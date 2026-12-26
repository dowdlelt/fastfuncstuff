"""Population receptive-field (pRF) fitting primitives.

The compressive spatial summation (CSS) model and every convention here - the
super-grid seed list, the ``(row, column, sigma, gain, exponent)`` parameter
order, the one-based square-frame pixel coordinates, the parameter bounds, and
the staged fit - come from:

    Kay KN, Winawer J, Mezer A, Wandell BA (2013).
    Compressive spatial summation in human visual cortex.
    Journal of Neurophysiology 110(2), 481-494.
    https://doi.org/10.1152/jn.00105.2013

    analyzePRF (MATLAB), by Kendrick Kay - http://kendrickkay.net/analyzePRF/
    Copyright (c) 2014 Kendrick Kay. Licensed CC BY 3.0 Unported.

Work published using these primitives should cite Kay et al. 2013.

The grid search deliberately returns seeds instead of refining them, so callers
can validate it independently and choose an optimizer suited to their workload.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.glm.core import nuisance_basis, orthogonalize_design
from fastfuncstuff.utils import linalg_device, shape_bucket, widest_float_dtype


@dataclass(frozen=True)
class PRFGrid:
    """Candidate spatial/CSS parameters using MATLAB's one-based pixel coordinates."""

    parameters: torch.Tensor  # (n_candidates, 4): row, column, sigma, exponent

    @property
    def n_candidates(self) -> int:
        return self.parameters.shape[0]


@dataclass
class PRFGridFit:
    """Best super-grid candidate and linear gain for every fitted voxel."""

    candidate_index: torch.Tensor  # (n_voxels,), zero-based
    hrf_index: torch.Tensor  # (n_voxels,), zero-based
    parameters: torch.Tensor  # (n_voxels, 4): row, column, sigma, exponent
    gain: torch.Tensor  # (n_voxels,), constrained non-negative
    correlation: torch.Tensor  # (n_voxels,)
    r2: torch.Tensor  # (n_voxels,), correlation squared
    # Each HRF's own best grid candidate, kept only under track_per_hrf. The
    # winner above is the max over these; these are what seed a forced-HRF refine.
    correlation_per_hrf: torch.Tensor | None = None  # (n_voxels, n_hrfs)
    candidate_per_hrf: torch.Tensor | None = None  # (n_voxels, n_hrfs), int32
    grid_parameters: torch.Tensor | None = None  # (n_candidates, 4), the full table

    def seeds_for_hrf(self, hrf_index: torch.Tensor) -> PRFGridFit:
        """Re-seed every voxel at the given HRF's *own* best super-grid candidate.

        Forcing only ``hrf_index`` and leaving ``parameters`` at the global winner
        starts Gauss-Newton from the position the *winning* HRF preferred, which is
        not neutral: HRF delay trades against position along the sweep, so a
        non-winning HRF's grid optimum sits systematically elsewhere (about a third
        of a pixel per library step). Under a step limit and early stopping that
        biases the comparison toward whichever HRF supplied the seed. The super grid
        already scored every (candidate, HRF) pair, so the honest seed is free --
        it just has to be kept.

        Falls back to forcing the HRF alone when the per-HRF tables were not
        tracked, which keeps callers that never asked for them working unchanged.
        ``gain`` is left at the winner's value: refinement solves it by variable
        projection and never reads the seed.
        """
        if self.candidate_per_hrf is None or self.grid_parameters is None:
            return replace(self, hrf_index=hrf_index)
        rows = torch.arange(hrf_index.shape[0], device=hrf_index.device)
        candidate = self.candidate_per_hrf[rows, hrf_index].long()
        correlation = (
            self.correlation_per_hrf[rows, hrf_index]
            if self.correlation_per_hrf is not None
            else self.correlation
        )
        return replace(
            self,
            hrf_index=hrf_index,
            candidate_index=candidate,
            parameters=self.grid_parameters.to(self.parameters.device)[candidate],
            correlation=correlation,
            r2=correlation.square(),
        )


@dataclass(frozen=True)
class PRFRefinementConfig:
    """Numerical controls for bounded CSS Gauss-Newton refinement."""

    max_iter: int = 50
    damping: float = 1e-3
    step_tolerance: float = 1e-4
    # In stimulus pixels. Below about half a pixel the Gaussian is one pixel whatever its
    # size: sigma and gain trade off without limit (gains past 1e20), the position
    # gradient vanishes and Gauss-Newton stalls in that corner. On ds004496 unit 6995 a
    # 1e-3 floor lost 76 voxels to analyzePRF by > 0.5 R2 points; 0.5 lost 11 and won 119.
    min_sigma: float = 0.5
    min_exponent: float = 1e-3
    max_line_search: int = 4
    # After refining in the data's dtype, refine again from that answer in this
    # one (None: don't). The CSS model itself is precision-dependent at small
    # exponents: drive^n ~ 1 for any drive that has not underflowed, so where the
    # Gaussian's tail stops counting is set by the float range (~13 sigma in
    # float32, ~38 in float64), and analyzePRF -- float64 -- fits that function.
    # On ds003787 46% of screened vertices settle at n < 0.01, and float32 alone
    # was >0.5 R2 points worse than float64 on 17% of them; the polish brings it
    # to 1.3% for ~5x the float32 refinement (float64 throughout is ~7x).
    polish_dtype: torch.dtype | None = torch.float64
    # Refine the mean of runs that share a stimulus and a nuisance design instead
    # of every run (see _plan_repeat_collapse). Exact, not an approximation; off
    # only to A/B it.
    collapse_repeats: bool = True
    fix_exponent: bool = False
    stagewise_exponent: bool = False
    # Which of (row, column, sigma, exponent) Gauss-Newton may move, by index.
    # None means the historical behaviour: a prefix, all four or the first three
    # under fix_exponent. An explicit set exists for the per-stimulus-type fit,
    # where a parameter can be tied across types (held at the combined fit's
    # value) while another is refit per type -- which is not a prefix.
    free_parameters: tuple[int, ...] | None = None

    def free_indices(self) -> tuple[int, ...]:
        """The parameter columns Gauss-Newton may move, ascending."""
        if self.free_parameters is None:
            return (0, 1, 2) if self.fix_exponent else (0, 1, 2, 3)
        chosen = tuple(sorted(set(self.free_parameters)))
        if not chosen or any(index not in (0, 1, 2, 3) for index in chosen):
            raise ValueError(
                f"free_parameters must be a non-empty subset of (0, 1, 2, 3), got "
                f"{self.free_parameters}"
            )
        if self.fix_exponent:
            # fix_exponent NARROWS the set rather than conflicting with it: the
            # stagewise refinement composes the two by holding the exponent for
            # its first stage, so a caller's free set has to survive that. A
            # caller who asked for the exponent and nothing else gets told.
            chosen = tuple(column for column in chosen if column != 3)
            if not chosen:
                raise ValueError(
                    "free_parameters is the exponent alone but fix_exponent holds it, "
                    "leaving nothing for Gauss-Newton to move"
                )
        return chosen


@dataclass
class PRFRefinedFit:
    """Refined CSS parameters and full-fit metrics for every voxel."""

    candidate_index: torch.Tensor
    hrf_index: torch.Tensor
    parameters: torch.Tensor  # (n_voxels, 4): row, column, sigma, exponent
    gain: torch.Tensor
    correlation: torch.Tensor
    r2: torch.Tensor  # Coefficient of determination after nuisance projection
    residual_ss: torch.Tensor
    n_iters: torch.Tensor
    converged: torch.Tensor


@dataclass
class PRFTypeGainFit:
    """Per-stimulus-type response of one fitted pRF.

    The tied model: every type shares the receptive field in ``parameters`` and
    gets its own gain, so the comparison between types is a comparison of
    response size at the same location and scale. ``r2`` is the joint fit of all
    types; ``single_r2`` is the same pRF with one gain for everything, and the
    difference is the direct answer to whether a voxel distinguishes the types
    at all.
    """

    gains: torch.Tensor  # (n_voxels, n_types)
    amplitude: torch.Tensor  # (n_voxels, n_types), response peak above baseline
    residual_ss: torch.Tensor
    total_ss: torch.Tensor
    r2: torch.Tensor
    single_r2: torch.Tensor

    @property
    def delta_r2(self) -> torch.Tensor:
        """How much separating the types bought, in R2."""
        return self.r2 - self.single_r2


@dataclass
class PRFPerTypeFit:
    """A pRF per stimulus type: the fully flexible end of the ladder.

    ``parameters`` is ``(n_voxels, n_types, 4)``. Which of the four a type may
    move is the caller's choice (``free_parameters``); the rest keep the value
    the combined fit gave them, identical across types.
    """

    parameters: torch.Tensor  # (n_voxels, n_types, 4)
    gains: torch.Tensor  # (n_voxels, n_types)
    amplitude: torch.Tensor  # (n_voxels, n_types)
    residual_ss: torch.Tensor
    total_ss: torch.Tensor
    r2: torch.Tensor
    free_parameters: tuple[int, ...] = ()
    n_sweeps: int = 0


@dataclass
class PRFCrossValidationFit:
    """Held-out metrics from fold-local leave-one-run-out pRF fitting."""

    r2: torch.Tensor
    residual_ss: torch.Tensor
    total_ss: torch.Tensor


def stimulus_pixel_axes(
    stimulus_shape: tuple[int, int],
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the row and column coordinates of each aperture pixel.

    analyzePRF evaluates the Gaussian on a square ``resmx x resmx`` grid and then
    centers that square into the true ``rows x columns`` aperture (``placematrix``
    with an empty position). Every pRF coordinate — the super-grid seeds, the
    parameter bounds, and the reported eccentricity — therefore lives in the
    square frame, whose center is ``(1 + resmx) / 2`` on both axes. Working in
    the aperture's own 1..rows / 1..columns frame instead silently shifts every
    non-square fit; this offset reproduces the square frame exactly.
    """
    rows, columns = stimulus_shape
    extent = max(rows, columns)
    row_axis = torch.arange(1, rows + 1, device=device, dtype=dtype) + (extent - rows) // 2
    column_axis = torch.arange(1, columns + 1, device=device, dtype=dtype) + (extent - columns) // 2
    return row_axis, column_axis


def choose_aperture_bin_factor(length: int, target: int) -> int:
    """Pick the block-mean factor that divides ``length`` and lands nearest ``target``.

    An exact divisor keeps every output pixel an equal-area average of the same
    number of input pixels, so a 1080-pixel aperture becomes 108 (factor 10)
    rather than an uneven resampling to exactly 100. Ties prefer the smaller
    factor, i.e. the higher-resolution aperture. Divisors that would land below
    half the target are rejected: a prime length like 101 has only itself as a
    non-trivial divisor, and collapsing the axis to a single pixel is far worse
    than leaving it for the caller's resize fallback.
    """
    if length <= target or target < 1:
        return 1
    divisors = [
        factor
        for factor in range(1, length + 1)
        if length % factor == 0 and length / factor >= target / 2
    ]
    return min(divisors, key=lambda factor: (abs(length / factor - target), factor))


def downsample_aperture(movie: torch.Tensor, target: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Block-average a ``rows x columns x time`` aperture down to roughly ``target`` pixels.

    The pRF Gaussian is evaluated over every aperture pixel, so refinement cost
    and memory scale with the aperture area: a 1080x1080 stimulus is ~136x the
    work of the ~100x100 aperture analyzePRF resizes to. Block averaging turns a
    binary mask into fractional coverage, which is what the reference's
    ``imresize`` produces too. Axes whose length has no useful divisor fall back
    to an area-weighted resize, which is uneven but never leaves the aperture
    at full resolution.
    """
    rows, columns, _ = movie.shape
    row_factor = choose_aperture_bin_factor(rows, target)
    column_factor = choose_aperture_bin_factor(columns, target)
    if row_factor == 1 and column_factor == 1:
        return movie, (rows, columns)

    # A divisor of 1 on an axis that still needs shrinking means the length is
    # prime-ish; resize that axis rather than silently keeping it huge.
    stuck = (row_factor == 1 and rows > target) or (column_factor == 1 and columns > target)
    if stuck:
        frames = movie.permute(2, 0, 1).unsqueeze(1)
        resized = F.interpolate(
            frames,
            size=(min(rows, target), min(columns, target)),
            mode="area",
        )
        binned = resized[:, 0].permute(1, 2, 0).contiguous()
    else:
        binned = movie.reshape(
            rows // row_factor,
            row_factor,
            columns // column_factor,
            column_factor,
            movie.shape[2],
        ).mean(dim=(1, 3))
    return binned.contiguous(), (binned.shape[0], binned.shape[1])


def _hrf_convolve_columns(values: torch.Tensor, hrf: torch.Tensor) -> torch.Tensor:
    """Causally convolve every column of a ``(time, batch)`` matrix with one HRF.

    The HRF is shared across the batch, so this is a banded lower-triangular
    Toeplitz matrix applied to every column at once -- a plain GEMM.

    ``F.conv1d`` is the obvious spelling and was the original one, but the batch
    here is one channel per voxel-parameter (voxels x 4) against a kernel of a
    few dozen taps, which is the worst possible shape for cuDNN. With
    ``cudnn.benchmark`` on -- as ffs had it until 2026-12-25 -- the first call probes
    algorithms needing a **3.4 GB** workspace (measured, 4,724-voxel chunk)
    purely to time them, and that one probe was the peak VRAM of the entire pRF
    fit, scaling with whatever chunk size the memory model picks. Turning
    autotuning off for the call removes the spike but picks an algorithm 15x
    slower. The GEMM has no autotune step at all, and is also 1.4-2x faster than
    the autotuned convolution and uses half the memory, measured at 300/600/1200
    timepoints. It costs ``n_timepoints`` more flops per output than the
    convolution does, so a run long enough for that to matter (far beyond 1200
    TRs) would want the FFT form instead.

    TF32 is switched off for the GEMM. It is worth ~20% here, but it makes the
    prediction differ from the convolution by ~2e-4 relative, and that is enough
    to push ill-conditioned voxels into a different local optimum of the flat
    sigma/exponent valley. Full fp32 keeps this bit-identical to the convolution
    it replaces, and is still faster than it.
    """
    n_timepoints = values.shape[0]
    positions = torch.arange(n_timepoints, device=values.device)
    lag = positions.view(-1, 1) - positions.view(1, -1)
    causal_hrf = torch.where(
        (lag >= 0) & (lag < hrf.numel()),
        hrf[lag.clamp(0, hrf.numel() - 1)],
        torch.zeros((), device=values.device, dtype=values.dtype),
    )
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return causal_hrf @ values
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32


class _HRFApplier:
    """Convolve a time-by-voxel block whose voxels may use different HRFs.

    Voxels are kept sorted by HRF, so each HRF owns a contiguous column range and
    is applied as one GEMM against a slice -- no gather, no scatter. This is what
    lets a mixed-HRF refinement run as a single full-width batch: everything
    upstream (receptive fields, neural drive, derivatives) is HRF-agnostic, and
    only this step has to know which voxel wants which HRF.

    Grouping the voxels *outside* the batch instead, one refinement per HRF, is
    what the code used to do, and it made every operation 20x smaller and purely
    launch-bound: ~100-row predictions taking as long as 4,724-row ones.
    """

    def __init__(self, hrfs: torch.Tensor, bounds: Sequence[int] | None = None) -> None:
        self.hrfs = hrfs if hrfs.ndim == 2 else hrfs.unsqueeze(0)
        if bounds is not None and len(bounds) != self.hrfs.shape[0] + 1:
            raise ValueError("bounds must hold one boundary per HRF plus a final end")
        self.bounds = None if bounds is None else [int(bound) for bound in bounds]
        self._matrix_cache: dict[tuple, torch.Tensor] = {}
        self._nuisance_refs: dict[int, torch.Tensor] = {}

    def with_bounds(self, bounds: Sequence[int]) -> _HRFApplier:
        """Return a view with new column boundaries, reusing the built matrices."""
        applier = _HRFApplier(self.hrfs, bounds)
        applier._matrix_cache = self._matrix_cache
        applier._nuisance_refs = self._nuisance_refs
        return applier

    def _matrices(
        self,
        n_timepoints: int,
        run: _ApertureRun | None = None,
        nuisance_basis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Banded lower-triangular Toeplitz operators, one per HRF, cached per run length.

        With ``run``, the operator is composed with that run's frame expansion:
        ``(n_hrfs, time, unique_frames)``, columns of the Toeplitz matrix summed
        over the timepoints that show the same frame. With ``nuisance_basis``
        (orthonormal ``Q``), the operator is pre-projected ``(I - Q Q^T) H`` once
        per run so downstream predictions and derivatives skip per-iteration
        nuisance projection completely.
        """
        nuis_id = None if nuisance_basis is None else id(nuisance_basis)
        key = (n_timepoints, None if run is None else run.key, nuis_id)
        cached = self._matrix_cache.get(key)
        if cached is None:
            if nuisance_basis is not None:
                if nuisance_basis.shape[0] != n_timepoints:
                    raise ValueError(
                        f"nuisance basis has {nuisance_basis.shape[0]} rows, expected {n_timepoints}"
                    )
                base = self._matrices(n_timepoints, run)
                q = nuisance_basis.to(device=base.device, dtype=base.dtype)
                # (n_hrfs, T, F) - (T, K) @ ((K, T) @ (n_hrfs, T, F))
                cached = base - torch.matmul(q, torch.matmul(q.T, base))
                self._nuisance_refs[nuis_id] = nuisance_basis
            elif run is None:
                positions = torch.arange(n_timepoints, device=self.hrfs.device)
                lag = positions.view(-1, 1) - positions.view(1, -1)
                valid = (lag >= 0) & (lag < self.hrfs.shape[1])
                gathered = self.hrfs[:, lag.clamp(0, self.hrfs.shape[1] - 1)]
                cached = torch.where(valid, gathered, torch.zeros((), device=self.hrfs.device))
            else:
                # Summed on the CPU: index_add_ with repeated indices is an
                # atomic float scatter on MPS (and CUDA), whose order -- and so
                # last bit -- changes run to run, which made whole fits differ.
                toeplitz = self._matrices(n_timepoints).cpu()
                cached = (
                    torch.zeros((*toeplitz.shape[:2], run.n_frames), dtype=toeplitz.dtype)
                    .index_add_(2, run.inverse.cpu(), toeplitz)
                    .to(self.hrfs.device)
                )
            self._matrix_cache[key] = cached
        return cached

    def apply(
        self,
        values: torch.Tensor,
        block: int = 1,
        run: _ApertureRun | None = None,
        nuisance_basis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convolve ``(time, voxels * block)`` columns, ``block`` adjacent per voxel.

        With ``run``, ``values`` holds one row per *unique frame* of that run and
        the result has one row per timepoint (see :meth:`_matrices`).
        """
        if run is None:
            matrices = self._matrices(values.shape[0], nuisance_basis=nuisance_basis)
        else:
            matrices = self._matrices(run.n_timepoints, run, nuisance_basis=nuisance_basis)
        return self._convolve(matrices, values, block)

    def session_matrices(
        self,
        runs: Sequence[_ApertureRun],
        sets: Sequence[int],
        bases: Sequence[torch.Tensor | None],
    ) -> torch.Tensor:
        """Every run's operator in one: ``(n_hrfs, all timepoints, all distinct frames)``.

        ``sets[i]`` numbers the distinct frame set run ``i`` shows; the columns hold the
        sets in that order.
        """
        key = tuple(
            (r.key, r.n_frames, s, id(b)) for r, s, b in zip(runs, sets, bases, strict=True)
        )
        cached = self._matrix_cache.get(key)
        if cached is None:
            sizes = dict(zip(sets, (run.n_frames for run in runs), strict=True))
            offsets = [sum(sizes[i] for i in range(s)) for s in sets]
            cached = self.hrfs.new_zeros(
                (self.hrfs.shape[0], sum(r.n_timepoints for r in runs), sum(sizes.values()))
            )
            row = 0
            for run, column, basis in zip(runs, offsets, bases, strict=True):
                block = cached[:, row : row + run.n_timepoints, column : column + run.n_frames]
                block.copy_(self._matrices(run.n_timepoints, run, basis))
                row += run.n_timepoints
            self._matrix_cache[key] = cached
        return cached

    def _convolve(self, matrices: torch.Tensor, values: torch.Tensor, block: int) -> torch.Tensor:
        # TF32 would perturb the prediction by ~2e-4 relative, enough to push
        # ill-conditioned voxels into a different local optimum of the flat
        # sigma/exponent valley. See _hrf_convolve_columns.
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            if self.bounds is None:
                return matrices[0] @ values
            convolved = values.new_empty((matrices.shape[1], values.shape[1]))
            n_columns = values.shape[1]
            for index, (start, end) in enumerate(
                zip(self.bounds[:-1], self.bounds[1:], strict=True)
            ):
                if end > start:
                    first, last = start * block, end * block
                    # Every group's width is data-dependent, so on MPS each would
                    # be a fresh kernel compile. Convolve a shape-bucketed window
                    # around the group instead and keep only its own columns.
                    width = shape_bucket(last - first, values.device, limit=n_columns)
                    window = min(first, n_columns - width)
                    result = matrices[index] @ values[:, window : window + width]
                    convolved[:, first:last] = result[:, first - window : last - window]
            return convolved
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32


def _as_applier(hrf: torch.Tensor | _HRFApplier) -> _HRFApplier:
    """Accept a single shared HRF or a per-voxel applier interchangeably."""
    return hrf if isinstance(hrf, _HRFApplier) else _HRFApplier(hrf)


def _group_bounds(group: torch.Tensor, n_groups: int) -> list[int]:
    """Start/end column of each group in an ascending-sorted group vector.

    One host transfer per call, which is why the boundaries are materialised as
    Python ints: reading them inside the convolution would sync per HRF per run.
    """
    counts = torch.bincount(group, minlength=n_groups)
    return [0, *torch.cumsum(counts, dim=0).tolist()]


def _subdivide_eccentricities(values: Sequence[float], steps: int) -> list[float]:
    """Insert ``steps - 1`` rings between consecutive reference eccentricities.

    The reference ring spacing is roughly geometric, so new rings are placed
    geometrically too -- linear interpolation would crowd the periphery and
    leave the fovea, where pRFs are smallest and most densely packed, coarse.
    """
    if steps <= 1:
        return list(values)
    subdivided = [float(values[0])]
    for inner, outer in zip(values[:-1], values[1:], strict=True):
        for step in range(1, steps + 1):
            fraction = step / steps
            if inner <= 0.0:
                subdivided.append(float(outer) * fraction)
            else:
                subdivided.append(float(inner) * (float(outer) / float(inner)) ** fraction)
    return subdivided


def make_analyzeprf_grid(
    stimulus_shape: tuple[int, int],
    *,
    eccentricities: Sequence[float] = (
        0.0,
        0.00551,
        0.014,
        0.0269,
        0.0459,
        0.0731,
        0.112,
        0.166,
        0.242,
        0.348,
        0.498,
        0.707,
        1.0,
    ),
    n_angles: int = 16,
    exponents: Sequence[float] = (0.5, 0.25, 0.125),
    sigma_steps_per_octave: int = 1,
    eccentricity_steps: int = 1,
    angle_mode: str = "uniform",
    sigma_mode: str = "absolute",
    size_slopes: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> PRFGrid:
    """Construct the analyzePRF super-grid of Gaussian CSS candidates.

    Candidate coordinates use the MATLAB convention: row then column, both
    one-based.  The reference sigma grid is 1, 2, 4, ... pixels up to the longest
    stimulus dimension, and CSS exponents are the reference defaults.

    ``sigma_steps_per_octave`` and ``eccentricity_steps`` subdivide the sigma and
    eccentricity axes; with ``n_angles`` they control how finely the seed grid
    samples the parameter space. Density matters beyond seeding: the super-grid
    also picks the HRF, and its errors are quantization, not unidentifiability --
    the *correct* HRF is scored at an off-grid position, and that penalty can
    exceed the cost of a neighbouring HRF that happens to land on a better grid
    point. Finer sampling removes the handicap.

    ``angle_mode`` decides how the angular budget is spread over the rings.
    ``"uniform"`` is the reference's: ``n_angles`` on every ring, so arc spacing
    grows from 0.12 px at the innermost ring to 21 px at the outermost.
    ``"arc"`` scales the count with radius for constant pixel spacing.

    **Uniform measured better, and the reason is worth keeping.** At matched
    candidate counts (8.1k vs 8.7k) uniform picked the refine-selected HRF for
    84.2% of well-fit voxels against arc's 82.0%, and arc stayed behind even at
    twice the candidates. Constant *pixel* spacing is the wrong invariant: pRF
    size grows about linearly with eccentricity, so uniform angles already give
    constant spacing measured in pRF widths -- it is cortical-magnification-aware
    in the metric that matters. Making the spacing constant in pixels instead
    strips the mid-eccentricity rings down to 2-5 angles, which is genuinely too
    coarse where much of V1/V2 lives. ``"arc"`` is kept for stimulus geometries
    where that trade may differ, but it is not the default for good reason.

    ``sigma_mode`` is the one that did pay, modestly. ``"absolute"`` is the
    reference's: the same sigma ladder at every eccentricity, which spends
    candidates on combinations anatomy rules out -- a 64-pixel pRF at the fovea,
    a 1-pixel one at the far periphery. ``"slope"`` samples the slope of the
    linear size-versus-eccentricity relationship (Freeman & Simoncelli 2011)
    instead, so each ring gets the sizes plausible *there*; this is the CNI
    toolbox's parametrisation. Measured, it lifts HRF agreement 84.2% -> 85.1%
    for 22% more candidates (0.8 -> 1.0 s), and 86.0% when combined with a much
    finer angular grid. Worth having; not a transformation.
    """
    rows, columns = stimulus_shape
    if rows < 1 or columns < 1:
        raise ValueError(f"stimulus_shape must be positive, got {stimulus_shape}")
    if n_angles < 1:
        raise ValueError("n_angles must be positive")
    if sigma_steps_per_octave < 1 or eccentricity_steps < 1:
        raise ValueError("sigma_steps_per_octave and eccentricity_steps must be positive")
    if angle_mode not in ("uniform", "arc"):
        raise ValueError(f"angle_mode must be 'uniform' or 'arc', got {angle_mode!r}")
    if sigma_mode not in ("absolute", "slope"):
        raise ValueError(f"sigma_mode must be 'absolute' or 'slope', got {sigma_mode!r}")
    if sigma_mode == "slope" and (not size_slopes or any(s <= 0 for s in size_slopes)):
        raise ValueError("size_slopes must contain positive values")
    if not exponents or any(exponent <= 0 for exponent in exponents):
        raise ValueError("exponents must contain positive values")

    extent = max(rows, columns)
    n_octaves = extent.bit_length()
    sigmas = [
        float(2 ** (octave + step / sigma_steps_per_octave))
        for octave in range(n_octaves)
        for step in range(sigma_steps_per_octave)
        if 2 ** (octave + step / sigma_steps_per_octave) <= extent
    ]
    eccentricities = _subdivide_eccentricities(eccentricities, eccentricity_steps)
    largest_eccentricity = max(eccentricities) or 1.0
    # Seeds live in the square resmx frame (see stimulus_pixel_axes), so both
    # centers are (1 + resmx) / 2 even when the aperture is not square.
    center_row = center_column = (1.0 + extent) / 2.0
    candidates: list[tuple[float, float, float, float]] = []

    for eccentricity in eccentricities:
        if eccentricity == 0:
            ring_angles = 1
        elif angle_mode == "arc":
            ring_angles = max(1, round(n_angles * eccentricity / largest_eccentricity))
        else:
            ring_angles = n_angles
        if sigma_mode == "slope":
            # Sizes plausible at THIS eccentricity, floored at the smallest
            # absolute sigma so the foveal ring is not left with sigma ~ 0.
            radius = eccentricity * extent
            ring_sigmas = sorted({max(slope * radius, sigmas[0]) for slope in size_slopes})
        else:
            ring_sigmas = sigmas
        for index in range(ring_angles):
            angle = index * (2 * math.pi / ring_angles)
            row = center_row - math.sin(angle) * eccentricity * extent
            column = center_column + math.cos(angle) * eccentricity * extent
            for sigma in ring_sigmas:
                for exponent in exponents:
                    candidates.append((row, column, sigma * exponent**0.5, exponent))

    return PRFGrid(torch.tensor(candidates, device=device, dtype=dtype))


def gaussian_receptive_fields(
    parameters: torch.Tensor,
    stimulus_shape: tuple[int, int],
) -> torch.Tensor:
    """Return flattened, continuous unit-mass Gaussian receptive fields.

    The normalization is ``2*pi*sigma^2``, matching analyzePRF rather than
    renormalizing each image after its support is clipped at the aperture edge.
    """
    if parameters.ndim != 2 or parameters.shape[1] != 4:
        raise ValueError("parameters must have shape (n_candidates, 4)")
    row_axis, column_axis = stimulus_pixel_axes(
        stimulus_shape, device=parameters.device, dtype=parameters.dtype
    )
    row_grid, column_grid = torch.meshgrid(row_axis, column_axis, indexing="ij")

    center_row = parameters[:, 0, None, None]
    center_column = parameters[:, 1, None, None]
    sigma = parameters[:, 2, None, None].abs().clamp_min(torch.finfo(parameters.dtype).eps)
    squared_distance = (row_grid - center_row).square() + (column_grid - center_column).square()
    fields = torch.exp(-squared_distance / (2 * sigma.square())) / (2 * torch.pi * sigma.square())
    return fields.flatten(start_dim=1).contiguous()


def predict_prf_runwise(
    stimulus_runs: Sequence[torch.Tensor],
    receptive_fields: torch.Tensor,
    exponents: torch.Tensor,
    hrf: torch.Tensor | _HRFApplier,
) -> torch.Tensor:
    """Predict one time series per candidate without convolving across runs."""
    if receptive_fields.ndim != 2:
        raise ValueError("receptive_fields must have shape (n_candidates, n_pixels)")
    n_candidates, n_pixels = receptive_fields.shape
    if exponents.shape != (n_candidates,):
        raise ValueError("exponents must contain one value per receptive field")
    if isinstance(hrf, torch.Tensor) and (hrf.ndim != 1 or hrf.numel() == 0):
        raise ValueError("hrf must be a non-empty one-dimensional tensor")

    def drives():
        for run_index, stimulus in enumerate(stimulus_runs):
            if stimulus.ndim != 2 or stimulus.shape[1] != n_pixels:
                raise ValueError(
                    f"stimulus run {run_index} must have shape (time, {n_pixels}), got {tuple(stimulus.shape)}"
                )
            yield (stimulus @ receptive_fields.T).clamp_min(0).pow(exponents)

    return _convolve_prf_drives(drives(), hrf)


def _convolve_prf_drives(
    neural_drives: Iterable[torch.Tensor], hrf: torch.Tensor | _HRFApplier
) -> torch.Tensor:
    """Apply an HRF to independent runs without mixing their boundary samples."""
    applier = _as_applier(hrf)
    return torch.cat([applier.apply(drive) for drive in neural_drives], dim=0)


@dataclass(frozen=True)
class _NuisanceBases:
    """Orthonormal bases of per-run nuisance, factored once for repeated projection.

    ``orthogonalize_design`` factors its nuisance on every call, and on MPS that
    QR is routed to the CPU, so each projection is a host round trip. The GN loop
    projects several times per iteration against the same nuisance; this holds
    the identical ``Q`` that each of those calls would have recomputed.
    """

    bases: tuple[torch.Tensor | None, ...]


def _nuisance_bases(
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None,
    device: torch.device,
    dtype: torch.dtype,
) -> _NuisanceBases | None:
    """Factor per-run nuisance exactly as :func:`orthogonalize_design` would."""
    if nuisance_per_run is None or isinstance(nuisance_per_run, _NuisanceBases):
        return nuisance_per_run
    bases: list[torch.Tensor | None] = []
    for index, nuisance in enumerate(nuisance_per_run):
        # Equal designs (drift alone, say) share one basis, which is how
        # _predict_runs knows that two runs predict the same.
        twin = next(
            (i for i in range(index) if _same_nuisance(nuisance_per_run[i], nuisance)), None
        )
        bases.append(
            nuisance_basis(nuisance.to(device=device, dtype=dtype)) if twin is None else bases[twin]
        )
    return _NuisanceBases(tuple(bases))


def _project_per_run(
    values: torch.Tensor,
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None,
    run_starts: Sequence[int],
) -> torch.Tensor:
    """Project time-by-feature values from block-diagonal per-run nuisance."""
    if nuisance_per_run is None:
        return values
    run_ends = [*run_starts[1:], values.shape[0]]
    if isinstance(nuisance_per_run, _NuisanceBases):
        if len(nuisance_per_run.bases) != len(run_starts):
            raise ValueError("nuisance_per_run must contain one matrix per run")
        projected = []
        for start, end, basis in zip(run_starts, run_ends, nuisance_per_run.bases, strict=True):
            run_values = values[start:end]
            if basis is not None and basis.shape[0] != run_values.shape[0]:
                raise ValueError(
                    f"nuisance basis has {basis.shape[0]} rows, expected {run_values.shape[0]}"
                )
            projected.append(
                run_values if basis is None else run_values - basis @ (basis.T @ run_values)
            )
        return torch.cat(projected, dim=0)
    if len(nuisance_per_run) != len(run_starts):
        raise ValueError("nuisance_per_run must contain one matrix per run")

    projected = []
    for run_index, (start, end, nuisance) in enumerate(
        zip(run_starts, run_ends, nuisance_per_run, strict=True)
    ):
        run_values = values[start:end]
        nuisance = nuisance.to(device=values.device, dtype=values.dtype)
        if nuisance.shape[0] != run_values.shape[0]:
            raise ValueError(
                f"nuisance run {run_index} has {nuisance.shape[0]} rows, expected {run_values.shape[0]}"
            )
        projected.append(orthogonalize_design(run_values, nuisance))
    return torch.cat(projected, dim=0)


def project_nuisance_per_run(
    data: torch.Tensor,
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None,
    run_starts: Sequence[int],
) -> torch.Tensor:
    """Project per-run nuisance out of ``(n_voxels, n_timepoints)`` data.

    The voxel-major public spelling of the projection the fitting path uses
    internally. Anything comparing raw timecourses across runs -- a noise
    ceiling above all -- has to see the same projected data the fit is scored
    on, or shared drift gets counted as reproducible signal.
    """
    return _project_per_run(data.T, nuisance_per_run, run_starts).T


def _project_prf_derivatives(
    derivatives: torch.Tensor,
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None,
    run_starts: Sequence[int],
) -> torch.Tensor:
    """Project ``(time, voxel, parameter)`` derivatives per run."""
    n_timepoints, n_voxels, n_parameters = derivatives.shape
    flattened = derivatives.reshape(n_timepoints, n_voxels * n_parameters)
    return _project_per_run(flattened, nuisance_per_run, run_starts).reshape(
        n_timepoints, n_voxels, n_parameters
    )


@dataclass(frozen=True)
class _ApertureRun:
    """One stimulus run reduced to its distinct frames, laid out for separable contraction.

    Retinotopy stimuli repeat themselves: blank periods, and the same bar or
    wedge position shown on every sweep. A 306-TR bar run measured 27 distinct
    frames. The CSS drive of a repeated frame is identical, so it is computed
    once per distinct frame and expanded only by the HRF convolution, which is
    linear and absorbs the expansion exactly (``_HRFApplier._matrices``).

    ``frames`` is ``(n_frames * rows, columns)``: each frame's rows stacked, so
    one GEMM against per-voxel column profiles contracts every frame at once.
    """

    frames: torch.Tensor
    inverse: torch.Tensor  # (n_timepoints,) index of each timepoint's frame
    n_frames: int
    n_timepoints: int
    rows: int
    key: tuple[int, ...]
    # Occupied-line plans for the float64 contraction (_occupied_line_groups),
    # keyed by frame block, device and dtype. Shared by the copies .to() makes:
    # they hold the same frames.
    line_plans: dict = field(default_factory=dict, compare=False, repr=False)
    # Exact low-rank frame factorization plans, keyed by (device, dtype).
    svd_plans: dict = field(default_factory=dict, compare=False, repr=False)
    # Runs that show the same set of frames share this, so their drives are computed once.
    # Sessions often repeat one stimulus among others: three of six runs in ds004496.
    frame_set: object = field(default_factory=object, compare=False, repr=False)

    def to(self, device: torch.device | None = None, dtype: torch.dtype | None = None):
        """Move the frame table, so a compressed run passes anywhere a dense one does.

        Callers accept ``Sequence[Tensor] | Sequence[_ApertureRun]`` and some of
        them move the runs to the compute device first; without this an
        already-compressed run (the per-type streams, say) could not be handed
        to them.
        """
        frames = self.frames.to(device=device).to(dtype=dtype)
        inverse = self.inverse.to(device=device)
        if frames is self.frames and inverse is self.inverse:
            return self
        return replace(self, frames=frames, inverse=inverse)


def _compress_aperture_runs(
    stimulus_runs: Sequence[torch.Tensor] | Sequence[_ApertureRun],
    stimulus_shape: tuple[int, int],
) -> list[_ApertureRun]:
    """Deduplicate each run's frames; already-compressed runs pass through."""
    rows, columns = stimulus_shape
    compressed: list[_ApertureRun] = []
    tables: list[tuple[torch.Tensor, _ApertureRun]] = []
    for run_index, stimulus in enumerate(stimulus_runs):
        if isinstance(stimulus, _ApertureRun):
            compressed.append(stimulus)
            continue
        if stimulus.ndim != 2 or stimulus.shape[1] != rows * columns:
            raise ValueError(
                f"stimulus run {run_index} must have shape (time, {rows * columns}), "
                f"got {tuple(stimulus.shape)}"
            )
        # On the CPU whatever the compute device: Metal's unique(dim=0) took
        # ~360 ms per call on a 306 x 10,000 run, against milliseconds here.
        frames, inverse = plinalg.unique_rows(stimulus.cpu(), return_inverse=True)
        twin = next(
            (r for t, r in tables if t.dtype == frames.dtype and torch.equal(t, frames)), None
        )
        shared = (
            {}
            if twin is None
            else {name: getattr(twin, name) for name in ("line_plans", "svd_plans", "frame_set")}
        )
        compressed.append(
            _ApertureRun(
                frames=frames.reshape(-1, columns).to(stimulus.device).contiguous(),
                inverse=inverse.to(stimulus.device),
                n_frames=frames.shape[0],
                n_timepoints=stimulus.shape[0],
                rows=rows,
                # Identifies the expansion for the applier's operator cache; one
                # host read per run, at construction rather than per iteration.
                key=tuple(inverse.tolist()),
                **shared,
            )
        )
        if twin is None:
            tables.append((frames, compressed[-1]))
    return compressed


def decode_aperture_type_labels(
    stimulus_runs: Sequence[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor], int, list[float]]:
    """Read stimulus types out of the aperture's own pixel values.

    An aperture that codes its types in the frames -- 0 where nothing was shown,
    then one value per kind of thing -- needs no separate label file. Returns
    ``(binary_runs, type_labels, n_types, levels)``.

    **The distinct non-zero values ARE the codes, taken in ascending order.**
    Nothing tries to recover the integer a PNG was written with, because that
    integer does not survive the read: matplotlib normalises 8-bit to ``v/255``
    and 16-bit to ``v/65535``, and an RGB frame is luma-mixed, so codes 1 and 2
    arrive as ``0.0039/0.0078``, ``1.5e-5/3.1e-5`` or ``0.0028/0.0056``
    depending on the file. What survives all three is the ORDER and identity of
    the levels, so that is what the mapping uses: dimmest non-zero level is type
    1, next is type 2.

    **The returned apertures are binarised to presence.** They have to be: the
    neural drive is a sum of the aperture's values against the receptive field,
    so leaving a type-2 pixel at twice a type-1 pixel's value would give it
    twice the drive and bias the fitted pRF toward wherever the higher-numbered
    type appeared. The cost is that this mode cannot also carry graded contrast
    -- one channel cannot be both "how much" and "which kind".

    Raises when the aperture is really a contrast mask (more distinct levels
    than there could be types), and when one frame holds two different levels at
    once -- a type varying across SPACE within a frame, which needs a frame
    table per type rather than the shared one
    :func:`split_aperture_by_type` builds.
    """
    if not stimulus_runs:
        raise ValueError("no stimulus runs to decode")
    present = [torch.unique(run[run > 0]) for run in stimulus_runs if bool((run > 0).any())]
    if not present:
        raise ValueError("every aperture frame is blank, so there are no stimulus types to read")
    levels = torch.unique(torch.cat(present))
    if levels.numel() > MAX_STIMULUS_TYPES:
        raise ValueError(
            f"the aperture holds {levels.numel()} distinct non-zero values, more than the "
            f"{MAX_STIMULUS_TYPES} a type code could mean -- this looks like a graded "
            "contrast mask, so pass the types as -stim_types label files instead"
        )
    n_types = int(levels.numel())
    binary_runs, type_labels = [], []
    for run_index, run in enumerate(stimulus_runs):
        # Which level each pixel is, 0 for blank: an exact match, because the
        # levels came out of these very frames.
        code = torch.zeros(run.shape, dtype=torch.long, device=run.device)
        for index, level in enumerate(levels.tolist()):
            code[run == level] = index + 1
        per_frame = [torch.unique(frame[frame > 0]) for frame in code]
        clashes = [
            frame_index for frame_index, present in enumerate(per_frame) if present.numel() > 1
        ]
        if clashes:
            raise ValueError(
                f"aperture run {run_index} frame {clashes[0]} shows "
                f"{per_frame[clashes[0]].numel()} stimulus types at once. Types read from the "
                "aperture must not vary within a frame; a design that shows two kinds of "
                "stimulus simultaneously in different places needs a frame table per type, "
                "which is not implemented"
            )
        type_labels.append(
            torch.tensor(
                [0 if present.numel() == 0 else int(present[0]) for present in per_frame],
                device=run.device,
            )
        )
        binary_runs.append((run > 0).to(run.dtype))
    return binary_runs, type_labels, n_types, levels.tolist()


def split_aperture_by_type(
    run: _ApertureRun, type_labels: torch.Tensor, n_types: int
) -> list[_ApertureRun]:
    """One stream per stimulus type, all sharing a single frame table.

    A stimulus type label is per *timepoint*: 0 where nothing was shown, 1..N
    for which kind of thing it was. Stream ``k`` is the aperture movie with
    every frame outside type ``k`` blanked, so the per-type responses are
    additive and a voxel can hold a different pRF for each type.

    The trick is that nothing is blanked by building a masked movie. One blank
    frame is appended to the run's frame table, and each stream's ``inverse``
    points its off-type timepoints at that frame instead. Three things follow:
    the frame table is shared rather than copied N times; the neural drive is
    computed **once** against it, no matter how many types, because a blank
    frame drives nothing; and :class:`_HRFApplier` needs no change at all --
    each stream is an ordinary run with its own expansion, so its operator
    caches under its own key and the convolution is the only per-type work.

    Note that the frame dedup is untouched: the same bar position shown under
    two types stays one frame, which is exactly what lets the drive be shared.
    """
    if type_labels.shape[0] != run.n_timepoints:
        raise ValueError(
            f"type_labels has {type_labels.shape[0]} entries but the run has "
            f"{run.n_timepoints} timepoints"
        )
    if n_types < 1:
        raise ValueError("n_types must be positive")
    blank = run.n_frames
    frames = torch.cat([run.frames, run.frames.new_zeros(run.rows, run.frames.shape[1])], dim=0)
    labels = type_labels.to(run.inverse.device)
    streams = []
    for stimulus_type in range(1, n_types + 1):
        inverse = torch.where(labels == stimulus_type, run.inverse, blank)
        streams.append(
            _ApertureRun(
                frames=frames,
                inverse=inverse,
                n_frames=blank + 1,
                n_timepoints=run.n_timepoints,
                rows=run.rows,
                key=tuple(inverse.tolist()),
            )
        )
    return streams


def aperture_timepoints(stimulus_runs: Sequence[torch.Tensor] | Sequence[_ApertureRun]) -> int:
    """Total timepoints over runs given either dense movies or compressed ones."""
    return sum(
        run.n_timepoints if isinstance(run, _ApertureRun) else run.shape[0] for run in stimulus_runs
    )


def _frame_blocks(run: _ApertureRun, columns: int) -> list[slice]:
    """Frame ranges whose ``(frames * rows, voxels)`` contraction is at most one aperture.

    Keeps the separable intermediate no larger per voxel than the dense
    receptive field it replaces, so a stimulus with few repeats (a natural
    movie) costs the memory model nothing extra.
    """
    step = max(1, columns)
    return [slice(start, min(start + step, run.n_frames)) for start in range(0, run.n_frames, step)]


#: Column tile for grouping a frame's occupied lines (see _occupied_line_groups).
_LINE_TILE = 10


def _occupied_line_groups(
    run: _ApertureRun, frames: slice
) -> tuple[list[tuple[int, int, torch.Tensor, torch.Tensor]], torch.Tensor]:
    """A frame block's non-empty (frame, row) lines, grouped by the columns they span.

    Returns ``(groups, empty)``: each group is ``(start, stop, lines, panel)``,
    the lines whose occupied pixels all fall in columns ``start:stop`` (whole
    tiles of ``_LINE_TILE``) and those lines' pixels there; ``empty`` holds the
    lines with no pixel set. Built once per block, device and dtype.
    """
    key = (frames.start, frames.stop, run.frames.device, run.frames.dtype)
    plan = run.line_plans.get(key)
    if plan is not None:
        return plan
    block = run.frames[frames.start * run.rows : frames.stop * run.rows]
    occupied_pixels = block != 0
    occupied = occupied_pixels.any(dim=1)
    lines = torch.nonzero(occupied).squeeze(1)
    columns = torch.arange(block.shape[1], device=block.device)
    width = block.shape[1]
    first = torch.where(occupied_pixels, columns, width).amin(dim=1)[lines] // _LINE_TILE
    last = torch.where(occupied_pixels, columns, -1).amax(dim=1)[lines] // _LINE_TILE
    members: dict[tuple[int, int], list[int]] = {}
    for position, span in enumerate(zip(first.tolist(), last.tolist(), strict=True)):
        members.setdefault(span, []).append(position)
    groups = []
    for (first_tile, last_tile), positions in sorted(members.items()):
        index = lines[torch.tensor(positions, device=block.device)]
        start, stop = first_tile * _LINE_TILE, min((last_tile + 1) * _LINE_TILE, width)
        groups.append((start, stop, index, block[index, start:stop].contiguous()))
    plan = (groups, torch.nonzero(~occupied).squeeze(1))
    run.line_plans[key] = plan
    return plan


def _interval_line_plan(run: _ApertureRun):
    """Each occupied line as ``(frame, row, first, stop, value)`` arrays, or ``None``.

    ``None`` unless every non-empty (frame, row) line is a single run of one
    value: a bar inside a circle is, a checkerboard or graded contrast is not.
    Built once per run on the CPU.
    """
    key = ("interval",)
    if key in run.line_plans:
        return run.line_plans[key]
    block = run.frames.detach().cpu()
    occupied = block != 0
    lines = torch.nonzero(occupied.any(dim=1)).squeeze(1)
    plan = None
    if lines.numel():
        width = block.shape[1]
        columns = torch.arange(width)
        sub = occupied[lines]
        first = torch.where(sub, columns, width).amin(dim=1)
        stop = torch.where(sub, columns, -1).amax(dim=1) + 1
        values = block[lines, first]
        inside = (columns >= first.view(-1, 1)) & (columns < stop.view(-1, 1))
        if bool((block[lines] == torch.where(inside, values.view(-1, 1), 0)).all()):
            plan = tuple(
                t.contiguous().numpy()
                for t in (
                    lines // run.rows,
                    lines % run.rows,
                    first,
                    stop,
                    values.to(torch.float64),
                )
            )
    run.line_plans[key] = plan
    return plan


def _contract_occupied_lines(
    run: _ApertureRun, frames: slice, flat_profiles: torch.Tensor
) -> torch.Tensor:
    """``(lines, profiles)``: the block's lines against every column profile, skipping zeros.

    Equal to ``block @ flat_profiles.T`` -- the skipped terms are exact zeros, and
    on ds003787 the result is bit-identical -- but a bar inside a circle leaves
    44% of lines empty and 90% of pixels unset, so the grouped GEMMs do 15% of
    the work: 2.5x faster in float64, where the polish spends most of its time
    (26 of 33 s of the ds003787 parity fit). Each line is written once, so it is
    deterministic, unlike cuSPARSE's SpMM (faster still, but atomics change its
    last bits run to run). float32 stays dense: its GEMM is cheap enough that the
    small grouped ones lose, 3x slower.
    """
    groups, empty = _occupied_line_groups(run, frames)
    n_lines = (frames.stop - frames.start) * run.rows
    contracted = flat_profiles.new_empty((n_lines, flat_profiles.shape[0]))
    contracted.index_fill_(0, empty, 0.0)
    for start, stop, lines, panel in groups:
        contracted.index_copy_(0, lines, panel @ flat_profiles[:, start:stop].T)
    return contracted


def _reduce_rows(panels: torch.Tensor, row_weight: torch.Tensor, step: int = 8) -> torch.Tensor:
    """``(frames, voxels)`` = sum over rows of ``panels[f, r, v] * row_weight[v, r]``.

    A few frames at a time: done in one go, the product is a second copy of the
    contraction, which the chunk planner does not budget for.
    """
    out = panels.new_empty((panels.shape[0], panels.shape[2]))
    weights = row_weight.T.unsqueeze(0)
    for start in range(0, panels.shape[0], step):
        out[start : start + step] = (panels[start : start + step] * weights).sum(dim=1)
    return out


def _lowrank_frame_plan(
    run: _ApertureRun,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, bool] | None:
    """Exact low-rank factorization of a run's unique frames, or ``None`` if full-rank.

    For separable apertures (bars, rectangles, rings/wedges, checkerboards), each
    ``(rows, cols)`` frame ``F_f`` admits an exact factorization ``F_f = U_f V_f^T``
    of tiny rank ``r_f`` (``r_f = 1`` for every horizontal/vertical bar). Contracting
    ``row_w @ U^T * (col_p @ V^T)`` reduces ``_separable_drives`` by 10x-50x in both
    FLOPs and memory traffic across CPU, Metal, and CUDA at machine precision.

    Returns ``(U, V, frame_idx, sum_mat, all_rank1_full)`` or ``None``:
    - ``U``: ``(R, rows)``, ``V``: ``(R, cols)`` on ``run.frames.device`` / ``dtype``.
    - ``all_rank1_full``: True when every frame ``0..n_frames-1`` has rank 1 in order
      (zero scatter/reduce needed).
    - ``frame_idx``: ``(R,)`` frame indices when every non-blank frame has rank 1
      (direct assignment, zero duplicates, 100% deterministic).
    - ``sum_mat``: ``(n_frames, R)`` binary reduction matrix when some frames have
      rank > 1 (deterministic GEMM reduction on every backend).
    """
    dev, dt = run.frames.device, run.frames.dtype
    key = (dev, dt)
    if key in run.svd_plans:
        return run.svd_plans[key]
    frames_cpu = run.frames.detach().cpu().to(torch.float64).view(run.n_frames, run.rows, -1)
    n_frames, rows, cols = frames_cpu.shape
    n_occ = int((frames_cpu != 0).any(dim=2).sum().item())
    if n_occ == 0:
        plan = (
            torch.zeros((0, rows), device=dev, dtype=dt),
            torch.zeros((0, cols), device=dev, dtype=dt),
            torch.zeros((0,), device=dev, dtype=torch.long),
            None,
            False,
        )
        run.svd_plans[key] = plan
        return plan

    tol = 1e-13 if dt == torch.float64 else 1e-6
    budget = max(1, int(0.4 * n_occ))
    u_list: list[torch.Tensor] = []
    v_list: list[torch.Tensor] = []
    f_idx: list[int] = []
    total_r = 0
    max_rank = 0
    nonblank_frames = 0

    for f in range(n_frames):
        F = frames_cpu[f]
        f_max = float(F.abs().max().item())
        if f_max == 0.0:
            continue
        nonblank_frames += 1
        # Fast O(H*W) exact rank-1 check (catches every bar/rectangle in microseconds).
        row_max = F.abs().amax(dim=1)
        r0 = int(row_max.argmax().item())
        v0 = F[r0]
        v_norm2 = float(torch.dot(v0, v0).item())
        u0 = (F @ v0) / v_norm2
        err1 = float((F - u0[:, None] * v0[None, :]).abs().max().item())
        if err1 <= tol * f_max:
            u_list.append(u0.unsqueeze(0))
            v_list.append(v0.unsqueeze(0))
            f_idx.append(f)
            total_r += 1
            if max_rank < 1:
                max_rank = 1
        else:
            # Restrict SVD to occupied rows/cols only.
            occ_r = torch.nonzero(row_max > 0, as_tuple=False).squeeze(1)
            occ_c = torch.nonzero(F.abs().amax(dim=0) > 0, as_tuple=False).squeeze(1)
            sub = F[occ_r][:, occ_c]
            U_s, S_s, Vh_s = plinalg.svd(sub, full_matrices=False)
            rk = int((S_s > tol * float(S_s[0].item())).sum().item())
            if rk == 0:
                continue
            total_r += rk
            if total_r > budget:
                run.svd_plans[key] = None
                return None
            if rk > max_rank:
                max_rank = rk
            U_full = torch.zeros((rk, rows), dtype=torch.float64)
            V_full = torch.zeros((rk, cols), dtype=torch.float64)
            U_full[:, occ_r] = (U_s[:, :rk] * S_s[:rk].unsqueeze(0)).T
            V_full[:, occ_c] = Vh_s[:rk]
            u_list.append(U_full)
            v_list.append(V_full)
            f_idx.extend([f] * rk)
        if total_r > budget:
            run.svd_plans[key] = None
            return None

    U_mat = torch.cat(u_list, dim=0).to(device=dev, dtype=dt).contiguous()
    V_mat = torch.cat(v_list, dim=0).to(device=dev, dtype=dt).contiguous()
    if max_rank == 1 and nonblank_frames == n_frames:
        plan = (U_mat, V_mat, None, None, True)
    elif max_rank == 1:
        plan = (U_mat, V_mat, torch.tensor(f_idx, device=dev, dtype=torch.long), None, False)
    else:
        sum_mat = torch.zeros((n_frames, total_r), dtype=dt)
        for col_i, fr_i in enumerate(f_idx):
            sum_mat[fr_i, col_i] = 1.0
        plan = (U_mat, V_mat, None, sum_mat.to(device=dev).contiguous(), False)
    run.svd_plans[key] = plan
    return plan


def _separable_drives(
    run: _ApertureRun,
    column_profiles: torch.Tensor,
    row_weights: Sequence[tuple[torch.Tensor, int]],
) -> list[torch.Tensor]:
    """Contract a run's distinct frames against separable per-voxel fields.

    A field that factors as ``row_weight[v, r] * column_profile[v, c]`` meets a
    frame as ``row_weight[v] . (frame @ column_profile[v])``. ``column_profiles``
    is ``(k, voxels, columns)``; each ``(row_weight, j)`` pair reduces against
    the contraction with column profile ``j``. Returns ``(n_frames, voxels)``
    drives in ``row_weights`` order.

    This never forms a ``(voxels, pixels)`` field: the Gaussian costs
    ``rows + columns`` exponentials per voxel rather than ``rows * columns``,
    and the GEMM runs on distinct frames only.
    """
    n_profiles, n_voxels, n_columns = column_profiles.shape
    lr = _lowrank_frame_plan(run)
    if lr is not None:
        U_mat, V_mat, frame_idx, sum_mat, all_rank1_full = lr
        R = U_mat.shape[0]
        if R == 0:
            return [column_profiles.new_zeros((run.n_frames, n_voxels)) for _ in row_weights]
        flat_profiles = column_profiles.reshape(n_profiles * n_voxels, n_columns)
        col_proj = (flat_profiles @ V_mat.T).view(n_profiles, n_voxels, R)
        row_proj_cache: dict[int, torch.Tensor] = {}
        outputs: list[torch.Tensor] = []
        for row_weight, profile_index in row_weights:
            rw_id = id(row_weight)
            r_proj = row_proj_cache.get(rw_id)
            if r_proj is None:
                r_proj = row_weight @ U_mat.T  # (n_voxels, R)
                row_proj_cache[rw_id] = r_proj
            prod = (col_proj[profile_index] * r_proj).T  # (R, n_voxels)
            if all_rank1_full:
                outputs.append(prod)
            elif frame_idx is not None:
                out = column_profiles.new_zeros((run.n_frames, n_voxels))
                out[frame_idx] = prod
                outputs.append(out)
            else:
                assert sum_mat is not None
                outputs.append(sum_mat @ prod)
        return outputs

    if column_profiles.dtype == torch.float64 and column_profiles.device.type == "cpu":
        # The CPU polish's hot path: two running-sum lookups per line instead of the
        # GEMM, 5x faster on ds003787's bars (processing/numba_kernels.py).
        intervals = _interval_line_plan(run)
        if intervals is not None:
            from fastfuncstuff.processing.numba_kernels import interval_drives_cpu

            return interval_drives_cpu(intervals, run.n_frames, column_profiles, list(row_weights))
        # Wedges, rings and anything resampled to grey: 6x faster than the grouped GEMMs on
        # ds004496, whose row reduction alone cost as much as its products.
        from fastfuncstuff.processing.prf_cpu import strip_drives_cpu

        return strip_drives_cpu(run, column_profiles, list(row_weights))
    return _gemm_drives(run, column_profiles, row_weights)


def _gemm_drives(
    run: _ApertureRun,
    column_profiles: torch.Tensor,
    row_weights: Sequence[tuple[torch.Tensor, int]],
) -> list[torch.Tensor]:
    """:func:`_separable_drives` by matrix products: any frames, any device."""
    n_profiles, n_voxels, n_columns = column_profiles.shape
    flat_profiles = column_profiles.reshape(n_profiles * n_voxels, n_columns)
    outputs = [column_profiles.new_empty((run.n_frames, n_voxels)) for _ in row_weights]
    for frames in _frame_blocks(run, n_columns):
        if flat_profiles.dtype == torch.float64:
            panels = _contract_occupied_lines(run, frames, flat_profiles).view(
                frames.stop - frames.start, run.rows, n_profiles, n_voxels
            )
            for output, (row_weight, profile_index) in zip(outputs, row_weights, strict=True):
                output[frames] = _reduce_rows(panels[:, :, profile_index, :], row_weight)
            del panels
            continue
        block = run.frames[frames.start * run.rows : frames.stop * run.rows]
        # Voxel-major, so the row reduction is a batched matvec over contiguous
        # (frame, row) panels. The frame-major einsum it replaces reduced over a
        # strided view and cost 3-4x the GEMM itself on CPU and MPS alike.
        contracted = (flat_profiles @ block.T).view(n_profiles, n_voxels, -1, run.rows)
        for output, (row_weight, profile_index) in zip(outputs, row_weights, strict=True):
            output[frames] = (
                torch.bmm(contracted[profile_index], row_weight.unsqueeze(2)).squeeze(2).T
            )
        del contracted
    return outputs


#: Where the runs' HRF operators are merged into one, and how many multiplications by zero
#: that may add per launch it saves. A small product costs a GPU more to launch than to
#: compute, until the zeros outweigh it, and where that happens depends on every size
#: involved: over 108 shapes merging ran from 7.7x faster to 7.7x slower on an M4 Max. There
#: the rule came within 5% of always choosing right (8e6 to 1.8e7 are as good), on CUDA
#: within 1% (2.2e8 to 7.1e8). Absent, so never merged: the CPU, where separate runs were
#: within 5% of the best, and CUDA in float64, within 8%. Measured with
#: scripts/bench_prf_merge.py.
_MERGE_WORK_PER_LAUNCH: dict[tuple[str, torch.dtype], float] = {
    ("mps", torch.float32): 1e7,
    ("cuda", torch.float32): 4e8,
}


def _merging_pays(
    runs: Sequence[_ApertureRun],
    sets: Sequence[int],
    bases: Sequence[torch.Tensor | None],
    applier: _HRFApplier,
    n_columns: int,
    n_tables: int,
) -> bool:
    """Whether one operator for all runs beats one per run (:data:`_MERGE_WORK_PER_LAUNCH`)."""
    frames = runs[0].frames
    work_per_launch = _MERGE_WORK_PER_LAUNCH.get((frames.device.type, frames.dtype))
    if work_per_launch is None or len(runs) < 2:
        return False
    alone = {
        (s, run.key, id(basis)): run.n_timepoints * run.n_frames
        for run, s, basis in zip(runs, sets, bases, strict=True)
    }
    merged = sum(run.n_timepoints for run in runs) * sum(
        dict(zip(sets, (run.n_frames for run in runs), strict=True)).values()
    )
    bounds = applier.bounds
    n_hrfs = 1 if bounds is None else sum(b > a for a, b in zip(bounds, bounds[1:], strict=False))
    saved = (len(alone) - 1) * n_hrfs * n_tables
    return (merged - sum(alone.values())) * n_columns <= work_per_launch * saved


def _predict_runs(
    runs: Sequence[_ApertureRun],
    nuisance_bases: Sequence[torch.Tensor | None] | None,
    applier: _HRFApplier,
    n_voxels: int,
    respond: Callable[[_ApertureRun], Sequence[torch.Tensor]],
    blocks: Sequence[int],
) -> list[torch.Tensor]:
    """Convolve each run's responses and join the runs, computing nothing twice.

    ``respond(run)`` gives one ``(n_frames, voxels * block)`` table per entry of ``blocks``,
    and depends only on which frames the run shows; the convolution also on their order and
    on the run's nuisance basis. The numbers are the ones each run would have got alone.
    """
    bases = [None] * len(runs) if nuisance_bases is None else list(nuisance_bases)
    order: dict[object, int] = {}
    sets = [order.setdefault(run.frame_set, len(order)) for run in runs]
    if _merging_pays(runs, sets, bases, applier, n_voxels * sum(blocks), len(blocks)):
        tables = zip(*(respond(runs[sets.index(s)]) for s in range(len(order))), strict=True)
        matrices = applier.session_matrices(runs, sets, bases)
        return [
            applier._convolve(matrices, torch.cat(table), block)
            for table, block in zip(tables, blocks, strict=True)
        ]

    uses = Counter(sets)
    responses: dict[int, Sequence[torch.Tensor]] = {}
    done: dict[tuple, list[torch.Tensor]] = {}
    parts = []
    for run, s, basis in zip(runs, sets, bases, strict=True):
        key = (s, run.key, id(basis))
        if key not in done:
            if s not in responses:
                responses[s] = respond(run)
            done[key] = [
                applier.apply(table, block, run, basis)
                for table, block in zip(responses[s], blocks, strict=True)
            ]
        parts.append(done[key])
        uses[s] -= 1
        if not uses[s]:  # working memory: gone as soon as no later run needs it
            responses.pop(s, None)
    return [torch.cat(tables) for tables in zip(*parts, strict=True)]


def _separable_gaussian(
    parameters: torch.Tensor, stimulus_shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Row/column factors of the unit-mass Gaussian of :func:`gaussian_receptive_fields`.

    Returns ``(row_delta, column_delta, row_profile, column_profile, sigma,
    normalization)`` with ``field = normalization * row_profile (x) column_profile``.
    """
    dtype, device = parameters.dtype, parameters.device
    row_axis, column_axis = stimulus_pixel_axes(stimulus_shape, device=device, dtype=dtype)
    sigma = parameters[:, 2:3].abs().clamp_min(torch.finfo(dtype).eps)
    two_variance = 2 * sigma.square()
    row_delta = row_axis.view(1, -1) - parameters[:, 0:1]
    column_delta = column_axis.view(1, -1) - parameters[:, 1:2]
    row_profile = torch.exp(-row_delta.square() / two_variance)
    column_profile = torch.exp(-column_delta.square() / two_variance)
    normalization = (torch.pi * two_variance).reciprocal()
    return row_delta, column_delta, row_profile, column_profile, sigma, normalization


def _css_prediction_and_derivatives(
    stimulus_runs: Sequence[torch.Tensor] | Sequence[_ApertureRun],
    parameters: torch.Tensor,
    hrf: torch.Tensor | _HRFApplier,
    stimulus_shape: tuple[int, int],
    n_derivatives: int = 4,
    nuisance_bases: Sequence[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predict CSS responses and analytic derivatives for one voxel batch.

    Parameters are ``(row, column, sigma, exponent)`` in stimulus-pixel units.
    The returned derivatives are ordered identically and exclude gain, which is
    solved exactly by variable projection in the GN loop.

    ``n_derivatives=3`` omits the exponent derivative for the fixed-exponent
    (linear pRF) model, which never uses it. That drops a log over the whole
    time-by-voxel block and a quarter of the derivative convolution and of the
    derivative buffer, every iteration.

    Every spatial derivative of the separable Gaussian is itself a sum of
    separable terms, so all of them come out of one contraction against three
    column profiles (see :func:`_separable_drives`):

        d/d row    = norm/sigma^2 * (row_delta * row) (x) column
        d/d column = norm/sigma^2 * row (x) (column_delta * column)
        d/d sigma  = norm/sigma^3 * [(row_delta^2 * row) (x) column
                                     + row (x) (column_delta^2 * column)]
                     - 2/sigma * field
    """
    if n_derivatives not in (3, 4):
        raise ValueError(f"n_derivatives must be 3 or 4, got {n_derivatives}")
    runs = _compress_aperture_runs(stimulus_runs, stimulus_shape)
    n_voxels = parameters.shape[0]
    applier = _as_applier(hrf)
    dtype, device = parameters.dtype, parameters.device
    row_delta, column_delta, row_profile, column_profile, sigma, normalization = (
        _separable_gaussian(parameters, stimulus_shape)
    )
    exponent = parameters[:, 3:4].clamp_min(torch.finfo(dtype).eps)
    column_profiles = torch.stack(
        [column_profile, column_profile * column_delta, column_profile * column_delta.square()]
    )
    row_weights = [
        (row_profile, 0),
        (row_profile * row_delta, 0),
        (row_profile, 1),
        (row_profile * row_delta.square(), 0),
        (row_profile, 2),
    ]
    norm_t = normalization.T
    inverse_variance = sigma.square().reciprocal().T

    def responses(run: _ApertureRun) -> tuple[torch.Tensor, torch.Tensor]:
        """Each distinct frame's neural response and its parameter derivatives."""
        field, row_moment, column_moment, row_square, column_square = _separable_drives(
            run, column_profiles, row_weights
        )
        drive = field * norm_t
        # The value must match `_css_prediction` exactly (the line search compares
        # the two objectives).
        neural = drive.clamp_min(0).pow(exponent.T)
        # The chain rule is written as n * drive^n * (moment / field) rather than
        # n * drive^(n-1) * moment. The two are equal, but the first form never
        # forms drive^(n-1), which is huge for a small exponent and a drive that
        # barely touches the bar. The old code floored that drive at float eps
        # (1.2e-7 in float32), while a drive of 1e-10 still contributes 0.056 to
        # the prediction at n = 0.125: the Jacobian was wrong exactly where the
        # exponent is small, steps were rejected until the damping capped out, and
        # about a quarter of real-data voxels kept their super-grid exponent
        # (float64 hid it behind its smaller eps). moment / field is a weighted
        # mean of pixel offsets, so it stays bounded however small the field is.
        # Divide the moments by the field FIRST: neural / field alone overflows
        # float32 for a denormal field.
        live = field > 0
        safe_field = torch.where(live, field, torch.ones_like(field))
        scaled = torch.where(live, exponent.T * neural, torch.zeros_like(field))

        neural_derivatives = torch.empty(
            (run.n_frames, n_voxels, n_derivatives), device=device, dtype=dtype
        )
        neural_derivatives[:, :, 0] = scaled * inverse_variance * (row_moment / safe_field)
        neural_derivatives[:, :, 1] = scaled * inverse_variance * (column_moment / safe_field)
        neural_derivatives[:, :, 2] = scaled * (
            (row_square + column_square) / safe_field / sigma.pow(3).T - 2.0 / sigma.T
        )
        if n_derivatives == 4:
            # Masked on the drive, not the field: a denormal field (3e-323 seen on
            # ds003787) times the normalisation underflows to a drive of exactly 0,
            # and 0 * log(0) is NaN. One NaN frame made the whole voxel's step NaN,
            # every trial failed, and the voxel froze where it started -- the float64
            # polish then kept a float32 answer up to 21 R2 points short. The value
            # there is exactly 0, so its derivative is too.
            positive = drive > 0
            neural_derivatives[:, :, 3] = torch.where(
                positive, neural * torch.where(positive, drive, torch.ones_like(drive)).log(), 0.0
            )
        return neural, neural_derivatives.reshape(run.n_frames, n_voxels * n_derivatives)

    prediction, derivatives = _predict_runs(
        runs, nuisance_bases, applier, n_voxels, responses, (1, n_derivatives)
    )
    return prediction, derivatives.view(-1, n_voxels, n_derivatives)


def _css_prediction(
    stimulus_runs: Sequence[torch.Tensor] | Sequence[_ApertureRun],
    parameters: torch.Tensor,
    hrf: torch.Tensor | _HRFApplier,
    stimulus_shape: tuple[int, int],
    nuisance_bases: Sequence[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Predict CSS responses without the derivatives the line search never uses."""
    runs = _compress_aperture_runs(stimulus_runs, stimulus_shape)
    applier = _as_applier(hrf)
    _, _, row_profile, column_profile, _, normalization = _separable_gaussian(
        parameters, stimulus_shape
    )
    exponent = parameters[:, 3].clamp_min(torch.finfo(parameters.dtype).eps)

    def responses(run: _ApertureRun) -> tuple[torch.Tensor]:
        (field,) = _separable_drives(run, column_profile.unsqueeze(0), [(row_profile, 0)])
        return ((field * normalization.T).clamp_min(0).pow(exponent),)

    return _predict_runs(runs, nuisance_bases, applier, len(parameters), responses, (1,))[0]


def css_prediction_by_type(
    stimulus_runs: Sequence[torch.Tensor] | Sequence[_ApertureRun],
    parameters: torch.Tensor,
    hrf: torch.Tensor | _HRFApplier,
    stimulus_shape: tuple[int, int],
    type_labels: Sequence[torch.Tensor],
    n_types: int,
    per_type_parameters: bool = False,
) -> torch.Tensor:
    """``(time, voxels, n_types)`` unit-gain CSS predictors, one per stimulus type.

    With ``per_type_parameters`` False (the tied model) every type shares one
    pRF and ``parameters`` is ``(voxels, 4)``: the drive is computed once per run
    and only the expansion-and-convolution is repeated, so N types cost barely
    more than one. Each type then gets its own gain downstream, which is the
    "same receptive field, different response size" model.

    With it True, ``parameters`` is ``(voxels, n_types, 4)`` and each type gets
    its own position, size and exponent -- the full model, at N times the drive.

    The predictors are additive: the fitted response is
    ``sum_k gain_k * prediction[..., k]``.
    """
    runs = _compress_aperture_runs(stimulus_runs, stimulus_shape)
    if len(type_labels) != len(runs):
        raise ValueError(
            f"type_labels must hold one label vector per run: got {len(type_labels)} "
            f"for {len(runs)} runs"
        )
    applier = _as_applier(hrf)
    eps = torch.finfo(parameters.dtype).eps
    n_voxels = parameters.shape[0]
    blocks = []
    for run, labels in zip(runs, type_labels, strict=True):
        streams = split_aperture_by_type(run, labels, n_types)
        block = parameters.new_empty((run.n_timepoints, n_voxels, n_types))
        if per_type_parameters:
            for stimulus_type, stream in enumerate(streams):
                block[..., stimulus_type] = _neural_drive_to_response(
                    stream, parameters[:, stimulus_type, :], applier, stimulus_shape, eps
                )
        else:
            # The drive is the same for every type -- only which timepoints see
            # it differs -- so compute it once and expand it N ways.
            _, _, row_profile, column_profile, _, normalization = _separable_gaussian(
                parameters, stimulus_shape
            )
            exponent = parameters[:, 3].clamp_min(eps)
            (field,) = _separable_drives(
                streams[0], column_profile.unsqueeze(0), [(row_profile, 0)]
            )
            neural = (field * normalization.T).clamp_min(0).pow(exponent)
            for stimulus_type, stream in enumerate(streams):
                block[..., stimulus_type] = applier.apply(neural, run=stream)
        blocks.append(block)
    return torch.cat(blocks, dim=0)


def _neural_drive_to_response(
    run: _ApertureRun,
    parameters: torch.Tensor,
    applier: _HRFApplier,
    stimulus_shape: tuple[int, int],
    eps: float,
) -> torch.Tensor:
    """One parameter set's unit-gain response over one aperture stream."""
    _, _, row_profile, column_profile, _, normalization = _separable_gaussian(
        parameters, stimulus_shape
    )
    (field,) = _separable_drives(run, column_profile.unsqueeze(0), [(row_profile, 0)])
    neural = (field * normalization.T).clamp_min(0).pow(parameters[:, 3].clamp_min(eps))
    return applier.apply(neural, run=run)


def _bounded_css_parameters(
    parameters: torch.Tensor,
    stimulus_shape: tuple[int, int],
    config: PRFRefinementConfig,
) -> torch.Tensor:
    """Apply analyzePRF-compatible parameter bounds after a GN update."""
    extent = float(max(stimulus_shape))
    bounded = parameters.clone()
    bounded[:, 0].clamp_(2.0 - extent, 2.0 * extent - 1.0)
    bounded[:, 1].clamp_(2.0 - extent, 2.0 * extent - 1.0)
    bounded[:, 2].clamp_(min=config.min_sigma)
    bounded[:, 3].clamp_(min=config.min_exponent)
    return bounded


# Past this many types the active-set enumeration below stops being the cheap
# way to get an exact non-negative solution (2**n subsets), and the problem
# stops being a sensible thing to ask of one pRF run anyway.
MAX_STIMULUS_TYPES = 6


def nonnegative_gains(gram: torch.Tensor, cross: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-voxel non-negative least squares for a handful of predictors.

    ``gram`` is ``(voxels, k, k)`` (``P^T P``) and ``cross`` is ``(voxels, k)``
    (``P^T y``). Returns the non-negative minimiser and the explained term
    ``2 g.b - g^T G g``, so the caller gets ``SSE = y.y - explained`` without
    needing the predictors again.

    Exact rather than iterative: the solution's active set is one of the ``2**k``
    subsets of the coefficients, so every subset is solved at once (clamping the
    rest to zero) and the feasible candidate with the least error wins. At k <= 6
    that is at most 64 small batched solves, which is cheaper than running an
    iterative NNLS to convergence and has no tolerance to tune. Clamping an
    unconstrained solve instead -- the obvious shortcut -- is simply a different
    answer: with correlated predictors it can leave error on the table that
    re-solving without the dropped coefficient recovers.

    The all-zero subset is always a candidate, so a voxel the stimulus does not
    drive at all gets zero gains rather than an arbitrary tiny fit.
    """
    n_voxels, k = cross.shape
    if k > MAX_STIMULUS_TYPES:
        raise ValueError(f"nonnegative_gains handles at most {MAX_STIMULUS_TYPES} predictors")
    gains = torch.zeros_like(cross)
    # The empty active set: zero gains, nothing explained.
    best_explained = torch.zeros(n_voxels, device=cross.device, dtype=cross.dtype)
    for mask in range(1, 1 << k):
        columns = [index for index in range(k) if mask & (1 << index)]
        picked = torch.tensor(columns, device=cross.device)
        sub_gram = gram[:, picked][:, :, picked]
        sub_cross = cross[:, picked]
        # A ridge the size of the matrix keeps a voxel whose predictors are
        # collinear (a type that never appeared, say) from throwing here; its
        # gain is then pinned near zero, which is the honest answer for it.
        scale = sub_gram.diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1e-12)
        eye = torch.eye(len(columns), device=cross.device, dtype=cross.dtype)
        regularized = sub_gram + eye * (1e-9 * scale).view(-1, 1, 1)
        try:
            candidate = plinalg.solve(regularized, sub_cross.unsqueeze(-1)).squeeze(-1)
        except torch.linalg.LinAlgError:
            candidate = (plinalg.pinv(regularized) @ sub_cross.unsqueeze(-1)).squeeze(-1)
        feasible = (candidate >= 0).all(dim=1)
        explained = 2.0 * (candidate * sub_cross).sum(dim=1) - torch.einsum(
            "vi,vij,vj->v", candidate, sub_gram, candidate
        )
        take = feasible & (explained > best_explained)
        best_explained = torch.where(take, explained, best_explained)
        full = torch.zeros_like(gains)
        full[:, picked] = candidate
        gains = torch.where(take.unsqueeze(1), full, gains)
    return gains, best_explained


def variable_projection_sse_by_type(
    data: torch.Tensor, predictions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Profiled residual sum of squares at the optimal per-type non-negative gains.

    ``data`` is ``(time, voxels)`` and ``predictions`` ``(time, voxels, k)``.
    The one-type case reduces to :func:`_variable_projection_sse` exactly.
    """
    gram = torch.einsum("tvi,tvj->vij", predictions, predictions)
    cross = torch.einsum("tvi,tv->vi", predictions, data)
    gains, explained = nonnegative_gains(gram, cross)
    return gains, (data.square().sum(dim=0) - explained).clamp_min(0)


# Floor on p.p, the variable-projection gain's denominator. Not eps: a pRF off
# the screen predicts only its Gaussian tail, ~1e-8 per sample, so p.p ~ 1e-14
# sits below float32's eps and a floor there divided by the wrong number -- gains
# came out far too small and those positions were misjudged (they were most of
# the fits >3 R2 points short of analyzePRF on ds003787). Nor each dtype's own
# tiny: the float64 polish then followed the near-flat tail valley out to
# p.p ~ 1e-200, where the gain (~|y|/sqrt(p.p)) overflows the float32 output to
# inf. One floor for both dtypes keeps refine and polish on the same objective,
# and below it the fit fades (N^2/floor -> 0), so the search stops there with a
# gain of at most ~1e19 |y|.
_PREDICTION_ENERGY_FLOOR = torch.finfo(torch.float32).tiny


def _variable_projection_sse(data: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
    """Return the profiled residual sum of squares at the optimal non-negative gain."""
    gain = (
        (prediction * data).sum(dim=0)
        / prediction.square().sum(dim=0).clamp_min(_PREDICTION_ENERGY_FLOOR)
    ).clamp_min(0)
    return (data - prediction * gain).square().sum(dim=0)


def _variable_projection_terms(
    data: torch.Tensor,
    prediction: torch.Tensor,
    derivatives: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return gain, residual, variable-projection Jacobian, and SSE.

    ``data`` and ``prediction`` are time-by-voxel. The exact derivative of the
    per-voxel OLS gain is included, so GN follows the profiled CSS objective
    instead of treating gain as an additional slow nonlinear parameter.
    """
    denominator = prediction.square().sum(dim=0).clamp_min(_PREDICTION_ENERGY_FLOOR)
    numerator = (prediction * data).sum(dim=0)
    unconstrained_gain = numerator / denominator
    gain = unconstrained_gain.clamp_min(0)
    residual = data - prediction * gain

    derivative_data = (derivatives * data.unsqueeze(-1)).sum(dim=0)
    derivative_prediction = (derivatives * prediction.unsqueeze(-1)).sum(dim=0)
    # d(N/D) = (dN - 2 (N/D) dP) / D, never forming D^2, which underflows for
    # the tail-only predictions the floor above exists for.
    gain_derivative = (
        derivative_data - 2.0 * unconstrained_gain.unsqueeze(1) * derivative_prediction
    ) / denominator.unsqueeze(1)
    jacobian = -(derivatives * gain.view(1, -1, 1) + prediction.unsqueeze(-1) * gain_derivative)
    # At the non-negative gain boundary, the profiled model is the zero predictor
    # locally; permitting a GN spatial update there creates artificial motion.
    jacobian[:, unconstrained_gain <= 0] = 0
    return gain, residual, jacobian, residual.square().sum(dim=0)


def _padded_rows(mask: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor, int]:
    """Rows to compute for ``mask``: all of its rows, padded to a shape bucket.

    Returns ``(rows, real, count)``: ascending row indices (``None`` meaning
    every row), which of them ``mask`` actually selected, and how many it
    selected. Padding rows are other, distinct rows -- never duplicates, whose
    scattered writes would race -- and the caller masks their results with
    ``real``. Off MPS the bucket is the count itself, so this is exactly
    ``nonzero(mask)``. Ascending order keeps HRF groups contiguous.
    """
    count = int(mask.sum())
    total = mask.numel()
    size = shape_bucket(count, mask.device, limit=total)
    if size == total:
        return None, mask, count
    # A stable sort puts the selected rows first, then the padding rows, at a
    # fixed (total,) shape; nonzero would hand Metal a new shape every call.
    order = torch.argsort((~mask).to(torch.int8), stable=True)[:size]
    rows = torch.sort(order).values
    return rows, mask[rows], count


def _refine_css_batch(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    parameters: torch.Tensor,
    hrf: torch.Tensor | _HRFApplier,
    stimulus_shape: tuple[int, int],
    run_starts: Sequence[int],
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None,
    config: PRFRefinementConfig,
    hrf_group: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Refine one voxel chunk, then polish it in ``config.polish_dtype``.

    The polish is skipped when the exponent is held (the fixed-exponent stage and
    the linear Gaussian cannot reach the small-exponent regime it exists for),
    or when the data already have that dtype. Metal runs just the double pass
    on CPU so no tensors cross devices inside the Gauss-Newton loop.
    It runs in half-size sub-chunks, because float64 doubles every working
    tensor and the chunk was sized for the data's dtype.
    """
    first = _refine_css_batch_once(
        data,
        stimulus_runs,
        parameters,
        hrf,
        stimulus_shape,
        run_starts,
        nuisance_per_run,
        config,
        hrf_group,
    )
    polish = config.polish_dtype
    if polish is None or config.fix_exponent or data.dtype == polish:
        return first

    target = linalg_device(data.device) if polish == torch.float64 else data.device
    runs = [
        run.to(device=target, dtype=polish)
        for run in _compress_aperture_runs(stimulus_runs, stimulus_shape)
    ]
    applier = _as_applier(hrf)
    polish_hrf = _HRFApplier(applier.hrfs.to(target).to(polish))
    if isinstance(nuisance_per_run, _NuisanceBases):
        # A float32 Q is orthonormal only to ~1e-7; refactor its span in float64, once for
        # the runs that share it.
        refactored = {
            id(q): plinalg.qr(q.to(target).to(polish))[0]
            for q in nuisance_per_run.bases
            if q is not None
        }
        polish_nuisance: _NuisanceBases | Sequence[torch.Tensor] | None = _NuisanceBases(
            tuple(None if q is None else refactored[id(q)] for q in nuisance_per_run.bases)
        )
    elif nuisance_per_run is not None:
        polish_nuisance = [n.to(target).to(polish) for n in nuisance_per_run]
    else:
        polish_nuisance = None
    polish_config = replace(config, polish_dtype=None)
    n_voxels = data.shape[0]
    step = max(1, (n_voxels + 1) // 2)
    parts = []
    for start in range(0, n_voxels, step):
        rows = slice(start, start + step)
        group = None if hrf_group is None else hrf_group[rows].to(target)
        parts.append(
            _refine_css_batch_once(
                data[rows].to(target).to(polish),
                runs,
                first[0][rows].to(target).to(polish),
                polish_hrf,
                stimulus_shape,
                run_starts,
                polish_nuisance,
                polish_config,
                group,
            )
        )
    merged = [torch.cat([part[i] for part in parts]) for i in range(7)]
    dtype = data.dtype
    return (
        merged[0].to(data.device, dtype),
        merged[1].to(data.device, dtype),
        merged[2].to(data.device, dtype),
        merged[3].to(data.device, dtype),
        merged[4].to(data.device, dtype),
        first[5] + merged[5].to(data.device),
        merged[6].to(data.device),
    )


def _solve_spd_small(normal: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Closed-form batched Cholesky solve for small SPD systems ``(B, p, p)`` (p <= 4).

    Runs entirely on ``normal.device`` (no Metal->CPU round-trip per GN iteration);
    any non-PD or non-finite rows fall back to ``plinalg.pinv``.
    """
    p = normal.shape[-1]
    if p > 4:
        try:
            return plinalg.solve(normal, rhs.unsqueeze(-1)).squeeze(-1)
        except torch.linalg.LinAlgError:
            return (plinalg.pinv(normal) @ rhs.unsqueeze(-1)).squeeze(-1)
    if p == 1:
        a00 = normal[:, 0, 0]
        ok = a00 > 1e-30
        x0 = torch.where(ok, rhs[:, 0] / a00.clamp_min(1e-30), torch.zeros_like(a00))
        sol = x0.unsqueeze(1)
    elif p == 2:
        a00, a01, a11 = normal[:, 0, 0], normal[:, 0, 1], normal[:, 1, 1]
        l00 = a00.clamp_min(1e-30).sqrt()
        l10 = a01 / l00
        d1 = a11 - l10 * l10
        ok = (a00 > 1e-30) & (d1 > 1e-30)
        l11 = d1.clamp_min(1e-30).sqrt()
        y0 = rhs[:, 0] / l00
        y1 = (rhs[:, 1] - l10 * y0) / l11
        x1 = y1 / l11
        x0 = (y0 - l10 * x1) / l00
        sol = torch.stack((x0, x1), dim=1)
    elif p == 3:
        a00, a01, a02 = normal[:, 0, 0], normal[:, 0, 1], normal[:, 0, 2]
        a11, a12, a22 = normal[:, 1, 1], normal[:, 1, 2], normal[:, 2, 2]
        l00 = a00.clamp_min(1e-30).sqrt()
        l10 = a01 / l00
        l20 = a02 / l00
        d1 = a11 - l10 * l10
        l11 = d1.clamp_min(1e-30).sqrt()
        l21 = (a12 - l20 * l10) / l11
        d2 = a22 - l20 * l20 - l21 * l21
        l22 = d2.clamp_min(1e-30).sqrt()
        ok = (a00 > 1e-30) & (d1 > 1e-30) & (d2 > 1e-30)
        y0 = rhs[:, 0] / l00
        y1 = (rhs[:, 1] - l10 * y0) / l11
        y2 = (rhs[:, 2] - l20 * y0 - l21 * y1) / l22
        x2 = y2 / l22
        x1 = (y1 - l21 * x2) / l11
        x0 = (y0 - l10 * x1 - l20 * x2) / l00
        sol = torch.stack((x0, x1, x2), dim=1)
    else:
        a00, a01, a02, a03 = (
            normal[:, 0, 0],
            normal[:, 0, 1],
            normal[:, 0, 2],
            normal[:, 0, 3],
        )
        a11, a12, a13 = normal[:, 1, 1], normal[:, 1, 2], normal[:, 1, 3]
        a22, a23, a33 = normal[:, 2, 2], normal[:, 2, 3], normal[:, 3, 3]
        l00 = a00.clamp_min(1e-30).sqrt()
        l10 = a01 / l00
        l20 = a02 / l00
        l30 = a03 / l00
        d1 = a11 - l10 * l10
        l11 = d1.clamp_min(1e-30).sqrt()
        l21 = (a12 - l20 * l10) / l11
        l31 = (a13 - l30 * l10) / l11
        d2 = a22 - l20 * l20 - l21 * l21
        l22 = d2.clamp_min(1e-30).sqrt()
        l32 = (a23 - l30 * l20 - l31 * l21) / l22
        d3 = a33 - l30 * l30 - l31 * l31 - l32 * l32
        l33 = d3.clamp_min(1e-30).sqrt()
        ok = (a00 > 1e-30) & (d1 > 1e-30) & (d2 > 1e-30) & (d3 > 1e-30)
        y0 = rhs[:, 0] / l00
        y1 = (rhs[:, 1] - l10 * y0) / l11
        y2 = (rhs[:, 2] - l20 * y0 - l21 * y1) / l22
        y3 = (rhs[:, 3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
        x3 = y3 / l33
        x2 = (y2 - l32 * x3) / l22
        x1 = (y1 - l21 * x2 - l31 * x3) / l11
        x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3) / l00
        sol = torch.stack((x0, x1, x2, x3), dim=1)
    finite_in = torch.isfinite(normal).all(dim=(1, 2)) & torch.isfinite(rhs).all(dim=1)
    bad = finite_in & (~ok | ~torch.isfinite(sol).all(dim=1))
    if bool(bad.any()):
        bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(1)
        fallback = (plinalg.pinv(normal[bad_idx]) @ rhs[bad_idx].unsqueeze(-1)).squeeze(-1)
        sol[bad_idx] = fallback
    if not bool(finite_in.all()):
        sol = torch.where(finite_in.unsqueeze(1), sol, torch.zeros_like(sol))
    return sol


def _refine_css_batch_once(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    parameters: torch.Tensor,
    hrf: torch.Tensor | _HRFApplier,
    stimulus_shape: tuple[int, int],
    run_starts: Sequence[int],
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None,
    config: PRFRefinementConfig,
    hrf_group: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Damped, batched GN refinement for one voxel chunk.

    ``hrf_group`` gives each voxel's index into a multi-HRF ``hrf`` applier and
    must be sorted ascending, so every HRF owns a contiguous column range. That
    lets voxels using different HRFs refine together in one full-width batch
    instead of one small batch per HRF.

    The batch shrinks as voxels finish. Voxels leave at very different rates --
    measured on real data, 99% are still iterating at iteration 10 but only 14%
    at iteration 25 and 1% at iteration 50 -- so a fixed-width batch spends over
    half its work recomputing voxels that converged or exhausted long ago. Every
    working tensor is therefore compacted to the live set as soon as any voxel
    drops out, and results are scattered back through ``live``.

    The Jacobian is also cached across rejected steps. A rejected line search
    leaves the parameters exactly where they were and changes only the damping,
    so the next sweep's Jacobian would be recomputed identically. Since ~65% of
    steps are rejected here, that recomputation was most of the Jacobian cost.
    """
    stimulus_runs = _compress_aperture_runs(stimulus_runs, stimulus_shape)
    nuisance_per_run = _nuisance_bases(nuisance_per_run, data.device, data.dtype)
    nuis_bases = None if nuisance_per_run is None else nuisance_per_run.bases
    projected_data = _project_per_run(data.T, nuisance_per_run, run_starts)
    current = _bounded_css_parameters(parameters, stimulus_shape, config)
    n_voxels = current.shape[0]
    free_columns = config.free_indices()
    n_free = len(free_columns)
    # The derivative builder forms a prefix (3 or 4 columns); the free set need
    # not be one, so build the prefix that covers it and keep the chosen
    # columns. Only the exponent derivative is worth not computing -- the
    # spatial ones all fall out of a single contraction.
    n_derivatives = 4 if 3 in free_columns else 3
    derivative_columns = torch.tensor(free_columns, device=current.device)
    scatter_columns = derivative_columns

    applier = _as_applier(hrf)
    n_groups = applier.hrfs.shape[0]
    if hrf_group is not None and n_groups > 1:
        # Keep group indices on CPU: _group_bounds returns Python ints, so keeping
        # group on CPU avoids 100+ MPS bincount + .tolist() GPU pipeline flushes.
        group_cpu = hrf_group.detach().cpu()
        applier = applier.with_bounds(_group_bounds(group_cpu, n_groups))
    else:
        group_cpu = None
    solve_dtype = widest_float_dtype(current.device)

    final_parameters = current.clone()
    n_iters = torch.full((n_voxels,), config.max_iter, device=current.device, dtype=torch.int32)
    converged = torch.zeros(n_voxels, device=current.device, dtype=torch.bool)

    # `live` maps working rows back to voxel rows. On MPS the working set is
    # padded to a shape bucket (see shape_bucket) instead of shrinking by a few
    # rows every iteration, so it can hold voxels that have already finished:
    # `active` marks the rows still iterating, and nothing an inactive row
    # computes is ever written back. Off MPS every working row is active.
    live = torch.arange(n_voxels, device=current.device)
    active = torch.ones(n_voxels, device=current.device, dtype=torch.bool)
    damping = torch.full((n_voxels,), config.damping, device=current.device, dtype=current.dtype)
    jtj = torch.zeros((n_voxels, n_free, n_free), device=current.device, dtype=solve_dtype)
    rhs = torch.zeros((n_voxels, n_free), device=current.device, dtype=solve_dtype)
    current_ss = torch.zeros(n_voxels, device=current.device, dtype=current.dtype)
    stale = torch.ones(n_voxels, device=current.device, dtype=torch.bool)
    identity = torch.eye(n_free, device=current.device, dtype=solve_dtype)

    def subset_applier(rows: torch.Tensor | None) -> _HRFApplier:
        # `rows` is ascending, so the HRF groups stay contiguous within the
        # gathered subset -- only the boundaries move.
        if group_cpu is None or rows is None:
            return applier
        return applier.with_bounds(_group_bounds(group_cpu[rows.cpu()], n_groups))

    for iteration in range(config.max_iter):
        refresh, refresh_real, n_refresh = _padded_rows(stale & active)
        if n_refresh:
            selected = slice(None) if refresh is None else refresh
            prediction, derivatives = _css_prediction_and_derivatives(
                stimulus_runs,
                current[selected],
                subset_applier(refresh),
                stimulus_shape,
                n_derivatives=n_derivatives,
                nuisance_bases=nuis_bases,
            )
            if n_free != n_derivatives:
                derivatives = derivatives.index_select(2, derivative_columns)
            _, residual, jacobian, refreshed_ss = _variable_projection_terms(
                projected_data[:, selected], prediction, derivatives
            )
            # The Jacobian holds only the free parameters: the derivative prefix
            # is narrowed to the chosen columns above, and the fixed-exponent
            # model never forms the exponent column at all.
            jtj[selected] = torch.where(
                refresh_real.view(-1, 1, 1),
                torch.einsum("tbp,tbq->bpq", jacobian, jacobian).to(solve_dtype),
                jtj[selected],
            )
            rhs[selected] = torch.where(
                refresh_real.view(-1, 1),
                (-torch.einsum("tbp,tb->bp", jacobian, residual)).to(solve_dtype),
                rhs[selected],
            )
            current_ss[selected] = torch.where(refresh_real, refreshed_ss, current_ss[selected])
            del prediction, derivatives, jacobian, residual

        diagonal_scale = jtj.diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1e-12)
        normal = jtj + identity * (damping.to(solve_dtype) * diagonal_scale).view(-1, 1, 1)
        free_step = _solve_spd_small(normal, rhs).to(current.dtype)
        step = torch.zeros_like(current)
        step.index_copy_(1, scatter_columns, free_step)

        accepted = torch.zeros_like(active)
        best_parameters = current.clone()
        # Halving h tries step * 0.5**h, and only for voxels with no accepted
        # trial yet: each keeps its FIRST improvement, so re-predicting a voxel
        # that already has one is pure waste. Trials outnumbered Jacobian
        # evaluations ~10x, so this is most of the refinement's work. Per-voxel
        # predictions do not depend on which other voxels share the batch.
        trial_rows, trial_real = None, active
        for halving in range(config.max_line_search):
            selected = slice(None) if trial_rows is None else trial_rows
            trial = _bounded_css_parameters(
                current[selected] + step[selected] * (0.5**halving), stimulus_shape, config
            )
            trial_prediction = _css_prediction(
                stimulus_runs,
                trial,
                subset_applier(trial_rows),
                stimulus_shape,
                nuisance_bases=nuis_bases,
            )
            trial_ss = _variable_projection_sse(projected_data[:, selected], trial_prediction)
            improved = trial_real & torch.isfinite(trial_ss) & (trial_ss < current_ss[selected])
            best_parameters[selected] = torch.where(
                improved.unsqueeze(1), trial, best_parameters[selected]
            )
            accepted[selected] = accepted[selected] | improved
            # Exiting once every live voxel has an accepted trial is exact.
            if halving + 1 == config.max_line_search or bool((accepted | ~active).all()):
                break
            trial_rows, trial_real, _ = _padded_rows(~accepted & active)

        effective_step = (best_parameters - current).abs().amax(dim=1)
        current = torch.where(accepted.unsqueeze(1), best_parameters, current)
        # Classic Levenberg bookkeeping: a rejected step raises the damping and is
        # retried on the next sweep. Dropping the voxel on first rejection would
        # freeze it at the point where the Gauss-Newton step was merely too long.
        damping = torch.where(
            accepted, (damping * 0.5).clamp_min(1e-8), (damping * 10.0).clamp_max(1e8)
        )
        newly_converged = active & accepted & (effective_step < config.step_tolerance)
        exhausted = active & ~accepted & (damping >= 1e8)

        final_parameters[live] = torch.where(active.unsqueeze(1), current, final_parameters[live])
        n_iters[live] = torch.where(
            newly_converged, torch.full_like(n_iters[live], iteration + 1), n_iters[live]
        )
        converged[live] = converged[live] | newly_converged

        # Only voxels whose parameters actually moved need a new Jacobian.
        stale = accepted
        active = active & ~(newly_converged | exhausted)
        keep, _, n_active = _padded_rows(active)
        if n_active == 0:
            break
        if keep is not None:
            live = live[keep]
            active = active[keep]
            current = current[keep].contiguous()
            projected_data = projected_data[:, keep].contiguous()
            damping = damping[keep]
            jtj = jtj[keep]
            rhs = rhs[keep]
            current_ss = current_ss[keep]
            stale = stale[keep]
            if group_cpu is not None:
                group_cpu = group_cpu[keep.cpu()]
                applier = applier.with_bounds(_group_bounds(group_cpu, n_groups))

    current = final_parameters
    projected_data = _project_per_run(data.T, nuisance_per_run, run_starts)
    final_applier = (
        _as_applier(hrf)
        if hrf_group is None or n_groups == 1
        else _as_applier(hrf).with_bounds(_group_bounds(hrf_group.detach().cpu(), n_groups))
    )
    prediction = _css_prediction(
        stimulus_runs, current, final_applier, stimulus_shape, nuisance_bases=nuis_bases
    )
    dot_py = (prediction * projected_data).sum(dim=0)
    gain = (dot_py / prediction.square().sum(dim=0).clamp_min(_PREDICTION_ENERGY_FLOOR)).clamp_min(
        0.0
    )
    residual_ss = (projected_data - prediction * gain).square().sum(dim=0)
    ss_total = (projected_data - projected_data.mean(dim=0, keepdim=True)).square().sum(dim=0)
    r2 = 1.0 - residual_ss / ss_total.clamp_min(torch.finfo(data.dtype).eps)
    correlation = dot_py / (
        torch.linalg.vector_norm(prediction, dim=0)
        * torch.linalg.vector_norm(projected_data, dim=0)
    ).clamp_min(torch.finfo(data.dtype).eps)
    return current, gain, correlation, r2, residual_ss, n_iters, converged


@dataclass(frozen=True)
class _RepeatCollapse:
    """Runs grouped into equal-size pseudo-runs, each the mean of identical runs.

    Runs that show the same aperture movie and carry the same nuisance design
    have the same projected prediction ``p`` for any parameters, so for ``g`` of
    them ``sum_r ||P y_r - b p||^2 = sum_r ||P y_r - P ybar||^2 + g ||P ybar - b p||^2``.
    The first term does not depend on the model, and a uniform factor ``g``
    scales J^T J and J^T r alike, which the relative damping cancels. Refining
    the means therefore takes the same Gauss-Newton steps, accepts the same
    trials and lands on the same parameters and gains, at 1/g of the prediction
    work. Classes of different sizes split into pseudo-runs of their gcd, so
    every pseudo-run carries the same weight and the objective stays unweighted.
    """

    groups: tuple[tuple[int, ...], ...]
    size: int
    run_starts: tuple[int, ...]  # the original runs'
    run_ends: tuple[int, ...]
    collapsed_starts: tuple[int, ...]

    def stimuli(self, stimuli: Sequence[_ApertureRun]) -> list[_ApertureRun]:
        return [stimuli[group[0]] for group in self.groups]

    def nuisance(self, nuisance: Sequence[torch.Tensor] | _NuisanceBases | None):
        if nuisance is None:
            return None
        if isinstance(nuisance, _NuisanceBases):
            return _NuisanceBases(tuple(nuisance.bases[group[0]] for group in self.groups))
        return [nuisance[group[0]] for group in self.groups]

    def data(self, data: torch.Tensor) -> torch.Tensor:
        """``(voxels, time)`` data averaged within each pseudo-run."""
        return torch.cat(
            [
                torch.stack([data[:, self.run_starts[r] : self.run_ends[r]] for r in group])
                .to(widest_float_dtype(data.device))
                .mean(dim=0)
                .to(data.dtype)
                for group in self.groups
            ],
            dim=1,
        )


def _same_nuisance(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and bool(torch.equal(a, b))


def _plan_repeat_collapse(
    stimuli: Sequence[_ApertureRun],
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None,
    run_starts: Sequence[int],
    n_timepoints: int,
) -> _RepeatCollapse | None:
    """Group identical runs; None when no two runs can be merged.

    Identity is exact: the same frame table in the same order and a bit-equal
    nuisance matrix. Anything per-run in the nuisance -- denoising's noise
    components above all -- makes every run its own class, and the fit falls
    back to the runs as given.
    """
    if len(stimuli) < 2:
        return None
    if nuisance_per_run is None:
        nuisance: list[torch.Tensor | None] = [None] * len(stimuli)
    elif isinstance(nuisance_per_run, _NuisanceBases):
        nuisance = list(nuisance_per_run.bases)
    else:
        nuisance = [None if n.shape[1] == 0 else n for n in nuisance_per_run]
    classes: list[list[int]] = []
    for index, run in enumerate(stimuli):
        for members in classes:
            first = stimuli[members[0]]
            if (
                run.key == first.key
                and run.frames.shape == first.frames.shape
                and bool(torch.equal(run.frames, first.frames))
                and _same_nuisance(nuisance[index], nuisance[members[0]])
            ):
                members.append(index)
                break
        else:
            classes.append([index])
    size = math.gcd(*(len(members) for members in classes))
    if size == 1:
        return None
    groups = tuple(
        tuple(members[start : start + size])
        for members in classes
        for start in range(0, len(members), size)
    )
    ends = (*run_starts[1:], n_timepoints)
    collapsed_starts = [0]
    for group in groups[:-1]:
        collapsed_starts.append(collapsed_starts[-1] + stimuli[group[0]].n_timepoints)
    return _RepeatCollapse(
        groups=groups,
        size=size,
        run_starts=tuple(run_starts),
        run_ends=tuple(ends),
        collapsed_starts=tuple(collapsed_starts),
    )


def _widen_bases(nuisance: _NuisanceBases | None, dtype: torch.dtype) -> _NuisanceBases | None:
    """Refactor float32 bases in ``dtype``: a float32 Q is orthonormal only to ~1e-7."""
    if nuisance is None:
        return None
    return _NuisanceBases(
        tuple(None if q is None else plinalg.qr(q.to(dtype))[0] for q in nuisance.bases)
    )


def _full_data_statistics(
    data: torch.Tensor,
    collapsed_data: torch.Tensor,
    plan: _RepeatCollapse,
    nuisance: _NuisanceBases | None,
    collapsed_nuisance: _NuisanceBases | None,
    correlation: torch.Tensor,
    residual_ss: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Correlation, R2 and residual SS of a collapsed fit, restated on every run.

    With ``A = P Y`` the projected runs and ``Abar`` their pseudo-run means,
    the full residual is the collapsed one times ``g`` plus the within-group
    scatter ``||A||^2 - g ||Abar||^2``, and the full correlation is the
    collapsed one times ``sqrt(g) ||Abar|| / ||A||``. Summed in the widest float,
    because the scatter is a difference of two large sums.
    """
    wide = widest_float_dtype(data.device)
    # Projected in the wide dtype too: unscaled scanner data (~1e4) projected in
    # float32 moved the restated R2 by ~0.1 points against the float64 polish's.
    full = _project_per_run(data.T.to(wide), _widen_bases(nuisance, wide), plan.run_starts)
    mean = _project_per_run(
        collapsed_data.T.to(wide), _widen_bases(collapsed_nuisance, wide), plan.collapsed_starts
    )
    full_ss = full.square().sum(dim=0)
    mean_ss = mean.square().sum(dim=0)
    g = float(plan.size)
    full_residual = g * residual_ss.to(wide) + (full_ss - g * mean_ss).clamp_min(0)
    total = (full - full.mean(dim=0, keepdim=True)).square().sum(dim=0)
    eps = torch.finfo(data.dtype).eps
    r2 = 1.0 - full_residual / total.clamp_min(eps)
    full_correlation = correlation.to(wide) * (g * mean_ss / full_ss.clamp_min(eps)).sqrt()
    dtype = data.dtype
    return full_correlation.to(dtype), r2.to(dtype), full_residual.to(dtype)


def refine_prf_supergrid(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    stimulus_shape: tuple[int, int],
    grid_fit: PRFGridFit,
    hrf_library: torch.Tensor,
    run_starts: Sequence[int],
    *,
    nuisance_per_run: Sequence[torch.Tensor] | None = None,
    voxel_chunk_size: int = 20_000,
    device: torch.device | None = None,
    config: PRFRefinementConfig = PRFRefinementConfig(),
    verbose: bool = False,
) -> PRFRefinedFit:
    """Refine super-grid seeds per voxel.

    Voxels are sorted by their selected HRF and then chunked, so a chunk holds
    contiguous runs of each HRF and refines them together at full width. Chunking
    by HRF *first* -- one batch per HRF -- is the obvious implementation and was
    the original one, but it makes every batch ``n_voxels / n_hrfs`` wide and
    leaves the GPU launch-bound: with a 20-HRF library it ran ~100-row
    predictions that cost as much as the full-width ones.
    """
    if data.ndim != 2:
        raise ValueError("data must have shape (n_voxels, n_timepoints)")
    if voxel_chunk_size < 1:
        raise ValueError("voxel_chunk_size must be positive")
    if grid_fit.parameters.shape != (data.shape[0], 4):
        raise ValueError("grid_fit parameters must contain one four-parameter seed per voxel")

    device = device or data.device
    output_device = data.device
    n_voxels = data.shape[0]
    parameters = torch.empty((n_voxels, 4), device=output_device, dtype=data.dtype)
    gain = torch.empty(n_voxels, device=output_device, dtype=data.dtype)
    correlation = torch.empty(n_voxels, device=output_device, dtype=data.dtype)
    r2 = torch.empty(n_voxels, device=output_device, dtype=data.dtype)
    residual_ss = torch.empty(n_voxels, device=output_device, dtype=data.dtype)
    n_iters = torch.empty(n_voxels, device=output_device, dtype=torch.int32)
    converged = torch.empty(n_voxels, device=output_device, dtype=torch.bool)
    # Factored once for every chunk and stage rather than once per batch call.
    stimuli = _compress_aperture_runs(
        [run.to(device=device, dtype=data.dtype) for run in stimulus_runs], stimulus_shape
    )
    nuisance_per_run = _nuisance_bases(nuisance_per_run, device, data.dtype)
    hrf_library = hrf_library.to(device=device, dtype=data.dtype)
    plan = (
        _plan_repeat_collapse(stimuli, nuisance_per_run, run_starts, data.shape[1])
        if config.collapse_repeats
        else None
    )
    if plan is None:
        fit_stimuli, fit_nuisance, fit_starts = stimuli, nuisance_per_run, run_starts
    else:
        fit_stimuli = plan.stimuli(stimuli)
        fit_nuisance = plan.nuisance(nuisance_per_run)
        fit_starts = plan.collapsed_starts
        if verbose:
            print(
                f"  pRF refinement: {len(stimuli)} runs refined as {len(plan.groups)} "
                f"(identical stimulus and nuisance, averaged in groups of {plan.size})"
            )

    progress = None
    if verbose:
        from tqdm.auto import tqdm

        progress = tqdm(
            total=n_voxels, desc="pRF refinement", unit="vox", leave=True, disable=n_voxels < 1000
        )

    # Sorting by HRF makes every HRF a contiguous column range inside a chunk,
    # which is what _HRFApplier needs to apply each one as a single GEMM.
    hrf_order = torch.argsort(grid_fit.hrf_index, stable=True)
    used_hrfs, dense_group = grid_fit.hrf_index[hrf_order].unique(return_inverse=True)
    chunk_library = hrf_library[used_hrfs.to(hrf_library.device)]
    # One applier for every chunk: the Toeplitz operators are (n_hrfs, T, T) and
    # rebuilding them per chunk would repeat that for no reason.
    applier = _HRFApplier(chunk_library)

    for start in range(0, n_voxels, voxel_chunk_size):
        chunk_indices = hrf_order[start : start + voxel_chunk_size]
        chunk_group = dense_group[start : start + voxel_chunk_size].to(device)
        chunk_data = data[chunk_indices].to(device=device, dtype=data.dtype)
        fit_data = chunk_data if plan is None else plan.data(chunk_data)
        if config.stagewise_exponent and not config.fix_exponent:
            stage_config = replace(
                config,
                max_iter=max(1, config.max_iter // 2),
                fix_exponent=True,
                stagewise_exponent=False,
            )
            stage_parameters, _, _, _, _, stage_iters, _ = _refine_css_batch(
                fit_data,
                fit_stimuli,
                grid_fit.parameters[chunk_indices].to(device=device, dtype=data.dtype),
                applier,
                stimulus_shape,
                fit_starts,
                fit_nuisance,
                stage_config,
                hrf_group=chunk_group,
            )
            refine_parameters = stage_parameters
        else:
            refine_parameters = grid_fit.parameters[chunk_indices].to(
                device=device, dtype=data.dtype
            )
            stage_iters = torch.zeros(chunk_indices.numel(), device=device, dtype=torch.int32)
        (
            chunk_parameters,
            chunk_gain,
            chunk_corr,
            chunk_r2,
            chunk_ss,
            chunk_iters,
            chunk_converged,
        ) = _refine_css_batch(
            fit_data,
            fit_stimuli,
            refine_parameters,
            applier,
            stimulus_shape,
            fit_starts,
            fit_nuisance,
            replace(config, stagewise_exponent=False),
            hrf_group=chunk_group,
        )
        if plan is not None:
            chunk_corr, chunk_r2, chunk_ss = _full_data_statistics(
                chunk_data,
                fit_data,
                plan,
                nuisance_per_run,
                fit_nuisance,
                chunk_corr,
                chunk_ss,
            )
        del chunk_data, fit_data
        parameters[chunk_indices] = chunk_parameters.to(output_device)
        gain[chunk_indices] = chunk_gain.to(output_device)
        correlation[chunk_indices] = chunk_corr.to(output_device)
        r2[chunk_indices] = chunk_r2.to(output_device)
        residual_ss[chunk_indices] = chunk_ss.to(output_device)
        n_iters[chunk_indices] = (stage_iters + chunk_iters).to(output_device)
        converged[chunk_indices] = chunk_converged.to(output_device)
        if progress is not None:
            progress.update(chunk_indices.numel())
    if progress is not None:
        progress.close()

    return PRFRefinedFit(
        candidate_index=grid_fit.candidate_index,
        hrf_index=grid_fit.hrf_index,
        parameters=parameters,
        gain=gain,
        correlation=correlation,
        r2=r2,
        residual_ss=residual_ss,
        n_iters=n_iters,
        converged=converged,
    )


def refine_prf_all_hrfs(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    stimulus_shape: tuple[int, int],
    grid_fit: PRFGridFit,
    hrf_library: torch.Tensor,
    run_starts: Sequence[int],
    *,
    nuisance_per_run: Sequence[torch.Tensor] | None = None,
    voxel_chunk_size: int = 20_000,
    device: torch.device | None = None,
    config: PRFRefinementConfig = PRFRefinementConfig(),
    keep_hrf_index: int | None = None,
    verbose: bool = False,
) -> tuple[PRFRefinedFit, torch.Tensor, PRFRefinedFit | None]:
    """Refine under every HRF and keep each voxel's best, returning the full R2 map.

    The super-grid picks its HRF against position quantized to 16 angles and
    powers-of-two sigmas, and at that resolution the HRF is very nearly
    unidentifiable: on noiseless synthetic data the grid recovers the true HRF
    about 9% of the time against a 5% chance rate. The failure is silent, because
    a wrong HRF is absorbed almost perfectly by sliding the pRF along the
    stimulus sweep -- R2 stays at 0.997 either way while position picks up a
    systematic bias of roughly a third of a pixel per HRF step.

    Refining under each HRF separates them (about 62% exact, and the residual
    error is one HRF step rather than five), because only then is position free
    enough for the timing mismatch to show up in the residual.

    Returns the best fit per voxel and an ``(n_voxels, n_hrfs)`` R2 map. Save the
    map: a voxel whose R2 is flat across the library has no HRF evidence, and its
    selected index should not be interpreted.

    ``keep_hrf_index`` additionally returns that one HRF's fit unreduced, for
    free — every HRF is refined anyway. It is how the fixed-canonical-HRF result
    is obtained alongside the selected one, so the two can be compared voxelwise
    on the same data rather than across two runs of the tool.
    """
    n_hrfs = hrf_library.shape[0]
    if keep_hrf_index is not None and not 0 <= keep_hrf_index < n_hrfs:
        raise ValueError(f"keep_hrf_index {keep_hrf_index} is outside the {n_hrfs}-HRF library")
    kept_fit: PRFRefinedFit | None = None
    r2_per_hrf = torch.full(
        (data.shape[0], n_hrfs), -torch.inf, device=data.device, dtype=data.dtype
    )
    best_fit: PRFRefinedFit | None = None

    hrf_iterator = range(n_hrfs)
    if verbose:
        from tqdm.auto import tqdm

        hrf_iterator = tqdm(hrf_iterator, desc="pRF refine per HRF", leave=True)

    for hrf_index in hrf_iterator:
        forced = grid_fit.seeds_for_hrf(torch.full_like(grid_fit.hrf_index, hrf_index))
        fit = refine_prf_supergrid(
            data,
            stimulus_runs,
            stimulus_shape,
            forced,
            hrf_library,
            run_starts,
            nuisance_per_run=nuisance_per_run,
            voxel_chunk_size=voxel_chunk_size,
            device=device,
            config=config,
        )
        r2_per_hrf[:, hrf_index] = fit.r2
        if hrf_index == keep_hrf_index:
            kept_fit = fit
        best_fit = _keep_better_fit(best_fit, fit)

    assert best_fit is not None
    return best_fit, r2_per_hrf, kept_fit


def _keep_better_fit(best: PRFRefinedFit | None, candidate: PRFRefinedFit) -> PRFRefinedFit:
    """Per-voxel elementwise max over R2 of two complete fits."""
    if best is None:
        return candidate
    improved = candidate.r2 > best.r2
    return PRFRefinedFit(
        # Seeds differ per HRF once seeds_for_hrf is in play, so the winning
        # candidate has to be selected like every other field.
        candidate_index=torch.where(improved, candidate.candidate_index, best.candidate_index),
        hrf_index=torch.where(improved, candidate.hrf_index, best.hrf_index),
        parameters=torch.where(improved.unsqueeze(1), candidate.parameters, best.parameters),
        gain=torch.where(improved, candidate.gain, best.gain),
        correlation=torch.where(improved, candidate.correlation, best.correlation),
        r2=torch.where(improved, candidate.r2, best.r2),
        residual_ss=torch.where(improved, candidate.residual_ss, best.residual_ss),
        n_iters=torch.where(improved, candidate.n_iters, best.n_iters),
        converged=torch.where(improved, candidate.converged, best.converged),
    )


def refine_prf_hrf_window(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    stimulus_shape: tuple[int, int],
    grid_fit: PRFGridFit,
    hrf_library: torch.Tensor,
    run_starts: Sequence[int],
    *,
    window: int = 1,
    nuisance_per_run: Sequence[torch.Tensor] | None = None,
    voxel_chunk_size: int = 20_000,
    device: torch.device | None = None,
    config: PRFRefinementConfig = PRFRefinementConfig(),
    verbose: bool = False,
) -> PRFRefinedFit:
    """Refine only the HRFs within ``window`` steps of each voxel's grid choice.

    The middle ground between trusting the super-grid's HRF and refitting all of
    them. It is justified by where the grid actually errs: on real data its
    choice lands within one library step of the refine-selected HRF for 99.3% of
    voxels at R2>0.2 and 100% at R2>0.4, so a +/-1 window recovers essentially
    the whole benefit of the full search at a fraction of its cost.

    The window **slides** at the library edges rather than clamping: a voxel that
    picked HRF 0 is scored on 0, 1, 2 -- not on a degenerate two-wide window. Every
    voxel therefore gets the same number of candidates, which keeps the selection
    from being quietly weaker at the ends of the library.
    """
    n_hrfs = hrf_library.shape[0]
    width = 2 * window + 1
    if window < 1:
        raise ValueError(f"window must be positive, got {window}")
    if width >= n_hrfs:
        return refine_prf_all_hrfs(
            data,
            stimulus_runs,
            stimulus_shape,
            grid_fit,
            hrf_library,
            run_starts,
            nuisance_per_run=nuisance_per_run,
            voxel_chunk_size=voxel_chunk_size,
            device=device,
            config=config,
            verbose=verbose,
        )[0]

    window_start = (grid_fit.hrf_index - window).clamp(0, n_hrfs - width)
    best_fit: PRFRefinedFit | None = None
    slots = range(width)
    if verbose:
        from tqdm.auto import tqdm

        slots = tqdm(slots, desc=f"pRF refine grid+/-{window}", leave=True)

    for slot in slots:
        forced = grid_fit.seeds_for_hrf(window_start + slot)
        fit = refine_prf_supergrid(
            data,
            stimulus_runs,
            stimulus_shape,
            forced,
            hrf_library,
            run_starts,
            nuisance_per_run=nuisance_per_run,
            voxel_chunk_size=voxel_chunk_size,
            device=device,
            config=config,
        )
        best_fit = _keep_better_fit(best_fit, fit)

    assert best_fit is not None
    return best_fit


def refine_prf_hrf_ranked(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    stimulus_shape: tuple[int, int],
    grid_fit: PRFGridFit,
    hrf_library: torch.Tensor,
    run_starts: Sequence[int],
    *,
    n_extra: int = 2,
    nuisance_per_run: Sequence[torch.Tensor] | None = None,
    voxel_chunk_size: int = 20_000,
    device: torch.device | None = None,
    config: PRFRefinementConfig = PRFRefinementConfig(),
    verbose: bool = False,
) -> PRFRefinedFit:
    """Refine the grid's HRF plus the ``n_extra`` next-best HRFs *by grid fit*.

    The library-index window of :func:`refine_prf_hrf_window` assumes neighbouring
    indices are neighbouring shapes, which holds for a swept library but not for a
    Latin-hypercube (pighs) draw, where index order is close to arbitrary. Ranking
    by each voxel's own super-grid correlation is shape-agnostic: it picks the
    HRFs that actually came closest to fitting that voxel, whatever their position
    in the library.

    ``n_extra`` counts the *additional* candidates, so ``n_extra=2`` refines three
    HRFs per voxel -- the same budget as ``window=1``.

    Requires ``grid_fit.correlation_per_hrf``, i.e. the super grid must have run
    with ``track_per_hrf=True``.
    """
    if n_extra < 1:
        raise ValueError(f"n_extra must be positive, got {n_extra}")
    if grid_fit.correlation_per_hrf is None:
        raise ValueError(
            "refine_prf_hrf_ranked needs per-HRF grid scores; call fit_prf_supergrid "
            "with track_per_hrf=True"
        )
    n_hrfs = hrf_library.shape[0]
    width = min(n_extra + 1, n_hrfs)
    if width >= n_hrfs:
        return refine_prf_all_hrfs(
            data,
            stimulus_runs,
            stimulus_shape,
            grid_fit,
            hrf_library,
            run_starts,
            nuisance_per_run=nuisance_per_run,
            voxel_chunk_size=voxel_chunk_size,
            device=device,
            config=config,
            verbose=verbose,
        )[0]

    ranked = grid_fit.correlation_per_hrf.topk(width, dim=1).indices
    best_fit: PRFRefinedFit | None = None
    slots = range(width)
    if verbose:
        from tqdm.auto import tqdm

        slots = tqdm(slots, desc=f"pRF refine grid-{n_extra}", leave=True)

    for slot in slots:
        forced = grid_fit.seeds_for_hrf(ranked[:, slot].to(grid_fit.hrf_index.device))
        fit = refine_prf_supergrid(
            data,
            stimulus_runs,
            stimulus_shape,
            forced,
            hrf_library,
            run_starts,
            nuisance_per_run=nuisance_per_run,
            voxel_chunk_size=voxel_chunk_size,
            device=device,
            config=config,
        )
        best_fit = _keep_better_fit(best_fit, fit)

    assert best_fit is not None
    return best_fit


def summarize_hrf_selection(
    r2_per_hrf: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce an ``(n_voxels, n_hrfs)`` R2 map to index, sub-step index, evidence.

    Which criterion *should* pick the HRF is unsettled -- see the wiki note
    [[pRF HRF selection]]. What is not in doubt is that a single argmax is a
    lossy summary of this map, so all three come back:

    ``index``
        Plain argmax. The provisional choice.
    ``continuous_index``
        Parabolic interpolation through the argmax and its two neighbours. The
        R2-vs-HRF curve is smooth and unimodal, so its peak generally falls
        between library entries; this recovers that without enlarging the
        library, and is far less jumpy than the discrete argmax under noise.
    ``evidence``
        Peak minus median R2 across the library. Near zero means the data do not
        distinguish the HRFs at all and the selected index carries no
        information -- the map to threshold on before believing an HRF result.
    """
    if r2_per_hrf.ndim != 2:
        raise ValueError("r2_per_hrf must have shape (n_voxels, n_hrfs)")
    n_hrfs = r2_per_hrf.shape[1]
    index = r2_per_hrf.argmax(dim=1)
    evidence = r2_per_hrf.amax(dim=1) - r2_per_hrf.median(dim=1).values

    if n_hrfs < 3:
        return index, index.to(r2_per_hrf.dtype), evidence

    # Parabolic vertex through (i-1, i, i+1); interior peaks only, since a peak
    # at either end of the library is unbracketed and its offset is undefined.
    interior = index.clamp(1, n_hrfs - 2)
    rows = torch.arange(r2_per_hrf.shape[0], device=r2_per_hrf.device)
    left = r2_per_hrf[rows, interior - 1]
    center = r2_per_hrf[rows, interior]
    right = r2_per_hrf[rows, interior + 1]
    curvature = left - 2 * center + right
    offset = torch.where(
        curvature.abs() > torch.finfo(r2_per_hrf.dtype).eps,
        0.5 * (left - right) / curvature,
        torch.zeros_like(curvature),
    ).clamp(-1.0, 1.0)
    continuous = torch.where(
        (index == interior), interior.to(offset.dtype) + offset, index.to(offset.dtype)
    )
    return index, continuous, evidence


def grid_seeds_as_fit(grid_fit: PRFGridFit) -> PRFRefinedFit:
    """Present raw super-grid seeds as a refined fit (analyzePRF ``seedmode -2``).

    The grid search scores candidates by correlation, so ``r2`` here is ``r^2``
    of the best candidate rather than a coefficient of determination: it cannot
    go negative, and it is not comparable to a refined fit's ``r2``.
    """
    return PRFRefinedFit(
        candidate_index=grid_fit.candidate_index,
        hrf_index=grid_fit.hrf_index,
        parameters=grid_fit.parameters,
        gain=grid_fit.gain,
        correlation=grid_fit.correlation,
        r2=grid_fit.r2,
        residual_ss=torch.full_like(grid_fit.gain, torch.nan),
        n_iters=torch.zeros_like(grid_fit.hrf_index, dtype=torch.int32),
        converged=torch.zeros_like(grid_fit.hrf_index, dtype=torch.bool),
    )


def prediction_dtype(
    polish_dtype: torch.dtype | None, device: torch.device, dtype: torch.dtype
) -> torch.dtype:
    """The dtype a fitted CSS model must be evaluated in to be the model that was fit.

    At small exponents the CSS model's value depends on float range (see
    ``PRFRefinementConfig.polish_dtype``), so parameters and gains polished in
    float64 describe the float64 function. Evaluating them in float32 -- for
    held-out R2 or a response amplitude -- scores a different function: on a
    ds003787 sample that moved held-out R2 by more than half a point on most
    small-exponent vertices and peak amplitude by more than 25% on a fifth.
    Metal evaluates the polished model on the same CPU used for refinement.
    """
    if polish_dtype is None or widest_float_dtype(linalg_device(device)) != polish_dtype:
        return dtype
    return polish_dtype


def _predict_selected_prfs(
    stimulus_runs: Sequence[torch.Tensor],
    parameters: torch.Tensor,
    hrf_index: torch.Tensor,
    gain: torch.Tensor,
    hrf_library: torch.Tensor,
    stimulus_shape: tuple[int, int],
    voxel_chunk_size: int,
    model_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Predict one selected-HRF CSS response for each voxel.

    ``model_dtype`` evaluates the CSS model in a wider dtype (see
    :func:`prediction_dtype`); the result comes back in ``parameters.dtype``.
    """
    n_timepoints = aperture_timepoints(stimulus_runs)
    dtype = parameters.dtype
    model_dtype = model_dtype or dtype
    prediction = torch.empty(
        (n_timepoints, parameters.shape[0]), device=parameters.device, dtype=dtype
    )
    runs = _compress_aperture_runs(stimulus_runs, stimulus_shape)
    target = linalg_device(parameters.device) if model_dtype == torch.float64 else parameters.device
    if model_dtype != dtype:
        runs = [run.to(device=target, dtype=model_dtype) for run in runs]
    for selected_hrf in hrf_index.unique(sorted=True).tolist():
        indices = torch.nonzero(hrf_index == selected_hrf, as_tuple=False).squeeze(1)
        hrf = hrf_library[selected_hrf].to(target).to(model_dtype)
        for start in range(0, indices.numel(), voxel_chunk_size):
            chunk = indices[start : start + voxel_chunk_size]
            prediction[:, chunk] = (
                _css_prediction(
                    runs, parameters[chunk].to(target).to(model_dtype), hrf, stimulus_shape
                ).to(parameters.device, dtype)
                * gain[chunk]
            )
    return prediction


def prf_response_peak(
    stimulus_runs: Sequence[torch.Tensor],
    parameters: torch.Tensor,
    hrf_index: torch.Tensor,
    gain: torch.Tensor,
    hrf_library: torch.Tensor,
    stimulus_shape: tuple[int, int],
    voxel_chunk_size: int,
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None = None,
    run_starts: Sequence[int] | None = None,
    device: torch.device | None = None,
    model_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Peak of each voxel's fitted response above its own baseline, in data units.

    The height of the modelled BOLD excursion at the stimulus position that
    drives the voxel hardest. ``gain`` alone is not that height: the drive
    carries the Gaussian's unit-mass normalisation and then the ``^n`` exponent,
    so two voxels with the same response express it as different gains. Dividing
    that out is what makes an amplitude map comparable across voxels, across
    stimulus types, and across separate pRF runs.

    **The predictor is projected through the same per-run nuisance the fit used
    before the peak is taken**, so the peak is measured from the baseline the
    model actually fitted. Skipping that measures it from zero instead, and a
    predictor whose stimulus is on for much of the run has a large mean that the
    per-run polynomials absorb: on a test run whose simulated response was
    10.3%, the unprojected peak read 28.3%.

    Reduces inside the chunk loop: the full ``(time, voxels)`` prediction is the
    size of the dataset, and nothing here needs it.

    ``device`` is where the prediction is computed; the returned map always
    lands where ``parameters`` live. They differ whenever the fit itself
    streamed a CPU-resident dataset through the GPU.

    ``model_dtype`` evaluates the CSS model in a wider dtype, as
    :func:`_predict_selected_prfs` does.
    """
    if (nuisance_per_run is None) != (run_starts is None):
        raise ValueError("nuisance_per_run and run_starts go together")
    # Predict on ``device``, keep the map beside the parameters, as the fit
    # functions do: a dataset too big for the card leaves its fit on the CPU
    # while the library and the apertures were built on the compute device.
    out_device, dtype = parameters.device, parameters.dtype
    device = device or out_device
    model_dtype = model_dtype or dtype
    projection_device = device
    if model_dtype == torch.float64:
        device = linalg_device(device)
    # Compressed and moved once: the frame table is the same for every chunk,
    # and deduplicating a run costs a unique() over the whole aperture.
    runs = [
        run.to(device=device, dtype=model_dtype)
        for run in _compress_aperture_runs(stimulus_runs, stimulus_shape)
    ]
    hrf_library = hrf_library.to(device).to(model_dtype)
    peak = torch.zeros(parameters.shape[0], device=out_device, dtype=dtype)
    for selected_hrf in hrf_index.unique(sorted=True).tolist():
        indices = torch.nonzero(hrf_index == selected_hrf, as_tuple=False).squeeze(1)
        # One applier per HRF rather than per chunk, so the banded operator the
        # convolution needs is built once for all of that HRF's voxels.
        applier = _as_applier(hrf_library[selected_hrf])
        for start in range(0, indices.numel(), voxel_chunk_size):
            chunk = indices[start : start + voxel_chunk_size]
            prediction = _css_prediction(
                runs,
                parameters[chunk].to(device).to(model_dtype),
                applier,
                stimulus_shape,
            ).to(projection_device, dtype)
            if run_starts is not None:
                prediction = _project_per_run(prediction, nuisance_per_run, run_starts)
            peak[chunk] = (prediction.amax(dim=0) * gain[chunk].to(projection_device)).to(
                out_device
            )
    return peak


def fit_prf_type_gains(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    parameters: torch.Tensor,
    hrf_index: torch.Tensor,
    hrf_library: torch.Tensor,
    stimulus_shape: tuple[int, int],
    type_labels: Sequence[torch.Tensor],
    n_types: int,
    run_starts: Sequence[int],
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None = None,
    voxel_chunk_size: int = 20_000,
) -> PRFTypeGainFit:
    """Give each stimulus type its own gain on an already-fitted pRF.

    The tied model, evaluated where the combined fit landed: position, size and
    exponent are shared, and only the response size is free to differ. That is
    the well-posed half of the question -- it adds one parameter per extra type
    rather than five, needs no new search, and still answers "does this voxel
    respond more to one kind of stimulus than another, and by how much".

    Everything is measured the way the fit measures it: the data and every
    predictor go through the same per-run nuisance projection, ``r2`` is
    ``1 - rss/tss`` against the centred projected data, and the amplitudes are
    peaks above the fitted baseline (see :func:`prf_response_peak`).

    ``single_r2`` refits the same pRF with ONE gain shared across types, so
    ``delta_r2`` isolates what separating them bought and nothing else: same
    receptive field, same HRF, same nuisance, one parameter per extra type.
    """
    if not 1 <= n_types <= MAX_STIMULUS_TYPES:
        raise ValueError(f"n_types must be between 1 and {MAX_STIMULUS_TYPES}")
    if voxel_chunk_size < 1:
        raise ValueError("voxel_chunk_size must be positive")
    n_voxels = parameters.shape[0]
    if data.shape[0] != n_voxels:
        raise ValueError(f"data has {data.shape[0]} voxels but parameters has {n_voxels}")
    device = parameters.device
    dtype = parameters.dtype
    # The library was built on the compute device, which is not where the fit's
    # maps live once a dataset too big for the card streamed through it. Compress
    # the apertures once here too: css_prediction_by_type would otherwise
    # deduplicate every run's frames again for every voxel chunk.
    hrf_library = hrf_library.to(device=device, dtype=dtype)
    stimulus_runs = [
        run.to(device=device, dtype=dtype)
        for run in _compress_aperture_runs(stimulus_runs, stimulus_shape)
    ]
    fit = PRFTypeGainFit(
        gains=torch.zeros((n_voxels, n_types), device=device, dtype=dtype),
        amplitude=torch.zeros((n_voxels, n_types), device=device, dtype=dtype),
        residual_ss=torch.zeros(n_voxels, device=device, dtype=dtype),
        total_ss=torch.zeros(n_voxels, device=device, dtype=dtype),
        r2=torch.zeros(n_voxels, device=device, dtype=dtype),
        single_r2=torch.zeros(n_voxels, device=device, dtype=dtype),
    )
    eps = torch.finfo(dtype).eps
    for selected_hrf in hrf_index.unique(sorted=True).tolist():
        indices = torch.nonzero(hrf_index == selected_hrf, as_tuple=False).squeeze(1)
        for start in range(0, indices.numel(), voxel_chunk_size):
            chunk = indices[start : start + voxel_chunk_size]
            predictions = css_prediction_by_type(
                stimulus_runs,
                parameters[chunk],
                hrf_library[selected_hrf],
                stimulus_shape,
                type_labels,
                n_types,
            )
            predictions = _project_prf_derivatives(predictions, nuisance_per_run, run_starts)
            observed = _project_per_run(data[chunk].T, nuisance_per_run, run_starts)
            gains, residual_ss = variable_projection_sse_by_type(observed, predictions)
            total_ss = (observed - observed.mean(dim=0, keepdim=True)).square().sum(dim=0)
            # One gain for everything, on the same pRF: the null this is measured
            # against. Summing the type predictors IS the combined predictor,
            # which is what makes delta_r2 a clean one-parameter-per-type test.
            _, single_ss = variable_projection_sse_by_type(
                observed, predictions.sum(dim=-1, keepdim=True)
            )
            fit.gains[chunk] = gains
            fit.amplitude[chunk] = predictions.amax(dim=0) * gains
            fit.residual_ss[chunk] = residual_ss
            fit.total_ss[chunk] = total_ss
            fit.r2[chunk] = 1.0 - residual_ss / total_ss.clamp_min(eps)
            fit.single_r2[chunk] = 1.0 - single_ss / total_ss.clamp_min(eps)
    return fit


def _per_type_predictions(
    compressed: Sequence[_ApertureRun],
    parameters: torch.Tensor,
    hrf_index: torch.Tensor,
    hrf_library: torch.Tensor,
    stimulus_shape: tuple[int, int],
    type_labels: Sequence[torch.Tensor],
    n_types: int,
) -> torch.Tensor:
    """``(time, voxels, n_types)`` unit-gain predictors, each voxel on its OWN HRF.

    Grouped by HRF the way every other path here is. Handing the whole library
    to the applier instead silently convolves every voxel with library row 0,
    which is invisible on a single-HRF library and wrong on any real one.
    """
    n_timepoints = aperture_timepoints(compressed)
    out = parameters.new_empty((n_timepoints, parameters.shape[0], n_types))
    for selected_hrf in hrf_index.unique(sorted=True).tolist():
        rows = torch.nonzero(hrf_index == selected_hrf, as_tuple=False).squeeze(1)
        out[:, rows] = css_prediction_by_type(
            compressed,
            parameters[rows],
            hrf_library[selected_hrf],
            stimulus_shape,
            type_labels,
            n_types,
            per_type_parameters=True,
        )
    return out


def refine_prf_per_type(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    stimulus_shape: tuple[int, int],
    parameters: torch.Tensor,
    hrf_index: torch.Tensor,
    hrf_library: torch.Tensor,
    run_starts: Sequence[int],
    type_labels: Sequence[torch.Tensor],
    n_types: int,
    free_parameters: Sequence[int],
    nuisance_per_run: Sequence[torch.Tensor] | _NuisanceBases | None = None,
    voxel_chunk_size: int = 20_000,
    config: PRFRefinementConfig = PRFRefinementConfig(),
    n_sweeps: int = 3,
    improvement_tolerance: float = 1e-4,
    verbose: bool = False,
) -> PRFPerTypeFit:
    """Give each stimulus type its own pRF, by block coordinate descent over types.

    Starting from the combined fit, each sweep refines one type at a time
    against the residual the other types leave, then re-solves every gain
    jointly. The parameters in ``free_parameters`` are the only ones a type may
    move; the others stay where the combined fit put them, identical across
    types, which is what makes a partially tied model well posed.

    **Why coordinate descent and not a joint Gauss-Newton.** A joint step would
    need a Jacobian over ``n_types * 4`` parameters with the gain vector's own
    derivative threaded through it -- a second refiner beside the one that
    already handles shape bucketing, line search, HRF grouping and damping.
    Coordinate descent reuses that refiner untouched: a block step IS an
    ordinary single-pRF refinement, of one type's aperture stream against one
    partial residual. And it costs little here, because the thing that makes
    the per-type grid tractable also makes the blocks nearly independent --
    stream ``k`` is zero wherever ``label != k``, so for a blocked design the
    only coupling is HRF spillover at the boundaries and the shared drift.

    Every step is monotone in the residual: a block step minimises over that
    type's parameters and gain given the others, and the joint gain re-solve
    minimises over all gains at fixed parameters. Sweeps stop early when a full
    sweep improves the summed residual by less than
    ``improvement_tolerance`` of it.

    The HRF is shared across types. A per-type HRF would be a different and
    much larger claim -- that the vasculature responds with a different timing
    to the same location depending on what was shown there.
    """
    free_columns = tuple(sorted(set(int(index) for index in free_parameters)))
    if not free_columns:
        raise ValueError(
            "free_parameters is empty: with nothing free per type this is the tied "
            "model, so call fit_prf_type_gains instead"
        )
    if not 1 <= n_types <= MAX_STIMULUS_TYPES:
        raise ValueError(f"n_types must be between 1 and {MAX_STIMULUS_TYPES}")
    block_config = replace(config, free_parameters=free_columns)
    block_config.free_indices()  # validate before any work
    n_voxels = parameters.shape[0]
    device, dtype = parameters.device, parameters.dtype
    eps = torch.finfo(dtype).eps

    fit = PRFPerTypeFit(
        parameters=parameters.unsqueeze(1).repeat(1, n_types, 1),
        gains=torch.zeros((n_voxels, n_types), device=device, dtype=dtype),
        amplitude=torch.zeros((n_voxels, n_types), device=device, dtype=dtype),
        residual_ss=torch.zeros(n_voxels, device=device, dtype=dtype),
        total_ss=torch.zeros(n_voxels, device=device, dtype=dtype),
        r2=torch.zeros(n_voxels, device=device, dtype=dtype),
        free_parameters=free_columns,
        n_sweeps=0,
    )
    hrf_library = hrf_library.to(device=device, dtype=dtype)
    compressed = [
        run.to(device=device, dtype=dtype)
        for run in _compress_aperture_runs(stimulus_runs, stimulus_shape)
    ]
    # One aperture stream per type, shared frame table (see split_aperture_by_type).
    streams = [
        split_aperture_by_type(run, labels, n_types)
        for run, labels in zip(compressed, type_labels, strict=True)
    ]
    per_type_runs = [[run_streams[index] for run_streams in streams] for index in range(n_types)]

    sweeps_used = 0
    for start in tqdm(
        range(0, n_voxels, voxel_chunk_size),
        desc="Refining per stimulus type",
        unit="chunk",
        disable=not verbose or n_voxels <= voxel_chunk_size,
        leave=True,
    ):
        stop = min(start + voxel_chunk_size, n_voxels)
        rows = slice(start, stop)
        chunk_data = data[rows]
        chunk_hrf = hrf_index[rows]
        current = fit.parameters[rows].clone()
        # Start at the TIED solution, parameters and gains both. Leaving the
        # gains at zero makes the first block step fit its own type against the
        # whole of the data, including every other type's signal -- which a
        # stream that is blank half the time cannot explain, so with all four
        # parameters free it distorts badly to try (measured: the exponent ran
        # to 12.2 against a simulated 1.0, and later sweeps only crawled back).
        # Seeded here, sweep one starts from the tied residual and the result
        # can never be worse than the tied model's.
        observed = _project_per_run(chunk_data.T, nuisance_per_run, run_starts)
        tied_predictions = _project_prf_derivatives(
            _per_type_predictions(
                compressed,
                current,
                chunk_hrf,
                hrf_library,
                stimulus_shape,
                type_labels,
                n_types,
            ),
            nuisance_per_run,
            run_starts,
        )
        gains, tied_ss = variable_projection_sse_by_type(observed, tied_predictions)
        del tied_predictions

        previous_ss = float(tied_ss.sum())
        for sweep in range(max(1, n_sweeps)):
            for stimulus_type in range(n_types):
                # What the other types already explain, so this block fits only
                # what is left for it.
                others = torch.zeros(
                    (sum(run.n_timepoints for run in compressed), stop - start),
                    device=device,
                    dtype=dtype,
                )
                for other in range(n_types):
                    if other == stimulus_type or not bool((gains[:, other] > 0).any()):
                        continue
                    others += _predict_selected_prfs(
                        per_type_runs[other],
                        current[:, other, :],
                        chunk_hrf,
                        gains[:, other],
                        hrf_library,
                        stimulus_shape,
                        stop - start,
                        model_dtype=prediction_dtype(config.polish_dtype, device, dtype),
                    )
                seed = PRFGridFit(
                    candidate_index=torch.zeros(stop - start, dtype=torch.long, device=device),
                    hrf_index=chunk_hrf,
                    parameters=current[:, stimulus_type, :].contiguous(),
                    gain=gains[:, stimulus_type].clamp_min(eps),
                    correlation=torch.zeros(stop - start, device=device, dtype=dtype),
                    r2=torch.zeros(stop - start, device=device, dtype=dtype),
                )
                block = refine_prf_supergrid(
                    chunk_data - others.T,
                    per_type_runs[stimulus_type],
                    stimulus_shape,
                    seed,
                    hrf_library,
                    run_starts,
                    nuisance_per_run=nuisance_per_run,
                    voxel_chunk_size=stop - start,
                    config=block_config,
                )
                current[:, stimulus_type, :] = block.parameters
                gains[:, stimulus_type] = block.gain
                del others

            # Every gain again, at the parameters this sweep reached: the block
            # steps each saw their own type's residual, not the cross terms.
            predictions = _project_prf_derivatives(
                _per_type_predictions(
                    compressed,
                    current,
                    chunk_hrf,
                    hrf_library,
                    stimulus_shape,
                    type_labels,
                    n_types,
                ),
                nuisance_per_run,
                run_starts,
            )
            gains, residual_ss = variable_projection_sse_by_type(observed, predictions)
            sweeps_used = max(sweeps_used, sweep + 1)
            summed = float(residual_ss.sum())
            if previous_ss is not None and previous_ss - summed <= improvement_tolerance * max(
                previous_ss, eps
            ):
                previous_ss = summed
                break
            previous_ss = summed

        total_ss = (observed - observed.mean(dim=0, keepdim=True)).square().sum(dim=0)
        fit.parameters[rows] = current
        fit.gains[rows] = gains
        fit.amplitude[rows] = predictions.amax(dim=0) * gains
        fit.residual_ss[rows] = residual_ss
        fit.total_ss[rows] = total_ss
        fit.r2[rows] = 1.0 - residual_ss / total_ss.clamp_min(eps)
        del predictions, observed
    fit.n_sweeps = sweeps_used
    return fit


def prf_percent_signal_change(
    response_peak: torch.Tensor, mean_volume: torch.Tensor
) -> torch.Tensor:
    """Response peak as a percentage of each voxel's own mean signal.

    Works whether or not the fit ran on ``-do_scale`` data: scaling sets every
    voxel's run mean to 100, so the division is by 100 and the peak is already
    the percentage; unscaled, it divides by the raw mean and gets there too.
    That is why this takes the mean volume rather than trusting a flag.

    Voxels with a non-positive mean have no percentage to report and come back
    NaN rather than as a division artefact.
    """
    mean = mean_volume.to(response_peak.dtype)
    return torch.where(
        mean > 0, 100.0 * response_peak / mean, torch.full_like(response_peak, torch.nan)
    )


def balanced_group_halves(
    group_labels: Sequence[int],
    *,
    n_draws: int = 2,
    seed: int = 0,
) -> list[tuple[list[int], list[int]]]:
    """Split runs into two disjoint halves that each cover every stimulus group.

    Returns ``(half_a, half_b)`` run-index pairs, one per draw.

    Two constraints shape this, and they pull in opposite directions. Parameter
    reliability requires the two fits to share **no** training data, which caps
    each side at half the runs. A pRF fit is only valid if its training set
    contains every stimulus type -- bars and wedges are complementary probes of
    one receptive field, not competing models, so a fit that saw only bars is
    deficient rather than alternative. Together these force one run per group
    per side (``n_g // 2`` when a group has more), which is what this builds.

    Groups with a single run cannot appear on both sides and are dropped; the
    caller is expected to say so out loud, since their stimulus is then absent
    from the reliability estimate entirely.

    Odd-sized groups leave one run unused per draw, and which one it is rotates
    with the draw. That rotation is the point of ``n_draws``: a fixed choice
    would tie the estimate to whichever runs happen to sit out, and with
    retinotopy runs acquired in order those are systematically the late,
    motion-heavy ones. Draws that come out identical are dropped rather than
    refitted, so ``n_draws`` is a ceiling and not a promise.
    """
    if n_draws < 1:
        raise ValueError(f"n_draws must be positive, got {n_draws}")
    labels: list[int] = []
    for label in group_labels:
        if label not in labels:
            labels.append(label)

    draws: list[tuple[list[int], list[int]]] = []
    seen: set[tuple[int, ...]] = set()
    for draw in range(n_draws):
        generator = torch.Generator().manual_seed(seed + draw)
        first: list[int] = []
        second: list[int] = []
        for label in labels:
            members = [index for index, value in enumerate(group_labels) if value == label]
            if len(members) < 2:
                continue
            shuffled = [
                members[position]
                for position in torch.randperm(len(members), generator=generator).tolist()
            ]
            take = len(members) // 2
            first.extend(shuffled[:take])
            second.extend(shuffled[take : 2 * take])
        if not first or not second:
            continue
        first, second = sorted(first), sorted(second)
        # Swapping the halves gives the same pair of fits, so canonicalise on
        # which side owns the lowest run index before testing for duplicates.
        if second[0] < first[0]:
            first, second = second, first
        key = (*first, -1, *second)
        if key in seen:
            continue
        seen.add(key)
        draws.append((first, second))
    return draws


def prf_parameter_maps(
    parameters: torch.Tensor,
    stimulus_shape: tuple[int, int],
    scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Derive the reported pRF quantities from raw ``(row, column, sigma, n)``.

    One place computes these, because the saved bucket and the reliability
    analysis have to agree on them exactly -- particularly the sign convention
    relating ``y`` to ``angle``, which is silently reversible.

    ``angle`` is in degrees to match the saved bucket; circular statistics on it
    need radians.
    """
    extent = float(max(stimulus_shape))
    center = (1.0 + extent) / 2.0
    exponent = parameters[:, 3].clamp_min(torch.finfo(parameters.dtype).eps)
    # Row 0 is the TOP of the aperture -- PNG frames read top-down, and a NIfTI
    # aperture written by the same stimulus code keeps that order -- so the
    # upward direction is center - row. This matches analyzePRF, whose
    # ang = atan2((1+res(1))/2 - R, C - (1+res(2))/2); the opposite sign used to
    # ship here and showed up as y (and therefore angle) mirrored against MATLAB.
    vertical = center - parameters[:, 0]
    horizontal = parameters[:, 1] - center
    eccentricity = torch.hypot(vertical, horizontal)
    angle = torch.rad2deg(torch.atan2(vertical, horizontal)).remainder(360.0)
    return {
        "x": horizontal * scale,
        "y": vertical * scale,
        "sigma": parameters[:, 2].abs() * scale,
        "exponent": parameters[:, 3],
        "angle": torch.where(eccentricity == 0, torch.full_like(angle, torch.nan), angle),
        "eccentricity": eccentricity * scale,
        "rfsize": parameters[:, 2].abs() / torch.sqrt(exponent) * scale,
    }


def loro_folds(n_runs: int) -> list[tuple[list[int], list[int]]]:
    """Classic leave-one-run-out fold specification."""
    return [
        ([index for index in range(n_runs) if index != held_out], [held_out])
        for held_out in range(n_runs)
    ]


def fit_prf_folds(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    stimulus_shape: tuple[int, int],
    grid: PRFGrid,
    hrf_library: torch.Tensor,
    run_starts: Sequence[int],
    folds: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    nuisance_per_run: Sequence[torch.Tensor] | None = None,
    candidate_chunk_size: int = 256,
    voxel_chunk_size: int = 20_000,
    refine_chunk_size: int | None = None,
    device: torch.device | None = None,
    refinement_config: PRFRefinementConfig = PRFRefinementConfig(),
    hrf_mode: str = "grid",
    fixed_hrf_index: torch.Tensor | None = None,
    refine: bool = True,
    return_fits: bool = False,
    verbose: bool = False,
) -> tuple[PRFCrossValidationFit, list[PRFRefinedFit]]:
    """Cross-validate with fold-local pRF fitting over explicit run partitions.

    Each fold is ``(training_runs, held_out_runs)``; every fold performs the
    complete grid-selection and GN-refinement pipeline on its training runs, so
    the CSS parameters and gain are never informed by the held-out data. Folds
    need not hold out a single run, and need not be exhaustive -- what makes the
    pooled R2 a whole-dataset number is each timepoint being held out once, and
    that is the caller's business to arrange.

    ``return_fits`` additionally hands back each fold's fitted parameters. That
    is what makes split-half reliability free: two folds with disjoint training
    sets are, between them, a cross-validation and a reliability estimate.

    ``hrf_mode`` decides how much of the fold-locality applies to the HRF, which
    is the one place where cost and rigour genuinely trade off:

    ``"grid"``
        The fold's own super-grid picks the HRF. Leak-free, and the default, but
        grid-resolution HRF selection is barely better than chance, so the
        held-out R2 scores a different (worse) model than a refine-selected fit
        reports -- read it as a conservative lower bound.
    ``"fixed"``
        Reuse ``fixed_hrf_index``, normally the full fit's per-voxel choice.
        Same cost, and it scores the model actually reported, but the HRF was
        chosen using every run including the held-out one: one discrete choice
        out of the library leaks, biasing R2 optimistic.
    ``"refine"``
        Refine under every HRF inside each fold. Leak-free *and* consistent, at
        roughly ``n_hrfs`` times the cost.
    """
    if not refine and hrf_mode == "refine":
        raise ValueError("hrf_mode='refine' has no meaning when refine=False")
    if hrf_mode not in ("grid", "fixed", "refine"):
        raise ValueError(f"hrf_mode must be 'grid', 'fixed', or 'refine', got {hrf_mode!r}")
    if hrf_mode == "fixed" and fixed_hrf_index is None:
        raise ValueError("hrf_mode='fixed' requires fixed_hrf_index")
    if not folds:
        raise ValueError("at least one fold is required")
    if data.shape[1] != sum(run.shape[0] for run in stimulus_runs):
        raise ValueError("stimulus runs must span every data timepoint")
    for training_indices, held_indices in folds:
        if not training_indices or not held_indices:
            raise ValueError("every fold needs at least one training and one held-out run")
        if set(training_indices) & set(held_indices):
            raise ValueError("a fold cannot both train on and hold out the same run")

    device = device or data.device
    output_device = data.device
    n_voxels = data.shape[0]
    run_ends = [*run_starts[1:], data.shape[1]]
    residual_ss = torch.zeros(n_voxels, device=output_device, dtype=data.dtype)
    total_ss = torch.zeros(n_voxels, device=output_device, dtype=data.dtype)
    fold_fits: list[PRFRefinedFit] = []
    fold_iterator = list(folds)
    if verbose:
        from tqdm.auto import tqdm

        fold_iterator = tqdm(fold_iterator, desc="pRF CV folds", leave=True)

    for training_indices, held_indices in fold_iterator:
        training_indices = list(training_indices)
        held_indices = list(held_indices)
        training_data = torch.cat(
            [data[:, run_starts[index] : run_ends[index]] for index in training_indices], dim=1
        )
        training_stimuli = [stimulus_runs[index] for index in training_indices]
        training_starts = [
            sum(run.shape[0] for run in training_stimuli[:index])
            for index in range(len(training_stimuli))
        ]
        training_nuisance = (
            [nuisance_per_run[index] for index in training_indices]
            if nuisance_per_run is not None
            else None
        )
        training_grid = fit_prf_supergrid(
            training_data,
            training_stimuli,
            stimulus_shape,
            grid,
            hrf_library,
            training_starts,
            nuisance_per_run=training_nuisance,
            candidate_chunk_size=candidate_chunk_size,
            voxel_chunk_size=voxel_chunk_size,
            device=device,
            track_per_hrf=refine and hrf_mode in ("refine", "fixed") and hrf_library.shape[0] > 1,
        )
        if hrf_mode == "fixed":
            assert fixed_hrf_index is not None
            # Seed at the imposed HRF's own grid optimum, not the grid winner's:
            # position and HRF delay trade off, so the winner's seed would start
            # refinement systematically off-target for every other HRF.
            training_grid = training_grid.seeds_for_hrf(
                fixed_hrf_index.to(training_grid.hrf_index.device)
            )
        refine_kwargs = dict(
            nuisance_per_run=training_nuisance,
            voxel_chunk_size=refine_chunk_size or voxel_chunk_size,
            device=device,
            config=refinement_config,
        )
        if not refine:
            # Seeds only. The super-grid is ~1 s where refinement is minutes, and
            # for comparing nuisance models against each other -- which noise
            # regressors are worth keeping -- the seeds move together with the
            # refined fit. Not a substitute for the reported fit.
            training_fit = grid_seeds_as_fit(training_grid)
        elif hrf_mode == "refine" and hrf_library.shape[0] > 1:
            training_fit, _, _ = refine_prf_all_hrfs(
                training_data,
                training_stimuli,
                stimulus_shape,
                training_grid,
                hrf_library,
                training_starts,
                **refine_kwargs,
            )
        else:
            training_fit = refine_prf_supergrid(
                training_data,
                training_stimuli,
                stimulus_shape,
                training_grid,
                hrf_library,
                training_starts,
                **refine_kwargs,
            )

        if return_fits:
            fold_fits.append(training_fit)

        held_stimuli = [
            stimulus_runs[index].to(device=device, dtype=data.dtype) for index in held_indices
        ]
        held_lengths = [run.shape[0] for run in held_stimuli]
        held_starts = [sum(held_lengths[:index]) for index in range(len(held_lengths))]
        held_nuisance = (
            [nuisance_per_run[index] for index in held_indices]
            if nuisance_per_run is not None
            else None
        )
        held_data = torch.cat(
            [data[:, run_starts[index] : run_ends[index]] for index in held_indices], dim=1
        ).T.to(device=device, dtype=data.dtype)
        held_data = _project_per_run(held_data, held_nuisance, held_starts)
        held_prediction = _predict_selected_prfs(
            held_stimuli,
            training_fit.parameters.to(device=device, dtype=data.dtype),
            training_fit.hrf_index.to(device=device),
            training_fit.gain.to(device=device, dtype=data.dtype),
            hrf_library.to(device=device, dtype=data.dtype),
            stimulus_shape,
            refine_chunk_size or voxel_chunk_size,
            model_dtype=prediction_dtype(refinement_config.polish_dtype, device, data.dtype),
        )
        held_prediction = _project_per_run(held_prediction, held_nuisance, held_starts)
        residual_ss += (held_data - held_prediction).square().sum(dim=0).to(output_device)
        # Centred per held-out run, not over the concatenation: between-run mean
        # offsets are not variance the model was ever asked to explain, and
        # folding them into the denominator quietly inflates R2. With a polort
        # that includes the constant this is a no-op, but -polort -1 is legal.
        for start, length in zip(held_starts, held_lengths, strict=True):
            segment = held_data[start : start + length]
            total_ss += (
                (segment - segment.mean(dim=0, keepdim=True)).square().sum(dim=0).to(output_device)
            )

    r2 = 1.0 - residual_ss / total_ss.clamp_min(torch.finfo(data.dtype).eps)
    return PRFCrossValidationFit(r2=r2, residual_ss=residual_ss, total_ss=total_ss), fold_fits


def fit_prf_loro(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    stimulus_shape: tuple[int, int],
    grid: PRFGrid,
    hrf_library: torch.Tensor,
    run_starts: Sequence[int],
    **kwargs,
) -> PRFCrossValidationFit:
    """Leave-one-run-out cross-validation: :func:`fit_prf_folds` over single runs."""
    if len(stimulus_runs) < 2:
        raise ValueError("LORO pRF fitting requires at least two runs")
    cross_validation, _ = fit_prf_folds(
        data,
        stimulus_runs,
        stimulus_shape,
        grid,
        hrf_library,
        run_starts,
        loro_folds(len(stimulus_runs)),
        **kwargs,
    )
    return cross_validation


def fit_prf_supergrid(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    stimulus_shape: tuple[int, int],
    grid: PRFGrid,
    hrf_library: torch.Tensor,
    run_starts: Sequence[int],
    *,
    nuisance_per_run: Sequence[torch.Tensor] | None = None,
    candidate_chunk_size: int = 256,
    voxel_chunk_size: int = 20_000,
    device: torch.device | None = None,
    track_per_hrf: bool = False,
    verbose: bool = False,
) -> PRFGridFit:
    """Fit the best CSS super-grid and HRF candidate per voxel.

    ``data`` is voxel-major while stimulus runs are time-major.  Candidate
    predictions are generated on the compute device, while result maps remain
    on the data device.  This permits CPU-backed data with CUDA voxel streaming.

    ``track_per_hrf`` additionally keeps each voxel's best candidate *under every
    HRF*, not just the winner, in ``correlation_per_hrf`` / ``candidate_per_hrf``.
    Two (n_voxels, n_hrfs) buffers and one masked update per chunk buys both the
    ability to rank HRFs by fit rather than by library index, and an unbiased seed
    for each HRF's refinement -- see :meth:`PRFGridFit.seeds_for_hrf`.
    """
    if data.ndim != 2:
        raise ValueError("data must have shape (n_voxels, n_timepoints)")
    if hrf_library.ndim != 2:
        raise ValueError("hrf_library must have shape (n_hrfs, n_hrf_samples)")
    if candidate_chunk_size < 1 or voxel_chunk_size < 1:
        raise ValueError("chunk sizes must be positive")
    if not stimulus_runs:
        raise ValueError("at least one stimulus run is required")

    device = device or data.device
    n_voxels, n_timepoints = data.shape
    run_lengths = [run.shape[0] for run in stimulus_runs]
    if sum(run_lengths) != n_timepoints:
        raise ValueError("stimulus frames across runs must equal the data timepoints")
    expected_starts = [sum(run_lengths[:index]) for index in range(len(run_lengths))]
    if list(run_starts) != expected_starts:
        raise ValueError(f"run_starts must be {expected_starts}, got {list(run_starts)}")

    output_device = data.device
    best_correlation = torch.full((n_voxels,), -torch.inf, device=output_device, dtype=data.dtype)
    best_candidate = torch.zeros(n_voxels, device=output_device, dtype=torch.long)
    best_hrf = torch.zeros(n_voxels, device=output_device, dtype=torch.long)
    best_gain = torch.zeros(n_voxels, device=output_device, dtype=data.dtype)
    hrf_correlation = None
    hrf_candidate = None
    if track_per_hrf:
        hrf_correlation = torch.full(
            (n_voxels, hrf_library.shape[0]), -torch.inf, device=output_device, dtype=data.dtype
        )
        # int32 halves the buffer against long, and no super-grid comes close to
        # 2^31 candidates.
        hrf_candidate = torch.zeros(
            (n_voxels, hrf_library.shape[0]), device=output_device, dtype=torch.int32
        )

    parameters = grid.parameters.to(device=device, dtype=data.dtype)
    hrf_library = hrf_library.to(device=device, dtype=data.dtype)
    stimuli = [run.to(device=device, dtype=data.dtype) for run in stimulus_runs]

    n_pixels = stimulus_shape[0] * stimulus_shape[1]
    if any(
        (run.rows * (run.frames.shape[1]) if isinstance(run, _ApertureRun) else run.shape[1])
        != n_pixels
        for run in stimulus_runs
    ):
        raise ValueError(f"stimulus runs must each contain {n_pixels} flattened pixels")

    compressed_runs = _compress_aperture_runs(stimuli, stimulus_shape)
    nuisance_bases_obj = _nuisance_bases(nuisance_per_run, device, data.dtype)
    nuis_bases = None if nuisance_bases_obj is None else nuisance_bases_obj.bases
    hrf_applier = _HRFApplier(hrf_library)

    eps = torch.finfo(data.dtype).eps
    # Project and unit-normalize the data exactly once. Doing it inside the
    # candidate loop repeats an O(voxels x time x nuisance) QR projection for
    # every candidate chunk and HRF, which dominates the grid search once the
    # library has more than a couple of HRFs.
    normalized_data = torch.empty_like(data)
    data_norm = torch.empty(n_voxels, device=output_device, dtype=data.dtype)
    for voxel_start in range(0, n_voxels, voxel_chunk_size):
        voxel_end = min(voxel_start + voxel_chunk_size, n_voxels)
        projected = _project_per_run(
            data[voxel_start:voxel_end].T.to(device=device, dtype=data.dtype),
            nuisance_bases_obj,
            run_starts,
        )
        chunk_norm = torch.linalg.vector_norm(projected, dim=0).clamp_min(eps)
        normalized_data[voxel_start:voxel_end] = (projected / chunk_norm).T.to(output_device)
        data_norm[voxel_start:voxel_end] = chunk_norm.to(output_device)

    from fastfuncstuff.memory import estimate_chunk_size

    candidate_chunk_size = estimate_chunk_size(
        n_voxels=grid.n_candidates,
        n_timepoints=n_timepoints,
        n_regressors=n_pixels,
        device=device,
        operation="prf_grid",
        min_chunk_size=1,
        max_chunk_size=candidate_chunk_size,
        n_trials=min(voxel_chunk_size, n_voxels),
        use_double=data.dtype == torch.float64,
    )
    n_candidate_chunks = (grid.n_candidates + candidate_chunk_size - 1) // candidate_chunk_size
    candidate_starts = range(0, grid.n_candidates, candidate_chunk_size)
    if verbose:
        from tqdm.auto import tqdm

        candidate_starts = tqdm(
            candidate_starts,
            total=n_candidate_chunks,
            desc="pRF super-grid",
            leave=True,
            disable=n_candidate_chunks < 2,
        )

    # Pre-fetch pre-projected (n_hrfs, T_r, F_r) operators once per run.
    run_ops = [
        hrf_applier._matrices(
            run.n_timepoints, run, nuisance_basis=None if nuis_bases is None else nuis_bases[r_i]
        )
        for r_i, run in enumerate(compressed_runs)
    ]

    for candidate_start in candidate_starts:
        candidate_end = min(candidate_start + candidate_chunk_size, grid.n_candidates)
        candidate_parameters = parameters[candidate_start:candidate_end]
        # Group by unique spatial (row, col, sigma) so shared Gaussians across CSS
        # exponents only run _separable_drives once per unique spatial pRF.
        spatial_unique, spatial_inv = plinalg.unique_rows(
            candidate_parameters[:, :3].cpu(), return_inverse=True
        )
        spatial_params = spatial_unique.to(device=device, dtype=data.dtype)
        spatial_inv_dev = spatial_inv.to(device=device)
        _, _, row_profile, column_profile, _, normalization = _separable_gaussian(
            spatial_params, stimulus_shape
        )
        exponents = candidate_parameters[:, 3]

        # Unique-frame neural drives per run, HRF-independent.
        neural_drives = []
        for run in compressed_runs:
            (lin_field,) = _separable_drives(run, column_profile.unsqueeze(0), [(row_profile, 0)])
            lin_drive = (lin_field * normalization.T).clamp_min(0)
            neural_drives.append(lin_drive[:, spatial_inv_dev].pow(exponents))

        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for hrf_index in range(hrf_library.shape[0]):
                predictions = torch.cat(
                    [
                        run_ops[r_i][hrf_index] @ neural_drives[r_i]
                        for r_i in range(len(compressed_runs))
                    ],
                    dim=0,
                )
                prediction_norm = torch.linalg.vector_norm(predictions, dim=0).clamp_min(eps)
                normalized_predictions = predictions / prediction_norm
                del predictions

                for voxel_start in range(0, n_voxels, voxel_chunk_size):
                    voxel_end = min(voxel_start + voxel_chunk_size, n_voxels)
                    output_slice = slice(voxel_start, voxel_end)
                    chunk = normalized_data[output_slice].to(device=device, dtype=data.dtype)
                    correlations = chunk @ normalized_predictions
                    candidate_scores, candidate_offsets = correlations.max(dim=1)
                    # analyzePRF's identity: the least-squares gain of the winning
                    # candidate is r * |data| / |prediction|, so the selected
                    # predictions never have to be gathered into a (time, voxel) block.
                    gains = (
                        candidate_scores
                        * data_norm[output_slice].to(device)
                        / prediction_norm[candidate_offsets]
                    ).clamp_min(0)

                    if hrf_correlation is not None and hrf_candidate is not None:
                        scores_out = candidate_scores.to(output_device)
                        better = scores_out > hrf_correlation[output_slice, hrf_index]
                        hrf_correlation[output_slice, hrf_index] = torch.where(
                            better, scores_out, hrf_correlation[output_slice, hrf_index]
                        )
                        hrf_candidate[output_slice, hrf_index] = torch.where(
                            better,
                            (candidate_start + candidate_offsets).to(output_device, torch.int32),
                            hrf_candidate[output_slice, hrf_index],
                        )

                    previous_scores = best_correlation[output_slice].to(device)
                    improved_out = (candidate_scores > previous_scores).to(output_device)
                    best_correlation[output_slice] = torch.where(
                        improved_out,
                        candidate_scores.to(output_device),
                        best_correlation[output_slice],
                    )
                    best_candidate[output_slice] = torch.where(
                        improved_out,
                        (candidate_start + candidate_offsets).to(output_device),
                        best_candidate[output_slice],
                    )
                    best_hrf[output_slice] = torch.where(
                        improved_out,
                        torch.full_like(candidate_offsets, hrf_index).to(output_device),
                        best_hrf[output_slice],
                    )
                    best_gain[output_slice] = torch.where(
                        improved_out, gains.to(output_device), best_gain[output_slice]
                    )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32

        del neural_drives

    best_parameters = grid.parameters.to(output_device, dtype=data.dtype)[best_candidate]
    return PRFGridFit(
        candidate_index=best_candidate,
        hrf_index=best_hrf,
        parameters=best_parameters,
        gain=best_gain,
        correlation=best_correlation,
        r2=best_correlation.square(),
        correlation_per_hrf=hrf_correlation,
        candidate_per_hrf=hrf_candidate,
        grid_parameters=grid.parameters.to(output_device, dtype=data.dtype)
        if track_per_hrf
        else None,
    )


def hashed_gaussian_tiles(
    stimulus_shape: tuple[int, int],
    *,
    n_tiles: int = 250,
    gaussians_per_tile: int = 5,
    sigma_fraction: tuple[float, float] = (0.05, 0.25),
    seed: int = 0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a random ``(n_pixels, n_tiles)`` basis of hashed Gaussian tiles.

    Each tile is the sum of ``gaussians_per_tile`` randomly placed isotropic
    Gaussians, normalised to unit volume. Overlapping several Gaussians per tile
    is the "hashing" step: it lets a few hundred tiles cover the visual field
    densely enough to localise a pRF, where a few hundred *single* Gaussians
    would leave gaps.

    This is the stimulus encoding from Bhat, Luhrs, Goebel & Senden (2021),
    'Extremely fast pRF mapping for real-time applications', NeuroImage 245:118671
    (Computational Neuroimaging Toolbox, https://github.com/ccnmaastricht/CNI_toolbox).
    The basis is deliberately random rather than a grid: it is used with ridge
    regression, where what matters is that the tiles span the space, not that any
    one of them matches a pRF.
    """
    if n_tiles < 1 or gaussians_per_tile < 1:
        raise ValueError("n_tiles and gaussians_per_tile must be positive")
    if not 0 < sigma_fraction[0] <= sigma_fraction[1]:
        raise ValueError(
            f"sigma_fraction must be an increasing positive pair, got {sigma_fraction}"
        )

    rows, columns = stimulus_shape
    extent = float(max(rows, columns))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    n_gaussians = n_tiles * gaussians_per_tile
    centers_row = torch.rand(n_gaussians, generator=generator) * rows
    centers_column = torch.rand(n_gaussians, generator=generator) * columns
    low, high = sigma_fraction
    sigmas = (torch.rand(n_gaussians, generator=generator) * (high - low) + low) * extent

    parameters = torch.stack(
        [
            centers_row.to(device=device, dtype=dtype),
            centers_column.to(device=device, dtype=dtype),
            sigmas.to(device=device, dtype=dtype),
            torch.ones(n_gaussians, device=device, dtype=dtype),
        ],
        dim=1,
    )
    fields = gaussian_receptive_fields(parameters, stimulus_shape)
    tiles = fields.view(n_tiles, gaussians_per_tile, -1).sum(dim=1)
    return (tiles / tiles.sum(dim=1, keepdim=True).clamp_min(torch.finfo(dtype).eps)).T.contiguous()


def _screening_folds(
    run_starts: Sequence[int], n_timepoints: int, n_blocks: int
) -> list[torch.Tensor]:
    """Cross-validation folds for screening: whole runs, or time blocks within one run."""
    if len(run_starts) > 1:
        ends = [*run_starts[1:], n_timepoints]
        return [torch.arange(start, end) for start, end in zip(run_starts, ends, strict=True)]
    edges = torch.linspace(0, n_timepoints, n_blocks + 1).round().long().tolist()
    return [torch.arange(start, end) for start, end in zip(edges[:-1], edges[1:], strict=True)]


def screen_voxels_ridge(
    data: torch.Tensor,
    stimulus_runs: Sequence[torch.Tensor],
    stimulus_shape: tuple[int, int],
    hrf: torch.Tensor,
    run_starts: Sequence[int],
    *,
    nuisance_per_run: Sequence[torch.Tensor] | None = None,
    n_tiles: int = 250,
    gaussians_per_tile: int = 5,
    ridge: float = 1.0,
    n_blocks: int = 4,
    voxel_chunk_size: int = 50_000,
    seed: int = 0,
    device: torch.device | None = None,
    verbose: bool = False,
) -> torch.Tensor:
    """Cross-validated R2 of a fast *linear* pRF model, for every voxel.

    A screening statistic, not a fit. The CSS model is nonlinear and costs a
    Gauss-Newton refinement per voxel; this replaces the pRF with a ridge
    regression onto a random hashed-Gaussian basis, which is one small linear
    solve shared by every voxel and runs in seconds over a whole brain. Voxels
    that no linear combination of tiles can predict have no pRF worth refining,
    so thresholding this is a *functionally* derived mask -- far more specific
    than an anatomical or intensity mask, and the cheapest large win available
    on whole-brain data, where refinement cost is simply linear in voxels.

    Held out by run when there is more than one, otherwise by contiguous time
    blocks. Nuisance regressors are projected out fold-locally, so drift cannot
    leak into the held-out score (see the LORO principle).

    Method from Bhat et al. (2021), NeuroImage 245:118671. Their own use is the
    same: fit everything linearly, keep the top voxels, spend the real fitting
    effort there.
    """
    device = device or data.device
    output_device = data.device
    n_voxels, n_timepoints = data.shape
    tiles = hashed_gaussian_tiles(
        stimulus_shape,
        n_tiles=n_tiles,
        gaussians_per_tile=gaussians_per_tile,
        seed=seed,
        device=device,
        dtype=data.dtype,
    )
    hrf = hrf.to(device=device, dtype=data.dtype)
    design = torch.cat(
        [
            _hrf_convolve_columns(run.to(device=device, dtype=data.dtype) @ tiles, hrf)
            for run in stimulus_runs
        ],
        dim=0,
    )

    folds = _screening_folds(run_starts, n_timepoints, n_blocks)
    eps = torch.finfo(data.dtype).eps
    residual_ss = torch.zeros(n_voxels, device=output_device, dtype=data.dtype)
    total_ss = torch.zeros(n_voxels, device=output_device, dtype=data.dtype)
    fold_iterator = folds
    if verbose:
        from tqdm.auto import tqdm

        fold_iterator = tqdm(folds, desc="pRF screening", leave=True, disable=len(folds) < 2)

    for test_index in fold_iterator:
        train_mask = torch.ones(n_timepoints, dtype=torch.bool)
        train_mask[test_index] = False
        train_index = torch.nonzero(train_mask, as_tuple=False).squeeze(1).to(device)
        test_index = test_index.to(device)

        # Fold-local nuisance: the same block-diagonal design, restricted to the
        # fold's timepoints, so drift is removed without seeing the held-out data.
        train_design = design[train_index]
        test_design = design[test_index]
        if nuisance_per_run is not None:
            nuisance = torch.block_diag(*[block.to(device) for block in nuisance_per_run])
            train_design = orthogonalize_design(train_design, nuisance[train_index])
            test_design = orthogonalize_design(test_design, nuisance[test_index])

        # The design is shared by every voxel, so the whole ridge fit collapses to
        # one (test, train) hat matrix: built once per fold in float64 where
        # float64 exists (the CPU, on a Mac), then applied to every voxel chunk as
        # a single float32 GEMM on the compute device. Device before dtype: torch
        # 2.14 turns a combined MPS -> (cpu, float64) cast into silent zeros.
        solve_device = linalg_device(device)
        train_f64 = train_design.to(solve_device).double()
        gram = train_f64.T @ train_f64
        penalty = ridge * gram.diagonal().mean().clamp_min(eps)
        normal = gram + torch.eye(n_tiles, device=solve_device, dtype=gram.dtype) * penalty
        hat = (
            test_design.to(solve_device).double()
            @ plinalg.cholesky_solve(train_f64.T, plinalg.cholesky(normal))
        ).to(device=device, dtype=data.dtype)

        for start in range(0, n_voxels, voxel_chunk_size):
            stop = min(start + voxel_chunk_size, n_voxels)
            chunk = data[start:stop].to(device=device, dtype=data.dtype)
            train_data = chunk[:, train_index].T
            test_data = chunk[:, test_index].T
            if nuisance_per_run is not None:
                train_data = orthogonalize_design(train_data, nuisance[train_index])
                test_data = orthogonalize_design(test_data, nuisance[test_index])
            prediction = hat @ train_data
            residual_ss[start:stop] += (
                (test_data - prediction).square().sum(dim=0).to(output_device)
            )
            centered = test_data - test_data.mean(dim=0, keepdim=True)
            total_ss[start:stop] += centered.square().sum(dim=0).to(output_device)
            del chunk, train_data, test_data, prediction, centered

    # A voxel with no variance to explain (all-zero, or constant) would score a
    # perfect 1.0 from 0/0 and sail to the top of any ranking. This is the same
    # trap that made constant voxels win PC selection in ffs_z_denoisatorial.
    return torch.where(
        total_ss > eps,
        1.0 - residual_ss / total_ss.clamp_min(eps),
        torch.full_like(total_ss, -torch.inf),
    )


def select_noise_pc_count(
    median_r2_by_count: Sequence[float],
    tolerance: float = 0.05,
) -> int:
    """Choose how many noise PCs to keep, GLMdenoise's conservative rule.

    ``median_r2_by_count[n]`` is the cross-validated median R2 over responsive
    voxels when ``n`` components are projected out, so entry 0 is the undenoised
    model. Rather than the argmax -- that curve is noisy, and its peak sits at
    more components than the data supports -- take the FEWEST components that
    reach within ``tolerance`` of the best improvement over the undenoised fit.

    Returns 0 when no count improves on the undenoised model, which is the
    answer whenever denoising is not worth its degrees of freedom. That case is
    the point of running the sweep: a design with strong stimulus-locked signal
    can genuinely want zero components, and taking the argmax would hide it.

    Kay, Rokem, Winawer, Dougherty & Wandell (2013), 'GLMdenoise: a fast,
    automated technique for denoising task-based fMRI data', Front Neurosci 7:247.
    """
    if not median_r2_by_count:
        raise ValueError("median_r2_by_count must not be empty")
    if not 0 <= tolerance < 1:
        raise ValueError(f"tolerance must be in [0, 1), got {tolerance}")

    baseline = median_r2_by_count[0]
    improvements = [value - baseline for value in median_r2_by_count]
    best = max(improvements)
    if best <= 0:
        return 0
    target = (1.0 - tolerance) * best
    return next(count for count, gain in enumerate(improvements) if gain >= target)
