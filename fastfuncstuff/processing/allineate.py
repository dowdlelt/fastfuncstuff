"""GPU-accelerated affine/rigid alignment engine.

Implements a multi-stage alignment pipeline:
  1. Center-of-mass initialization
  2. GPU-parallel coarse rotation search (thousands of candidates at once)
  3. Progressive refinement: normalized Adam (GPU) + Powell polish (CPU/GPU)

Hybrid approach:
  - GPU batched grid_sample for coarse search (fast parallel evaluation)
  - Normalized Adam on [0,1] params for smoothing passes (GPU-fast, fixes
    the scale mismatch between mm/degrees/ratios that breaks single-lr Adam)
  - scipy Powell for final full-resolution polish (derivative-free, robust
    convergence without gradient noise issues)
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import wraps

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.memory import compute_registration_candidate_batch_size, empty_device_cache
from fastfuncstuff.utils import cpu_if_mps, widest_float_dtype

from . import cost_hist
from .affine import (
    apply_affine,
    apply_affine_batched,
    apply_affine_interp,
    apply_affine_wsinc5,
    batched_sample_bytes_per_point,
    grid_from_dxyz,
    identity_params,
    matrix_to_params,
    params_to_matrix,
    params_to_matrix_batched,
    sample_affine_at_points_batched,
)
from .cost import (
    _auto_clip,
    _separable_smooth_3d,
    clipped_pearson_correlation,
    lpa_correlation,
    lpc_correlation,
)
from .cost_blok import (
    BlokSet,
    affine_local_pearson_fused,
    assign_bloks,
    assign_bloks_points,
    fused_blok_kernels,
    local_pearson_value_batched_prepared,
    lpa_cost,
    lpa_cost_batched,
    lpc_cost,
    lpc_cost_batched,
    prepare_local_pearson_batched,
    sorted_blok_points,
)
from .cost_hist import clip_range
from .interp import cache_resample_plans
from .mask import automask
from .weight import compute_weight_image

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _tqdm_bar(iterable, total=None, desc=None, disable=False):
    """Wrap iterable in tqdm if available, otherwise passthrough."""
    if tqdm is not None and not disable:
        return tqdm(iterable, total=total, desc=desc, file=sys.stderr, leave=True, ncols=80)
    return iterable


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class AffineAlignConfig:
    """Configuration for affine/rigid alignment."""

    # Degrees of freedom
    dof: str = "affine"  # "rigid" (6), "affine" (12), "epi" (9), "scale" (9)

    # Cost function. AFNI-faithful: ls, lpa, lpc, mi, nmi, je, hel,
    # cru/cra/crm (correlation ratio). ffs-special per-voxel Gaussian local
    # Pearson: lps (absolute), lpsc (signed).
    cost: str = "lpa"
    lpa_sigma: float = 4.0  # Gaussian sigma / box radius for lps/lpsc
    lpa_kernel: str = "gauss"  # "gauss" or "box" (lps/lpsc only)

    # Blok geometry for AFNI-faithful lpa/lpc (radius in mm; None auto-sizes
    # to ~555 voxels per blok, matching 3dAllineate).
    bloktype: str = "tohd"  # "tohd" (AFNI default), "rhdd", or "cube"
    blokrad: float | None = None
    ppow: float = 1.0  # |z| emphasis exponent (AFNI AFNI_LPC_POWER)
    # What signed lpc does with bloks on the brain outline, which correlate POSITIVELY
    # at the right pose whatever the tissue contrast (see _lpc_edge_adjust): "keep"
    # (AFNI), "drop" them, "flip" their sign so outline and tissue agree, or
    # "flipdrop" (flip on the work-grid rungs, drop on the final base-grid rung).
    lpc_edge: str = "keep"
    # The -ov overlap term on a partial-FoV source: "keep" (AFNI), "off", or "auto": off
    # under -cost auto and kept under an explicit +ZZ cost. The term assumes the true pose
    # covers >= 99.5% of the smaller automask, which a slab does not (see _prepare_grid).
    ov_partial: str = "auto"
    # What the sharp refinement samples: the source resampled onto the base grid
    # ("resampled", as AFNI), its own voxels ("native"), or its own only when the fit
    # enters that stage nearly aligned with the grid ("auto"); see _stage_cost.
    source_sampling: str = "resampled"

    # Overlap penalty weight (AFNI lpc+/lpa+ "ov"). 0 = off (default). When > 0,
    # a differentiable (max(0, 9.95-10*overlap))**2 term is subtracted from the
    # cost so the refiner is pushed back toward full base/source overlap.
    ov: float = 0.0

    # Match-point subsampling for blok-cost (lpa/lpc) refinement (AFNI npt_match).
    # The cost is evaluated on a fixed random subset of weight-domain points via
    # point-wise sampling, so each iteration is O(n_match) instead of O(all
    # voxels). Interpreted unit-free: <=1.0 is a *fraction* of the in-mask voxels
    # (0.47 = AFNI default, 1.0 = all); >1.0 is an absolute count (e.g. 150000).
    n_match: float = 0.47

    # torch.compile the batched refinement forward (matrix build + point sample +
    # blok cost) to cut per-iteration kernel-launch overhead. Also enabled by the
    # FFS_ALLINEATE_COMPILE=1 environment variable.
    compile: bool = False
    # "auto" (default) picks per stage: COBYQA for single-pass (-onepass)
    # subsampled alignment (matching AFNI's NEWUOA), CMA-ES / Adam for twopass
    # (see _pick_optimizer). Explicit "cobyqa", "cmaes", "adam", "pattern" force
    # that optimizer.
    optimizer: str = "auto"

    # Coarse search. Ranges mirror 3dAllineate's defaults: angle ±30°,
    # shift ±32% of grid size, scale ±20%. ``range_scale`` shrinks all of them
    # (-smallrange -> 0.5, -verysmallrange -> 0.25).
    twopass: bool = True
    coarse_range: float = 30.0  # rotation half-range, degrees
    coarse_step: float = 5.0  # rotation step, degrees
    coarse_shift_frac: float = 0.321  # translation half-range (fraction of grid)
    coarse_shift_steps: int = 7  # samples per translation axis (odd, incl. 0)
    coarse_scale_range: float = 0.20  # scale half-range (fraction)
    range_scale: float = 1.0  # global shrink for all coarse ranges + bounds
    # Best coarse candidates carried into refinement. None -> resolved per cost
    # by `_default_tbest`, because "more trials" is only free on the blok path.
    tbest: int | None = None
    # Joint-coarse seed grid: samples per translation axis and per rotation axis,
    # so the seed count is n_trans^3 * n_rot^3 (+ a few random). Rotation is
    # sampled finer because cmass already fixes translation but never rotation.
    coarse_n_trans: int = 3
    coarse_n_rot: int | None = None  # None -> derived from coarse_range/coarse_step
    coarse_n_random: int = 32  # extra random joint seeds, for robustness

    # Re-anchoring: evaluate the cost where the data is. The blok cost samples match
    # points only where the source's field of view sat at the START pose (base brain
    # inside that footprint), and warped points that land outside it are dropped. If
    # the fit then lands where the footprint is mostly outside what was sampled, the
    # true peak is under-scored and the search settles on a shoulder. A thin slab
    # started a few mm off is the sharp case (ds004539 VASO: 0.37 vs 1.07 on a common
    # yardstick; more trials, denser coarse seeds, other optimizers, wider ranges and a
    # perturbation cloud all left it there); a start far from the data is the same
    # failure in other clothes. Refitting with the footprint rebuilt at the fitted pose
    # moves the sampled domain onto the data each pass: 0.105 -> 0.57 -> 1.10 -> 1.20.
    # ``auto`` refits when under ``reanchor_overlap`` of the fitted footprint (within
    # the brain) lies inside what was sampled, and stops once the source's corners move
    # less than ``reanchor_tol_mm``. A source whose field of view covers the whole base
    # brain samples the whole brain at any pose, so it never triggers.
    reanchor: str = "auto"
    reanchor_passes: int = 3
    reanchor_overlap: float = 0.9
    reanchor_tol_mm: float = 0.25

    # Refinement tuning. Iteration counts are ceilings; Adam stops early on a
    # relative-tolerance plateau, so generous caps are cheap when converged.
    adam_iters_2x: int = 300  # Adam iters at 2x downsampled (ceiling)
    adam_iters_1x: int = 400  # Adam iters at full resolution (ceiling)
    # lr 0.005 climbs steadily to a good optimum; higher (e.g. 0.02) overshoots
    # from the cmass start, oscillates, and trips early-stop at a worse point.
    adam_lr_2x: float = 0.01  # Adam learning rate at 2x
    adam_lr: float = 0.005  # Adam learning rate at full resolution
    powell_maxfev: int = 500  # Powell max function evaluations (0=skip)

    # Center-of-mass
    cmass: bool = True
    # Manual cmass shift [dx, dy, dz] in base-grid voxels — the same space and
    # sign the auto path prints. When set, skips the automatic center-of-mass
    # estimate and uses these directly, so you can reproduce or hand-tune the
    # initial placement (manual positioning) instead of relying on COM matching.
    cmass_direct: tuple[float, float, float] | None = None
    # Drop the cmass shift along a base axis the source covers less than this share of
    # (by the base's nonzero extent): a slab's centroid sits in the slab, not the
    # brain, so on that axis the shift drags it toward the brain's middle (Forest's
    # posterior coronal slabs: 50-68 mm A-P). AFNI's -cmass+xz, chosen per axis. 0 = off.
    cmass_partial_frac: float = 0.5
    # Which start to refine from when headers and cmass both exist: None lets the start
    # costs choose (``_header_or_cmass_start``); "headers" / "cmass" force one.
    force_start: str | None = None
    # A fit that ends weak (local correlation < _WEAK_FIT_COST) is refitted from the
    # start the start costs passed over, each with its own footprint, and the better on
    # one yardstick kept. Costs a second fit only when the first failed.
    start_rescue: bool = True
    # Refit once with the coarse range and bounds widened 1.5x (-hugerange) when the
    # kept fit has a rotation pinned at the bound.
    widen_at_bound: bool = False
    # Starting transform, as an .aff12.1D would hold it: 4x4, base->source, AFNI
    # DICOM mm. Baked into the pre-resample exactly where the header grid map
    # goes, so the optimiser starts from it and searches only a residual -- the
    # hand-off for a coarse alignment done by eye (the viewer's align mode) or a
    # previous run. Needs both headers; the cmass estimate is skipped, since the
    # placement is the point of passing one.
    init_matrix: np.ndarray | None = None

    # Interpolation
    interp: str = "linear"  # "linear" or "cubic"
    final_interp: str = "wsinc5"

    # Masking
    source_automask: bool = False
    autoweight: bool = True
    # Restrict the cost to these base voxels (base grid, nonzero = in): folded into
    # the weight, so with autoweight off the mask IS the weight.
    base_mask: Tensor | None = None

    # Cropping
    autocrop: bool = True  # crop zero margins from base for optimization

    # Optimisation grid resolution, in mm. "auto" runs the search on the coarser
    # of the two images' voxel sizes, "off" always uses the base's own grid, and
    # a number forces that spacing. See _plan_work_grid.
    work_dxyz: str | float = "auto"

    # Device
    device: str | None = None

    # Verbosity
    verb: int = 1

    def __post_init__(self):
        if self.tbest is None:
            self.tbest = _default_tbest(self.cost)


# ---------------------------------------------------------------------------
# Optimiser cost trace (diagnostic)
# ---------------------------------------------------------------------------

_COST_TRACE_COLUMNS = (
    "stage",
    "step",
    "nevals",
    "best",
    "step_best",
    "step_med",
    "step_worst",
    "scale",
)


class _CostTrace:
    """Per-step record of what the refiners' cost actually did.

    One row per optimiser *step*, not per evaluation, because the question this
    answers is about a step's population: a search that has stopped improving
    while its samples still spread widely is measuring noise, and best-so-far
    alone -- which is all the progress bar shows -- cannot tell you that. For a
    sequential optimiser (Powell) a step is one evaluation and the three
    population columns collapse to the same number, which is still the trace.

    Costs are AFNI-signed as the optimisers see them: higher is better.
    """

    def __init__(self) -> None:
        self.rows: list[tuple[float, ...]] = []
        self.stage = 0
        self.stage_labels: dict[int, str] = {}

    def set_stage(self, index: int, label: str) -> None:
        self.stage = index
        self.stage_labels[index] = label

    def record(
        self,
        step: int,
        nevals: int,
        best: float,
        step_costs=None,
        scale: float = float("nan"),
    ) -> None:
        if step_costs is None:
            lo = med = hi = best
        else:
            vals = torch.as_tensor(step_costs).cpu().to(torch.float64).flatten()
            lo = float(vals.min())
            hi = float(vals.max())
            med = float(vals.median())
        self.rows.append((self.stage, step, nevals, best, hi, med, lo, scale))

    def save(self, path: str) -> None:
        """Write an AFNI .1D: a comment header naming the columns and stages."""
        lines = [
            "# ffs_allineate optimiser cost trace",
            "# costs are AFNI-signed as the optimiser sees them (higher is better)",
            "# " + " ".join(_COST_TRACE_COLUMNS),
            "# a stage refining trials one at a time contributes one run of "
            "steps per trial, so step restarts within that stage",
        ]
        for index in sorted(self.stage_labels):
            lines.append(f"# stage {index} = {self.stage_labels[index]}")
        for row in self.rows:
            lines.append(
                f"{int(row[0]):d} {int(row[1]):d} {int(row[2]):d} "
                + " ".join(f"{v:.8g}" for v in row[3:])
            )
        with open(path, "w") as fh:
            fh.write("\n".join(lines) + "\n")


# Set for the duration of one alignment rather than threaded through five
# refiners and the stage loop that drives them; the refiners already carry as
# many parameters as they can hold.
_cost_trace: ContextVar[_CostTrace | None] = ContextVar("_ffs_allineate_cost_trace", default=None)


@contextmanager
def _recording_cost_trace(enabled: bool):
    """Collect a trace for this alignment, or nothing at all when disabled."""
    if not enabled:
        yield None
        return
    trace = _CostTrace()
    token = _cost_trace.set(trace)
    try:
        yield trace
    finally:
        _cost_trace.reset(token)


# ---------------------------------------------------------------------------
# Movie recording
# ---------------------------------------------------------------------------


class _AffineMovie:
    """Turns what the search is currently trying into frames of a ``-movie``.

    The recorder (:mod:`fastfuncstuff.viz.warp_movie`) samples the *native* source at
    the display planes through a base->source matrix, so a frame always shows the
    source exactly where the output would put it. What the stages hand over instead is
    a residual parameter vector on whatever grid they were prepared on -- cropped,
    decimated by the resolution ladder, or the base's own -- so each stage declares its
    own :meth:`set_map` and the frames stay comparable across the hand-offs.

    Like :class:`_CostTrace`, this rides a ContextVar rather than a parameter threaded
    through five refiners; the capture sites sit next to the trace's, at the host syncs
    the refiners already pay for, so a movie costs no extra one.
    """

    def __init__(self, recorder, device: torch.device) -> None:
        self.recorder = recorder
        self.device = device
        self.prefix = ""
        self._map: Callable[[Tensor], Tensor] = lambda m: m

    def set_map(self, fn: Callable[[Tensor], Tensor]) -> None:
        """Declare how a residual matrix of the current stage becomes base->source."""
        self._map = fn

    def set_prefix(self, text: str) -> None:
        """Name the pass the stages belong to, so the ladder's two rungs read apart."""
        self.prefix = text
        self.stage("")

    def stage(self, label: str) -> None:
        """Name the phase every later caption belongs to."""
        self.recorder.set_context(" ".join(t for t in (self.prefix, label) if t))

    def tick(self) -> bool:
        return bool(self.recorder.tick())

    @staticmethod
    def trial_tag(index: int, n_trials: int) -> str:
        """`` trial k/N`` when there is more than one, else nothing.

        Worth the caption space: the refiners show the best trial *of the moment*,
        and which trial that is can change from one frame to the next -- most
        visibly at a stage boundary, where the sharp cost can rank the trials
        differently from the blurred one and the picture jumps to another basin.
        """
        return f" trial {index + 1}/{n_trials}" if n_trials > 1 else ""

    def capture(self, params, label: str, pinned: bool = False) -> None:
        """Frame from a (12,) residual parameter vector (tensor or array)."""
        p = torch.as_tensor(params, dtype=torch.float32, device=self.device)
        self.capture_residual(_p2m_fns()[0](p), label, pinned)

    def capture_residual(self, residual: Tensor, label: str, pinned: bool = False) -> None:
        """Frame from a residual (4, 4) on the current stage's grid."""
        self.capture_matrix(self._map(residual.to(self.device)), label, pinned)

    def capture_matrix(self, matrix: Tensor, label: str, pinned: bool = False) -> None:
        """Frame from a base-voxel -> source-native-voxel matrix (no mapping applied)."""
        self.recorder.capture_matrix(matrix, label, pinned)


_movie: ContextVar[_AffineMovie | None] = ContextVar("_ffs_allineate_movie", default=None)


@contextmanager
def _recording_movie(recorder, device: torch.device):
    """Expose a movie recorder to the search for this alignment, if there is one."""
    if recorder is None:
        yield None
        return
    movie = _AffineMovie(recorder, device)
    token = _movie.set(movie)
    try:
        yield movie
    finally:
        _movie.reset(token)


# Rotation pivot of the residual parametrization, (x, y, z) voxels of the grid
# being searched. params_to_matrix rotates about voxel (0,0,0) -- here the corner
# of the cropped base box -- which makes a rotation drag the brain through a
# ~half-diagonal lever: rotation and translation become strongly correlated, the
# descent valley turns diagonal, and coordinate search, Powell and the coarse
# rotation grid all pay for it (the random-direction stencil and part of CMA-ES's
# case were workarounds). Pivoting at the grid centre removes the lever; matrices
# stay ordinary voxel pulls, so nothing outside the search changes. Same finding
# as ffs_moco's centered_rigid_p2m. A ContextVar, like _movie, because the pivot
# is a property of the grid each stage runs on; search functions read it ONCE at
# entry via _p2m_fns, so a torch.compile'd forward sees only a closure constant.
#
# The pivot carries the grid's voxel sizes too: the linear part is built in mm
# and pulled into index space as D^-1 L D. Built directly in index space, a
# rotation on anisotropic voxels is a rotation plus stretch and shear, so -rigid
# was not rigid (an 8 deg pitch on a 1x1x4 mm base came back as 1.8 deg). Same
# fix as ffs_moco's centered_rigid_p2m; translations stay in voxels, which is exact.
_pivot: ContextVar[tuple[Tensor, Tensor] | None] = ContextVar("_ffs_allineate_pivot", default=None)


def _set_deterministic(on: bool, warn_only: bool) -> None:
    """``torch.use_deterministic_algorithms`` for eager kernels only. torch's own also sets a
    flag of its compiler's, importing the compiler (900 modules, 0.8 s a process) to do so;
    nothing under :func:`_deterministic_scatter` compiles."""
    if "torch._inductor.config" in sys.modules:
        torch.use_deterministic_algorithms(on, warn_only=warn_only)
    else:
        torch._C._set_deterministic_algorithms(on, warn_only=warn_only)


@contextmanager
def _deterministic_scatter():
    """Deterministic CUDA scatters for one alignment, then the caller's setting back.

    The blok sums and joint histograms are index_add_ deposits, whose float atomics sum
    in a different order every run. Near-tied coarse candidates then trade places and
    the fit lands a different basin: ds002702 3534 found one of two equally scored poses
    run to run (12-07), while the CPU repeated bit for bit. Only the choices are wrapped
    (the start and the coarse search): there the deterministic index_add measured no
    slower, while over the refinement it made lpc+ZZ 1.5x slower, for differences inside
    one basin. grid_sample's backward has no deterministic CUDA kernel; it warns and did
    not move the result."""
    import warnings

    was, warn_only = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    _set_deterministic(True, True)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*does not have a deterministic implementation"
            )
            yield
    finally:
        _set_deterministic(was, warn_only)


def _deterministic(fn):
    """``fn`` run under :func:`_deterministic_scatter`."""

    def run(*args, **kwargs):
        with _deterministic_scatter():
            return fn(*args, **kwargs)

    return run


def _grid_frame(
    shape: tuple[int, ...], voxdims: tuple[float, float, float], device: torch.device
) -> tuple[Tensor, Tensor]:
    """(centre, voxel sizes), both (x, y, z), of a (nz, ny, nx) grid.

    Only the ratios of ``voxdims`` matter, so a uniformly decimated grid may pass
    its parent's sizes.
    """
    nz, ny, nx = shape[-3:]
    centre = torch.tensor([(nx - 1) / 2.0, (ny - 1) / 2.0, (nz - 1) / 2.0], device=device)
    return centre, torch.tensor([float(v) for v in voxdims], device=device)


# (base, weight) pairs of the alignment in progress. A re-anchor, a rescued start or
# -cost auto refits on the same grids, and the weight of a 0.7 mm base is 2 s of median
# filter and clustering each time.
_autoweights: ContextVar[list[tuple[Tensor, Tensor]] | None] = ContextVar(
    "_ffs_allineate_autoweights", default=None
)


@contextmanager
def _autoweight_scope():
    """Keep autoweights for one alignment, however many fits it makes."""
    token = _autoweights.set([])
    try:
        yield
    finally:
        _autoweights.reset(token)


def _autoweight(base: Tensor) -> Tensor:
    """3dAllineate's autoweight of ``base``; callers must not write to it."""
    known = _autoweights.get()
    for seen, weight in known or ():
        if seen is base or (seen.shape == base.shape and torch.equal(seen, base)):
            return weight
    weight = compute_weight_image(
        base,
        edge_fraction=0.05,
        median_radius=2.25,
        clusterize=True,
        hist_cliplevel=True,
    )
    if known is not None:
        known.append((base, weight))
        del known[:-2]  # the work grid's and the base grid's
    return weight


@contextmanager
def _pivot_scope():
    """One alignment's pivot lifetime: whatever its stages set is undone on exit,
    so a -batch run (or a caught failure) never hands a stale pivot onward."""
    token = _pivot.set(None)
    try:
        yield
    finally:
        _pivot.reset(token)


@contextmanager
def _pivot_at(shape: tuple[int, ...], voxdims: tuple[float, float, float], device: torch.device):
    """Pivot at the centre of a (nz, ny, nx) grid for this block, then restore."""
    token = _pivot.set(_grid_frame(shape, voxdims, device))
    try:
        yield
    finally:
        _pivot.reset(token)


def _p2m_fns():
    """(p2m, p2m_batched, m2p) for the current pivot; plain functions when unset."""
    frame = _pivot.get()
    if frame is None:
        return params_to_matrix, params_to_matrix_batched, matrix_to_params
    c, vs = frame

    def p2m(p: Tensor) -> Tensor:
        M = params_to_matrix(p)
        cc = c.to(device=M.device, dtype=M.dtype)
        v = vs.to(device=M.device, dtype=M.dtype)
        L = M[:3, :3] * v / v[:, None]  # D^-1 L D
        t = M[:3, 3] + cc - L @ cc
        return torch.cat([torch.cat([L, t[:, None]], dim=1), M[3:]], dim=0)

    def p2m_b(p: Tensor) -> Tensor:
        M = params_to_matrix_batched(p)
        cc = c.to(device=M.device, dtype=M.dtype)
        v = vs.to(device=M.device, dtype=M.dtype)
        L = M[:, :3, :3] * v / v[:, None]
        t = M[:, :3, 3] + cc - L @ cc
        return torch.cat([torch.cat([L, t[:, :, None]], dim=2), M[:, 3:]], dim=1)

    def m2p(M: Tensor) -> Tensor:
        cc = c.to(device=M.device, dtype=M.dtype)
        v = vs.to(device=M.device, dtype=M.dtype)
        M0 = M.clone()
        M0[:3, 3] = M[:3, 3] - cc + M[:3, :3] @ cc
        M0[:3, :3] = M[:3, :3] * v[:, None] / v  # D L D^-1, back to mm
        return matrix_to_params(M0)

    return p2m, p2m_b, m2p


# ---------------------------------------------------------------------------
# Cost function dispatch
# ---------------------------------------------------------------------------

# Costs that need the blok lattice (AFNI-faithful local Pearson).
_BLOK_COSTS = ("lpa", "lpc")

# Default coarse candidates to refine, by cost family. The blok costs refine
# their trials as one batched, point-subsampled Adam, so trials are nearly free
# up to ~10 (measured: tbest 1..10 all inside the run-to-run spread) and keeping
# more of the coarse lottery costs nothing. The other costs refine on the full
# grid without that batching, where each extra trial is paid in full — measured
# on one pair, tbest 3 -> 10 took ls from 34s to 86s and nmi from 60s to 159s.


def _blurred_ctx(ctx: CostContext) -> CostContext:
    """The cost a BLURRED stage scores ``lpc`` with: ``lpa`` (|r| per blok).

    lpc rewards negative local correlation, which holds for an EPI against a T1 only
    while the interior tissue contrast is resolved. A blur of a few voxels washes the
    GM/WM contrast out and leaves the brain outline, which correlates POSITIVELY when
    the images are aligned -- so blurred lpc ranks the right pose worst. On ds002785
    sub-0178 (AFNI allcostX, lower better, 5.4 mm blur) the right pose reads lpc 2.10
    and the spurious ffs pose 0.22, while lpa reads -1.10 against +0.78. AFNI's own
    twopass has the same inversion (its coarse pass scores lpc blurred); it survives
    by judging its null set unblurred, and fails where that set starts too far off
    (ds004499: AFNI lpc -0.13, the start refined sharp -0.72). |r| keeps the outline
    as the basin-finder; the sharp stages still optimise and judge signed lpc.
    ``FFS_ALLINEATE_BLUR_LPC=signed`` restores signed lpc everywhere, for A/B.
    Shares the blok and subset caches (dataclasses.replace copies the references).
    """
    if ctx.name != "lpc" or os.environ.get("FFS_ALLINEATE_BLUR_LPC") == "signed":
        return ctx
    return replace(ctx, name="lpa")


_TBEST_DEFAULT_BLOK = 10
_TBEST_DEFAULT_OTHER = 3


def _default_tbest(cost: str) -> int:
    return _TBEST_DEFAULT_BLOK if _base_cost(cost) in _BLOK_COSTS else _TBEST_DEFAULT_OTHER


# AFNI's lpc+/lpa+ combination weights (DEFAULT_MICHO_* in 3dAllineate.c), as
# (hel, mi, nmi, crA). The overlap term is carried separately by -ov, since it
# needs the source coverage map rather than the joint histogram. lpa+ drops the
# MI term (3dAllineate.c, 27 May 2021), which is the only difference.
_MICHO_LPC = (0.4, 0.2, 0.2, 0.4)
_MICHO_LPA = (0.4, 0.0, 0.2, 0.4)
_MICHO_OV = 0.4

_COMBO_COSTS = {
    "lpc+": ("lpc", _MICHO_LPC, False),
    "lpa+": ("lpa", _MICHO_LPA, False),
    "lpc+zz": ("lpc", _MICHO_LPC, True),
    "lpa+zz": ("lpa", _MICHO_LPA, True),
    # Auto chooses on sharp candidates. The internal variants pin subsequent passes.
    "auto": ("lpc", _MICHO_LPC, True),
    "auto-lpc": ("lpc", _MICHO_LPC, True),
    "auto-lpa": ("lpc", _MICHO_LPC, True),
}


def _parse_cost(name: str) -> tuple[str, tuple[float, float, float, float] | None, bool]:
    """Split a cost name into (base cost, combination weights, ZZ final flag).

    ``lpc+``/``lpa+`` add weighted hel/mi/nmi/crA terms to the local-Pearson
    cost, which makes the basin wider and the search more robust. ``+ZZ`` then
    drops those terms for the final polish, so the answer is a pure lpc/lpa
    optimum that the combination merely helped to find.
    """
    key = name.lower()
    if key in _COMBO_COSTS:
        return _COMBO_COSTS[key]
    return name, None, False


def _auto_finish(ctx: CostContext, cost: str) -> None:
    """-cost auto after its search: drop the combination (and its overlap term), whose
    price is paid in every refinement step. Start signed for the sharp polarity probe."""
    ctx.micho, ctx.micho_zfinal, ctx.ov_weight = None, False, 0.0
    ctx.name = "lpa" if cost.lower() == "auto-lpa" else "lpc"


def _base_cost(name: str) -> str:
    return _parse_cost(name)[0]


# Bytes of scratch per candidate per point in the batched histogram deposit: the
# scaled coordinate, its bin index (int64), the fractional part and its
# complement, the linear index (int64) and the deposited product. Measured shapes,
# not a guess -- see cost_hist.build_joint_hist.
_MICHO_BYTES_PER_POINT = 56


def _micho_terms(
    ctx: CostContext,
    base_v: Tensor,
    warped_v: Tensor,
    weight_v,
    *,
    prepared: cost_hist.PreparedJointHistBase | None = None,
) -> Tensor:
    """The lpc+/lpa+ extra terms, in ffs (higher == better) units.

    Each of AFNI's four extra functionals, converted to our sign convention, is
    just the standalone ffs cost, so the combination collapses to a plain
    weighted sum ``base + sum(w_i * term_i)`` (the constant offsets AFNI carries
    do not affect the optimum).

    ``warped_v`` may be one set of sampled values or (B, M) for B candidates,
    which then returns (B,). The batch is what makes the combination affordable:
    one histogram per candidate in a Python loop was costing more than the
    point-sampled cost it is added to (793 ms against 19 ms for 187 candidates),
    because a deposit of this size is launch-bound. Candidates are chunked to the
    registration memory budget.
    """
    base_v = base_v.reshape(-1)
    batched = warped_v.dim() > 1
    warped_v = warped_v.reshape(warped_v.shape[0], -1) if batched else warped_v.reshape(-1)
    weight_v = None if weight_v is None else weight_v.reshape(-1)
    idx = ctx.micho_subset(base_v.numel(), base_v.device)
    if idx is not None:
        base_v = base_v[idx]
        warped_v = warped_v[..., idx]
        weight_v = None if weight_v is None else weight_v[idx]

    def _terms(w: Tensor) -> Tensor:
        return cost_hist.combo_terms(
            base_v,
            w,
            ctx.micho,  # type: ignore[arg-type]
            weight=weight_v,
            base_clip=ctx.base_clip,
            source_clip=ctx.source_clip,
            batched=batched,
            prepared=prepared,
        )

    if not batched:
        return _terms(warped_v)
    b = warped_v.shape[0]
    chunk = max(
        1,
        compute_registration_candidate_batch_size(
            base_v.numel(), b, base_v.device, bytes_per_point=_MICHO_BYTES_PER_POINT
        ),
    )
    if chunk >= b:
        return _terms(warped_v)
    return torch.cat([_terms(warped_v[s : s + chunk]) for s in range(0, b, chunk)])


# Costs built from the 2D joint histogram.
_HIST_COSTS = ("mi", "nmi", "je", "hel", "cru", "cra", "crm")


@dataclass
class CostContext:
    """Everything a cost evaluation needs, built once per ``allineate`` call.

    Holds the cost name, the Gaussian-kernel params for the ``lps`` family, the
    blok geometry params (resolved radius is in mm), the per-grid blok cache,
    and the intensity clip ranges / bin count for the histogram costs.
    """

    name: str
    sigma: float = 4.0
    kernel: str = "gauss"
    bloktype: str = "tohd"
    blokrad_mm: float | None = None
    base_voxdims: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ppow: float = 1.0
    base_clip: tuple[float, float] | None = None
    source_clip: tuple[float, float] | None = None
    # Interpolation for the source resample *inside* the cost, i.e. -interp.
    # Lives here rather than being read off the config at each call site because
    # the cost evaluators are closures that capture ctx and nothing else.
    interp: str = "linear"
    # Overlap penalty (AFNI lpc+/lpa+ "ov"): differentiable additive term so the
    # gradient-based refiner is steered away from low-overlap configurations.
    # ``src_cov`` is a soft source-coverage map on the optimisation grid that is
    # warped with the candidate transform; ``base_dom`` is the base brain domain;
    # ``ov_denom`` mirrors AFNI's MIN(nbsmask, najmask) normaliser. ``ov_weight``
    # is 0 (off) unless the user passes -ov.
    ov_weight: float = 0.0
    src_cov: Tensor | None = None
    base_dom: Tensor | None = None
    ov_denom: float = 1.0
    small_source: bool = False
    # lpc+/lpa+ combination weights (hel, mi, nmi, crA); None == a pure cost.
    # ``micho_zfinal`` is AFNI's +ZZ: drop them for the final polish.
    micho: tuple[float, float, float, float] | None = None
    micho_zfinal: bool = False
    # Points used for the combination's joint histogram. The extra functionals
    # are a basin-widening prior, not the precision term, and a 97x97 histogram
    # is already well determined by ~10^5 samples — while the index_add backward
    # over every match point is what makes the combined costs slow (measured
    # fwd+bwd at 11 trials: 95 ms/iteration on 896k points, 12 ms on 100k).
    micho_npts: int = 100_000
    # -lpc_edge: the mode, and each optimisation-grid voxel's distance (mm) to the edge
    # of the base's brain weight; None when the mode is keep.
    lpc_edge: str = "keep"
    edge_mm: Tensor | None = None
    # The same for the source's own mask (src_cov), for stages that hold the source's
    # points fixed (a slab under -cost auto): there the outline is the source's.
    src_edge_mm: Tensor | None = None
    # -source_sampling native: the source as acquired, and the matrix taking an
    # optimisation-grid voxel to its voxels.
    native: Tensor | None = None
    native_from_opt: Tensor | None = None
    _micho_idx: dict = None  # type: ignore[assignment]
    _blok_cache: dict = None  # type: ignore[assignment]
    _ov_points: tuple[Tensor, Tensor] | None = None
    _ov_points_cpu: tuple[np.ndarray, np.ndarray] | None = None

    def __post_init__(self):
        if self._blok_cache is None:
            self._blok_cache = {}
        if self._micho_idx is None:
            self._micho_idx = {}

    def overlap_points(self) -> tuple[Tensor, Tensor]:
        """The base domain as ``((M, 3) xyz voxel coordinates, (M,) weights)``.

        The overlap sum reads the warped coverage only where ``base_dom`` is
        non-zero -- a third of the grid on a typical EPI-to-anat pair -- so the
        penalty samples those voxels instead of warping the whole volume for the
        same number. Built once: the base domain does not move.
        """
        if self._ov_points is None:
            assert self.base_dom is not None
            idx = self.base_dom.nonzero()
            weights = self.base_dom[idx[:, 0], idx[:, 1], idx[:, 2]]
            self._ov_points = (idx.flip(-1).to(self.base_dom.dtype), weights)
        return self._ov_points

    def micho_subset(self, n: int, device) -> Tensor | None:
        """Fixed random subset of ``n`` point positions for the combination terms.

        Cached and deterministic, so the combined cost surface is stable across
        iterations the way the main match-point set is. ``None`` means "use all
        of them" (the input is already small enough).
        """
        if n <= self.micho_npts:
            return None
        idx = self._micho_idx.get(n)
        if idx is None:
            g = torch.Generator(device="cpu").manual_seed(4242)
            # Sort so consecutive points keep 3-D spatial locality in CPU L1/L2
            # and GPU texture caches; the histogram sum is order-invariant.
            idx, _ = torch.sort(torch.randperm(n, generator=g)[: self.micho_npts])
            idx = idx.to(device)
            self._micho_idx[n] = idx
        return idx

    def blokset(self, shape, voxdims, device, blokrad_mm=None) -> BlokSet:
        """Get (or build + cache) the blok assignment for one grid.

        Cached per (shape, rounded voxdims, blokrad) so the lattice is computed
        once and reused across every optimiser iteration on that grid. The blur
        pyramid passes a per-stage ``blokrad_mm`` (inflated by the smoothing
        radius, AFNI-style), so the radius is part of the cache key.
        """
        rad = self.blokrad_mm if blokrad_mm is None else blokrad_mm
        key = (
            tuple(shape),
            tuple(round(v, 4) for v in voxdims),
            None if rad is None else round(rad, 4),
        )
        bs = self._blok_cache.get(key)
        if bs is None:
            bs = assign_bloks(tuple(shape), voxdims, self.bloktype, rad, device=device)
            self._blok_cache[key] = bs
        return bs


@dataclass
class SampleSet:
    """A fixed random subset of weight-domain points for subsampled blok costs.

    Built once per run from the voxels the optimiser actually cares about
    (weight > 0), so the per-iteration cost of the local-Pearson refinement is
    O(M) instead of O(all voxels). The matching points are fixed across
    iterations (a stable cost surface, like AFNI's npt_match), and the per-stage
    blok lattice over them is cached by blok radius.
    """

    idx_flat: Tensor  # (M,) flat indices into the optimisation grid
    points_xyz: Tensor  # (M, 3) base voxel coords (x, y, z) for the point sampler
    coords_mm: Tensor  # (M, 3) physical mm coords for blok assignment
    weight_s: Tensor  # (M,) gathered weight
    bloktype: str = "tohd"
    _blok_cache: dict = None  # type: ignore[assignment]

    def __post_init__(self):
        if self._blok_cache is None:
            self._blok_cache = {}

    def coarse_indices(self, cost: str, limit: int = 40_000) -> slice | Tensor:
        """Stratify the sorted domain except for the original signed LPC search."""
        n = self.idx_flat.numel()
        if n <= limit:
            return slice(None)
        # Explicit LPC lost the HiHiFaces slab by 32 mm when its original
        # coarse candidates were replaced. LPA needs the full span on that pair.
        if cost.lower() == "lpc":
            return slice(limit)
        # One point per equal-population stratum. A prefix can exclude the
        # superior brain entirely, a fixed stride can alias the row length.
        rng = np.random.default_rng(2024)
        edges = np.arange(limit + 1, dtype=np.int64) * n // limit
        return torch.from_numpy(rng.integers(edges[:-1], edges[1:])).to(self.idx_flat.device)

    def blokset(self, blokrad_mm, device) -> BlokSet:
        key = None if blokrad_mm is None else round(blokrad_mm, 4)
        bs = self._blok_cache.get(key)
        if bs is None:
            bs = assign_bloks_points(self.coords_mm, self.bloktype, blokrad_mm, device=device)
            self._blok_cache[key] = bs
        return bs


_SAMPLE_DEFAULT_FRAC = 0.47  # AFNI 3dAllineate default: 47% of the in-mask voxels
# Floor on the match-point count (3dAllineate.c:4378, applied there to explicit
# -nmatch values too). A tight mask can put 47% at a few thousand points, which
# is a needlessly noisy cost surface -- and on GPU it is free to fix, since the
# refinement is launch-bound below ~300k points and a bigger sample costs the
# same wall time. Clamped to the domain size, so small volumes just use it all.
_SAMPLE_MIN_POINTS = 9999

# Cap on rotation samples per axis in the joint coarse grid. Seed count goes as
# n_rot^3, and the batched evaluation is launch-bound (so nearly free) up to
# ~20k seeds, then roughly linear: measured 3.4k -> 0.83s, 20k -> 0.99s,
# 91k -> 2.94s, 166k -> 4.68s. 19 samples/axis is ~185k seeds, the most that
# buys tickets at a defensible price; -hugerange is what reaches for it.
_MAX_COARSE_ROT_SAMPLES = 19
# The CPU pays for every seed (59k seeds x 35k points was 31 s of a 110 s EPI -> T1
# run), so it gets a coarser rotation lattice: 7 per axis is ~9k seeds, still two
# orders above AFNI's 2-per-axis grid plus ~50 random starts. An explicit
# -coarse_n_rot is honoured as given.
_CPU_MAX_COARSE_ROT_SAMPLES = 7
# CMA-ES population on the CPU. 19 is free on a GPU; on the CPU a generation costs
# lambda x trials evaluations. On an EPI -> T1 pair 8 took the run 131 -> 97 s with
# the benchmark judges unchanged (19 and 10 measured alongside).
_CPU_CMA_LAM = 8


def _batch_is_free(device: torch.device, interp: str = "linear") -> bool:
    """Whether scoring many candidates in one call costs about what one does.

    True on a GPU, where the refinement is launch-bound (B=1 and B=64 take the same
    wall time) -- the premise of the CMA-ES population, the coarse seed counts and
    the match-point floor. False on the CPU, where every candidate is paid for
    point by point: one candidate over 629k points is ~15 ms at any batch size.
    Also False when a non-linear kernel routes ``separable_resample`` onto the CPU
    (e.g. MPS), where inflating the batch dimension just multiplies CPU work.
    """
    if device.type == "cpu":
        return False
    if interp != "linear" and cpu_if_mps(device, "separable_resample").type == "cpu":
        return False
    return True


def _build_sample_set(
    base_opt: Tensor,
    weight_opt: Tensor | None,
    voxdims: tuple[float, float, float],
    n_match: float,
    bloktype: str,
    device: torch.device,
    n_source_vox: int | None = None,
) -> SampleSet | None:
    """Draw a fixed random subset of the weight domain for subsampled costs.

    The domain is ``weight > 0`` (the autoweight already drops the background and
    fades the FOV edge); without a weight it falls back to nonzero base voxels.
    ``n_match`` is interpreted like 3dAllineate's npt_match but unit-free:
    ``<= 0`` -> default 47% of the domain; ``<= 1.0`` -> that *fraction* of the
    domain (so 1.0 == all); ``> 1.0`` -> that many points (e.g. 150000). Every
    path is then floored at ``_SAMPLE_MIN_POINTS`` and clamped to the domain,
    as AFNI does. Returns None if the domain is too small to bother subsampling.

    On the CPU a fractional ``n_match`` is taken of AFNI's ``ntask``
    (3dAllineate.c:4371): ``sqrt(n_source_vox * n_dom)`` when the source has fewer
    voxels than the domain, since sampling a 3 mm EPI at the density of a 1 mm base
    grid adds points and no information (629k -> 289k on an EPI -> T1 base rung).
    The GPU keeps the full domain, where the extra points cost nothing.
    """
    _, ny, nx = base_opt.shape
    if weight_opt is not None:
        domain = (weight_opt.reshape(-1) > 0).nonzero(as_tuple=False).reshape(-1)
    else:
        domain = (base_opt.reshape(-1) != 0).nonzero(as_tuple=False).reshape(-1)
    n_dom = int(domain.numel())
    if n_dom < 2000:  # tiny / synthetic: not worth the point machinery
        return None

    n_task = n_dom
    if n_source_vox is not None and n_source_vox < n_dom and not _batch_is_free(device):
        n_task = int(math.sqrt(float(n_source_vox) * n_dom))
    if n_match <= 0.0:
        budget = int(_SAMPLE_DEFAULT_FRAC * n_task)
    elif n_match <= 1.0:
        budget = int(n_match * n_task)
    else:
        budget = int(n_match)
    budget = min(max(budget, _SAMPLE_MIN_POINTS), n_dom)
    if budget >= n_dom:
        idx_flat = domain
    else:
        # Deterministic subset, sorted by flat voxel index so consecutive points have
        # 3-D spatial locality in CPU cache and GPU texture cache across all costs.
        g = torch.Generator(device="cpu").manual_seed(12345)
        perm = torch.randperm(n_dom, generator=g)[:budget]
        idx_flat, _ = torch.sort(domain[perm.to(domain.device)])

    nxy = ny * nx
    z = torch.div(idx_flat, nxy, rounding_mode="floor")
    rem = idx_flat - z * nxy
    y = torch.div(rem, nx, rounding_mode="floor")
    x = rem - y * nx
    points_xyz = torch.stack([x, y, z], dim=1).to(dtype=torch.float32)
    dx, dy, dz = (float(v) for v in voxdims)
    coords_mm = points_xyz * torch.tensor([dx, dy, dz], device=points_xyz.device)
    weight_s = (
        weight_opt.reshape(-1)[idx_flat]
        if weight_opt is not None
        else torch.ones(idx_flat.numel(), device=device)
    )
    return SampleSet(
        idx_flat=idx_flat,
        points_xyz=points_xyz,
        coords_mm=coords_mm,
        weight_s=weight_s,
        bloktype=bloktype,
    )


def _voxdims_from_header(header: dict | None) -> tuple[float, float, float]:
    """Voxel sizes (dx, dy, dz) in mm from a load_image header (x fastest).

    Falls back to isotropic 1 mm when no affine is available.
    """
    if header is None or "affine" not in header:
        return (1.0, 1.0, 1.0)
    aff = np.asarray(header["affine"], dtype=np.float64)
    dx = float(np.linalg.norm(aff[:3, 0]))
    dy = float(np.linalg.norm(aff[:3, 1]))
    dz = float(np.linalg.norm(aff[:3, 2]))
    return (dx or 1.0, dy or 1.0, dz or 1.0)


def _overlap_penalty(ctx: CostContext, matrix: Tensor) -> Tensor:
    """AFNI lpc+/lpa+ overlap penalty, differentiable and >= 0.

    Warps the soft source-coverage map by ``matrix`` and measures the fraction
    of the base brain domain it covers, then applies AFNI's
    ``(max(0, 9.95 - 10*ov))**2`` shape (mri_genalign.c GA_scalar_costfun). The
    fraction depends on the warp through grid_sample, so the term is
    differentiable and the Adam/Powell refiner is actively pushed back toward
    overlap rather than only being re-ranked after the fact.

    ``matrix`` may be a single (4, 4) -- returning a scalar -- or (B, 4, 4),
    returning (B,). The batched form is the one that matters: CMA-ES asks for
    population x trials of them at once (187 for a rigid fit at -tbest 11), and
    one at a time this was costing more than the point-sampled cost it is added
    to. Candidates are chunked to the same memory budget the rest of the
    registration uses.

    The coverage is read at the base domain's own voxels rather than warped onto
    the whole grid: the sum ignores everything outside ``base_dom`` anyway, which
    on an EPI-to-anat pair is two thirds of the volume (measured 5.6x on MPS,
    3.2x on the CPU, same value to float32 summation order). Nearest-neighbour
    sampling would be cheaper still and is the wrong trade: this term exists to
    give the refiner a *gradient* back toward overlap, and a mask sampled
    nearest has none.
    """
    single = matrix.dim() == 2
    matrices = matrix[None] if single else matrix
    points, weights = ctx.overlap_points()
    b = matrices.shape[0]
    if points.numel() == 0:
        return torch.zeros(() if single else (b,), device=matrices.device)
    fused = (
        ctx.src_cov is not None
        and not (torch.is_grad_enabled() and (matrices.requires_grad or ctx.src_cov.requires_grad))
        and not torch.compiler.is_compiling()
    )
    cov_sum = None
    if fused and ctx.src_cov.device.type == "mps" and ctx.src_cov.dtype == torch.float32:
        from ..metal_kernels import weighted_sums_metal

        cov_sum = weighted_sums_metal(ctx.src_cov, matrices, points, weights)
    elif fused and ctx.src_cov.device.type == "cpu":
        from .numba_kernels import affine_overlap_sum_cpu

        ov_cpu = ctx._ov_points_cpu
        if ov_cpu is None:
            ov_cpu = (
                np.ascontiguousarray(points.detach().to(ctx.src_cov.dtype).numpy()),
                np.ascontiguousarray(weights.detach().to(ctx.src_cov.dtype).numpy()),
            )
            ctx._ov_points_cpu = ov_cpu
        cov_sum = affine_overlap_sum_cpu(ctx.src_cov, matrices, ov_cpu[0], ov_cpu[1])
    if cov_sum is not None:
        ov = cov_sum / max(ctx.ov_denom, 1e-6)
        ovv = torch.clamp(9.95 - 10.0 * ov, min=0.0)
        pen = ovv * ovv
        return pen[0] if single else pen
    chunk = max(
        1,
        compute_registration_candidate_batch_size(
            points.shape[0],
            b,
            matrices.device,
            # The coverage mask is always read linearly, whatever -interp asks
            # for the image: it is binary, and the linear ramp at its boundary is
            # the term's gradient.
            bytes_per_point=batched_sample_bytes_per_point("linear"),
        ),
    )
    parts = []
    for start in range(0, b, chunk):
        covered = sample_affine_at_points_batched(
            ctx.src_cov,
            matrices[start : start + chunk],
            points,
            zero_outside=True,
            interp="linear",
        )
        parts.append((covered * weights).sum(-1))
    ov = torch.cat(parts) / max(ctx.ov_denom, 1e-6)
    ovv = torch.clamp(9.95 - 10.0 * ov, min=0.0)
    pen = ovv * ovv
    return pen[0] if single else pen


def _compute_cost(
    base: Tensor,
    warped: Tensor,
    weight: Tensor | None,
    ctx: CostContext,
    voxdims: tuple[float, float, float] = (1.0, 1.0, 1.0),
    matrix: Tensor | None = None,
    blokrad_mm: float | None = None,
) -> Tensor:
    """Compute alignment cost for one warped volume (higher == better).

    ``matrix`` (base->source voxel map) is only needed when the overlap penalty
    is active; ``blokrad_mm`` overrides the blok radius for the current blur
    pyramid stage.
    """
    name = ctx.name
    if name in ("ls", "pearclp"):
        cost = clipped_pearson_correlation(
            base.reshape(-1),
            warped.reshape(-1),
            weight.reshape(-1) if weight is not None else None,
        )
    elif name == "lps":
        cost = lpa_correlation(base, warped, weight, sigma=ctx.sigma, kernel_type=ctx.kernel)
    elif name == "lpsc":
        cost = lpc_correlation(base, warped, weight, sigma=ctx.sigma, kernel_type=ctx.kernel)
    elif name in _BLOK_COSTS:
        bs = ctx.blokset(base.shape, voxdims, base.device, blokrad_mm=blokrad_mm)
        fn = lpa_cost if name == "lpa" else lpc_cost
        cost = fn(base, warped, weight, bs, ppow=ctx.ppow)
    elif name in _HIST_COSTS:
        kw = dict(weight=weight, base_clip=ctx.base_clip, source_clip=ctx.source_clip)
        if name == "mi":
            cost = cost_hist.mi_cost(base, warped, **kw)
        elif name == "nmi":
            cost = cost_hist.nmi_cost(base, warped, **kw)
        elif name == "je":
            cost = cost_hist.je_cost(base, warped, **kw)
        elif name == "hel":
            cost = cost_hist.hel_cost(base, warped, **kw)
        else:
            mode = {"cru": "u", "cra": "a", "crm": "m"}[name]
            cost = cost_hist.cr_cost(base, warped, mode=mode, **kw)
    else:
        raise ValueError(f"Unknown cost function: {name}")

    if ctx.micho is not None:
        # Flattened: _micho_terms reads a 2-D input as a batch of candidates, and a
        # volume is 3-D (lpc+ZZ died indexing a 63x74x62 volume as 63 candidates).
        cost = cost + _micho_terms(ctx, base.reshape(-1), warped.reshape(-1), weight)

    # Overlap penalty (subtracted because we maximise; AFNI adds it to a cost it
    # minimises). Only when -ov is set and a transform is available.
    if ctx.ov_weight > 0.0 and ctx.src_cov is not None and matrix is not None:
        cost = cost - ctx.ov_weight * _overlap_penalty(ctx, matrix)
    return cost


def _batched_cost(
    base: Tensor,
    warped_batch: Tensor,
    weight: Tensor | None,
    ctx: CostContext,
    voxdims: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tensor:
    """Compute cost for B warped images against a single base -> (B,)."""
    B = warped_batch.shape[0]

    if ctx.name in ("ls", "pearclp"):
        base_flat = base.reshape(-1)
        w_flat = weight.reshape(-1) if weight is not None else None
        base_clip = _auto_clip(base_flat, w_flat)
        bc = base_flat.clamp(base_clip[0], base_clip[1])

        warped_flat = warped_batch.reshape(B, -1)
        # Each candidate clips by its own range, as _compute_cost does for one.
        # One shared clip from candidate 0 -- the corner of the shift grid, mostly
        # off the weighted region -- collapsed to a constant and clamped the
        # whole batch flat: every coarse ls candidate scored 0 and argmax took
        # the first (failed test_allineate_init on torch 2.15).
        d = warped_flat[:, w_flat > 0] if w_flat is not None else warped_flat
        n = d.shape[1]
        if n == 0:
            return torch.zeros(B, device=base.device)
        if n < 10:
            lo, hi = d.amin(dim=1), d.amax(dim=1)
        else:
            lo = d.kthvalue(max(0, int(0.01 * n)) + 1, dim=1).values
            hi = d.kthvalue(min(n - 1, int(0.99 * n)) + 1, dim=1).values
        sc = torch.minimum(torch.maximum(warped_flat, lo[:, None]), hi[:, None])

        if w_flat is not None:
            w = w_flat[None, :]
            wsum = w.sum()
            bm = (w * bc[None, :]).sum(dim=1) / wsum
            sm = (w * sc).sum(dim=1) / wsum
            bd = bc[None, :] - bm[:, None]
            sd = sc - sm[:, None]
            bb = (w * bd * bd).sum(dim=1)
            ss = (w * sd * sd).sum(dim=1)
            bs = (w * bd * sd).sum(dim=1)
        else:
            N = base_flat.numel()
            bm = bc.sum() / N
            sm = sc.sum(dim=1) / N
            bd = bc[None, :] - bm
            sd = sc - sm[:, None]
            bb = (bd * bd).sum(dim=1)
            ss = (sd * sd).sum(dim=1)
            bs = (bd * sd).sum(dim=1)

        denom = (bb * ss).sqrt().clamp(min=1e-10)
        return bs / denom

    if ctx.name in _BLOK_COSTS:
        bs = ctx.blokset(base.shape, voxdims, base.device)
        fn = lpa_cost_batched if ctx.name == "lpa" else lpc_cost_batched
        return fn(base, warped_batch, weight, bs, ctx.ppow)

    # Histogram / lps costs: evaluate per candidate (coarse grids are small).
    costs = torch.zeros(B, device=base.device)
    for i in range(B):
        costs[i] = _compute_cost(base, warped_batch[i], weight, ctx, voxdims)
    return costs


# ---------------------------------------------------------------------------
# Multi-resolution utilities
# ---------------------------------------------------------------------------


def _downsample_3d(vol: Tensor, factor: int) -> Tensor:
    """Downsample a 3D volume by an integer factor using avg pooling."""
    if factor <= 1:
        return vol
    v = vol[None, None]
    v = F.avg_pool3d(v, kernel_size=factor, stride=factor)
    return v[0, 0]


def _smooth_to_resolution(vol: Tensor, factor: int) -> Tensor:
    """Apply Gaussian blur matching the target resolution."""
    if factor <= 1:
        return vol
    sigma = factor * 0.5
    return _separable_smooth_3d(vol, sigma)


# ---------------------------------------------------------------------------
# Auto-crop: remove zero margins for faster optimization
# ---------------------------------------------------------------------------


def _compute_nonzero_bbox(
    vol: Tensor, pad: int = 8
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Compute tight bounding box of nonzero voxels, with padding.

    Uses generous padding (default 8 voxels, at least 5% of each axis)
    to avoid clipping brain edges during optimization.

    Returns:
        (start, end): each is (z, y, x) indices for slicing [start:end].
    """
    nz, ny, nx = vol.shape
    nonzero = vol != 0

    # Project along each axis pair to find bounds per axis
    z_any = nonzero.any(dim=2).any(dim=1)  # (nz,)
    y_any = nonzero.any(dim=2).any(dim=0)  # (ny,)
    x_any = nonzero.any(dim=1).any(dim=0)  # (nx,)

    z_idx = torch.where(z_any)[0]
    y_idx = torch.where(y_any)[0]
    x_idx = torch.where(x_any)[0]

    if len(z_idx) == 0 or len(y_idx) == 0 or len(x_idx) == 0:
        return (0, 0, 0), (nz, ny, nx)

    # Per-axis padding: at least `pad` voxels, at least 5% of dimension
    pz = max(pad, int(math.ceil(nz * 0.05)))
    py = max(pad, int(math.ceil(ny * 0.05)))
    px = max(pad, int(math.ceil(nx * 0.05)))

    z0 = max(0, int(z_idx[0].item()) - pz)
    z1 = min(nz, int(z_idx[-1].item()) + 1 + pz)
    y0 = max(0, int(y_idx[0].item()) - py)
    y1 = min(ny, int(y_idx[-1].item()) + 1 + py)
    x0 = max(0, int(x_idx[0].item()) - px)
    x1 = min(nx, int(x_idx[-1].item()) + 1 + px)

    return (z0, y0, x0), (z1, y1, x1)


def _crop_volumes(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None,
    pad: int = 8,
) -> tuple[Tensor, Tensor, Tensor | None, tuple[int, int, int]]:
    """Crop base/source/weight to the nonzero bounding box of base.

    The crop is only used during optimization — the final output is always
    produced on the full original base grid. The crop offset is returned
    so the optimized matrix can be adjusted back to full-grid coordinates.

    Uses generous padding (default 8 voxels + 5% per axis) to avoid
    clipping brain edges.

    Args:
        base: (nz, ny, nx) base image.
        source: (nz, ny, nx) source on base grid.
        weight: optional (nz, ny, nx) weight image.
        pad: minimum padding voxels around the bounding box.

    Returns:
        (base_crop, source_crop, weight_crop, offset):
            offset is (x_off, y_off, z_off) in voxels — add to translations
            to convert from cropped to full-grid space.
    """
    (z0, y0, x0), (z1, y1, x1) = _compute_nonzero_bbox(base, pad=pad)

    base_crop = base[z0:z1, y0:y1, x0:x1].contiguous()
    source_crop = source[z0:z1, y0:y1, x0:x1].contiguous()
    weight_crop = weight[z0:z1, y0:y1, x0:x1].contiguous() if weight is not None else None

    # Offset: params are [dx, dy, dz] = [x, y, z] shifts
    # In cropped space, coordinate i maps to full-space coordinate i + offset
    # So to transform: full_coord = crop_coord + offset
    # The matrix maps base voxels → source voxels:
    #   source_voxel = M @ base_voxel
    # In cropped space: base_crop_voxel = base_full_voxel - offset
    # So: source_full_voxel = M @ (base_crop_voxel + offset)
    # Translation in cropped space = M_trans - (M_3x3 - I) @ offset
    # But for optimization, we work in cropped space and adjust after.
    offset = (x0, y0, z0)

    return base_crop, source_crop, weight_crop, offset


# ---------------------------------------------------------------------------
# Source validity mask
# ---------------------------------------------------------------------------


def _compute_source_validity_mask(
    source_shape: tuple[int, int, int],
    base_shape: tuple[int, int, int],
    grid_matrix: Tensor,
) -> Tensor:
    """Compute which base-grid voxels fall inside the source volume.

    When source and base have different FOVs, some base voxels map to
    locations outside the source volume. This mask identifies valid voxels.

    Args:
        source_shape: (nz, ny, nx) of native source.
        base_shape: (nz, ny, nx) of base grid.
        grid_matrix: (4, 4) mapping base voxels → source voxels.

    Returns:
        (nz, ny, nx) bool tensor on same device as grid_matrix.
    """
    device = grid_matrix.device
    dtype = grid_matrix.dtype
    onz, ony, onx = base_shape
    snz, sny, snx = source_shape

    kk, jj, ii = torch.meshgrid(
        torch.arange(onz, dtype=dtype, device=device),
        torch.arange(ony, dtype=dtype, device=device),
        torch.arange(onx, dtype=dtype, device=device),
        indexing="ij",
    )
    N = onz * ony * onx
    coords = torch.stack(
        [ii.reshape(-1), jj.reshape(-1), kk.reshape(-1), torch.ones(N, device=device, dtype=dtype)],
        dim=0,
    )
    src_coords = grid_matrix @ coords  # (4, N)

    src_x = src_coords[0]
    src_y = src_coords[1]
    src_z = src_coords[2]

    valid = (
        (src_x >= -0.5)
        & (src_x <= snx - 0.5)
        & (src_y >= -0.5)
        & (src_y <= sny - 0.5)
        & (src_z >= -0.5)
        & (src_z <= snz - 0.5)
    )

    return valid.reshape(onz, ony, onx)


# ---------------------------------------------------------------------------
# Parameter bounds and normalization (AFNI-style)
# ---------------------------------------------------------------------------


def _compute_param_bounds(
    base_shape: tuple[int, int, int],
    cmass_shift: np.ndarray | None = None,
    range_scale: float = 1.0,
    rot_range: float = 30.0,
    shift_frac: float = 0.321,
) -> np.ndarray:
    """Compute AFNI-style parameter bounds.

    All units match our internal convention (voxels for translations,
    degrees for rotations, ratios for scales/shears). ``range_scale`` shrinks
    the translation/rotation/scale ranges (-smallrange -> 0.5, etc.).

    Returns:
        (12, 2) array of [min, max] per parameter.
    """
    nz, ny, nx = base_shape
    if cmass_shift is None:
        cmass_shift = np.zeros(3)

    bounds = np.zeros((12, 2))
    rs = range_scale

    # Translation range: ±32% of FOV (* range_scale), centered at cmass.
    sf = shift_frac * rs
    tx, ty, tz = sf * (nx - 1), sf * (ny - 1), sf * (nz - 1)
    bounds[0] = [cmass_shift[0] - tx, cmass_shift[0] + tx]
    bounds[1] = [cmass_shift[1] - ty, cmass_shift[1] + ty]
    bounds[2] = [cmass_shift[2] - tz, cmass_shift[2] + tz]

    bounds[3:6] = [-rot_range * rs, rot_range * rs]  # rotations (degrees)
    sc = 0.20 * rs  # scale half-range (±20%)
    bounds[6:9] = [1.0 - sc, 1.0 + sc]
    bounds[9:12] = [-0.1111 * rs, 0.1111 * rs]  # shears

    return bounds


def _shift_search_shape(
    base_shape: tuple[int, ...],
    base_affine: np.ndarray,
    source_shape: tuple[int, ...],
    source_affine: np.ndarray,
    frac: float = 0.5,
) -> tuple[int, int, int]:
    """Grid (z, y, x) whose size sets the translation range: the base's, except along an
    axis where the base is thinner than ``frac`` of the source, which gives its own size.

    A third of a 46 mm slab is 15 mm, while a slab and a whole brain can sit further apart
    than that in their headers: one pair of sessions needed 20 mm, stopped at 15 and
    ended 9 mm off."""
    ab = np.asarray(base_affine, float)[:3, :3]
    a_s = np.asarray(source_affine, float)[:3, :3]
    vox = np.linalg.norm(ab, axis=0)
    along = np.abs((ab / vox).T @ a_s) @ np.asarray(source_shape[::-1][:3], float)  # mm
    size = [
        n if n * v >= frac * mm else int(round(mm / v))
        for n, v, mm in zip(base_shape[::-1][:3], vox, along, strict=True)
    ]
    return size[2], size[1], size[0]


def _get_free_mask(dof: str) -> np.ndarray:
    """Return boolean mask of which parameters are free."""
    free = np.ones(12, dtype=bool)
    if dof == "rigid":
        free[6:12] = False
    elif dof == "epi":
        free[6] = False  # sx
        free[8] = False  # sz
        free[11] = False  # shzy
    elif dof == "scale":
        free[9:12] = False  # AFNI -warp shift_rotate_scale: no shears
    elif dof != "affine":
        raise ValueError(f"unknown dof {dof!r}")
    return free


def _identity_physical() -> np.ndarray:
    """Return identity parameter values: (0,0,0, 0,0,0, 1,1,1, 0,0,0)."""
    p = np.zeros(12)
    p[6:9] = 1.0
    return p


def _normalize(params: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Physical → [0,1] normalized space."""
    span = bounds[:, 1] - bounds[:, 0]
    span[span < 1e-10] = 1.0
    return (params - bounds[:, 0]) / span


def _denormalize(x_norm: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """[0,1] normalized → physical space."""
    return bounds[:, 0] + (bounds[:, 1] - bounds[:, 0]) * x_norm


# Torch versions for Adam (stay on GPU, differentiable)
def _bounds_to_torch(bounds: np.ndarray, device: torch.device) -> tuple[Tensor, Tensor]:
    """Convert bounds to torch tensors: (bmin, span)."""
    bmin = torch.tensor(bounds[:, 0], dtype=torch.float32, device=device)
    bmax = torch.tensor(bounds[:, 1], dtype=torch.float32, device=device)
    span = bmax - bmin
    span[span < 1e-10] = 1.0
    return bmin, span


def _normalize_t(params: Tensor, bmin: Tensor, span: Tensor) -> Tensor:
    """Physical → [0,1] (differentiable)."""
    return (params - bmin) / span


def _denormalize_t(x_norm: Tensor, bmin: Tensor, span: Tensor) -> Tensor:
    """[0,1] → physical (differentiable)."""
    return bmin + span * x_norm


# ---------------------------------------------------------------------------
# Stage 1: Center-of-mass initialization
# ---------------------------------------------------------------------------


def _center_of_mass(vol: Tensor, weight: Tensor | None = None) -> Tensor:
    """Compute weighted center of mass in voxel coordinates.

    Summed by numpy in float64: torch's sum splits by thread count, which moved this
    start ~1e-5 voxel between 2 and 3 threads and changed the fitted matrix (issue #3).
    """
    nz, ny, nx = vol.shape
    w_t = weight * vol.abs() if weight is not None else vol.abs()
    w = w_t.detach().cpu().numpy().astype(np.float64)
    wsum = float(w.sum())
    if wsum < 1e-10:
        c = [nx / 2.0, ny / 2.0, nz / 2.0]
    else:
        c = [
            float(w.sum(axis=(0, 1)) @ np.arange(nx)) / wsum,
            float(w.sum(axis=(0, 2)) @ np.arange(ny)) / wsum,
            float(w.sum(axis=(1, 2)) @ np.arange(nz)) / wsum,
        ]
    return torch.tensor(c, device=vol.device, dtype=vol.dtype)


def _cmass_partial_normals(
    base: Tensor,
    source_shape: tuple[int, ...],
    base_affine: np.ndarray,
    source_affine: np.ndarray,
    frac: float,
) -> list[np.ndarray]:
    """World (mm) unit directions of the source axes that cover only part of the base.

    A source voxel axis is partial when its own length, n * voxel size, is shorter than
    ``frac`` of the base's nonzero extent measured along that same direction. Its
    direction comes from the header, so a tilted or double-oblique slab is measured
    across its own thickness (its bounding box is far taller) and the cmass shift is
    dropped along the slab normal only, keeping the in-plane part."""
    ab = np.asarray(base_affine, float)[:3, :3]
    a_s = np.asarray(source_affine, float)[:3, :3]
    nz = (base != 0).nonzero()  # (z, y, x) indices
    if nz.shape[0] == 0:
        return []
    step = max(1, nz.shape[0] // 200_000)
    pts = nz[::step].cpu().flip(-1).double().numpy() @ ab.T  # mm; CPU first: MPS has no float64
    nsrc = list(source_shape)[::-1][:3]  # source tensors are (z, y, x)
    normals = []
    for i in range(3):
        vox = float(np.linalg.norm(a_s[:, i]))
        u = a_s[:, i] / vox
        span = float(np.ptp(pts @ u)) + float(np.abs(ab.T @ u).max())
        if nsrc[i] * vox < frac * span:
            normals.append(u)
    return normals


def _partial_slab_cmass_shift(
    base: Tensor,
    source: Tensor,
    base_affine: np.ndarray,
    source_affine: np.ndarray,
    normals: list[np.ndarray],
) -> tuple[np.ndarray, list[float]]:
    """Center-of-mass shift (base voxels) for a partial-FOV source slab.

    A partial slab cannot be centred against the whole-brain base centroid along *any*
    axis: an occipital coronal slab sits ~45 mm inferior to the whole brain's I-S centroid,
    so dropping only the slab normal still drags the slab far away along the in-plane axes.
    Conversely, a separate-session slab whose header starts outside the brain along the
    slab normal has near-zero overlap and cannot climb into the brain without a nudge.

    For each orthonormal partial direction ``q``:
      1. If the source FOV already overlaps at least half its own thickness with the base
         brain along ``q``, keep the header placement (shift 0 along ``q``).
      2. Otherwise (the header missed the brain along ``q``), shift along ``q`` by the
         minimum distance that brings the source FOV inside the base brain boundary.
      3. Restrict the base centroid to voxels inside the slab's resulting band along every
         partial direction, and take the in-plane centroid shift against *that* slice of
         the base rather than the whole brain.

    Returns ``(shift_base_vox, clamp_shifts_mm)``.
    """
    ab_full = np.asarray(base_affine, dtype=np.float64)
    as_full = np.asarray(source_affine, dtype=np.float64)
    ab = ab_full[:3, :3]
    a_s = as_full[:3, :3]

    basis: list[np.ndarray] = []
    for n in normals:
        v = np.asarray(n, dtype=np.float64) - sum(
            (np.asarray(n, dtype=np.float64) @ q) * q for q in basis
        )
        nv = float(np.linalg.norm(v))
        if nv > 1e-6:
            basis.append(v / nv)

    nz_b = (base != 0).nonzero(as_tuple=False)
    if nz_b.shape[0] == 0 or not basis:
        return np.zeros(3, dtype=np.float64), []

    step = max(1, nz_b.shape[0] // 200_000)
    nz_sub = nz_b[::step]
    w_b = base[nz_sub[:, 0], nz_sub[:, 1], nz_sub[:, 2]].abs().cpu().double().numpy()
    pts_b = nz_sub.cpu().flip(-1).double().numpy() @ ab.T + ab_full[:3, 3]

    # Source FOV corners in world mm (source tensors are (z, y, x))
    sz, sy, sx = source.shape[-3:]
    corners_ijk = np.array(
        [
            [x, y, z]
            for x in (0.0, float(sx - 1))
            for y in (0.0, float(sy - 1))
            for z in (0.0, float(sz - 1))
        ],
        dtype=np.float64,
    )
    corners_w = corners_ijk @ a_s.T + as_full[:3, 3]

    clamp_shifts: list[float] = []
    in_band = np.ones(pts_b.shape[0], dtype=bool)
    for q in basis:
        pb = pts_b @ q
        b_lo, b_hi = float(np.percentile(pb, 1.0)), float(np.percentile(pb, 99.0))
        ps = corners_w @ q
        s_lo, s_hi = float(ps.min()), float(ps.max())
        s_len = max(s_hi - s_lo, 1e-6)
        ov = max(0.0, min(s_hi, b_hi) - max(s_lo, b_lo))
        if ov < 0.5 * s_len:
            if s_lo < b_lo:
                # Pull source inward from past the low edge (base->source sign: s_lo - b_lo < 0)
                sh_q = s_lo - b_lo
                if s_hi - sh_q > b_hi:
                    sh_q = 0.5 * ((s_lo + s_hi) - (b_lo + b_hi))
            else:
                sh_q = s_hi - b_hi
                if s_lo - sh_q < b_lo:
                    sh_q = 0.5 * ((s_lo + s_hi) - (b_lo + b_hi))
        else:
            sh_q = 0.0
        clamp_shifts.append(sh_q)
        band_lo = s_lo - sh_q
        band_hi = s_hi - sh_q
        in_band &= (pb >= band_lo) & (pb <= band_hi)

    c_src_ijk = _center_of_mass(source).cpu().double().numpy()
    c_src_w = a_s @ c_src_ijk + as_full[:3, 3]

    if int(in_band.sum()) >= 100 and float(w_b[in_band].sum()) > 1e-10:
        w_sel = w_b[in_band]
        c_base_w = (pts_b[in_band] * w_sel[:, None]).sum(axis=0) / w_sel.sum()
    else:
        c_base_w = (pts_b * w_b[:, None]).sum(axis=0) / max(float(w_b.sum()), 1e-10)

    diff_mm = c_src_w - c_base_w
    for q in basis:
        diff_mm = diff_mm - (diff_mm @ q) * q
    for q, sh_q in zip(basis, clamp_shifts, strict=True):
        diff_mm = diff_mm + sh_q * q
    return np.linalg.solve(ab, diff_mm), clamp_shifts


def _drop_along(shift_vox: np.ndarray, base_affine: np.ndarray, normals: list) -> np.ndarray:
    """Remove the components of a base-voxel shift along world directions ``normals``."""
    ab = np.asarray(base_affine, float)[:3, :3]
    mm = ab @ shift_vox
    basis: list[np.ndarray] = []
    for n in normals:  # orthonormalise: two partial axes span a plane
        v = n - sum((n @ q) * q for q in basis)
        if np.linalg.norm(v) > 1e-6:
            basis.append(v / np.linalg.norm(v))
    for q in basis:
        mm = mm - (mm @ q) * q
    return np.linalg.solve(ab, mm)


def _cmass_translation(base: Tensor, source: Tensor, grid_matrix: Tensor | None = None) -> Tensor:
    """Translation (base-grid voxels) mapping the source centroid onto the base.

    Each centroid is the value-weighted centre of mass of its OWN volume on its
    OWN grid (AFNI's mri_get_cmass_3D). Crucially the source centroid must come
    from the *native* source, not from the source resampled onto the base grid:
    that resample clips the source to the base FOV, so anything the base doesn't
    cover (e.g. the top of the brain under a short EPI) is dropped from the source
    centroid too and the shift comes up short ("not moved far enough").

    ``grid_matrix`` (base→source voxels) maps the native-source centroid back
    into base-grid voxels before differencing; pass None when the two already
    share a grid.
    """
    c_base = _center_of_mass(base)
    c_src = _center_of_mass(source)
    if grid_matrix is not None:
        c_h = torch.cat([c_src, c_src.new_ones(1)])
        c_src = (plinalg.inv(grid_matrix) @ c_h)[:3]
    return c_src - c_base


# ---------------------------------------------------------------------------
# Stage 2: GPU-parallel coarse search
# ---------------------------------------------------------------------------


@torch.no_grad()
def _rank_coarse_poses(
    costs: Tensor,
    matrices: Tensor,
    nkeep: int,
    joint: Callable[[Tensor], Tensor] | None,
    *,
    preserve_correlation: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return original seed indices and the winning score on the deciding objective."""
    if joint is None:
        values, top = costs.topk(nkeep)
        return top, values[0]
    # The cheap sweep sees only blurred correlation. A strong outline can
    # occupy every polish slot despite poor tissue overlap. Score a shortlist
    # with the actual joint objective before spending any optimizer steps.
    pool = costs.topk(min(costs.numel(), 12 * nkeep)).indices
    values, local = joint(matrices[pool]).topk(nkeep)
    # On a second start, hedge against the joint score discarding a good
    # inverse basin. Fill the remaining slots in correlation order, without
    # duplicating poses or increasing the polish budget.
    if preserve_correlation and nkeep >= 2:
        leaders = local[: nkeep - nkeep // 2]
        order = torch.arange(pool.numel(), device=pool.device)
        order[leaders] = pool.numel()
        local = torch.cat((leaders, order.topk(nkeep // 2, largest=False).indices))
    return pool[local], values[0]


def _coarse_search_joint(
    base_opt: Tensor,
    source_opt: Tensor,
    sample: SampleSet,
    ctx: CostContext,
    config: AffineAlignConfig,
    bounds: np.ndarray,
    device: torch.device,
    verb: int = 1,
) -> list[np.ndarray]:
    """Joint rigid coarse search, point-subsampled (AFNI ransetup-style).

    Instead of the split translation→rotation sweep (which seeds the refiner far
    from the basin when both are needed, because the best translation at zero
    rotation is not the best translation at the true rotation), this:

      1. builds a *joint* seed set over (translation, rotation) — a coarse grid
         plus a few random points — so every seed is a real (T, R) pair;
      2. scores them all on a small subset of the match points (batched, on a
         mild blur for a wide basin) — full-resolution points, not a distorted
         2x-downsample, so the ranking signal is real;
      3. for auto, reranks a shortlist with the combined cost and overlap,
         then polishes the best NKEEP with a short subsampled joint Adam;
      4. dedups by parameter distance and returns the best ``tbest``.

    All evaluation is point-wise (O(M)), so the joint search is cheaper than the
    old split+downsample one despite covering more of the space jointly.
    """
    free_mask = _get_free_mask(config.dof)
    ctx = _blurred_ctx(ctx)  # the whole pass is blurred; see _blurred_ctx
    is_lpc = ctx.name == "lpc"
    voxdims = ctx.base_voxdims
    vmean = sum(voxdims) / 3.0
    sigma = 2.0  # mild blur: wide capture basin for the seed polish

    # Coarse match points: a small subset of the refinement sample (AFNI scores
    # the coarse pass on far fewer points than the fine pass).
    take = sample.coarse_indices(config.cost)
    pts_xyz = sample.points_xyz[take]
    coords_mm = sample.coords_mm[take]
    weight_c = sample.weight_s[take]
    idx_c = sample.idx_flat[take]
    n_coarse = idx_c.numel()

    blokrad_c = math.sqrt(ctx.blokrad_mm**2 + (sigma * vmean) ** 2) if ctx.blokrad_mm else None
    base_blur = _separable_smooth_3d(base_opt, sigma)
    source_blur = _separable_smooth_3d(source_opt, sigma)
    base_pts = base_blur.reshape(-1)[idx_c]
    blokset_c = assign_bloks_points(coords_mm, ctx.bloktype, blokrad_c, device=device)
    base_pts, blokset_c = _lpc_edge_adjust(ctx, pts_xyz, base_pts, blokset_c)

    # The coarse pass always interpolates linearly, whatever -interp asks for.
    # It ranks seeds on a 2-voxel-blurred volume at 40k subsampled points, where
    # a higher-order kernel is below the noise of the blur -- but it is not free:
    # the separable sampler costs ~2x the bytes per point of grid_sample and is
    # far slower per evaluation. -interp still governs the fine refinement, which
    # is where kernel choice actually moves the answer.
    ctx_c = replace(ctx, interp="linear") if ctx.interp != "linear" else ctx

    # --- joint seed set: grid over (n_t translations x n_r rotations per axis) ---
    def _axis(lo, hi, n):
        return torch.linspace(float(lo), float(hi), n, device=device)

    # Rotation density follows -coarse_step across the (already -coarse_range
    # wide) bounds; -coarse_n_rot overrides it outright. Seeds are cheap: the
    # batched evaluation is launch-bound, so 3.4k -> 20k seeds costs ~0.2s.
    # What is NOT cheap is being wrong about the *range* — seeds packed more
    # densely into a box that excludes the answer never find it.
    n_t = config.coarse_n_trans
    if config.coarse_n_rot is not None:
        n_r = config.coarse_n_rot
    else:
        span = float(bounds[3, 1] - bounds[3, 0])
        cap = (
            _MAX_COARSE_ROT_SAMPLES
            if _batch_is_free(device, ctx_c.interp)
            else _CPU_MAX_COARSE_ROT_SAMPLES
        )
        n_r = int(min(cap, max(3, round(span / max(config.coarse_step, 0.5)) + 1)))
    tax = [_axis(bounds[a, 0], bounds[a, 1], n_t) for a in range(3)]
    rax = [_axis(bounds[3 + a, 0], bounds[3 + a, 1], n_r) for a in range(3)]
    tg = torch.meshgrid(*tax, indexing="ij")
    rg = torch.meshgrid(*rax, indexing="ij")
    trans = torch.stack([g.reshape(-1) for g in tg], dim=1)  # (n_t^3, 3)
    rots = torch.stack([g.reshape(-1) for g in rg], dim=1)  # (n_r^3, 3)
    nt3, nr3 = trans.shape[0], rots.shape[0]
    seeds = _base_params(nt3 * nr3, trans.repeat_interleave(nr3, 0), device)
    seeds[:, 3:6] = rots.repeat(nt3, 1)

    # plus a handful of random joint seeds (deterministic) for robustness
    n_rand = config.coarse_n_random
    if n_rand > 0:
        g = torch.Generator(device="cpu").manual_seed(2024)
        rnd = _base_params(n_rand, torch.zeros(n_rand, 3, device=device), device)
        for a in range(6):
            lo, hi = float(bounds[a, 0]), float(bounds[a, 1])
            rnd[:, a] = torch.rand(n_rand, generator=g).to(device) * (hi - lo) + lo
        seeds = torch.cat([seeds, rnd], dim=0)

    # --- batched subsampled evaluation of every seed ---
    matrices = _p2m_fns()[1](seeds)
    B = matrices.shape[0]
    pearson_c = prepare_local_pearson_batched(base_pts, weight_c, blokset_c)
    if ctx_c.interp == "linear" and fused_blok_kernels(source_blur) is not None:
        with torch.no_grad():
            val = affine_local_pearson_fused(
                pearson_c, source_blur, matrices, sorted_blok_points(pearson_c, pts_xyz), ctx.ppow
            )
        costs = (-val) if is_lpc else val.abs()
    else:
        chunk = compute_registration_candidate_batch_size(
            n_coarse,
            B,
            device,
            bytes_per_point=batched_sample_bytes_per_point(ctx_c.interp),
        )
        costs_list = []
        for s in range(0, B, chunk):
            with torch.no_grad():
                wb = sample_affine_at_points_batched(
                    source_blur,
                    matrices[s : s + chunk],
                    pts_xyz,
                    zero_outside=True,
                    interp=ctx_c.interp,
                    fused_cpu=not _batch_is_free(source_blur.device),
                )
                val = local_pearson_value_batched_prepared(pearson_c, wb, ctx.ppow)
            costs_list.append((-val) if is_lpc else val.abs())
        costs = torch.cat(costs_list)

    # --- polish a few of the best seeds with a short joint subsampled Adam ---
    # The batched eval above already ranks 3000+ seeds, so we only polish a
    # handful past the `tbest` we keep (a couple spares for the dedup) with few
    # iters — and we polish them all in one batched Adam, which keeps the GPU
    # busy (launch-bound otherwise). The fine refinement does the heavy lifting.
    nkeep = min(B, config.tbest + 2)
    coarse_cost = _batched_sampled_cost(source_blur, pts_xyz, base_pts, weight_c, blokset_c, ctx_c)
    # Many placements of a small slab have complete coverage. Preserve
    # correlation leaders there and let overlap guide the continuous polish.
    rerank = config.cost.lower().startswith("auto") and not ctx.small_source
    top, best_score = _rank_coarse_poses(
        costs,
        matrices,
        nkeep,
        coarse_cost if rerank else None,
        preserve_correlation=config.cost == "auto-lpc"
        and config.force_start == "headers"
        and config.dof == "rigid",
    )
    selected = seeds[top].cpu().numpy()
    movie = _movie.get()
    if movie is not None:
        # The sweep itself is one batched evaluation -- there is no sequence of states
        # to film -- so the movie shows what it elected out of B seeds, then films the
        # polish that follows.
        movie.stage("coarse")
        movie.capture(
            seeds[top[0]], f"best of {B} seeds  cost {float(best_score):.6f}", pinned=True
        )
        movie.stage("coarse polish")
    # Rigid polish, as AFNI's coarse pass (6 parameters, scale frozen): on a blurred
    # cross-contrast cost, freeing scale lets a seed shrink the source into whatever
    # spurious optimum the blur made -- the EPI->T1 lpc fits all ran to the 0.8 bound.
    out_phys, out_costs = _refine_adam_batched(
        list(selected),
        replace(config, dof="rigid"),
        bounds,
        device,
        coarse_cost,
        verb=0,
        n_iters=40,
        lr=config.adam_lr_2x,
        desc="seeds",
        compile_fwd=config.compile,
    )
    polished = [(float(out_costs[t]), out_phys[t]) for t in range(len(top))]
    polished.sort(key=lambda x: -x[0])

    # --- dedup by parameter distance, keep tbest distinct ---
    trials = [polished[0]]
    for c, p in polished[1:]:
        nj = _normalize(p, bounds)
        if all(
            np.max(np.abs(nj[free_mask] - _normalize(pk, bounds)[free_mask])) >= 0.05
            for _, pk in trials
        ):
            trials.append((c, p))
        if len(trials) >= config.tbest:
            break

    # The start itself is NOT added here: it joins at the sharp stage (see
    # _refine_progressive ``late_seeds``), as AFNI's null set does.
    out = [p for _, p in trials]

    if verb >= 1:
        p = trials[0][1]
        print(
            f"  Joint coarse: {B} seeds → polished {nkeep} → kept {len(trials)} "
            f"(best cost={trials[0][0]:.4f}, "
            f"rot=({p[3]:.1f}°,{p[4]:.1f}°,{p[5]:.1f}°), "
            f"shift=({p[0]:.1f},{p[1]:.1f},{p[2]:.1f}))"
        )
    return out


def _base_params(n: int, translations: Tensor, device: torch.device) -> Tensor:
    """(n, 12) identity-scale param rows with the given (n, 3) translations."""
    params = torch.zeros(n, 12, device=device)
    params[:, 0:3] = translations
    params[:, 6:9] = 1.0
    return params


def _translation_candidates(
    center: Tensor, shift_range: Tensor, steps: int, device: torch.device
) -> Tensor:
    """3D grid of translations (zero rotation) over center ± shift_range.

    ``shift_range`` is a per-axis (3,) half-range in voxels; ``steps`` samples
    per axis (forced odd so the center is included).
    """
    if steps < 1:
        steps = 1
    if steps % 2 == 0:
        steps += 1
    axes = []
    for a in range(3):
        r = float(shift_range[a])
        axes.append(
            torch.linspace(-r, r, steps, device=device) if r > 0 else torch.zeros(1, device=device)
        )
    gx, gy, gz = torch.meshgrid(axes[0], axes[1], axes[2], indexing="ij")
    offs = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=1)
    return _base_params(offs.shape[0], center[None, :] + offs, device)


def _rotation_candidates(
    angle_range: float,
    angle_step: float,
    translations: Tensor,
    device: torch.device,
) -> Tensor:
    """Rotation grid (±angle_range) replicated at each given translation."""
    angles = torch.arange(-angle_range, angle_range + angle_step * 0.5, angle_step, device=device)
    if angles.numel() == 0:
        angles = torch.zeros(1, device=device)
    rz, rx, ry = torch.meshgrid(angles, angles, angles, indexing="ij")
    rot = torch.stack([rz.reshape(-1), rx.reshape(-1), ry.reshape(-1)], dim=1)
    nrot = rot.shape[0]
    if translations.ndim == 1:
        translations = translations[None, :]
    blocks = []
    for t in translations:
        p = _base_params(nrot, t[None, :].expand(nrot, -1), device)
        p[:, 3:6] = rot
        blocks.append(p)
    return torch.cat(blocks, dim=0)


def _eval_candidates(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None,
    candidates: Tensor,
    ctx: CostContext,
    voxdims: tuple[float, float, float],
    device: torch.device,
    desc: str,
    verb: int,
) -> Tensor:
    """Cost of every (B, 12) candidate against base (chunked) -> (B,)."""
    matrices = _p2m_fns()[1](candidates)
    B = candidates.shape[0]
    chunk_size = _estimate_chunk_size(base.shape, device, B)
    all_costs = []
    chunks = range(0, B, chunk_size)
    for start in _tqdm_bar(chunks, total=len(range(0, B, chunk_size)), desc=desc, disable=verb < 1):
        end = min(start + chunk_size, B)
        with torch.no_grad():
            # zero_outside (AFNI outval=0): base voxels mapping outside the
            # source read 0, not a replicated border. Border padding smears the
            # brain edge into the shifted-in region and manufactures spurious
            # local correlation, letting the search drift out of overlap; the
            # zero fill dilutes those edge bloks instead (AFNI's implicit
            # overlap mechanism). See mri_genalign_util.c GA_interp_* outval.
            warped = apply_affine_batched(
                source, matrices[start:end], base.shape, zero_outside=True
            )
            costs = _batched_cost(base, warped, weight, ctx, voxdims)
        all_costs.append(costs)
        del warped
    return torch.cat(all_costs)


def _coarse_search(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None,
    config: AffineAlignConfig,
    ctx: CostContext,
    voxdims: tuple[float, float, float],
    init_translation: Tensor,
    device: torch.device,
    verb: int = 1,
    search_shape: tuple[int, ...] | None = None,
) -> list[Tensor]:
    """Two-phase broad coarse search (AFNI-style ranges).

    Phase A sweeps translations over center ± (coarse_shift_frac * grid) on a
    3D grid (rotation = 0). Phase B sweeps the rotation grid (±coarse_range) at
    each of the best translations from phase A. We *evaluate* many positions
    and keep the best ``tbest`` — we do not optimise each candidate.

    Coarse uses the same (signed) cost as the fine pass; ``range_scale`` shrinks
    the ranges for ``-smallrange`` / ``-verysmallrange``.

    Returns the top ``tbest`` parameter vectors (best first).
    """
    nz, ny, nx = search_shape or base.shape
    rs = config.range_scale
    # Per-axis translation half-range, in this grid's voxels.
    shift_range = torch.tensor(
        [
            config.coarse_shift_frac * rs * (nx - 1),
            config.coarse_shift_frac * rs * (ny - 1),
            config.coarse_shift_frac * rs * (nz - 1),
        ],
        device=device,
    )
    angle_range = config.coarse_range * rs

    # --- Phase A: broad translation sweep (no rotation) ---
    trans_cands = _translation_candidates(
        init_translation, shift_range, config.coarse_shift_steps, device
    )
    if verb >= 1:
        print(
            f"  Coarse phase A (translation): {trans_cands.shape[0]} "
            f"candidates, shift=±({shift_range[0]:.0f},{shift_range[1]:.0f},"
            f"{shift_range[2]:.0f})vox"
        )
    costs_a = _eval_candidates(
        base, source, weight, trans_cands, ctx, voxdims, device, "Coarse-T", verb
    )
    k = min(config.tbest, costs_a.shape[0])
    top_t = costs_a.topk(k).indices
    best_translations = trans_cands[top_t, 0:3]  # (k, 3)

    # --- Phase B: rotation sweep at the best translation(s) ---
    rot_cands = _rotation_candidates(angle_range, config.coarse_step, best_translations, device)
    if verb >= 1:
        print(
            f"  Coarse phase B (rotation): {rot_cands.shape[0]} candidates, "
            f"angle=±{angle_range:.0f}°, step={config.coarse_step}°"
        )
    costs_b = _eval_candidates(
        base, source, weight, rot_cands, ctx, voxdims, device, "Coarse-R", verb
    )

    # Combine both phases and keep the global best tbest.
    all_cands = torch.cat([trans_cands, rot_cands], dim=0)
    all_costs = torch.cat([costs_a, costs_b], dim=0)
    tbest = min(config.tbest, all_cands.shape[0])
    top_costs, top_idx = all_costs.topk(tbest)

    result = [all_cands[top_idx[i]] for i in range(tbest)]
    if verb >= 1:
        p = result[0]
        print(
            f"  Best coarse: cost={top_costs[0].item():.6f}, "
            f"rot=({p[3].item():.1f}°, {p[4].item():.1f}°, {p[5].item():.1f}°), "
            f"shift=({p[0].item():.1f}, {p[1].item():.1f}, {p[2].item():.1f})"
        )
        if tbest > 1:
            print(f"  Keeping top {tbest} candidates for refinement")
    return result


def _estimate_chunk_size(
    vol_shape: tuple[int, ...], device: torch.device, n_candidates: int = 4096
) -> int:
    """Estimate how many candidates we can process at once."""
    voxels = vol_shape[0] * vol_shape[1] * vol_shape[2]
    # Peak memory per candidate: src_coords(16) + gx/gy/gz(12) + grid(12)
    # + grid_sample output(4) + grid_sample internals (~8) ≈ 52 bytes/voxel
    return compute_registration_candidate_batch_size(voxels, n_candidates, device)


# ---------------------------------------------------------------------------
# Refinement: Normalized Adam (GPU-fast)
# ---------------------------------------------------------------------------


def _refine_adam_normalized(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None,
    init_params_phys: np.ndarray,
    config: AffineAlignConfig,
    ctx: CostContext,
    voxdims: tuple[float, float, float],
    bounds: np.ndarray,
    device: torch.device,
    verb: int = 1,
    n_iters: int = 150,
    lr: float = 0.01,
    desc: str = "Adam",
    blokrad_mm: float | None = None,
    cost_fn=None,
) -> tuple[np.ndarray, float]:
    """Refine parameters using Adam on [0,1] normalized params (GPU).

    ``cost_fn``, when given, maps a (4,4) matrix to a scalar cost (higher ==
    better) and replaces the full-grid ``apply_affine`` + ``_compute_cost`` path
    — used for the subsampled blok refinement.

    The key fix over raw Adam: all 12 parameters are normalized to [0,1]
    using AFNI-style bounds, so translations (voxels), rotations (degrees),
    scales (ratios), and shears (ratios) are all on comparable scales.
    Adam's per-parameter adaptive rates then work correctly.

    Returns:
        (params_phys, best_cost): refined params and best cost achieved.
    """
    p2m = _p2m_fns()[0]
    free_mask_np = _get_free_mask(config.dof)
    free_mask = torch.tensor(free_mask_np, dtype=torch.bool, device=device)
    identity_phys = _identity_physical()

    bmin, span = _bounds_to_torch(bounds, device)
    identity_norm = _normalize_t(
        torch.tensor(identity_phys, dtype=torch.float32, device=device),
        bmin,
        span,
    )

    # Initialize in normalized space
    init_t = torch.tensor(init_params_phys, dtype=torch.float32, device=device)
    params_norm = _normalize_t(init_t, bmin, span).clone().detach()
    params_norm.requires_grad_(True)

    optimizer = _Adam(params_norm, lr)

    # Best tracking lives on-device (no per-iter host sync): every step updates
    # best_norm / best_cost_t with torch.where / torch.maximum, which keeps the
    # GPU pipeline running ahead. We only copy a scalar back to the host every
    # `sync_every` steps — purely for the plateau test and the progress bar.
    best_cost_t = torch.full((), -float("inf"), device=device)
    best_norm = params_norm.detach().clone()
    last_best = -float("inf")
    no_improve = 0

    # Plateau detection: count progress only when the *best* cost rose by more
    # than a relative tolerance; stop once flat for `patience` iterations. The
    # generous iteration ceiling then costs nothing when converged.
    rel_tol = 1e-4
    abs_tol = 1e-6
    patience = 40
    sync_every = 15

    pbar = _tqdm_bar(range(n_iters), total=n_iters, desc=desc, disable=verb < 1)
    for it in pbar:
        optimizer.zero_grad()

        # Enforce frozen params and clamp to [0, 1]
        with torch.no_grad():
            params_norm.data[~free_mask] = identity_norm[~free_mask]
            params_norm.data.clamp_(0.0, 1.0)

        # Snapshot the params that produce this cost (before the step).
        cand_norm = params_norm.detach().clone()

        # Denormalize (differentiable) and build matrix
        params_phys = _denormalize_t(params_norm, bmin, span)
        matrix = p2m(params_phys)
        if cost_fn is not None:
            cost = cost_fn(matrix)
        else:
            # zero_outside (AFNI outval=0) during optimization — see _eval_candidates.
            warped = apply_affine_interp(source, matrix, ctx.interp, base.shape, zero_outside=True)
            cost = _compute_cost(
                base, warped, weight, ctx, voxdims, matrix=matrix, blokrad_mm=blokrad_mm
            )

        loss = -cost
        # A cost with no graph is a constant: the pose left no overlap (or no
        # variance) and the cost fn returned a plain zero. There is no gradient
        # to follow, so record it and stop rather than raise in backward().
        flat = not loss.requires_grad
        if not flat:
            loss.backward()

            # Zero gradients for frozen params
            if params_norm.grad is not None:
                params_norm.grad.data[~free_mask] = 0.0

            optimizer.step()

        # On-device best tracking — no sync, so the GPU can keep going.
        with torch.no_grad():
            cur = cost
            improved = cur > best_cost_t
            best_norm = torch.where(improved, cand_norm, best_norm)
            best_cost_t = torch.maximum(best_cost_t, cur)
        if flat:
            break

        if it % sync_every == 0 or it == n_iters - 1:
            bc = best_cost_t.item()  # the only host sync
            trace = _cost_trace.get()
            if trace is not None:
                trace.record(it, it + 1, bc, step_costs=[float(cost.detach())])
            movie = _movie.get()
            if movie is not None and movie.tick():
                movie.capture(
                    _denormalize_t(best_norm.clamp(0.0, 1.0), bmin, span),
                    f"{desc} it {it}  cost {bc:.6f}",
                )
            # Guard the first sync: with last_best == -inf the relative threshold
            # is -inf + inf == nan, and `bc > nan` is always False, which would
            # (wrongly) trip the plateau counter from iteration 0.
            thr = (
                last_best + max(abs_tol, rel_tol * abs(last_best))
                if math.isfinite(last_best)
                else -float("inf")
            )
            if bc > thr:
                last_best = bc
                no_improve = 0
            else:
                no_improve += sync_every

            if tqdm is not None and verb >= 1:
                pbar.set_postfix_str(f"cost={bc:.6f}")
            elif verb >= 2:
                print(f"    {desc} iter {it}: best={bc:.6f}")

            # Early stopping once the best has been flat (within rel_tol) for
            # `patience` iterations — handles plateaus and oscillation.
            if no_improve >= patience:
                # Only print when there's no live bar; otherwise it interleaves
                # with tqdm's in-place redraw and leaves a stale duplicate line.
                if verb >= 2 and tqdm is None:
                    print(f"    {desc} converged at iter {it} (best={bc:.6f})")
                break

    best_phys = _denormalize_t(best_norm.clamp(0.0, 1.0), bmin, span).detach().cpu().numpy()
    return best_phys, best_cost_t.item()


_EDGE_BLOK_FRAC = 0.3


def _lpc_edge_adjust(
    ctx: CostContext, points_xyz: Tensor, base_pts: Tensor, blokset: BlokSet
) -> tuple[Tensor, BlokSet]:
    """Apply -lpc_edge to the bloks that sit on the brain outline.

    At the right pose an EPI and its T1 correlate negatively inside the brain and
    POSITIVELY across its outline (both bright inside, dark outside): measured on three
    real pairs with a stripped T1, edge bloks +0.39..+0.43 against interior
    -0.27..-0.42. Signed lpc sums the two, so the outline cancels part of the tissue
    signal, and with noise all of it (synthetic EPI at noise 0.08: net +0.02 at the
    truth). A blok is an edge blok when over ``_EDGE_BLOK_FRAC`` of its points lie within
    a blok radius of the weight's edge. Negating the base within a blok flips its r
    exactly, so "flip" needs no kernel of its own; "drop" excludes the blok."""
    if ctx.name != "lpc" or ctx.lpc_edge == "keep" or ctx.edge_mm is None:
        return base_pts, blokset
    d = ctx.edge_mm.to(points_xyz.device)
    nz, ny, nx = d.shape
    ijk = points_xyz.round().long()
    x, y, z = ijk[:, 0].clamp(0, nx - 1), ijk[:, 1].clamp(0, ny - 1), ijk[:, 2].clamp(0, nz - 1)
    near = (d[z, y, x] < blokset.blokrad).to(torch.float32)
    idx = blokset.index.to(points_xyz.device)
    valid = idx >= 0
    safe = idx.clamp(min=0)
    n = torch.zeros(blokset.nblok, device=idx.device).index_add_(
        0, safe[valid], torch.ones_like(near[valid])
    )
    e = torch.zeros(blokset.nblok, device=idx.device).index_add_(0, safe[valid], near[valid])
    edge_pt = valid & ((e / n.clamp(min=1.0))[safe] > _EDGE_BLOK_FRAC)
    if ctx.lpc_edge in ("flip", "flipdrop"):
        return torch.where(edge_pt.to(base_pts.device), -base_pts, base_pts), blokset
    n_dropped = int(torch.unique(idx[edge_pt]).numel())
    return base_pts, replace(
        blokset,
        index=torch.where(edge_pt, -1, idx).to(blokset.index.device),
        n_populated=max(0, blokset.n_populated - n_dropped),
    )


def _batched_sampled_cost(
    source_stage,
    points_xyz,
    base_pts,
    weight_s,
    blokset,
    ctx: CostContext,
    to_stage: Tensor | None = None,
):
    """:func:`_batched_cost_on_device`, on Apple silicon with a twin on the CPU for the calls
    too small to be worth a Metal launch. Both give the same costs to rounding."""
    parts = (source_stage, points_xyz, base_pts, weight_s, blokset, ctx, to_stage)
    on_metal = _batched_cost_on_device(*parts)
    if source_stage.device.type != "mps" or ctx.interp != "linear" or source_stage.requires_grad:
        return on_metal
    cpu, n_points, twin = torch.device("cpu"), points_xyz.shape[0], None

    def fn(matrices: Tensor) -> Tensor:
        nonlocal twin
        op = "blok_gradient" if torch.is_grad_enabled() and matrices.requires_grad else "blok_score"
        if cpu_if_mps(source_stage.device, op, matrices.shape[0] * n_points) == cpu:
            if twin is None:
                twin = _batched_cost_on_device(*(_to_host(p) for p in parts))
            return twin(matrices.to(cpu)).to(matrices.device)
        return on_metal(matrices.to(source_stage.device)).to(matrices.device)

    fn.grad_batch_limit = on_metal.grad_batch_limit  # ty: ignore[missing-attribute]
    fn.takes_host_matrices = True  # ty: ignore[missing-attribute]
    return fn


def _to_host(x):
    """A tensor, or a dataclass of them, on the CPU. Its caches start empty."""
    if isinstance(x, Tensor):
        return x.cpu()
    if not is_dataclass(x) or isinstance(x, type):
        return x
    fresh = {f.name: None for f in fields(x) if f.name.startswith("_")}
    kept = {f.name: getattr(x, f.name) for f in fields(x) if f.name not in fresh}
    host = {k: v.cpu() for k, v in kept.items() if isinstance(v, Tensor)}
    return replace(x, **fresh, **host)


def _batched_cost_on_device(
    source_stage,
    points_xyz,
    base_pts,
    weight_s,
    blokset,
    ctx: CostContext,
    to_stage: Tensor | None = None,
):
    """Build a batched blok cost: (T,4,4) matrices -> (T,) costs (higher better).

    Scores T independent transforms against one shared base/point/blok set in a
    single set of kernels — the GPU does T× the work per launch, which is what
    lifts utilisation out of the launch-bound regime.

    ``to_stage`` takes the matrices' target voxels to ``source_stage``'s, when the
    volume sampled is not on the optimisation grid.
    """
    is_lpc = ctx.name == "lpc"
    pearson_base = prepare_local_pearson_batched(base_pts, weight_s, blokset)
    fused_cpu = not _batch_is_free(source_stage.device)
    # One pass over the points on every device, no (T, M) samples; on the CPU the histogram
    # terms of +ZZ have theirs too.
    kernels = fused_blok_kernels(source_stage) if ctx.interp == "linear" else None
    blok_pts = None if kernels is None else sorted_blok_points(pearson_base, points_xyz)
    fused_grad = kernels is not None and kernels[1] is not None and not source_stage.requires_grad
    cpu_micho = ctx.micho is not None and blok_pts is not None and points_xyz.device.type == "cpu"
    micho_prep: cost_hist.PreparedJointHistBase | None = None
    cpu_micho_pts: np.ndarray | None = None
    if ctx.micho is not None:
        b_flat = base_pts.reshape(-1)
        w_flat = None if weight_s is None else weight_s.reshape(-1)
        m_idx = ctx.micho_subset(b_flat.numel(), b_flat.device)
        b_sub = b_flat[m_idx] if m_idx is not None else b_flat
        w_sub = (w_flat[m_idx] if m_idx is not None else w_flat) if w_flat is not None else None
        micho_prep = cost_hist.prepare_joint_hist_base(b_sub, weight=w_sub, base_clip=ctx.base_clip)
        if cpu_micho and not micho_prep.degenerate and micho_prep.cpu_pack is not None:
            pts_sub = points_xyz[m_idx] if m_idx is not None else points_xyz
            pts_np = pts_sub.detach().to(source_stage.dtype).numpy()
            good_np = micho_prep.cpu_pack[5]
            if good_np is not None:
                pts_np = pts_np[good_np]
            cpu_micho_pts = np.ascontiguousarray(pts_np)
    # Available memory and point geometry are stable within one refinement stage.
    candidate_batch_steps: dict[int, int] = {}

    def onto_stage(matrices: Tensor) -> Tensor:
        return matrices if to_stage is None else to_stage.to(matrices) @ matrices

    # Separate from fn so that fn never names itself: a self-recursive closure is a
    # reference cycle, and this one held every stage's volumes until a full garbage
    # collection (0.35 GB per fit on a 3 mm EPI; parallel benches filled a 36 GB Mac).
    def score(matrices: Tensor) -> Tensor:
        warped = sample_affine_at_points_batched(
            source_stage,
            onto_stage(matrices),
            points_xyz,
            zero_outside=True,
            interp=ctx.interp,
            fused_cpu=fused_cpu,
        )  # (T, M)
        val = local_pearson_value_batched_prepared(pearson_base, warped, ctx.ppow)  # (T,)
        c = (-val) if is_lpc else val.abs()
        if ctx.micho is not None:
            c = c + _micho_terms(ctx, base_pts, warped, weight_s, prepared=micho_prep)
        if ctx.ov_weight > 0.0 and ctx.src_cov is not None:
            c = c - ctx.ov_weight * _overlap_penalty(ctx, matrices)
        return c

    def score_fused(matrices: Tensor) -> Tensor:
        val = affine_local_pearson_fused(
            pearson_base, source_stage, onto_stage(matrices), blok_pts, ctx.ppow
        )
        c = (-val) if is_lpc else val.abs()
        if ctx.micho is not None:
            # the histogram terms read a subset of the points, so only those are sampled
            idx = ctx.micho_subset(points_xyz.shape[0], points_xyz.device)
            pick = slice(None) if idx is None else idx
            pts = points_xyz[pick]
            step = compute_registration_candidate_batch_size(
                pts.shape[0],
                matrices.shape[0],
                matrices.device,
                bytes_per_point=batched_sample_bytes_per_point(ctx.interp),
            )
            base_m = base_pts.reshape(-1)[pick]
            weight_m = None if weight_s is None else weight_s.reshape(-1)[pick]
            terms = [
                _micho_terms(
                    ctx,
                    base_m,
                    sample_affine_at_points_batched(
                        source_stage, onto_stage(m), pts, zero_outside=True, interp=ctx.interp
                    ),
                    weight_m,
                    prepared=micho_prep,
                )
                for m in matrices.split(step)
            ]
            c = c + torch.cat(terms)
        if ctx.ov_weight > 0.0 and ctx.src_cov is not None:
            c = c - ctx.ov_weight * _overlap_penalty(ctx, matrices)
        return c

    def fn(matrices: Tensor) -> Tensor:
        no_grad = not (
            torch.is_grad_enabled() and (matrices.requires_grad or source_stage.requires_grad)
        )
        if cpu_micho and no_grad and ctx.micho is not None and micho_prep is not None:
            from .numba_kernels import affine_sample_joint_hist_cpu

            val = affine_local_pearson_fused(
                pearson_base, source_stage, onto_stage(matrices), blok_pts, ctx.ppow
            )
            c = (-val) if is_lpc else val.abs()
            if micho_prep.degenerate or cpu_micho_pts is None or micho_prep.cpu_pack is None:
                z = torch.zeros(
                    matrices.shape[0],
                    micho_prep.nbp,
                    micho_prep.nbp,
                    dtype=source_stage.dtype,
                    device=source_stage.device,
                )
                h = cost_hist.JointHist(z, z[:, :, 0].clone(), z[:, 0].clone(), micho_prep.nbp)
            else:
                jj_np, wx0_np, wx1_np, nww_f, xc1_norm_np, _good_np = micho_prep.cpu_pack
                xyc_np, yc_np, live_np = affine_sample_joint_hist_cpu(
                    source_stage,
                    onto_stage(matrices),
                    cpu_micho_pts,
                    jj_np,
                    wx0_np,
                    wx1_np,
                    micho_prep.nbp,
                    nww_f,
                    ctx.source_clip,
                )
                xc_np = live_np[:, None] * xc1_norm_np[None, :]
                h = cost_hist.JointHist(
                    torch.from_numpy(xyc_np).to(source_stage.dtype),
                    torch.from_numpy(xc_np).to(source_stage.dtype),
                    torch.from_numpy(yc_np).to(source_stage.dtype),
                    micho_prep.nbp,
                )
            c = c + cost_hist.combo_terms_from_hist(h, ctx.micho)
            if ctx.ov_weight > 0.0 and ctx.src_cov is not None:
                c = c - ctx.ov_weight * _overlap_penalty(ctx, matrices)
            return c
        if blok_pts is not None and (no_grad or fused_grad):
            return score_fused(matrices)
        # CMA-ES hands us population x trials matrices at once (289 of them for a
        # rigid fit at -tbest 16), and M is the full match-point set -- hundreds
        # of millions of sampled points, tens of GiB. Split the candidate axis
        # when nothing needs the graph; the costs are independent per candidate,
        # so this is arithmetically identical. Autograd (Adam) can't be split
        # for free -- it retains the activations either way -- but there T is
        # only the trial count.
        if no_grad and matrices.shape[0] > 1:
            n_candidates = int(matrices.shape[0])
            step = candidate_batch_steps.get(n_candidates)
            if step is None:
                step = compute_registration_candidate_batch_size(
                    points_xyz.shape[0],
                    n_candidates,
                    matrices.device,
                    bytes_per_point=batched_sample_bytes_per_point(ctx.interp),
                )
                candidate_batch_steps[n_candidates] = step
            if step < matrices.shape[0]:
                return torch.cat(
                    [score(matrices[s : s + step]) for s in range(0, matrices.shape[0], step)]
                )
        return score(matrices)

    def grad_batch_limit() -> int:
        """Trials whose *backward* graphs fit at once (see _refine_adam_batched)."""
        if fused_grad and ctx.micho is None:
            return 4096  # nothing per point is kept
        return compute_registration_candidate_batch_size(
            points_xyz.shape[0],
            4096,
            points_xyz.device,
            bytes_per_point=batched_sample_bytes_per_point(ctx.interp, grad=True),
        )

    fn.grad_batch_limit = grad_batch_limit  # ty: ignore[missing-attribute]
    return fn


# CMA-ES's population is free only while the cost evaluation is launch-bound.
# Past that it is a straight multiplier on real work and Adam, which evaluates one
# candidate per step, wins. The deciding quantity is the work in one generation:
# (match points) x (trials) x (population). Measured on anat->MNI (903,700 points,
# affine, population 19) by sweeping -tbest, which varies only the trial count:
#
#   trials   work    adam     cmaes
#        2    34M   26.27s   20.23s   <- CMA-ES
#        4    69M   26.79s   21.95s   <- CMA-ES
#        6   103M   21.78s   29.44s   <- Adam
#       11   189M   23.08s   40.80s   <- Adam
#
# So the crossover sits between 69M and 103M. Note this is checked PER STAGE, and
# it has to be: twopass explores wide (many trials) and then refines (the trials
# are deduplicated between resolution stages), so a single alignment legitimately
# wants Adam for its first stage and CMA-ES for its second.
_BATCH_FREE_WORK = 8.5e7


# Trials whose search centres come within this distance (max over free params, in
# normalized units) are in one basin -- the same threshold the stage-to-stage dedup
# uses. On a 1 mm EPI -> T1 base rung all four trials converged to within 6e-4 of
# one cost after 150-199 generations each: three of them were paid for nothing.
_MERGE_TOL = 0.02
_MERGE_CHECK_EVERY = 10


def _merged_trials(mean: Tensor, best_c: Tensor, alive: Tensor) -> Tensor:
    """(T,) True for an alive trial whose centre sits on a better alive trial's."""
    d = (mean[:, None, :] - mean[None, :, :]).abs().amax(dim=-1)  # (T, T)
    better = best_c[None, :] > best_c[:, None]  # [i, j]: j beats i
    tie = (best_c[None, :] == best_c[:, None]) & (
        torch.arange(len(best_c), device=mean.device)[None, :]
        < torch.arange(len(best_c), device=mean.device)[:, None]
    )
    beaten = (d < _MERGE_TOL) & (better | tie) & alive[None, :] & alive[:, None]
    return beaten.any(dim=1)


def _cma_state_dtype(device: torch.device) -> torch.dtype:
    """Use double CMA state except on Metal, which has no float64 tensors."""
    return widest_float_dtype(device)


def _pick_optimizer(requested: str, n_points: int, n_trials: int, n_free: int) -> str:
    """Resolve ``-optimizer auto`` for one refinement stage."""
    if requested != "auto":
        return requested
    lam = max(8, 4 + int(3 * math.log(max(n_free, 2))) + 8)
    return "cmaes" if n_points * n_trials * lam <= _BATCH_FREE_WORK else "adam"


@cache_resample_plans()
@torch.no_grad()
def _refine_cmaes_batched(
    init_params_phys_list: list[np.ndarray],
    config: AffineAlignConfig,
    bounds: np.ndarray,
    device: torch.device,
    batched_cost_fn,
    verb: int = 1,
    n_iters: int = 150,
    desc: str = "CMA",
    sigma0: float = 0.04,
    # sigma is in normalized parameter units; 5e-4 of the search span is far
    # below a tenth of a voxel, and tightening it to 1e-4 tripled the runtime for
    # no measurable accuracy (0.0860 deg vs 0.0862 deg against AFNI).
    sigma_min: float = 5e-4,
    popsize: int | None = None,
    state: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """CMA-ES refinement: T independent searches, one batched cost per generation.

    Why CMA-ES specifically
    -----------------------
    Three measured facts pick this method:

    1. The batched cost is nearly free in the batch dimension (B=1 and B=64 cost
       the same wall time -- the evaluation is launch-bound). Population methods
       are therefore free; sequential steps are what cost.
    2. The autograd gradient does not agree with a finite difference of the same
       function below h~1e-2, so the surface is rough at the scale where the
       search finishes. A derivative-free method sidesteps that entirely.
    3. Rotation and translation are strongly correlated for an off-centre object,
       so the improving direction is rarely axis-aligned. A *coordinate* search
       (``_refine_pattern_batched``) converges measurably short because of it.

    CMA-ES answers (3) directly: it adapts a full covariance for the sampling
    distribution, so it learns the valley's orientation rather than fighting it,
    while (1) makes its population free and (2) makes its derivative-freedom a
    feature rather than a cost.

    The implementation is the standard (mu/mu_w, lambda)-CMA-ES with cumulative
    step-size adaptation, run for all T trials at once: every tensor carries a
    leading T, and the whole population of every trial is evaluated in a single
    call to ``batched_cost_fn`` (T*lambda rows).

    Returns:
        (params_phys, costs): (T, 12) refined params and (T,) best costs.
    """
    p2m_b = _p2m_fns()[1]
    batch_free = _batch_is_free(device, config.interp)
    device, batched_cost_fn = _state_on_cpu(device, batched_cost_fn)

    free_mask = _get_free_mask(config.dof)
    free_idx = torch.as_tensor(np.flatnonzero(free_mask), device=device)
    n = int(free_idx.numel())
    bmin, span = _bounds_to_torch(bounds, device)

    init = torch.tensor(np.stack(init_params_phys_list), dtype=torch.float32, device=device)
    T = init.shape[0]
    x0 = _normalize_t(init, bmin, span).clamp_(0.0, 1.0)  # (T, 12) full parameter vector

    import os as _os

    lam = (
        int(popsize)
        if popsize
        else int(_os.environ.get("FFS_CMA_LAM", "0"))
        or (max(8, 4 + int(3 * math.log(max(n, 2))) + 8) if batch_free else _CPU_CMA_LAM)
    )
    sigma_min = float(_os.environ.get("FFS_CMA_SMIN", sigma_min))
    sigma0 = float(_os.environ.get("FFS_CMA_S0", sigma0))
    mu = lam // 2

    # The CMA algebra is n x n with n <= 12, so float64 is effectively free
    # and keeps the covariance update well-conditioned on CPU and CUDA. Only
    # MPS steps down to float32 because Metal cannot create float64 tensors.
    dt = _cma_state_dtype(device)
    w = torch.log(torch.tensor(mu + 0.5, dtype=dt, device=device)) - torch.log(
        torch.arange(1, mu + 1, dtype=dt, device=device)
    )
    w = w / w.sum()
    mueff = float(1.0 / (w**2).sum())

    c_sig = (mueff + 2.0) / (n + mueff + 5.0)
    d_sig = 1.0 + 2.0 * max(0.0, math.sqrt((mueff - 1.0) / (n + 1.0)) - 1.0) + c_sig
    cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n)
    c1 = 2.0 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1.0 - c1, 2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) ** 2 + mueff))
    chiN = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

    mean = x0[:, free_idx].to(dt)  # (T, n) search happens in the free subspace only
    sigma = torch.full((T,), float(sigma0), dtype=dt, device=device)
    C = torch.eye(n, dtype=dt, device=device).expand(T, n, n).contiguous()
    p_sig = torch.zeros(T, n, dtype=dt, device=device)
    p_c = torch.zeros(T, n, dtype=dt, device=device)

    # Warm start across resolution stages. C is what CMA-ES *learns* -- the
    # correlation structure of the problem (for an off-centre object, how
    # rotation trades against translation). Blurring the images changes the
    # sharpness of the optimum, not that geometry, so relearning C from the
    # identity at every stage repeats the expensive part of the search. The
    # step size deliberately does NOT carry over: it has converged to the
    # previous stage's precision, and the new stage needs to move again.
    if state and state.get("C") is not None and state["C"].shape == C.shape:
        C = state["C"].clone()
        p_c = state["p_c"].clone()
        p_sig = state["p_sig"].clone()

    # Fixed seed: CMA-ES is a randomized method, and an alignment that changes
    # run to run is not something a pipeline can build on.
    gen = torch.Generator(device=device).manual_seed(0x0A11)

    best_x = x0.clone()
    # The incoming point is part of the search, not merely the centre of its first
    # random population.  Without this evaluation the first sampled point replaced a
    # possibly exact optimum simply because the incumbent started at -inf.
    start_phys = _denormalize_t(x0, bmin, span)
    best_c = batched_cost_fn(p2m_b(start_phys)).detach()
    alive = torch.ones(T, dtype=torch.bool, device=device)
    n_eval = T

    # Stagnation stop. sigma alone does not end this search: once the samples
    # are within the cost's own reproducibility (~7.5e-5, from the blok scatter's
    # index_add atomics), selection is sorting noise, and CSA answers a
    # random-looking evolution path by holding sigma up rather than shrinking it
    # -- measured, sigma ROSE in 28-44% of generations while the best cost sat
    # frozen. Across six anat-to-MNI pairs the last improvement worth having
    # landed at 56-78% of the generations the old sigma-only rule ran.
    #
    # patience is set by the criterion the stop itself rests on: give up LESS
    # than the cost can resolve. Replayed on five 0.7mm subjects --
    #
    #   patience   mean generations   worst cost given up
    #         20         59% of full             4.6e-3
    #         30         75%                     1.1e-4
    #         40         78%                     9.6e-5
    #         60         85%                     6.8e-5
    #
    # -- there is a cliff just below 30 (the longest gap between real
    # improvements on the worst subject was 21 generations, so a patience near
    # it truncates a live climb), and 60 is the first value whose worst case is
    # under the noise floor. It is 2.9x that longest gap. An earlier 30 was
    # sized on a single pair whose longest gap was 8, which the five-subject
    # sweep showed was not representative.
    #
    # The tolerance is the rel/abs pair the Adam refiner already uses.
    # FFS_CMA_PATIENCE joins the FFS_CMA_* knobs above; set it huge to get the
    # old sigma-only termination back for an A/B.
    rel_tol, abs_tol = 1e-4, 1e-6
    patience = int(_os.environ.get("FFS_CMA_PATIENCE", "60"))
    stalled = torch.zeros(T, dtype=torch.long, device=device)
    prev_best = best_c.clone()
    stopped_at = torch.zeros(T, dtype=torch.long, device=device)

    # A stopped trial's samples are never read again (best_c/best_x only move while
    # it is alive), so on the CPU, where each candidate is paid for, they are not
    # scored. On a GPU they ride along for free and the batch shape stays fixed.
    skip_dead = not batch_free

    def _evaluate(cand_free: Tensor) -> Tensor:
        """(T, L, n) free-subspace points -> (T, L) costs, in one batched call."""
        L = cand_free.shape[1]
        full = x0[:, None, :].expand(T, L, 12).clone()
        full[:, :, free_idx] = cand_free.to(torch.float32)
        full = full.clamp_(0.0, 1.0)
        if skip_dead and not bool(alive.all()):
            live = alive.nonzero().flatten()
            flat = full[live].reshape(-1, 12)
            out = best_c[:, None].expand(T, L).clone()
            out[live] = batched_cost_fn(p2m_b(_denormalize_t(flat, bmin, span))).reshape(-1, L)
            return out
        flat = full.reshape(T * L, 12)
        return batched_cost_fn(p2m_b(_denormalize_t(flat, bmin, span))).reshape(T, L)

    pbar = _tqdm_bar(range(n_iters), total=n_iters, desc=desc, disable=verb < 1)
    for gi in pbar:
        # C is symmetric PSD; eigh gives C = B diag(d2) B^T, so the sampling
        # transform is B @ diag(sqrt(d2)).
        d2, Bm = plinalg.eigh(C)
        d = d2.clamp_min(1e-20).sqrt()  # (T, n)

        z = torch.randn(T, lam, n, generator=gen, dtype=dt, device=device)
        y = torch.einsum("tij,tlj->tli", Bm, z * d[:, None, :])  # (T, lam, n)
        cand = mean[:, None, :] + sigma[:, None, None] * y

        vals = _evaluate(cand)  # (T, lam), higher is better
        n_eval += (int(alive.sum()) if skip_dead else T) * lam

        order = vals.argsort(dim=1, descending=True)[:, :mu]  # (T, mu)
        sel_y = y.gather(1, order[:, :, None].expand(T, mu, n))  # (T, mu, n)
        sel_x = cand.gather(1, order[:, :, None].expand(T, mu, n))

        # Track the single best point seen, not the distribution mean: the mean
        # is a recombination and need not be a point we ever evaluated.
        gen_best = vals.gather(1, order[:, :1]).squeeze(1)  # (T,)
        improved = (gen_best > best_c) & alive
        top_full = x0.clone()
        top_full[:, free_idx] = sel_x[:, 0, :].to(torch.float32)
        best_x = torch.where(improved[:, None], top_full.clamp(0.0, 1.0), best_x)
        best_c = torch.where(improved, gen_best, best_c)

        y_w = (w[None, :, None] * sel_y).sum(dim=1)  # (T, n)
        mean = mean + sigma[:, None] * y_w

        # Step-size control (CSA): compare the realised path length against the
        # length a random walk would have produced.
        C_invsqrt_yw = torch.einsum(
            "tij,tj->ti", Bm, torch.einsum("tji,tj->ti", Bm, y_w) / d.clamp_min(1e-20)
        )
        p_sig = (1 - c_sig) * p_sig + math.sqrt(c_sig * (2 - c_sig) * mueff) * C_invsqrt_yw
        pn = p_sig.norm(dim=1)
        sigma = sigma * torch.exp((c_sig / d_sig) * (pn / chiN - 1.0))
        sigma = sigma.clamp(min=1e-12, max=0.5)

        denom = math.sqrt(max(1.0 - (1.0 - c_sig) ** (2 * (gi + 1)), 1e-12))
        h_sig = (pn / denom < (1.4 + 2.0 / (n + 1.0)) * chiN).to(dt)  # (T,)
        p_c = (1 - cc) * p_c + h_sig[:, None] * math.sqrt(cc * (2 - cc) * mueff) * y_w

        rank1 = p_c[:, :, None] * p_c[:, None, :]
        rankmu = torch.einsum("m,tmi,tmj->tij", w, sel_y, sel_y)
        # The h_sig correction restores the variance the skipped rank-1 update
        # would have contributed, so C stays unbiased when the path is long.
        corr = ((1.0 - h_sig) * cc * (2.0 - cc))[:, None, None] * C
        C = (1 - c1 - cmu) * C + c1 * (rank1 + corr) + cmu * rankmu
        C = 0.5 * (C + C.transpose(1, 2))  # keep it exactly symmetric

        trace = _cost_trace.get()
        if trace is not None:
            trace.record(gi, n_eval, float(best_c.max()), step_costs=vals, scale=float(sigma.max()))
        movie = _movie.get()
        if movie is not None and movie.tick():
            t_best = int(best_c.argmax())
            movie.capture(
                _denormalize_t(best_x[t_best].clamp(0.0, 1.0), bmin, span),
                f"{desc} gen {gi}{movie.trial_tag(t_best, T)}  cost {float(best_c[t_best]):.6f}",
            )

        # -inf on the first generation would make the relative threshold nan,
        # and `best > nan` is False, which would start the stall counter at 1.
        thresh = torch.where(
            torch.isfinite(prev_best),
            prev_best + torch.clamp(prev_best.abs() * rel_tol, min=abs_tol),
            torch.full_like(prev_best, -float("inf")),
        )
        stalled = torch.where(best_c > thresh, torch.zeros_like(stalled), stalled + 1)
        prev_best = torch.maximum(prev_best, best_c)

        was_alive = alive
        alive = alive & (sigma > sigma_min) & (stalled < patience)
        if skip_dead and gi % _MERGE_CHECK_EVERY == _MERGE_CHECK_EVERY - 1:
            alive = alive & ~_merged_trials(mean, best_c, alive)
        if verb >= 2:
            stopped_at = torch.where(was_alive & ~alive, gi + 1, stopped_at)
        if not bool(alive.any()):
            break
        if tqdm is not None and verb >= 1:
            pbar.set_postfix_str(f"best={best_c.max().item():.6f} s={sigma.max().item():.2e}")

    if verb >= 2:
        print(f"    {desc}: {n_eval} cost evaluations in {gi + 1} generations (lambda={lam})")
        stops = torch.where(stopped_at > 0, stopped_at, gi + 1).tolist()
        print(
            "      per trial (stop gen, best): "
            + ", ".join(f"({g}, {c:.6f})" for g, c in zip(stops, best_c.tolist(), strict=True))
        )

    if state is not None:
        state["C"], state["p_c"], state["p_sig"] = C, p_c, p_sig

    best_phys = _denormalize_t(best_x.clamp(0.0, 1.0), bmin, span).detach().cpu().numpy()
    return best_phys, best_c.detach().cpu().numpy()


@torch.no_grad()
def _refine_pattern_batched(
    init_params_phys_list: list[np.ndarray],
    config: AffineAlignConfig,
    bounds: np.ndarray,
    device: torch.device,
    batched_cost_fn,
    verb: int = 1,
    n_iters: int = 150,
    desc: str = "Pattern",
    h0: float = 0.04,
    h_min: float = 2e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Derivative-free coordinate pattern search over T trials, one batched cost per step.

    Why this instead of Adam
    ------------------------
    Adam is a high-dimensional stochastic-gradient method. This problem is the
    opposite: 6-12 parameters and one expensive cost. Two measurements decide it.

    1. A batched cost is nearly free in the batch dimension -- B=1 and B=64 take
       the same wall time, because the evaluation is launch-bound rather than
       compute-bound. Evaluations are therefore *not* the scarce resource;
       sequential steps are.
    2. The autograd gradient disagrees with a finite difference of the same
       function (cos ~ -0.44 at h=1e-4, only reaching 0.96 at h=1e-2). The cost
       surface is genuinely jagged below ~1e-2, so a gradient is a poor guide
       exactly where Adam spends most of its iterations.

    So we spend the free batch dimension on *search* rather than on a gradient.
    Each iteration evaluates, in one batched forward, a full coordinate-wise line
    search: every free parameter displaced by +/- h at several scales at once.
    That is a better-informed step than one Adam step, costs a quarter of the
    wall time (no backward: 658 of the 837 kernels in an Adam step are the
    backward pass), and never consults a derivative.

    The step size h contracts on a failed iteration and expands when the winner
    sits at the coarsest scale, which is what gives the method its convergence
    guarantee on continuous functions and its tolerance of small discontinuities.

    Returns:
        (params_phys, costs): (T, 12) refined params and (T,) best costs.
    """
    p2m_b = _p2m_fns()[1]
    free_mask = _get_free_mask(config.dof)
    free_idx = np.flatnonzero(free_mask)
    nfree = int(free_idx.size)
    bmin, span = _bounds_to_torch(bounds, device)

    init = torch.tensor(np.stack(init_params_phys_list), dtype=torch.float32, device=device)
    T = init.shape[0]
    x = _normalize_t(init, bmin, span).clamp_(0.0, 1.0)  # (T, 12)

    # Directions are built once: +/- each free axis, plus a set of fixed random
    # directions in the free subspace, each offered at three scales.
    #
    # The random directions are not decoration. A pure coordinate search stalls
    # in a narrow diagonal valley -- and this problem has one, because rotation
    # and translation are strongly correlated for an off-centre object, so the
    # descent direction is rarely axis-aligned. Coordinate-only search converged
    # to a measurably worse cost here. They are free: the batch dimension costs
    # nothing until it is very large, so widening the stencil is pure profit.
    n_rand = nfree
    gen = torch.Generator(device="cpu").manual_seed(0)  # fixed: keep runs reproducible
    rdir = torch.zeros(n_rand, 12)
    rr = torch.randn(n_rand, nfree, generator=gen)
    rr /= rr.norm(dim=1, keepdim=True).clamp_min(1e-12)
    rdir[:, torch.as_tensor(free_idx)] = rr
    rdir = rdir.to(device)

    unit = torch.zeros(2 * nfree, 12, device=device)
    for a, j in enumerate(free_idx):
        unit[2 * a, j] = 1.0
        unit[2 * a + 1, j] = -1.0

    base_dirs = torch.cat([unit, rdir, -rdir], dim=0)  # (D, 12)
    scales = (1.0, 0.3)
    offs = torch.cat([sc * base_dirs for sc in scales], dim=0)  # (K, 12)
    K = offs.shape[0]
    cand_scale = torch.cat(
        [torch.full((base_dirs.shape[0],), sc, device=device) for sc in scales]
    )  # (K,)

    h = torch.full((T,), float(h0), device=device)
    best_x = x.clone()
    best_c = torch.full((T,), -float("inf"), device=device)
    alive = torch.ones(T, dtype=torch.bool, device=device)

    def _costs(flat_x: Tensor) -> Tensor:
        return batched_cost_fn(p2m_b(_denormalize_t(flat_x, bmin, span)))

    # Seed the incumbent cost for all trials in one evaluation.
    best_c = _costs(x)
    n_eval = T

    pbar = _tqdm_bar(range(n_iters), total=n_iters, desc=desc, disable=verb < 1)
    momentum = torch.zeros_like(x)  # last accepted displacement, per trial
    mom_scales = (1.0, 2.0, 4.0)  # a pattern move is worth trying long
    stalled = torch.zeros(T, dtype=torch.long, device=device)
    prev_best = best_c.clone()
    patience = 12

    for _it in pbar:
        # (T, K, 12) candidates = incumbent + h * offset, clamped to the box.
        cand = (x[:, None, :] + h[:, None, None] * offs[None, :, :]).clamp_(0.0, 1.0)
        # Hooke-Jeeves pattern move: once a direction has worked, keep going
        # along it. This is what actually escapes the diagonal valley, and it
        # rides in the same batched evaluation as everything else.
        mom = torch.stack([(x + m * momentum).clamp(0.0, 1.0) for m in mom_scales], dim=1)
        cand = torch.cat([cand, mom], dim=1)  # (T, K + 3, 12)
        Kt = cand.shape[1]
        vals = _costs(cand.reshape(T * Kt, 12)).reshape(T, Kt)
        n_eval += T * Kt

        best_k = vals.argmax(dim=1)  # (T,)
        best_val = vals.gather(1, best_k[:, None]).squeeze(1)  # (T,)
        improved = (best_val > best_c) & alive

        # Accept the winner where it beat the incumbent; contract elsewhere.
        win_x = cand.gather(1, best_k[:, None, None].expand(T, 1, 12)).squeeze(1)
        momentum = torch.where(improved[:, None], win_x - x, momentum)
        x = torch.where(improved[:, None], win_x, x)
        best_c = torch.where(improved, best_val, best_c)
        best_x = torch.where(improved[:, None], win_x, best_x)

        # Expand when the winning step was the coarsest offered (the basin is
        # wider than h thinks), contract when nothing beat the incumbent. A
        # momentum win (index >= K) carries no scale, so it leaves h alone.
        is_dir = best_k < K
        won_coarse = improved & is_dir & (cand_scale[best_k.clamp(max=K - 1)] >= scales[0])
        h = torch.where(won_coarse, h * 1.6, h)
        h = torch.where(improved, h, h * 0.5).clamp_(max=0.5)

        # Two ways to be finished: the step has contracted below anything that
        # could matter (h is in normalized units, so h_min ~ 2e-4 is well under a
        # tenth of a voxel), or the best cost has stopped moving.
        stalled = stalled + 1
        stalled = torch.where(best_val > prev_best + 1e-7, torch.zeros_like(stalled), stalled)
        prev_best = torch.maximum(prev_best, best_val)
        trace = _cost_trace.get()
        if trace is not None:
            trace.record(_it, n_eval, float(best_c.max()), step_costs=vals, scale=float(h.max()))
        movie = _movie.get()
        if movie is not None and movie.tick():
            t_best = int(best_c.argmax())
            movie.capture(
                _denormalize_t(best_x[t_best].clamp(0.0, 1.0), bmin, span),
                f"{desc} step {_it}{movie.trial_tag(t_best, T)}  cost {float(best_c[t_best]):.6f}",
            )

        alive = alive & (h > h_min) & (stalled < patience)
        if not bool(alive.any()):
            break
        if tqdm is not None and verb >= 1:
            pbar.set_postfix_str(f"best={best_c.max().item():.6f} h={h.max().item():.2e}")

    if verb >= 2:
        print(f"    {desc}: {n_eval} cost evaluations in {_it + 1} batched steps")

    best_phys = _denormalize_t(best_x.clamp(0.0, 1.0), bmin, span).detach().cpu().numpy()
    return best_phys, best_c.detach().cpu().numpy()


def _state_on_cpu(device: torch.device, cost_fn):
    """``(cpu, cost_fn)`` with only the cost left on ``device``. A search's own arithmetic is
    a few trials x 12 numbers, and each step of it on an accelerator is a launch: a hundred
    of them around the two that do the work. On the CPU it also gives every device the same
    random numbers and the same steps."""
    cpu = torch.device("cpu")
    if device.type == "cpu" or getattr(cost_fn, "takes_host_matrices", False):
        return cpu, cost_fn

    def on_device(matrices: Tensor) -> Tensor:
        return cost_fn(matrices.to(device)).to(cpu)

    return cpu, on_device


class _Adam:
    """``torch.optim.Adam`` for one small tensor. Constructing torch's imports its compiler:
    894 modules, 0.8 s."""

    def __init__(self, x: Tensor, lr: float):
        self.x, self.lr, self.t = x, lr, 0
        self.m, self.v = torch.zeros_like(x), torch.zeros_like(x)

    @torch.no_grad()
    def step(self) -> None:
        g = self.x.grad
        if g is None:
            return
        self.t += 1
        self.m.lerp_(g, 1 - 0.9)
        self.v.mul_(0.999).addcmul_(g, g, value=1 - 0.999)
        denom = (self.v.sqrt() / math.sqrt(1 - 0.999**self.t)).add_(1e-8)
        self.x.addcdiv_(self.m, denom, value=-self.lr / (1 - 0.9**self.t))

    def zero_grad(self) -> None:
        self.x.grad = None


def _refine_adam_batched(
    init_params_phys_list: list[np.ndarray],
    config: AffineAlignConfig,
    bounds: np.ndarray,
    device: torch.device,
    batched_cost_fn,
    verb: int = 1,
    n_iters: int = 150,
    lr: float = 0.01,
    desc: str = "Adam",
    compile_fwd: bool = False,
    rel_tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized Adam over T trials at once (one batched cost per step).

    The T trials are independent (separate parameter rows), so a single
    ``loss = -cost.sum()`` backward produces per-row gradients and Adam steps
    them together. Best tracking and the plateau early-stop are per-trial; we
    stop once *all* trials have plateaued.

    Returns:
        (params_phys, costs): (T, 12) refined params and (T,) best costs.
    """
    p2m_b = _p2m_fns()[1]  # pivot read once, outside the compiled forward
    limit = getattr(batched_cost_fn, "grad_batch_limit", None)
    device, batched_cost_fn = _state_on_cpu(device, batched_cost_fn)
    free_mask = torch.tensor(_get_free_mask(config.dof), dtype=torch.bool, device=device)
    bmin, span = _bounds_to_torch(bounds, device)
    identity_norm = _normalize_t(
        torch.tensor(_identity_physical(), dtype=torch.float32, device=device), bmin, span
    )

    init = torch.tensor(np.stack(init_params_phys_list), dtype=torch.float32, device=device)
    T = init.shape[0]
    params_norm = _normalize_t(init, bmin, span).clone().detach()
    params_norm.requires_grad_(True)
    optimizer = _Adam(params_norm, lr)

    best_cost_t = torch.full((T,), -float("inf"), device=device)
    best_norm = params_norm.detach().clone()
    last_best = np.full(T, -np.inf)
    no_improve = np.zeros(T, dtype=np.int64)
    abs_tol, patience, sync_every = 1e-6, 40, 15
    prev_sync_best = np.full(T, -np.inf)  # -inf first time: nothing is judged hopeless yet

    # Forward = normalized params -> (T,) cost. The per-iter cost is launch-bound
    # (dozens of small kernels: matrix build + sample + blok scatter), so the
    # whole forward is a torch.compile target. Opt-in (FFS_ALLINEATE_COMPILE=1)
    # while it's validated for speed on real GPUs; the sync / early-stop break
    # live outside it, so they don't fragment the compiled graph.
    def _forward(pn: Tensor) -> Tensor:
        return batched_cost_fn(p2m_b(_denormalize_t(pn, bmin, span)))

    use_compile = compile_fwd or os.environ.get("FFS_ALLINEATE_COMPILE") == "1"
    forward = torch.compile(_forward) if use_compile else _forward

    # The trials are independent rows, so the backward can be taken a slice at a
    # time and Adam still sees the same gradient -- autograd accumulates into the
    # leaf. It has to be: a grad-enabled sample retains every gather chunk's
    # saved tensors until backward, so one step over all T trials at full match
    # -point count is the largest allocation the whole alignment makes (it is
    # what OOM'd a 16 GB card at -interp cubic -tbest 16). Cost fns that don't
    # publish a limit (the full-volume ones) keep the single-shot path.
    tchunk = min(T, limit()) if limit is not None else T

    def _cost_and_grad() -> Tensor:
        """Forward+backward over all T trials, in slices that fit; returns (T,)."""
        if tchunk >= T:
            cost = forward(params_norm)
            if cost.requires_grad:  # all trials off the base: constant, no graph
                (-cost.sum()).backward()
            return cost.detach()
        parts = []
        for s0 in range(0, T, tchunk):
            c = forward(params_norm[s0 : s0 + tchunk])
            if c.requires_grad:
                (-c.sum()).backward()
            parts.append(c.detach())
        return torch.cat(parts)

    pbar = _tqdm_bar(range(n_iters), total=n_iters, desc=desc, disable=verb < 1)
    for it in pbar:
        optimizer.zero_grad()
        with torch.no_grad():
            params_norm.data[:, ~free_mask] = identity_norm[~free_mask]
            params_norm.data.clamp_(0.0, 1.0)
        cand_norm = params_norm.detach().clone()
        cost = _cost_and_grad()  # (T,)
        if params_norm.grad is not None:
            params_norm.grad.data[:, ~free_mask] = 0.0
        optimizer.step()

        with torch.no_grad():
            cur = cost.detach()
            improved = cur > best_cost_t
            best_norm = torch.where(improved[:, None], cand_norm, best_norm)
            best_cost_t = torch.maximum(best_cost_t, cur)

        if it % sync_every == 0 or it == n_iters - 1:
            bc = best_cost_t.detach().cpu().numpy()
            finite = np.isfinite(last_best)
            lb = np.where(finite, last_best, 0.0)  # avoid -inf+inf -> nan in the unused branch
            thr = np.where(finite, lb + np.maximum(abs_tol, rel_tol * np.abs(lb)), -np.inf)
            imp = bc > thr
            last_best = np.where(imp, bc, last_best)
            no_improve = np.where(imp, 0, no_improve + sync_every)
            trace = _cost_trace.get()
            if trace is not None:
                # Only at the sync points: Adam deliberately runs ahead of the
                # host, and a per-iteration record would sync every step and
                # slow down the path it is supposed to be observing.
                trace.record(it, (it + 1) * T, float(bc.max()), step_costs=cur)
            movie = _movie.get()
            if movie is not None and movie.tick():
                t_best = int(bc.argmax())
                movie.capture(
                    _denormalize_t(best_norm[t_best].clamp(0.0, 1.0), bmin, span),
                    f"{desc} it {it}{movie.trial_tag(t_best, T)}  cost {float(bc[t_best]):.6f}",
                )
            if tqdm is not None and verb >= 1:
                pbar.set_postfix_str(f"best={bc.max():.6f}")

            # The stage runs to its cap unless EVERY trial is flat, and two
            # different things stop that happening. On five skull-stripped
            # subjects it was ten trials creeping by just over the tolerance,
            # each resetting its own counter -- that one is the caller's
            # `rel_tol` to answer, and a blurred stage asks for a looser one
            # because its job is to land inside the next stage's capture basin,
            # not to converge. On the benchmark anat pair it was a single
            # straggler: while the best of eleven trials sat flat from iteration
            # 105, one trial climbed steadily from 0.14 to 0.22 for the whole
            # 300, a gain far above any tolerance, and never plateaued.
            #
            # That straggler was 0.98 behind the leader and gaining 6.7e-4 per
            # iteration -- some 2400 iterations from catching it. A trial that
            # cannot reach the incumbent before the budget ends cannot change
            # the answer, so it does not get a vote on when to stop. The bound
            # is its own recent climb extrapolated over the iterations that
            # remain, which is generous (Adam decelerates), and it only ever
            # stops us waiting -- a trial's own result is never altered.
            climb = np.maximum(bc - prev_sync_best, 0.0) / sync_every
            prev_sync_best = bc.copy()
            reachable = bc + climb * (n_iters - it)
            leader = bc.max()
            hopeless = reachable < leader - np.maximum(abs_tol, rel_tol * abs(leader))
            if bool(((no_improve >= patience) | hopeless).all()):
                break

    best_phys = _denormalize_t(best_norm.clamp(0.0, 1.0), bmin, span).detach().cpu().numpy()
    return best_phys, best_cost_t.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Refinement: Powell (derivative-free, final polish)
# ---------------------------------------------------------------------------


def _make_powell_cost(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None,
    ctx: CostContext,
    voxdims: tuple[float, float, float],
    param_bounds: np.ndarray,
    free_mask: np.ndarray,
    fixed_norm: np.ndarray,
    device: torch.device,
    counter: list | None = None,
    pbar=None,
    matrix_cost_fn=None,
):
    """Create a closure for scipy Powell (avoids kwargs issue).

    ``matrix_cost_fn``, when given, maps a (4,4) matrix to a scalar cost (higher
    == better) and replaces the full-grid path (subsampled blok refinement).
    """
    p2m = _p2m_fns()[0]  # pivot read once, outside any trace

    best_seen = [-float("inf")]

    def cost_fn(x_free_norm: np.ndarray) -> float:
        # Clamp to [0,1] — Powell can overshoot, producing garbage warps
        x_clamped = np.clip(x_free_norm, 0.0, 1.0)

        full_norm = fixed_norm.copy()
        full_norm[free_mask] = x_clamped
        params_phys = _denormalize(full_norm, param_bounds)

        params_t = torch.tensor(params_phys, dtype=torch.float32, device=device)
        matrix = p2m(params_t)

        with torch.no_grad():
            if matrix_cost_fn is not None:
                cost = matrix_cost_fn(matrix)
            else:
                # zero_outside (AFNI outval=0) during optimization — see _eval_candidates.
                warped = apply_affine_interp(
                    source, matrix, ctx.interp, base.shape, zero_outside=True
                )
                cost = _compute_cost(base, warped, weight, ctx, voxdims, matrix=matrix)

        val = -cost.item()

        if counter is not None:
            counter[0] += 1
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix_str(f"cost={-val:.6f}")

        trace = _cost_trace.get()
        if trace is not None:
            # Powell probes are not monotone -- a line search is meant to
            # overshoot -- so the running max is tracked here rather than read
            # off the optimiser, which never exposes it.
            best_seen[0] = max(best_seen[0], -val)
            trace.record(
                counter[0] if counter else 0,
                counter[0] if counter else 0,
                best_seen[0],
                step_costs=[-val],
            )

        movie = _movie.get()
        if movie is not None and movie.tick():
            # The probe itself, not the best so far: a line search is meant to
            # overshoot, and watching it do so is the point of showing the polish.
            movie.capture_residual(matrix, f"eval {counter[0] if counter else 0}  cost {-val:.6f}")

        return val

    return cost_fn


def _refine_powell(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None,
    init_params_phys: np.ndarray,
    config: AffineAlignConfig,
    ctx: CostContext,
    voxdims: tuple[float, float, float],
    bounds: np.ndarray,
    device: torch.device,
    verb: int = 1,
    initial_step: float = 0.066,
    ftol: float = 1e-4,
    maxfev: int = 500,
    desc: str = "Powell",
    cost_fn=None,
) -> tuple[np.ndarray, float]:
    """Refine parameters using Powell's method (derivative-free).

    GPU-accelerated cost evaluation; only the optimizer loop is CPU.
    Parameters normalized to [0,1] for proper scaling.
    Clamped to [0,1] to prevent wild line search overshoots.

    Returns:
        (params_phys, cost): refined params and final cost.
    """
    free_mask = _get_free_mask(config.dof)
    nfree = int(free_mask.sum())

    identity_norm = _normalize(_identity_physical(), bounds)
    fixed_norm = identity_norm.copy()

    init_norm = _normalize(init_params_phys, bounds)
    x0 = np.clip(init_norm[free_mask], 0.0, 1.0)  # clamp to valid range

    # Set up progress bar and counter
    counter = [0]
    pbar = None
    if tqdm is not None and verb >= 1:
        pbar = tqdm(total=maxfev, desc=desc, file=sys.stderr, leave=True, ncols=80)

    powell_cost = _make_powell_cost(
        base,
        source,
        weight,
        ctx,
        voxdims,
        bounds,
        free_mask,
        fixed_norm,
        device,
        counter=counter,
        pbar=pbar,
        matrix_cost_fn=cost_fn,
    )

    # Powell with bounds to keep params in [0,1]
    param_bounds_01 = [(0.0, 1.0)] * nfree

    start_cost = -powell_cost(x0)  # cost at the incoming (refined) params

    result = minimize(
        powell_cost,
        x0,
        method="Powell",
        bounds=param_bounds_01,
        options={
            "maxfev": maxfev,
            "ftol": ftol,
            "direc": np.eye(nfree) * initial_step,
        },
    )

    if pbar is not None:
        pbar.close()

    final_cost = -result.fun
    # Powell's line search can drift out of a narrow basin and converge to a
    # worse point than it started (seen with the peaky lpc/blok surface). Never
    # return worse than the start — the polish must only ever help.
    if final_cost < start_cost:
        if verb >= 1:
            print(
                f"    {desc}: kept pre-polish (start={start_cost:.6f} "
                f">= powell={final_cost:.6f}, {counter[0]} evals)"
            )
        return init_params_phys.copy(), start_cost

    full_norm = fixed_norm.copy()
    full_norm[free_mask] = np.clip(result.x, 0.0, 1.0)
    params_phys = _denormalize(full_norm, bounds)

    if verb >= 1:
        # Report the gain, not just the endpoint: the polish costs a few hundred
        # cost evaluations, and "accepted" is not the same as "worth it" -- on a
        # same-modality pair the improvement is often in the 6th decimal.
        gain = final_cost - start_cost
        print(
            f"    {desc}: cost={final_cost:.6f} (start={start_cost:.6f}, "
            f"gain={gain:+.2e}, {counter[0]} evals)"
        )

    return params_phys, final_cost


def _refine_cobyqa(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None,
    init_params_phys: np.ndarray,
    config: AffineAlignConfig,
    ctx: CostContext,
    voxdims: tuple[float, float, float],
    bounds: np.ndarray,
    device: torch.device,
    verb: int = 1,
    initial_tr_radius: float = 0.06,
    final_tr_radius: float = 1e-4,
    maxfev: int = 400,
    desc: str = "COBYQA",
    cost_fn=None,
) -> tuple[np.ndarray, float]:
    """Refine parameters with COBYQA (quadratic trust-region, Powell/NEWUOA family).

    Builds a local quadratic surrogate in the normalized [0, 1] free subspace
    using ``2*n + 1`` initial points and 1 evaluation per step, converging a
    close-starting alignment in ~70-150 evaluations instead of ~2,000+ for
    2-stage CMA-ES + Powell.
    """
    free_mask = _get_free_mask(config.dof)
    nfree = int(free_mask.sum())

    identity_norm = _normalize(_identity_physical(), bounds)
    fixed_norm = identity_norm.copy()

    init_norm = _normalize(init_params_phys, bounds)
    x0 = np.clip(init_norm[free_mask], 0.0, 1.0)

    counter = [0]
    pbar = None
    if tqdm is not None and verb >= 1:
        pbar = tqdm(total=maxfev, desc=desc, file=sys.stderr, leave=True, ncols=80)

    cobyqa_cost = _make_powell_cost(
        base,
        source,
        weight,
        ctx,
        voxdims,
        bounds,
        free_mask,
        fixed_norm,
        device,
        counter=counter,
        pbar=pbar,
        matrix_cost_fn=cost_fn,
    )

    param_bounds_01 = [(0.0, 1.0)] * nfree
    start_cost = -cobyqa_cost(x0)

    result = minimize(
        cobyqa_cost,
        x0,
        method="COBYQA",
        bounds=param_bounds_01,
        options={
            "maxfev": maxfev,
            "initial_tr_radius": initial_tr_radius,
            "final_tr_radius": final_tr_radius,
        },
    )

    if pbar is not None:
        pbar.close()

    final_cost = -float(result.fun)
    if not math.isfinite(final_cost) or final_cost < start_cost:
        if verb >= 1:
            print(
                f"    {desc}: kept start (start={start_cost:.6f} "
                f">= cobyqa={final_cost:.6f}, {counter[0]} evals)"
            )
        return init_params_phys.copy(), start_cost

    full_norm = fixed_norm.copy()
    full_norm[free_mask] = np.clip(result.x, 0.0, 1.0)
    params_phys = _denormalize(full_norm, bounds)

    if verb >= 1:
        gain = final_cost - start_cost
        print(
            f"    {desc}: cost={final_cost:.6f} (start={start_cost:.6f}, "
            f"gain={gain:+.2e}, {counter[0]} evals)"
        )

    return params_phys, final_cost


# ---------------------------------------------------------------------------
# Stage 3: Progressive refinement
# ---------------------------------------------------------------------------


def _blur_rel_tol() -> float:
    """Plateau tolerance for a BLURRED refinement stage.

    Its own knob (FFS_ALLINEATE_BLUR_RTOL) because it is the one number in the
    stage ladder that trades wall time against nothing measurable, and the
    measurement that set it was made on one class of data -- see the comment at
    the call site for the five-subject sweep that picked 1e-3.
    """
    return float(os.environ.get("FFS_ALLINEATE_BLUR_RTOL", "1e-3"))


# Rotation (degrees) off the base grid under which -source_sampling auto reads the source's
# own voxels.
_GRID_ALIGNED_DEG = 7.0


def _voxel_jitter(points_xyz: Tensor) -> Tensor:
    """Fixed uniform offsets within +-half a voxel, one per point."""
    g = torch.Generator(device="cpu").manual_seed(0x0A11)
    return (torch.rand(points_xyz.shape, generator=g) - 0.5).to(points_xyz)


def _source_sampled_cost(
    cost: Callable[[Tensor], Tensor], voxdims: tuple[float, float, float], device: torch.device
) -> Callable[[Tensor], Tensor]:
    """Score source points in the base while keeping the usual rigid pull parameters."""
    # The voxel linear part is D^-1 R D. Its inverse is D^-2 L.T D^2,
    # including on anisotropic grids. No per-trial solve or host sync.
    squared = torch.tensor(voxdims, device=device, dtype=torch.float32).square()
    ratio = squared / squared[:, None]

    @wraps(cost)  # Preserve the sampled cost’s grad_batch_limit for Adam.
    def score(matrices: Tensor) -> Tensor:
        linear = matrices[:, :3, :3].transpose(1, 2) * ratio
        shift = -(linear @ matrices[:, :3, 3:])
        inverse = torch.cat([torch.cat([linear, shift], dim=2), matrices[:, 3:]], dim=1)
        return cost(inverse)

    return score


def _sharp_evidence(
    cost: Callable[[Tensor], Tensor], trials, starts: slice, device: torch.device
) -> tuple[float, float, float]:
    """Probe the sharp candidates before refinement can move a good start away."""
    poses = torch.as_tensor(np.stack([p for _, p in trials]), device=device, dtype=torch.float32)
    with torch.no_grad():
        scores = cost(_p2m_fns()[1](poses))
        lo, hi = torch.aminmax(scores)
        # An inverse match at a header/cmass start can be real tissue contrast
        # even when every blurred trial has chased a stronger positive outline.
        initial = scores[starts]
        anchor = initial.max() if initial.numel() else scores.new_zeros(())
        positive, inverse, anchored = torch.stack([-lo, hi, anchor]).cpu().tolist()
    return positive, inverse, anchored


def _refine_progressive(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None,
    trial_params_list: list[np.ndarray],
    config: AffineAlignConfig,
    ctx: CostContext,
    voxdims: tuple[float, float, float],
    bounds: np.ndarray,
    device: torch.device,
    verb: int = 1,
    sample: SampleSet | None = None,
    skip_blur: bool = False,
    late_seeds: list[np.ndarray] | tuple = (),
    out_trials: list | None = None,
) -> tuple[np.ndarray, float]:
    """Progressive multi-resolution refinement: Adam (GPU) + Powell polish.

    Blur pyramid (full resolution throughout — NO decimation):
      - Blurred stage: smooth base+source (σ≈2 vox) → wide basin, all trials
      - Sharp stage: full resolution → Adam, deduplicate to best trial
      - Powell polish on best

    AFNI widens the capture basin by *smoothing* both images and shrinking the
    blur across passes (3dAllineate ``smooth_radius_*``), never by downsampling:
    decimation changes the blok lattice geometry and aliases the cost surface,
    which for the local-Pearson costs drove the optimiser away from the true
    basin. For the blok costs the blok radius is inflated by the blur radius
    (AFNI ``rad=sqrt(blokrad^2+smooth^2)``) so the now-correlated neighbours
    don't dominate the within-blok variance.

    ``late_seeds`` (the start poses: identity residual, the other start) skip the
    blurred stage and join at the first sharp one, so the winner is picked on the
    unblurred cost. AFNI does the same with its null set (identity + cmass, appended
    to the candidates before the fine pass, fineblur 0). It matters for inverse
    contrast: blurred lpc between an EPI and a stripped T1 is inverted -- on ds002785
    the wrong pose scores better than the right one at every blur from 5 to 8 mm,
    in AFNI's cost as in ours -- so a good start sent through the blur is walked
    away from the answer before the sharp cost, which ranks it 50x better, can see it.

    ``out_trials``, when given, receives every (cost, params) of the last stage,
    best first, before the polish -- the resolution ladder carries runners-up on.

    Returns:
        (params, cost): the (12,) best refined parameters (physical units) and
        the best cost achieved (the in-mask sampled cost for blok costs).
    """
    free_mask = _get_free_mask(config.dof)
    trials = [(0.0, p.copy()) for p in trial_params_list]
    late = [(0.0, np.asarray(p, dtype=np.float64).copy()) for p in late_seeds]

    vmean = sum(voxdims) / 3.0

    def _stage_blokrad(sigma_vox: float) -> float | None:
        if ctx.blokrad_mm is None or sigma_vox <= 0.0:
            return ctx.blokrad_mm
        return math.sqrt(ctx.blokrad_mm**2 + (sigma_vox * vmean) ** 2)

    # Subsampled blok cost: evaluate lpa/lpc on the fixed point set in ``sample``
    # (point-wise warp + point blok lattice), so each iteration is O(M) instead
    # of O(all voxels). Only for the blok costs; other costs keep the full grid.
    if ctx.name not in _BLOK_COSTS:
        sample = None

    # A thin slab's cut faces are missing data. Holding its own tissue points
    # fixed avoids treating the zero padding as two strong anatomical edges.
    reverse = None
    if (
        sample is not None
        and config.cost.lower().startswith("auto")
        and config.dof == "rigid"
        and config.base_mask is None
        and ctx.small_source
        and ctx.src_cov is not None
    ):
        reverse = _build_sample_set(
            source, ctx.src_cov, voxdims, config.n_match, ctx.bloktype, device
        )

    use_native = [ctx.native is not None]

    def _pick_sampling(params):
        # The grid bias needs the grids lined up, which is a matter of rotation: a few
        # degrees spread the sub-voxel offsets across the head. Past that native gains
        # nothing, and a little is lost to interpolating the base.
        if config.source_sampling == "auto" and ctx.native is not None:
            use_native[0] = float(np.linalg.norm(params[3:6])) < _GRID_ALIGNED_DEG

    if trials:
        _pick_sampling(trials[0][1])

    def _stage_cost(fixed, moving, radius, samp, stage_ctx):
        # A volume sampled at a whole-voxel offset passes its noise through, and between
        # voxels averages it; a smoother source correlates better, so the cost favours
        # the half-voxel offsets around wherever the two grids line up, which is where
        # a fit with good headers starts. Two T1s 0.5 degrees apart ended 0.2-0.6 mm
        # off, 5 degrees apart 0.02 mm (synthbench, 2026-12-18). So under
        # -source_sampling native the points are spread within their voxels, which
        # meets every offset at any pose, and the source's own voxels are read rather
        # than a copy already resampled (and so already half smoothed) onto the base.
        native = ctx.native if moving is source and use_native[0] else None
        xyz, to_stage = samp.points_xyz, None
        if samp is reverse:
            fixed, moving = moving, fixed
        pts, bs = fixed.reshape(-1)[samp.idx_flat], samp.blokset(radius, device)
        if native is not None:
            xyz = xyz + _voxel_jitter(xyz)
            here = torch.eye(4, device=xyz.device)
            if samp is reverse:
                fixed, here = native, ctx.native_from_opt
            else:
                moving, to_stage = native, ctx.native_from_opt
            pts = sample_affine_at_points_batched(
                fixed, here[None].to(xyz), xyz, zero_outside=True, interp="linear"
            )[0]
        if samp is reverse:
            # The slab's own points are fixed here, so its outline is the one that
            # correlates positively. Skipping this left -lpc_edge off on exactly the
            # final rung a slab is refined on (synthbench MSC06: 1.05 mm vs 0.19 mm).
            src_ctx = replace(stage_ctx, edge_mm=stage_ctx.src_edge_mm)
            pts, bs = _lpc_edge_adjust(src_ctx, samp.points_xyz, pts, bs)
        else:
            pts, bs = _lpc_edge_adjust(stage_ctx, samp.points_xyz, pts, bs)
        cost = _batched_sampled_cost(moving, xyz, pts, samp.weight_s, bs, stage_ctx, to_stage)
        return _source_sampled_cost(cost, voxdims, device) if samp is reverse else cost

    if reverse is not None:
        # Only abandon slab sampling when the base actually offers a signal.
        # With both weak, sampling the slab keeps its tissue visible as the
        # optimizer moves away from the original footprint.
        def strength(samp):
            probe = _stage_cost(base, source, ctx.blokrad_mm, samp, ctx)
            return max(_sharp_evidence(probe, trials + late, slice(0, 0), device)[:2])

        source_peak = strength(reverse)
        if source_peak < _WEAK_FIT_COST <= strength(sample):
            reverse = None
        else:
            sample = reverse
        if verb >= 1:
            side = "source" if reverse is not None else "base"
            print(f"  Slab evidence {source_peak:.4f}, refining on {side} points")

    # Fast single-pass path for -onepass (or explicit -optimizer cobyqa):
    # When the caller declares small motion (-onepass), there is no coarse
    # multi-trial batch to amortize GPU launches across, so 2-stage CMA-ES +
    # Powell spends ~2,000+ evaluations where a quadratic trust-region solver
    # (COBYQA, Powell's NEWUOA successor) converges directly at full resolution
    # in ~70-150 evaluations.
    auto_cobyqa = config.optimizer == "auto" and not config.twopass and sample is not None
    if (config.optimizer == "cobyqa" or auto_cobyqa) and (
        config.adam_iters_1x > 0 or config.powell_maxfev > 0
    ):
        candidates = trials + late
        nfree = int(free_mask.sum())
        if config.powell_maxfev > 0:
            cobyqa_maxfev = max(config.powell_maxfev, 50 * nfree)
        else:
            cobyqa_maxfev = max(2 * nfree + 1, config.adam_iters_1x * 2)
        if verb >= 1:
            domain = "full grid" if sample is None else f"{sample.idx_flat.numel()} pts"
            print(f"  Full resolution ({base.shape}, {domain}, {len(candidates)} trials, cobyqa):")
        trace = _cost_trace.get()
        if trace is not None:
            trace.set_stage(0, "COBYQA")
        movie = _movie.get()
        if movie is not None:
            movie.stage("Full resolution")

        def cobyqa_objective():
            # None selects the full-grid objective in _make_powell_cost.
            if sample is None:
                return None
            batch_fn = _stage_cost(base, source, ctx.blokrad_mm, sample, ctx)

            def single_fn(matrix: Tensor) -> Tensor:
                return batch_fn(matrix[None])[0]

            return single_fn

        single_fn = cobyqa_objective()
        refined_c: list[tuple[float, np.ndarray]] = []
        for ti, (_, p_init) in enumerate(candidates):
            p_out, c_out = _refine_cobyqa(
                base,
                source,
                weight,
                p_init,
                config,
                ctx,
                voxdims,
                bounds,
                device,
                verb=verb,
                initial_tr_radius=0.06,
                final_tr_radius=1e-4,
                maxfev=cobyqa_maxfev,
                desc="COBYQA" if len(candidates) == 1 else f"COBYQA T{ti}",
                cost_fn=single_fn,
            )
            # 3dAllineate restarts its final NEWUOA from the converged point with a fresh
            # 0.0666 trust region (3dAllineate.c, the "Finalish" refinal pass, on by
            # default): a trust-region model that collapsed early gets rebuilt. One solve
            # alone stopped short on a crossalign pair, 0.54 deg from 3dAllineate.
            # _refine_cobyqa keeps its start when it cannot improve on it.
            p_out, c_out = _refine_cobyqa(
                base,
                source,
                weight,
                p_out,
                config,
                ctx,
                voxdims,
                bounds,
                device,
                verb=verb,
                initial_tr_radius=0.0666,
                final_tr_radius=1e-4,
                maxfev=cobyqa_maxfev,
                desc="COBYQA restart" if len(candidates) == 1 else f"COBYQA restart T{ti}",
                cost_fn=single_fn,
            )
            refined_c.append((c_out, p_out))
        refined_c.sort(key=lambda item: -item[0])
        best_cost, best_params = refined_c[0]
        if out_trials is not None:
            out_trials.extend((c, p.copy()) for c, p in refined_c)
        if movie is not None:
            movie.capture(best_params, f"cobyqa  cost {best_cost:.6f}", pinned=True)

        # +ZZ: drop combination terms and finish on pure lpc/lpa.
        if ctx.micho is not None and ctx.micho_zfinal:
            if verb >= 1:
                print(f"    +ZZ: finishing on pure {ctx.name} (combination terms dropped)")
            ctx.micho = None
            if config.powell_maxfev > 0:
                best_params, best_cost = _refine_cobyqa(
                    base,
                    source,
                    weight,
                    best_params,
                    config,
                    ctx,
                    voxdims,
                    bounds,
                    device,
                    verb=verb,
                    initial_tr_radius=0.02,
                    final_tr_radius=1e-4,
                    maxfev=cobyqa_maxfev,
                    desc="COBYQA +ZZ",
                    cost_fn=cobyqa_objective(),
                )
            else:
                with torch.no_grad():
                    _m = _p2m_fns()[0](
                        torch.tensor(best_params, dtype=torch.float32, device=device)
                    )
                    _w = apply_affine_interp(source, _m, ctx.interp, base.shape, zero_outside=True)
                    best_cost = float(_compute_cost(base, _w, weight, ctx, voxdims, matrix=_m))
                    del _w
        return best_params, best_cost

    # Stages: (sigma_vox, n_iters, lr, dedup_after). A blurred basin-widening
    # stage first (only when the volume is big enough for blurring to matter),
    # then the sharp full-resolution stage. Translations stay in full-grid
    # voxels throughout (no bound rescaling), since we never decimate.
    #
    # All stages use the full match-point set: refinement is launch-bound (each
    # Adam iteration is dominated by kernel-launch / autograd overhead, ~constant
    # for ≳300k points), so a per-stage point ramp bought no speed and only made
    # the blur trajectories noisier (changing how many trials survived dedup).
    stages: list[tuple[float, int, float, bool]] = []
    if min(base.shape) > 16 and not skip_blur:
        # ``skip_blur``: the ladder already ran the basin-widening stage on the
        # coarse work grid, and re-running it here would throw away that answer's
        # precision before the sharp stage ever sees it.
        stages.append((2.0, config.adam_iters_2x, config.adam_lr_2x, True))
    stages.append((0.0, config.adam_iters_1x, config.adam_lr, False))

    cma_state: dict = {}  # CMA-ES covariance carried between resolution stages
    for si, (sigma_vox, n_iters, lr, dedup_after) in enumerate(stages):
        if sigma_vox == 0.0 and reverse is not None and si > 0 and config.twopass:
            # The blurred reverse fit can lose a good forward basin. Let the
            # sharp cost see the leading forward poses as well as both starts.
            late.extend((0.0, p.copy()) for p in trial_params_list[:3])
        if sigma_vox == 0.0 and late:
            trials = trials + late
            late = []
            # the CMA covariance was learned for the carried trials, not these
            cma_state.clear()
        if not trials:
            continue
        if sigma_vox == 0.0:
            _pick_sampling(trials[0][1])  # after the blurred stage has moved them
        if sigma_vox > 0.0:
            base_s = _separable_smooth_3d(base, sigma_vox)
            source_s = _separable_smooth_3d(source, sigma_vox)
            label = f"Blur σ={sigma_vox:g}vox"
            # The movie's caption font is a bitmap one -- σ draws as a box.
            movie_label = f"blur {sigma_vox:g} vox"
        else:
            base_s, source_s = base, source
            label = movie_label = "Full resolution"
        blokrad_stage = _stage_blokrad(sigma_vox)
        stage_ctx = _blurred_ctx(ctx) if sigma_vox > 0.0 else ctx

        trace = _cost_trace.get()
        if trace is not None:
            trace.set_stage(si, label)
        movie = _movie.get()
        if movie is not None:
            movie.stage(movie_label)

        if verb >= 1:
            npts = f", {sample.idx_flat.numel()} pts" if sample is not None else ""
            print(f"  {label} ({base_s.shape}{npts}, {len(trials)} trials):")

        if sample is not None:
            # All trials in one batched Adam — T× the work per launch.
            bcost = _stage_cost(base_s, source_s, blokrad_stage, sample, stage_ctx)
            stage_opt = _pick_optimizer(
                config.optimizer,
                sample.idx_flat.numel(),
                len(trials),
                int(_get_free_mask(config.dof).sum()),
            )
            if verb >= 2:
                print(f"    optimizer={stage_opt} ({len(trials)} trials)")
            if stage_opt == "cmaes":
                # Stage-aware search scale. A stage blurred to sigma_vox cannot
                # see structure finer than its blur, so converging the parameters
                # tighter than that is pure waste -- and it was most of the cost:
                # the blur stage was spending 293 generations to the full-res
                # stage's 47. Conversely the full-res stage starts from the blur
                # stage's answer, so it wants a narrow initial sigma, not a wide
                # one. Both scale off the same blur level.
                out_phys, out_costs = _refine_cmaes_batched(
                    [p for _, p in trials],
                    config,
                    bounds,
                    device,
                    bcost,
                    verb=verb,
                    n_iters=n_iters,
                    desc=f"S{si}",
                    sigma0=0.05 if sigma_vox > 0 else 0.03,
                    sigma_min=2e-4 * (1.0 + 8.0 * sigma_vox),
                    state=cma_state,
                )
            elif stage_opt == "pattern":
                out_phys, out_costs = _refine_pattern_batched(
                    [p for _, p in trials],
                    config,
                    bounds,
                    device,
                    bcost,
                    verb=verb,
                    n_iters=n_iters,
                    desc=f"S{si}",
                )
            else:
                out_phys, out_costs = _refine_adam_batched(
                    [p for _, p in trials],
                    config,
                    bounds,
                    device,
                    bcost,
                    verb=verb,
                    n_iters=n_iters,
                    lr=lr,
                    desc=f"S{si}",
                    compile_fwd=config.compile,
                    # A blurred stage only has to hand the next one a starting
                    # point inside its capture basin, so chasing gains the sharp
                    # stage will overwrite is wasted: five subjects spent 55-70%
                    # of the blur stage earning 3e-5 to 1.4e-4, and four of the
                    # five ran to the iteration cap because a trial creeping by
                    # just over the sharp stage's tolerance kept resetting the
                    # plateau counter. The sharp stage keeps that tolerance,
                    # because there the gain IS the answer.
                    #
                    # 1e-3 and not looser: at 1e-2 the blur stage stops 36
                    # iterations sooner and hands the difference straight to the
                    # sharp stage (S1 233 -> 237 generations), for no wall time
                    # and a worse worst case (+3.4e-4 against +1.6e-4 by a
                    # referee outside the loop).
                    rel_tol=_blur_rel_tol() if sigma_vox > 0.0 else 1e-4,
                )
            refined = [(float(out_costs[t]), out_phys[t]) for t in range(len(trials))]
        else:
            refined = []
            for i, (_, params) in enumerate(trials):
                params_out, cost = _refine_adam_normalized(
                    base_s,
                    source_s,
                    weight,
                    params,
                    config,
                    stage_ctx,
                    voxdims,
                    bounds,
                    device,
                    verb=verb,
                    n_iters=n_iters,
                    lr=lr,
                    desc=f"S{si} T{i}",
                    blokrad_mm=blokrad_stage,
                )
                refined.append((cost, params_out))
        refined.sort(key=lambda c: -c[0])
        if verb >= 2:
            for c, p in refined:
                print(
                    f"    cost {c:+.4f}  shift ({p[0]:+.1f},{p[1]:+.1f},{p[2]:+.1f}) vox  "
                    f"rot ({p[3]:+.1f},{p[4]:+.1f},{p[5]:+.1f})  "
                    f"scale ({p[6]:.3f},{p[7]:.3f},{p[8]:.3f})"
                )
        if movie is not None:
            movie.capture(refined[0][1], f"best of {len(refined)}  cost {refined[0][0]:.6f}", True)

        if dedup_after:
            # Keep the best plus any trial not too close to a better one, so the
            # sharp stage still explores distinct basins.
            trials = [refined[0]]
            for j in range(1, len(refined)):
                nj = _normalize(refined[j][1], bounds)
                too_close = any(
                    np.max(np.abs(nj[free_mask] - _normalize(pk, bounds)[free_mask])) < 0.02
                    for _, pk in trials
                )
                if not too_close:
                    trials.append(refined[j])
        else:
            trials = refined

        if sigma_vox > 0.0:
            del base_s, source_s

    best_cost, best_params = trials[0]
    if out_trials is not None:
        out_trials.extend((c, p.copy()) for c, p in trials)

    # AFNI's +ZZ: the combination widened the basin and got us here, but the
    # answer we want is the pure lpc/lpa optimum, so drop the extra terms before
    # the final pass. Mutating ctx is deliberate — every cost closure captures ctx
    # and nothing else, so this switches all of them at once.
    #
    # This must stay OUTSIDE the polish block. It used to live inside it, so
    # -fast / -superfast (which set powell_maxfev=0) silently returned the
    # *combined* optimum for a +ZZ cost — the one thing +ZZ exists to avoid.
    if ctx.micho is not None and ctx.micho_zfinal:
        if verb >= 1:
            print(f"    +ZZ: finishing on pure {ctx.name} (combination terms dropped)")
        ctx.micho = None
        if config.powell_maxfev <= 0:
            # Nothing downstream will re-optimize, so the reported cost must at
            # least be the pure one the caller asked for, not the combined one.
            with torch.no_grad():
                _m = _p2m_fns()[0](torch.tensor(best_params, dtype=torch.float32, device=device))
                _w = apply_affine_interp(source, _m, ctx.interp, base.shape, zero_outside=True)
                best_cost = float(_compute_cost(base, _w, weight, ctx, voxdims, matrix=_m))
                del _w

    # --- Powell polish (single pass, tighter convergence) ---
    if config.powell_maxfev > 0:
        trace = _cost_trace.get()
        if trace is not None:
            trace.set_stage(len(stages), "Powell polish")
        movie = _movie.get()
        if movie is not None:
            movie.stage("Powell polish")
        if verb >= 1:
            print("  Powell polish (full resolution):")

        polish_cost_fn = None
        if sample is not None:
            polish_batch = _stage_cost(base, source, ctx.blokrad_mm, sample, ctx)

            def polish_cost_fn(matrix: Tensor) -> Tensor:
                return polish_batch(matrix[None])[0]

        best_params, best_cost = _refine_powell(
            base,
            source,
            weight,
            best_params,
            config,
            ctx,
            voxdims,
            bounds,
            device,
            verb=verb,
            initial_step=0.033,
            ftol=1e-4,
            maxfev=config.powell_maxfev,
            desc="Polish",
            cost_fn=polish_cost_fn,
        )
        if movie is not None:
            movie.capture(best_params, f"polished  cost {best_cost:.6f}", pinned=True)

    return best_params, best_cost


# ---------------------------------------------------------------------------
# Grid transform computation
# ---------------------------------------------------------------------------


def _compute_grid_matrix(
    source_affine: np.ndarray,
    base_affine: np.ndarray,
    device: torch.device,
) -> Tensor:
    """Compute the voxel grid transform: base voxel → source voxel."""
    base_ijk2xyz = torch.from_numpy(base_affine.astype(np.float64)).float().to(device)
    source_xyz2ijk = plinalg.inv(
        torch.from_numpy(source_affine.astype(np.float64)).float().to(device)
    )
    return source_xyz2ijk @ base_ijk2xyz


def _plan_work_grid(
    base: Tensor,
    base_header: dict | None,
    source_header: dict | None,
    spec: str | float,
    device: torch.device,
    verb: int,
) -> tuple[Tensor, dict | None, Tensor | None]:
    """Choose the grid the optimisation runs on: never finer than either image.

    The alignment used to run on the base's grid unconditionally, which for the
    usual cross-modal case (1 mm anat base, 1.6-3 mm EPI source) means
    *upsampling* the EPI by 4-30x in voxel count and then paying for every cost
    evaluation at that inflated size. It buys nothing: interpolation invents no
    detail, and the transform can only be constrained by structure both images
    actually resolve, i.e. by the coarser of the two.

    So the search runs on a grid at the coarser spacing -- same FOV, same centre,
    same orientation (``affine.py:grid_from_dxyz``), only fewer samples -- and
    the fit is mapped back afterwards. That mapping is exact, not an
    approximation: the returned ``full_to_work`` right-multiplies the fitted
    matrix, whose *source* side is native-source voxels either way, so the final
    matrix, the reported DICOM parameters and the output volume are all in the
    caller's original base grid. When the two images already match in resolution
    (two hi-res anatomicals) nothing is decimated and this is a no-op.

    Returns ``(base_for_optimisation, header_for_it, full_to_work)``, with
    ``full_to_work`` None when the base grid is used as-is.
    """
    if base_header is None or source_header is None or "affine" not in base_header:
        return base, base_header, None
    if isinstance(spec, str) and spec.lower() in ("off", "none", "0"):
        return base, base_header, None

    base_vox = np.asarray(_voxdims_from_header(base_header), dtype=np.float64)
    if isinstance(spec, str):
        # The source's *finest* axis, not its coarsest: a 1.6x1.6x3 mm EPI still
        # resolves 1.6 mm in-plane, and throwing that away to match the slice
        # direction would cost real alignment accuracy.
        target = float(min(_voxdims_from_header(source_header)))
    else:
        target = float(spec)

    # Never upsample: an axis already coarser than the target keeps its spacing.
    dxyz = np.maximum(base_vox, target)
    if np.all(dxyz <= base_vox * 1.05):
        return base, base_header, None

    work_affine, work_shape = grid_from_dxyz(base_header["affine"], tuple(base.shape), dxyz)
    if min(work_shape) < 16:
        # Degenerate grid (a very thin slab, or a nonsense -work_dxyz); the
        # search needs enough samples for the blok lattice to mean anything.
        return base, base_header, None

    # Anti-alias before decimating -- lpc reads local structure, and aliased
    # high-frequency detail is exactly the kind of false structure it latches on
    # to. Sigma is per-axis in *base* voxels, so an anisotropic base is handled.
    factors = dxyz / base_vox
    sigma_xyz = tuple(float(max(0.0, 0.5 * (f - 1.0))) for f in factors)
    smoothed = (
        _separable_smooth_3d(base, (sigma_xyz[2], sigma_xyz[1], sigma_xyz[0]))
        if max(sigma_xyz) > 0.0
        else base
    )
    work_to_full = _compute_grid_matrix(base_header["affine"], work_affine, device)
    base_work = apply_affine(smoothed, work_to_full, work_shape, zero_outside=True)

    work_header = dict(base_header)
    work_header["affine"] = work_affine
    full_to_work = _compute_grid_matrix(work_affine, base_header["affine"], device)

    if verb >= 1:
        d = ", ".join(f"{v:.2f}" for v in dxyz)
        print(
            f"Optimisation grid: {tuple(base.shape)} -> {work_shape} at ({d}) mm "
            f"({base.numel() / max(1, int(np.prod(work_shape))):.1f}x fewer voxels)"
        )
    return base_work, work_header, full_to_work


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


@dataclass
class _GridSetup:
    """Everything the search needs, built for one optimisation grid.

    Built once normally, twice when the resolution ladder runs (see
    _plan_work_grid): the coarse pass and the blurred refinement on the work
    grid, the final sharp stage on the base's own grid. Which is why this is a
    function and not 200 lines inline -- the two grids must be prepared by
    exactly the same code, or the fit carried between them means different
    things on either side.
    """

    base: Tensor
    base_opt: Tensor
    source_opt: Tensor
    weight: Tensor | None
    weight_opt: Tensor | None
    align_matrix: Tensor
    cmass_matrix: Tensor
    cmass_shift: np.ndarray
    """The (dx, dy, dz) voxel shift baked into ``align_matrix``, for a caller that needs
    the placement before it (the movie's opening frame) or wants to report it."""
    crop_offset: tuple[int, int, int] | None
    ctx: CostContext
    voxdims: tuple[float, float, float]
    bounds: np.ndarray
    sample: SampleSet | None
    init_params: Tensor
    native_alternative: bool = False
    start_footprint: Tensor | None = None
    """Base voxels the source's field of view covered at the start pose (None: all)."""
    brain_weight: Tensor | None = None
    """The base-side weight before it was cut to ``start_footprint``."""
    search_shape: tuple[int, ...] | None = None
    """Grid whose size sets the translation range (see ``_shift_search_shape``)."""


def _prepare_grid(
    base: Tensor,
    base_header: dict | None,
    source_native: Tensor,
    source_header: dict | None,
    config: AffineAlignConfig,
    device: torch.device,
    verb: int,
    *,
    save_automask_path: str | None = None,
    save_weight_path: str | None = None,
    force_cross_grid: bool = False,
) -> _GridSetup:
    """Resample the source onto ``base``'s grid and build the cost machinery."""
    source_native = source_native.to(device)
    # Pre-resample the source onto the base grid, folding in the center-of-mass
    # (or manual) shift BEFORE resampling. Computing the shift on the native
    # volumes and baking it into the base→source map is what makes very different
    # FOVs/orientations work: resampling the source at its un-shifted position
    # samples wherever the base grid points, so when the brains are far apart in
    # scanner space the resample captures the *wrong* part of the source and the
    # cost can never recover — it just drifts back to that wrong place. With the
    # shift baked in, the source brain lands in the base FOV up front and the
    # optimiser is left only a small residual. ``align_matrix`` (base voxel →
    # source-native voxel, shift applied first) is carried through to the final
    # transform so the chain stays consistent.
    grid_matrix = None
    source_validity = None
    cross_grid = (
        base_header is not None
        and source_header is not None
        and (
            source_native.shape != base.shape
            or (
                "affine" in base_header
                and "affine" in source_header
                and not np.array_equal(base_header["affine"], source_header["affine"])
            )
        )
    )
    if force_cross_grid:
        # A decimated base is a different grid from the source by construction,
        # even in the rare case the shapes happen to match.
        cross_grid = True
    if config.init_matrix is not None:
        if base_header is None or source_header is None:
            raise ValueError("init_matrix needs both base and source headers")
        cross_grid = True
    if cross_grid:
        if verb >= 1:
            print(f"Resampling source {source_native.shape} to base grid {base.shape}")
        if config.init_matrix is not None:
            from .affine import dicom_matrix_to_voxel

            dicom = torch.as_tensor(np.asarray(config.init_matrix), dtype=torch.float32)
            grid_matrix = dicom_matrix_to_voxel(
                dicom, base_header["affine"], source_header["affine"]
            ).to(device)
        else:
            grid_matrix = _compute_grid_matrix(
                source_header["affine"], base_header["affine"], device
            )

    cmass_shift = np.zeros(3)
    if config.cmass_direct is not None:
        cmass_shift = np.asarray(config.cmass_direct, dtype=np.float64)
        if verb >= 1:
            t = cmass_shift
            print(f"  Direct cmass shift: dx={t[0]:.2f}, dy={t[1]:.2f}, dz={t[2]:.2f} voxels")
    elif config.cmass and config.init_matrix is None:
        if grid_matrix is not None and config.cmass_partial_frac > 0:
            assert base_header is not None and source_header is not None
            normals = _cmass_partial_normals(
                base,
                source_native.shape,
                base_header["affine"],
                source_header["affine"],
                config.cmass_partial_frac,
            )
        else:
            normals = []
        if normals:
            assert base_header is not None and source_header is not None
            cmass_shift, clamp_mm = _partial_slab_cmass_shift(
                base, source_native, base_header["affine"], source_header["affine"], normals
            )
            if verb >= 1:
                names = []
                for n in normals:
                    j = int(np.argmax(np.abs(n)))
                    tilt = float(np.degrees(np.arccos(min(1.0, abs(n[j])))))
                    names.append(
                        ("L-R", "A-P", "I-S")[j]
                        + (f" (tilted {tilt:.0f} deg)" if tilt >= 2 else "")
                    )
                clamped = [f"{v:+.1f} mm" for v in clamp_mm if abs(v) > 0.5]
                if clamped:
                    print(
                        f"  Center-of-mass: partial along {', '.join(names)} and outside "
                        f"base brain; nudged inward ({', '.join(clamped)})"
                    )
                else:
                    print(
                        f"  Center-of-mass: the source covers only part of the base along "
                        f"{', '.join(names)}; no shift along it (in-plane matched to slab band)"
                    )
        else:
            translation = _cmass_translation(base, source_native, grid_matrix=grid_matrix)
            cmass_shift = translation.cpu().numpy()
        if verb >= 1:
            t = cmass_shift
            print(f"  Center-of-mass shift: dx={t[0]:.2f}, dy={t[1]:.2f}, dz={t[2]:.2f} voxels")

    g = grid_matrix if grid_matrix is not None else torch.eye(4, device=device)
    cmass_mat = torch.eye(4, device=device)
    cmass_mat[:3, 3] = torch.as_tensor(cmass_shift, device=device, dtype=cmass_mat.dtype)
    cmass_matrix = g @ cmass_mat
    align_matrix = cmass_matrix
    # Keep the measured placement for -save_cmass even when we skip a
    # pre-resample to avoid double interpolation on nearly aligned grids.
    if (
        not cross_grid
        and not config.twopass
        and config.cmass_direct is None
        and config.force_start != "cmass"
        and float(np.linalg.norm(cmass_shift)) < 1.5
    ):
        cmass_shift = np.zeros(3)
        align_matrix = g

    if cross_grid or bool(np.any(cmass_shift != 0.0)):
        source_validity = _compute_source_validity_mask(
            source_native.shape, base.shape, align_matrix
        )
        source_on_base = apply_affine(source_native, align_matrix, base.shape, zero_outside=True)
        source_on_base = source_on_base * source_validity.float()
        if verb >= 1 and cross_grid:
            n_valid = int(source_validity.sum().item())
            n_total = source_validity.numel()
            print(
                f"  Source covers {n_valid}/{n_total} base voxels "
                f"({100.0 * n_valid / n_total:.1f}%)"
            )
    else:
        source_on_base = source_native

    # Weight image — AFNI 3dAllineate mri_weightize: histogram clip level, median
    # pre-filter, and the bottom-clip + largest-cluster + erode cleanup that drops
    # the background (otherwise the smoothed weight fills the whole FOV).
    weight = _autoweight(base) if config.autoweight else None

    if config.base_mask is not None:
        if tuple(config.base_mask.shape) != tuple(base.shape):
            raise ValueError(
                f"base_mask {tuple(config.base_mask.shape)} is not on the base grid {tuple(base.shape)}"
            )
        inside = (config.base_mask.to(device) != 0).to(base.dtype)
        weight = inside if weight is None else weight * inside
        if verb >= 1:
            n = int(inside.sum().item())
            print(f"  Base mask: {n}/{inside.numel()} voxels ({100.0 * n / inside.numel():.1f}%)")

    # Apply source validity mask to weight (exclude base voxels outside source).
    # Guard: if the start pose misses the base brain (< 2000 overlapping weight voxels
    # AND < 5% of the source's valid footprint), clipping weight to source_validity would
    # starve _build_sample_set and fall back to full-volume Adam on a flat zero cost.
    # Valid coarse-grid thin slabs or small volumes still have high overlap fraction.
    brain_weight = weight if weight is not None else (base != 0).float()
    if source_validity is not None and weight is not None:
        masked_weight = weight * source_validity.float()
        n_masked = int((masked_weight > 0).sum().item())
        n_sv = int(source_validity.sum().item())
        if n_masked >= 2000 or (n_masked > 0 and n_masked / max(n_sv, 1) >= 0.05):
            weight = masked_weight

    # Source automask: restrict the SOURCE to its own object, the way AFNI does
    # (the source automask is applied to the source data, never to the base
    # weight). Folding this binary mask into the weight was wrong twice over: it
    # reshaped the base-space weight into the source's outline, and it replaced
    # the autoweight's smooth, SNR-graded halo with a hard edge — discarding the
    # soft base-edge contribution that lpc leans on. The weight stays purely
    # base-derived (autoweight, optionally FOV-clipped to source coverage).
    if config.source_automask:
        if verb >= 1:
            print("Computing source automask...")
        src_mask = automask(source_on_base, device=device)
        source_on_base = source_on_base * src_mask.float()
        if verb >= 1:
            n = int(src_mask.sum().item())
            print(
                f"  Source automask: {n}/{src_mask.numel()} voxels "
                f"({100.0 * n / src_mask.numel():.1f}%)"
            )

        if save_automask_path is not None:
            from .io import save_image

            save_image(src_mask.float(), save_automask_path, header_info=base_header)
            if verb >= 1:
                print(f"  Saved automask: {save_automask_path}")

    # Diagnostic: dump the exact weight the optimiser sees (autoweight × source
    # validity × source automask), on the full base grid. Compare against AFNI's
    # 3dAllineate -wtprefix to check the weight/mask is emphasising the right
    # voxels (e.g. that a faded brain edge isn't being dropped).
    if save_weight_path is not None:
        from .io import save_image

        w_save = weight if weight is not None else torch.ones_like(base)
        save_image(w_save, save_weight_path, header_info=base_header)
        if verb >= 1:
            print(f"  Saved optimisation weight: {save_weight_path}")

    if verb >= 1:
        print(f"Allineate: {config.dof} alignment, cost={config.cost}")
        print(f"  Base shape: {base.shape}, device: {device}")

    # Auto-crop: remove zero margins for faster optimization
    # We optimize on the cropped grid, then adjust the final matrix
    crop_offset = None
    if config.autocrop:
        base_crop, source_crop, weight_crop, offset = _crop_volumes(base, source_on_base, weight)
        if base_crop.shape != base.shape:
            crop_offset = offset
            if verb >= 1:
                savings = 100.0 * (1.0 - (base_crop.numel() / base.numel()))
                print(
                    f"  Auto-crop: {base.shape} → {base_crop.shape} ({savings:.0f}% fewer voxels)"
                )
            # Use cropped volumes for optimization
            base_opt = base_crop
            source_opt = source_crop
            weight_opt = weight_crop
        else:
            base_opt = base
            source_opt = source_on_base
            weight_opt = weight
    else:
        base_opt = base
        source_opt = source_on_base
        weight_opt = weight

    # Build the cost context (blok geometry + histogram clips), reused for
    # every cost evaluation in this run.
    voxdims = _voxdims_from_header(base_header)
    cost_name, micho, micho_zfinal = _parse_cost(config.cost)
    blokrad_mm = config.blokrad
    if cost_name in _BLOK_COSTS and blokrad_mm is None:
        from .cost_blok import auto_blok_radius

        blokrad_mm = auto_blok_radius(voxdims, config.bloktype)
    edge_mm = None
    if config.lpc_edge != "keep" and cost_name in _BLOK_COSTS:
        from scipy import ndimage as ndi

        dom = brain_weight > 0
        if crop_offset is not None:
            x0, y0, z0 = (int(v) for v in crop_offset)
            nz, ny, nx = base_opt.shape
            dom = dom[z0 : z0 + nz, y0 : y0 + ny, x0 : x0 + nx]
        dist = ndi.distance_transform_edt(
            dom.cpu().numpy(), sampling=(voxdims[2], voxdims[1], voxdims[0])
        )
        edge_mm = torch.from_numpy(dist.astype(np.float32)).to(device)
    base_clip = source_clip = None
    # The lpc+/lpa+ combinations lean on the histogram functionals too, so they
    # need the same clip ranges the pure histogram costs get.
    if cost_name in _HIST_COSTS or micho is not None:
        base_clip = clip_range(base_opt)
        source_clip = clip_range(source_opt)

    # Overlap penalty inputs (only when -ov is requested). ``src_cov`` is the
    # source coverage on the optimisation grid (a binary automask — grid_sample's
    # linear interpolation already gives a differentiable boundary, and a blurred
    # mask would leak mass outside ``base_dom`` and read overlap < 1 even at the
    # true alignment, breaking AFNI's 9.95/10 calibration). ``base_dom`` is the
    # base brain domain; ``ov_denom`` mirrors AFNI's MIN(nbsmask, najmask) so a
    # source brain smaller than the base can still reach overlap ~1.
    src_cov = base_dom = src_edge_mm = None
    ov_denom = 1.0
    small_source = False
    if config.ov > 0.0:
        base_dom = automask(base_opt, device=device).float()
        src_cov = automask(source_opt, device=device).float()
        nb, ns = base_dom.sum().item(), src_cov.sum().item()
        ov_denom = float(min(nb, ns))
        # Prefer the usual base weights for comparable supports. A much smaller
        # acquired slab can move right out of the initial match domain.
        small_source = source_validity is not None and 0 < ns < 0.6 * nb
        if edge_mm is not None:
            from scipy import ndimage as ndi

            # A slab's cut faces are not an outline: the brain goes on past them in
            # the base, so voxels outside the source's field of view count as inside.
            dom_s = src_cov > 0
            if source_validity is not None:
                sv = source_validity
                if crop_offset is not None:
                    x0, y0, z0 = (int(v) for v in crop_offset)
                    nz_, ny_, nx_ = base_opt.shape
                    sv = sv[z0 : z0 + nz_, y0 : y0 + ny_, x0 : x0 + nx_]
                dom_s = dom_s | ~sv.to(dom_s.device).bool()
            src_edge_mm = torch.from_numpy(
                ndi.distance_transform_edt(
                    dom_s.cpu().numpy(), sampling=(voxdims[2], voxdims[1], voxdims[0])
                ).astype(np.float32)
            ).to(device)

    # AFNI's (9.95 - 10 ov)^2 is zero only when the true pose covers >= 99.5% of the
    # smaller automask. Measured at the TRUE pose on synthbench pairs: full FoV 0.996-
    # 0.999, a 25% slab 0.92-0.97 (0.4 x penalty up to 0.22), a 40% slab against an
    # unstripped T1 0.69-0.74 (2.6-3.6) -- while the whole lpc signal there is
    # 0.1-0.4, so the term drags a slab off the right answer. Started at the truth,
    # an ov fit walked 3.9 mm off a clean 25% slab.
    ov_weight = config.ov
    if (
        ov_weight > 0.0
        and (
            config.ov_partial == "off"
            or (config.ov_partial == "auto" and config.cost.lower().startswith("auto"))
        )
        and grid_matrix is not None
        and base_header is not None
        and source_header is not None
        and _cmass_partial_normals(
            base, source_native.shape, base_header["affine"], source_header["affine"], 0.5
        )
    ):
        ov_weight = 0.0
        if verb >= 1:
            print("  Partial-FoV source: overlap term off (-ov_partial keep to have it)")

    ctx = CostContext(
        name=cost_name,
        micho=micho,
        micho_zfinal=micho_zfinal,
        sigma=config.lpa_sigma,
        kernel=config.lpa_kernel,
        bloktype=config.bloktype,
        blokrad_mm=blokrad_mm,
        base_voxdims=voxdims,
        ppow=config.ppow,
        base_clip=base_clip,
        source_clip=source_clip,
        ov_weight=ov_weight,
        src_cov=src_cov,
        base_dom=base_dom,
        ov_denom=ov_denom,
        small_source=small_source,
        interp=config.interp,
        lpc_edge=config.lpc_edge,
        edge_mm=edge_mm,
        src_edge_mm=src_edge_mm,
    )

    if config.source_sampling != "resampled":
        # A masked or multi-volume source has no single native counterpart.
        if not config.source_automask and source_native.dim() == 3:
            ctx.native = source_native.to(source_opt.dtype)
            ctx.native_from_opt = align_matrix.clone()
            if crop_offset is not None:
                off = torch.as_tensor([float(v) for v in crop_offset]).to(align_matrix)
                ctx.native_from_opt[:3, 3] += align_matrix[:3, :3] @ off

    # Stage 1: the optimiser starts from identity — the cmass/manual shift is
    # already folded into ``align_matrix`` (the source was resampled through it
    # above), so only a small residual remains to be found.
    init_params = identity_params(device=device)

    # Parameter bounds centred on identity (the residual after the baked shift).
    search_shape = tuple(base_opt.shape)
    if cross_grid and "affine" in base_header and "affine" in source_header:
        full = _shift_search_shape(
            base.shape, base_header["affine"], source_native.shape, source_header["affine"]
        )
        # base_opt may be cropped: only an axis the source sets is taken from here.
        search_shape = tuple(
            o if f == n else f for o, f, n in zip(search_shape, full, base.shape, strict=True)
        )
        if verb >= 1 and full != tuple(base.shape):
            print("  The base is a thin slab of the source: shifts are searched over the source")
    bounds = _compute_param_bounds(
        search_shape,
        range_scale=config.range_scale,
        rot_range=config.coarse_range,
        shift_frac=config.coarse_shift_frac,
    )

    # Match-point subsampling for the blok costs: build a fixed random subset of
    # the weight domain once (point-wise sampling), shared by the joint coarse
    # search and the refinement, so both are O(n_match) instead of O(all voxels)
    # and the bloks are populated only by brain points, not the background.
    sample = None
    if cost_name in _BLOK_COSTS:
        sample = _build_sample_set(
            base_opt,
            weight_opt,
            voxdims,
            config.n_match,
            config.bloktype,
            device,
            n_source_vox=int(
                source_native[0].numel() if source_native.dim() > 3 else source_native.numel()
            ),
        )
        if sample is not None and verb >= 1:
            n_dom = int((weight_opt > 0).sum()) if weight_opt is not None else base_opt.numel()
            print(
                f"  Match-point subsampling: {sample.idx_flat.numel()} points (of {n_dom} in domain)"
            )
    return _GridSetup(
        base=base,
        base_opt=base_opt,
        source_opt=source_opt,
        weight=weight,
        weight_opt=weight_opt,
        align_matrix=align_matrix,
        cmass_matrix=cmass_matrix,
        cmass_shift=cmass_shift,
        crop_offset=crop_offset,
        ctx=ctx,
        voxdims=voxdims,
        bounds=bounds,
        search_shape=search_shape,
        sample=sample,
        init_params=init_params,
        native_alternative=not cross_grid and bool(np.any(cmass_shift != np.rint(cmass_shift))),
        start_footprint=source_validity,
        brain_weight=brain_weight if source_validity is not None else None,
    )


def allineate(
    base: Tensor,
    source: Tensor,
    config: AffineAlignConfig | None = None,
    base_header: dict | None = None,
    source_header: dict | None = None,
    save_automask_path: str | None = None,
    save_cmass_path: str | None = None,
    save_weight_path: str | None = None,
    save_cost_trace_path: str | None = None,
    movie_recorder=None,
) -> tuple[Tensor, Tensor]:
    """GPU-accelerated affine/rigid alignment.

    Aligns source to base using a 3-stage pipeline:
      1. Center-of-mass pre-alignment
      2. GPU-parallel coarse rotation search
      3. Progressive refinement (Adam GPU + Powell polish)

    Args:
        base: (nz, ny, nx) base/reference image.
        source: (nz, ny, nx) source/moving image.
        config: Alignment configuration.
        base_header: Header info from load_image.
        source_header: Header info from load_image.
        save_automask_path: If set, save the computed automask here.
        save_cmass_path: If set, save the source positioned by the cmass shift
            alone (no rotation/scale), on the base grid — lets you eyeball the
            initial placement and reproduce it with config.cmass_direct.
        save_cost_trace_path: If set, write the refiners' per-step cost trace
            here as a .1D — see _CostTrace. Diagnostic only; it changes nothing
            about the fit.
        movie_recorder: Optional
            :class:`~fastfuncstuff.viz.warp_movie.WarpMovieRecorder` built on the
            base's grid with the NATIVE source as its row (``own_grid=True``), which
            records the alignment as it is found — see _AffineMovie.

    Returns:
        (matrix, warped):
            matrix: (4, 4) affine mapping base voxels → source (native) voxels.
            warped: the aligned source image on the base grid.
    """
    if config is None:
        config = AffineAlignConfig()
    # The recorder is reached through a ContextVar rather than five more parameters,
    # so it is opened here and the whole alignment runs inside it.
    with (
        _recording_movie(movie_recorder, _align_device(base, config)),
        _pivot_scope(),
        _autoweight_scope(),
    ):
        saves = (save_automask_path, save_cmass_path, save_weight_path, save_cost_trace_path)

        def fit(cfg):
            got: dict = {}
            if cfg.cost.lower() == "auto":
                m, w, got, cfg = _auto_choose(
                    base, source, cfg, base_header, source_header, saves, got
                )
            else:
                m, w = _align(base, source, cfg, base_header, source_header, *saves, got)
            if not cfg.cost.lower().startswith("auto"):
                m, w, got = _rescue_weak_start(
                    base, source, cfg, base_header, source_header, m, w, got
                )
            return m, w, got, cfg

        matrix, warped, info, used = fit(config)
        if (
            config.widen_at_bound
            and info.get("rot_at_bound")
            and config.twopass
            and config.range_scale <= 1.0
        ):
            # A rotation pinned to the search bound is usually the bound, not an answer:
            # a 45 degree start fails every time at +-30 and is found every time at
            # +-45 (ffs_synthbench anat_rigid).
            if config.verb >= 1:
                print("  Rotation at the search bound: refitting with the range widened 1.5x")
            wide = fit(replace(config, range_scale=config.range_scale * 1.5))
            # Keep the refit only if it agrees better with the base. A pinned fit is not
            # always wrong: on a noisy inverse-contrast EPI one candidate can pin while
            # the kept fit is right (0.37 mm), and the wider search lost it (45 mm).
            from .edge_agreement import edge_alignment

            b = base.detach().float().cpu().numpy()
            vox = _voxdims_from_header(base_header) if base_header is not None else (1.0, 1.0, 1.0)
            old_e, new_e = (
                edge_alignment(w.detach().float().cpu().numpy(), b, b != 0, vox)
                for w in (warped, wide[1])
            )
            if config.verb >= 1:
                print(f"  Edge agreement: in range {old_e:.3f}, widened {new_e:.3f}")
            if new_e == new_e and not (old_e >= new_e):
                info.clear()
                matrix, warped, info, used = wide
            else:
                wide[2].clear()
        config = used
        dev = _align_device(base, config)
        if not _reanchor_wanted(config, info, base_header, source_header):
            info.clear()
            return matrix, warped
        # Drop the initial pass's score closure (which holds its full _GridSetup)
        # before starting up to three additional alignment passes.
        info.clear()
        empty_device_cache(dev)
        from .affine import voxel_matrix_to_dicom

        voxdims = _voxdims_from_header(base_header)
        for k in range(config.reanchor_passes):
            init = voxel_matrix_to_dicom(matrix, base_header["affine"], source_header["affine"])
            # Each pass searches around the LAST fit, so the user's range would compound:
            # three passes of -verysmallrange can wander three ranges from the headers (a
            # wrong-cost run moved the source 16, 23 and 8 mm). Halve the range every pass,
            # so the total stays under twice what was asked for.
            pass_info: dict = {}
            nxt, nxt_warped = _align(
                base,
                source,
                replace(
                    config,
                    init_matrix=init.detach().cpu().numpy(),
                    range_scale=config.range_scale / 2 ** (k + 1),
                ),
                base_header,
                source_header,
                None,
                None,
                None,
                None,
                pass_info,
            )
            moved = _corner_motion_mm(matrix, nxt, tuple(source.shape), voxdims)
            # Only keep a pass that scores better on ONE set of match points: each fit's
            # own cost sits on its own domain, and re-anchoring moves the domain.
            scores = pass_info["score"]([matrix, nxt]) if "score" in pass_info else None
            pass_info.clear()
            # From a weak fit (no local correlation yet) a pass counts only if it climbs out
            # of the weak range and doubles: noise moves a wrong-cost fit 0.0172 -> 0.0175,
            # while a start far from the data that finds the real peak goes 0.04 -> 0.5.
            # Above it, any gain over 0.1% counts.
            needed = (
                max(2.0 * scores[0], _WEAK_FIT_COST)
                if scores is not None and abs(scores[0]) < _WEAK_FIT_COST
                else (scores[0] + 1e-3 * max(abs(scores[0]), 1e-3) if scores is not None else 0.0)
            )
            if scores is not None and scores[1] < needed:
                if config.verb >= 1:
                    print(
                        f"  Re-anchor pass {k + 1}: no gain on a common yardstick "
                        f"({scores[0]:.4f} -> {scores[1]:.4f}, moved {moved:.2f} mm); "
                        "keeping the previous fit"
                    )
                break
            matrix, warped = nxt, nxt_warped
            empty_device_cache(dev)
            if config.verb >= 1:
                gain = f", yardstick {scores[0]:.4f} -> {scores[1]:.4f}" if scores else ""
                print(f"  Re-anchor pass {k + 1}: source corners moved {moved:.2f} mm{gain}")
            if moved < config.reanchor_tol_mm:
                break
        return matrix, warped


# lpc score at its own fit from which auto takes that fit without trying lpa. Same-contrast
# pairs reach 0.06, wrong fits 0.01-0.02 and right ones 0.3-1.2 (see _weak_fit_warning).
_LPC_DECISIVE = 0.15
# Source-corner distance under which auto's two lpc fits count as the same answer.
_LPC_PAIR_AGREE_MM = 6.0
# Source-corner distance under which auto's lpc and lpa fits count as the same answer.
_COSTS_AGREE_MM = 2.0
# Source-corner distance from the headers within which a fit refined them, not walked off.
_NEAR_HEADERS_MM = 6.0
# Local |r| score above which a lpa fit that doubles lpc's is the answer outright.
_LPA_DECISIVE = 0.5


def _auto_choose(base, source, config, base_header, source_header, saves, info):
    """-cost auto: fit lpc and lpa and choose by sign-free edge agreement with the base,
    with the header pose as a third candidate unless the two fits agree.

    Neither cost is right everywhere. lpc only accepts inverse contrast and keeps out of
    same-contrast outline basins (ds000224 unit 3400: lpa landed 16 mm off), but on
    low-contrast short-TR EPI it walks 20 mm from correct same-session headers, where lpa
    stays (ds003357, ds006947). The two scores have opposite signs and cannot be compared,
    and the contrast cannot be read at the start (the EPI/T1 tissue curve at a header
    5-45 mm off correlates -0.93..0.96 with the true one, 24 units, 12-15). Gradient-
    magnitude agreement is sign-free and, on finished fits, picked the right one on every
    unit that needed a choice."""
    from .affine import apply_affine, apply_affine_wsinc5
    from .edge_agreement import edge_alignment

    verb = config.verb
    lpc_cfg = replace(config, cost="auto-lpc")
    m1, w1 = _align(base, source, lpc_cfg, base_header, source_header, *saves, info)
    coarse = info.get("coarse")
    m1, w1, info = _rescue_weak_start(
        base, source, lpc_cfg, base_header, source_header, m1, w1, info
    )
    # Tissue of opposite contrast lining up over the whole overlap does not happen by accident.
    # Of the 2,094 bench EPIs where 3dAllineate scores the lpc fit 0.1 or better, that fit had
    # the tissue wrong on 1 and the vote below on 47: it counts outlines, and on a slab lpa's
    # can beat the anatomy.
    if config.lpc_edge == "keep" and (info.get("own_signed") or 0.0) >= _LPC_DECISIVE:
        if verb >= 1:
            print(f"  -cost auto: strong inverse match (lpc {info['own_signed']:.2f}); done")
        return m1, w1, info, lpc_cfg
    lpa_cfg = replace(config, cost="auto-lpa")
    info2: dict = {"reuse_coarse": coarse}
    if verb >= 1:
        print("  -cost auto: fitting the lpa finish from the same search")
    m2, w2 = _align(
        base, source, lpa_cfg, base_header, source_header, None, None, None, None, info2
    )
    m2, w2, info2 = _rescue_weak_start(
        base, source, lpa_cfg, base_header, source_header, m2, w2, info2
    )
    cands = [("lpc", m1, w1, info, lpc_cfg), ("lpa", m2, w2, info2, lpa_cfg)]
    vox = _voxdims_from_header(base_header) if base_header is not None else (1.0, 1.0, 1.0)
    # Two costs that want opposite contrast meet only on the anatomy, so then the headers get
    # no vote. Edge agreement reads a few mm of slip as a hundredth, inside what distortion
    # adds: headers 1-20 mm off outvoted such a pair of fits on 420 of 2,555 bench EPIs.
    # flipdrop has rules of its own below.
    agree = (
        config.lpc_edge == "keep"
        and _corner_motion_mm(m1.cpu(), m2.cpu(), tuple(source.shape), vox) < _COSTS_AGREE_MM
    )
    if agree and verb >= 1:
        print("  -cost auto: the lpc and lpa fits agree; the headers get no vote")
    if not agree and base_header is not None and source_header is not None:
        mh = _compute_grid_matrix(source_header["affine"], base_header["affine"], w1.device)
        src = source.to(w1.device)
        wh = (
            apply_affine_wsinc5(src, mh, tuple(base.shape))
            if config.final_interp == "wsinc5"
            else apply_affine(src, mh, tuple(base.shape), zero_outside=True)
        )
        cands.append(("headers", mh, wh, {}, lpc_cfg))
    b = base.detach().float().cpu().numpy()
    scores = []
    for _, _, w, _, _ in cands:
        e = edge_alignment(w.detach().float().cpu().numpy(), b, b != 0, vox)
        scores.append(e if e == e else -np.inf)
    # A same-contrast pair reads lpa 1.0-1.9 at its fit and lpc 0.06 at most; on EPI -> T1
    # the two are within a factor of two whenever lpa passes 0.3 (493 synthbench cases).
    # So a strong, lone lpa needs no vote, and edges can lose it: on two stripped heads the
    # untouched headers, 24-32 mm off, outscored lpa fits at 0.04-0.07 mm.
    own_lpc, own_lpa = info.get("own_signed") or 0.0, info2.get("own_signed") or 0.0
    lpa_decides = (
        config.lpc_edge == "flipdrop" and own_lpa > _LPA_DECISIVE and own_lpa > 2.0 * own_lpc
    )
    if (
        config.lpc_edge == "flipdrop"
        and not lpa_decides
        and np.isfinite(scores[0])
        and scores[1] > scores[0]
    ):
        # flipdrop's drop polish can walk off on an EPI as flat as real ones, and the
        # sign is that lpa outscores it on edges. Only then is lpc fitted with the outline
        # flipped throughout (robust, less precise) as a further candidate. Fitting it
        # always and taking the argmax broke 12/60 strong-contrast cases, because edge
        # agreement prefers flip's 0.5 mm to flipdrop's 0.1; this way none broke, and on
        # calibrated heads the 40 mm worst became 2.5 (synthbench, 2026-12-17).
        flip_cfg = replace(lpc_cfg, lpc_edge="flip")
        info3: dict = {"reuse_coarse": coarse}
        if verb >= 1:
            print("  -cost auto: lpa beat the flipdrop lpc on edges; fitting lpc flipped")
        m3, w3 = _align(
            base, source, flip_cfg, base_header, source_header, None, None, None, None, info3
        )
        m3, w3, info3 = _rescue_weak_start(
            base, source, flip_cfg, base_header, source_header, m3, w3, info3
        )
        cands.append(("lpc-flip", m3, w3, info3, flip_cfg))
        e = edge_alignment(w3.detach().float().cpu().numpy(), b, b != 0, vox)
        scores.append(e if e == e else -np.inf)
        # Two lpc fits under different outline rules that land together found tissue, not
        # a runaway, and then lpa's win is edge agreement's slab bias: it threw away lpc
        # fits 0.14 mm off for lpa ones 1.4-23 mm off. Right lpc fits sat within 2.6 mm of
        # each other, wrong ones 15 mm or more apart, so the tolerance is not delicate
        # (same-contrast pairs, whose lpc fits can fail 5 mm apart, were settled above).
        gap = _corner_motion_mm(m1.cpu(), m3.cpu(), tuple(source.shape), vox)
        if gap < _LPC_PAIR_AGREE_MM and np.isfinite(max(scores[0], scores[-1])):
            scores[1] = -np.inf
            if verb >= 1:
                print(f"  -cost auto: both lpc fits agree ({gap:.1f} mm apart); lpa set aside")
    k = 1 if lpa_decides else int(np.argmax(scores))
    if config.lpc_edge == "flipdrop" and cands[k][0] == "headers":
        # The headers are there for fits that walk off. One that stayed close did not,
        # and refined them: with headers 2 mm off, edge agreement put them 0.00-0.02
        # above fits at 0.2-0.5 mm in 6 of 40 cases (synthbench, 2026-12-18).
        near = [
            j
            for j, (n, m, *_) in enumerate(cands)
            if n != "headers"
            and np.isfinite(scores[j])
            and _corner_motion_mm(cands[k][1].cpu(), m.cpu(), tuple(source.shape), vox)
            < _NEAR_HEADERS_MM
        ]
        if near:
            k = max(near, key=lambda j: scores[j])
            if verb >= 1:
                print(f"  -cost auto: the {cands[k][0]} fit stayed near the headers; using it")
    if not lpa_decides and not np.isfinite(scores[k]):
        # Too little brain in view for edges (a small slab or test volume): fall back
        # to the larger |local r| of the two fits on one set of match points.
        common = info["score"]([m1, m2]) if "score" in info else None
        k = 1 if common is not None and common[1] > common[0] else 0
        scores = [abs(c) for c in common] + [float("nan")] * (len(cands) - 2) if common else scores
    if verb >= 1:
        if lpa_decides:
            print(f"  -cost auto: same contrast (lpa {own_lpa:.2f}, lpc {own_lpc:.2f}); no vote")
        table = ", ".join(f"{n} {sc:.3f}" for (n, *_), sc in zip(cands, scores, strict=True))
        print(f"  -cost auto: edge agreement {table} -> keeping {cands[k][0]}")
    name, m, w, inf, cfg = cands[k]
    for j, c in enumerate(cands):
        if j != k:
            c[3].clear()
    return m, w, inf, cfg


def _rescue_weak_start(base, source, config, base_header, source_header, matrix, warped, info):
    """Refit a weak fit from the start the start costs passed over; keep the better.

    The start costs are read far from the answer, where both can be near zero (HiHiFaces
    434: headers 0.0008, cmass 0.0015), so the choice is a coin toss. The losing start
    is still refined, but as a late seed inside the winner's setup, whose footprint was
    built at the winner's pose: on a slab it is scored where the source is not, and
    never finds its basin (434: lpc 0.17 from the headers alone, 0.02 by default). A
    second fit gives it its own footprint; both are scored on one yardstick."""
    chosen = info.get("start")
    # On a shared grid only the header start sees unresampled tissue. A
    # fractional cmass shift can blur inverse contrast enough to move even a
    # strong rigid fit (1.72 mm vs 0.44 mm on ds000210).
    native_check = (
        config.cost == "auto-lpc"
        and config.dof == "rigid"
        and chosen == "cmass"
        and info.get("native_alternative", False)
    )
    if (
        not config.start_rescue
        or config.force_start is not None
        or chosen is None
        or (not native_check and info.get("own_score", 1.0) >= _WEAK_FIT_COST)
    ):
        return matrix, warped, info
    other = "headers" if chosen == "cmass" else "cmass"
    if config.verb >= 1:
        reason = "Checking native grid" if native_check else "Weak fit"
        print(f"  {reason} from the {chosen} start: refitting from the {other} start")
    info2: dict = {}
    m2, w2 = _align(
        base, source, replace(config, force_start=other), base_header, source_header,
        None, None, None, None, info2,
    )  # fmt: skip
    scores = info2["score"]([matrix, m2]) if "score" in info2 else None
    # A native header fit has no cut footprint and therefore no score
    # callback with weights. Use the first grid for both poses in that case.
    if scores is None and "score" in info:
        scores = info["score"]([matrix, m2])
    keep_second = scores is not None and scores[1] > scores[0]
    if config.verb >= 1 and scores is not None:
        print(
            f"  Start rescue: {chosen} {scores[0]:.4f}, {other} {scores[1]:.4f} on a common "
            f"yardstick -> keeping the {other if keep_second else chosen} fit"
        )
    if keep_second:
        info.clear()
        return m2, w2, info2
    info2.clear()
    return matrix, warped, info


def _common_scores(
    setup: _GridSetup, source: Tensor, matrices: list[Tensor], max_points: int = 200_000
) -> list[float] | None:
    """Score several fits on ONE set of match points, so they can be compared.

    Each fit's own cost is computed on the domain it was fitted on, and those domains
    differ (two fits 0.1 mm apart printed 1.02 and 1.19). The domain here is the brain
    inside the union of every fit's field of view, with one blok lattice, so a pose
    that covers less of it is penalised the same way for all of them. Higher is better.
    Only the blok costs have this sampled form; others return None.

    ``matrices`` map base voxels to native source voxels, like the fit's own result.
    """
    ctx = setup.ctx
    if ctx.name not in _BLOK_COSTS or ctx.blokrad_mm is None or setup.brain_weight is None:
        return None
    device = setup.base.device
    footprints = [
        _compute_source_validity_mask(tuple(source.shape), tuple(setup.base.shape), m.to(device))
        for m in matrices
    ]
    union = footprints[0]
    for fp in footprints[1:]:
        union = union | fp
    w = setup.brain_weight * union.to(setup.brain_weight.dtype)
    idx = (w > 0).nonzero(as_tuple=False)
    if idx.shape[0] < 2000:
        return None
    if idx.shape[0] > max_points:
        g = torch.Generator(device="cpu").manual_seed(5)
        idx = idx[torch.randperm(idx.shape[0], generator=g)[:max_points].to(device)]
    z, y, x = idx[:, 0], idx[:, 1], idx[:, 2]
    points_xyz = idx.flip(-1).to(torch.float32)
    coords_mm = points_xyz * torch.tensor(ctx.base_voxdims, dtype=torch.float32, device=device)
    blokset = assign_bloks_points(coords_mm, ctx.bloktype, ctx.blokrad_mm, device=device)
    cost_fn = _batched_sampled_cost(
        source.to(device, torch.float32),
        points_xyz,
        setup.base[z, y, x],
        w[z, y, x],
        blokset,
        ctx,
    )
    stacked = torch.stack([m.to(device, torch.float32) for m in matrices])
    with torch.no_grad():
        return [float(c) for c in cost_fn(stacked).cpu()]


# Below this a fit has essentially no local correlation: every good fit seen so far reads
# 0.3-1.2, and a fit to the wrong contrast reads ~0.01-0.02.
_WEAK_FIT_COST = 0.05


def _weak_fit_warning(cost_name: str, score: float) -> str | None:
    if score >= _WEAK_FIT_COST:
        return None
    hint = (
        " lpc expects INVERSE contrast (e.g. T2* EPI against a T1); a pair with the same "
        "contrast (T1w against T1w, MP2RAGE, VASO) wants -cost lpa."
        if cost_name == "lpc"
        else ""
    )
    return (
        f"  WARNING: local correlation at the fit is only {score:.3f} (good fits read 0.3 or "
        f"more): the fit has found little shared structure. Wrong -cost, a start too far "
        f"from the data, or nothing in common to align.{hint}"
    )


def _footprint_overlap(setup: _GridSetup, source_shape: tuple[int, ...], matrix: Tensor) -> float:
    """Share of the fitted footprint (within the brain) that the cost actually sampled.

    The footprint is where the source's field of view lands under ``matrix``; the
    sampled domain is where it landed at the start (``setup.start_footprint``). 1.0
    means the fit stayed on the data the cost could see; low means it moved onto
    data the cost had cut away. No footprint at all (the source covered the whole
    grid) is 1.0.
    """
    if setup.start_footprint is None or setup.brain_weight is None:
        return 1.0
    fitted = _compute_source_validity_mask(source_shape, tuple(setup.base.shape), matrix)
    w = setup.brain_weight * fitted.to(setup.brain_weight.dtype)
    total = float(w.sum())
    if total <= 0.0:
        return 1.0
    return float((w * setup.start_footprint.to(w.dtype)).sum()) / total


def _reanchor_wanted(
    config: AffineAlignConfig, info: dict, base_header: dict | None, source_header: dict | None
) -> bool:
    """Whether to refit with the sampling footprint rebuilt at the fitted pose."""
    if config.reanchor == "off" or config.reanchor_passes <= 0:
        return False
    if base_header is None or source_header is None or "affine" not in base_header:
        return False  # the pose is handed on as a header-space matrix
    if config.reanchor == "on":
        return True
    return float(info.get("footprint_overlap", 1.0)) < config.reanchor_overlap


def _corner_motion_mm(
    m_old: Tensor,
    m_new: Tensor,
    source_shape: tuple[int, ...],
    voxdims: tuple[float, float, float],
) -> float:
    """Largest distance the source volume's corners moved between two fits, in mm.

    Both matrices map base voxels to source voxels, so a corner's base position is
    ``inv(M) @ corner``. Reading the change at the corners keeps rotation and
    translation in one number without choosing a convention for either.
    """
    nz, ny, nx = source_shape[-3:]
    corners = np.array(
        [[x, y, z, 1.0] for x in (0, nx - 1) for y in (0, ny - 1) for z in (0, nz - 1)]
    ).T
    scale = np.asarray(voxdims, dtype=np.float64)[:, None]
    pos = []
    for m in (m_old, m_new):
        inv = np.linalg.inv(m.detach().cpu().double().numpy())  # CPU first: MPS has no float64
        pos.append((inv @ corners)[:3] * scale)
    return float(np.linalg.norm(pos[0] - pos[1], axis=0).max())


def _align_device(base: Tensor, config: AffineAlignConfig) -> torch.device:
    """Where the alignment runs: ``config.device`` if given, else the base's own."""
    return torch.device(config.device) if config.device is not None else base.device


_CMASS_START_MARGIN = 1.25
# Work-grid runners-up carried to the base-grid rung beside the best and the starts.
_LADDER_RUNNERS_UP = 1


def _cmass_wins(c_cmass: float, c_hdr: float) -> bool:
    """cmass beats the headers by the margin (higher cost is better).

    Costs can be negative far from the answer (lpc with the wrong sign of
    correlation), where ``c_cmass > 1.25 * c_hdr`` lets cmass win while scoring
    worse, so the margin is taken on the magnitude."""
    return c_cmass - c_hdr > (_CMASS_START_MARGIN - 1.0) * abs(c_hdr)


def _header_or_cmass_start(
    setup: _GridSetup,
    base: Tensor,
    base_header: dict | None,
    source_native: Tensor,
    source_header: dict | None,
    config: AffineAlignConfig,
    device: torch.device,
    verb: int,
    *,
    force_cross_grid: bool = False,
) -> tuple[_GridSetup, AffineAlignConfig, np.ndarray | None]:
    """Start where the headers put the source, unless the cmass shift scores better.

    The cmass shift is a guess from two centroids. With partial slabs they do not
    correspond: on ds003427 a posterior MP2RAGE slab against an oblique EPI slab
    from the same session, headers within 4 mm, cmass moved the source by several
    cm and the search settled 45 degrees off. Same-session (and same-landmark)
    headers already carry the rotation and the position, so they get their own
    start. The two cannot share one setup: the source is resampled, and its
    validity mask built, at the start, so a header candidate scored inside the
    cmass setup is judged against a field of view already cut away. Hence two
    preparations and one cost each, at the identity residual.

    The third return is the start NOT chosen, as a residual on the chosen setup (a
    pure voxel translation by the cmass shift): the choice is made on a blurred cost,
    which can rank the two backwards (ds002785: cmass 3 mm from the answer, headers
    13 mm, headers chosen), so the loser is still refined -- on the sharp cost,
    see ``late_seeds``. The choice still decides which footprint the cost samples."""
    if not np.any(setup.cmass_shift != 0.0) or config.cmass_direct is not None:
        return setup, config, None
    hdr_config = replace(config, cmass=False)
    hdr = _prepare_grid(
        base, base_header, source_native, source_header, hdr_config, device, 0,
        force_cross_grid=force_cross_grid,
    )  # fmt: skip

    def _start_cost(stp: _GridSetup) -> float:
        # On a 2-voxel blur, like the coarse pass: far from the answer the sharp
        # local costs are near zero for both starts, and the blur widens the basin.
        sigma = 2.0
        vmean = sum(stp.voxdims) / 3.0
        rad = stp.ctx.blokrad_mm
        ctx = _blurred_ctx(stp.ctx)
        if config.cost.lower().startswith("auto"):
            # The 25% margin needs a meaningful zero. Independent histograms
            # contribute -0.2 from NMI alone, changing the winner even when
            # both starts get the same offset. Keep the joint cost for ranking.
            ctx = replace(ctx, micho=None)
        with torch.no_grad():
            return float(
                _compute_cost(
                    _separable_smooth_3d(stp.base_opt, sigma),
                    _separable_smooth_3d(stp.source_opt, sigma),
                    stp.weight_opt,
                    ctx,
                    stp.voxdims,
                    blokrad_mm=math.sqrt(rad**2 + (sigma * vmean) ** 2) if rad else None,
                )
            )

    c_cmass, c_hdr = _start_cost(setup), _start_cost(hdr)

    # Check whether the header start actually overlaps the base brain. When a separate-
    # session slab sits outside the brain (e.g. <1% of its FOV hits brain weight while
    # cmass brings it onto the brain), the header start has no real overlap to score and
    # should not win by noise.
    def _overlap_stats(stp: _GridSetup) -> tuple[int, float]:
        if stp.start_footprint is None or stp.brain_weight is None:
            return int((stp.base != 0).sum().item()), 1.0
        n_sv = int(stp.start_footprint.sum().item())
        n_ov = int(((stp.brain_weight > 0) & stp.start_footprint).sum().item())
        return n_ov, n_ov / max(n_sv, 1)

    hdr_ov, hdr_frac = _overlap_stats(hdr)
    cm_ov, cm_frac = _overlap_stats(setup)
    hdr_missed = (hdr_ov < 2000 or hdr_frac < 0.01) and cm_ov >= max(2000, 5 * hdr_ov)
    # The headers are the prior; cmass is a guess from two centroids. On ds003427
    # sub-05 a 2.5% start-cost edge sent cmass 29 mm off, while correct header
    # starts won by 1.4-9x, so cmass has to win clearly.
    if config.force_start is not None:
        use_hdr = config.force_start == "headers"
    elif hdr_missed:
        use_hdr = False
    else:
        use_hdr = not _cmass_wins(c_cmass, c_hdr)
    if verb >= 1:
        why = (
            " (forced)"
            if config.force_start is not None
            else (" (header missed brain)" if hdr_missed else "")
        )
        print(
            f"  Start: headers cost {c_hdr:.4f}, headers + cmass {c_cmass:.4f} "
            f"-> {'headers' if use_hdr else 'cmass'}{why}"
        )
    # Pivot-free: a pure translation reads the same about any centre.
    t = np.asarray(setup.cmass_shift, dtype=np.float64)
    other = _identity_physical()
    other[:3] = t if use_hdr else -t
    return (hdr, hdr_config, other) if use_hdr else (setup, config, other)


def _align(
    base: Tensor,
    source: Tensor,
    config: AffineAlignConfig,
    base_header: dict | None,
    source_header: dict | None,
    save_automask_path: str | None,
    save_cmass_path: str | None,
    save_weight_path: str | None,
    save_cost_trace_path: str | None,
    info: dict | None = None,
) -> tuple[Tensor, Tensor]:
    """The alignment itself; :func:`allineate` is its public, movie-wrapped door.

    ``info`` is filled with facts the caller decides on (``footprint_overlap``)."""
    device = _align_device(base, config)
    base = base.to(device)
    source_native = source.to(device)
    verb = config.verb

    # Everything below optimises on ``base``; ``base_out`` is what the caller
    # asked for and what the output is written on. They differ when the source is
    # the coarser image -- see _plan_work_grid.
    base_out, base_header_out = base, base_header
    base, base_header, full_to_work = _plan_work_grid(
        base, base_header, source_header, config.work_dxyz, device, verb
    )
    # -base_mask is given on the caller's base grid; the work-grid rungs need it on
    # theirs (without this an EPI -> T1 -base_mask raised on the shape check), and
    # the final rung, back on the base grid, gets the original.
    full_mask = config.base_mask
    if full_to_work is not None and full_mask is not None:
        work_mask = apply_affine(
            full_mask.to(device).float(), plinalg.inv(full_to_work), tuple(base.shape),
            zero_outside=True,
        )  # fmt: skip
        config = replace(config, base_mask=(work_mask > 0.5).float())

    setup = _prepare_grid(
        base,
        base_header,
        source_native,
        source_header,
        config,
        device,
        verb,
        # With the ladder on, the diagnostics describe the final (base-grid)
        # pass, not the coarse one, so they are written by the second prep.
        save_automask_path=None if full_to_work is not None else save_automask_path,
        save_weight_path=None if full_to_work is not None else save_weight_path,
        force_cross_grid=full_to_work is not None,
    )
    # Header selection may replace the entire setup and discard the estimate.
    cmass_final = setup.cmass_matrix
    if full_to_work is not None:
        cmass_final = cmass_final @ full_to_work
    with _deterministic_scatter():
        setup, config, other_start = _header_or_cmass_start(
            setup, base, base_header, source_native, source_header, config, device, verb,
            force_cross_grid=full_to_work is not None,
        )  # fmt: skip
    if info is not None and other_start is not None:
        info["start"] = "cmass" if config.cmass else "headers"
        info["native_alternative"] = setup.native_alternative
    base_opt, source_opt, weight_opt = setup.base_opt, setup.source_opt, setup.weight_opt
    weight = setup.weight
    ctx, voxdims, bounds, sample = setup.ctx, setup.voxdims, setup.bounds, setup.sample
    init_params = setup.init_params
    cost_name = ctx.name

    # Build final matrix — adjust for crop offset if needed.
    def _crop_conj(residual: Tensor, offset, forward: bool = True) -> Tensor:
        """Move a residual between cropped-base and full-base voxel coordinates.

        The residual maps cropped-base voxels → cropped-source voxels. Source was
        cropped identically, so undo the crop by conjugating with the offset
        (full_base_voxel = crop_base_voxel + offset → T(+off) @ M @ T(-off)).
        ``forward=False`` conjugates the other way, which is how a fit from one
        grid is handed to another grid's (differently cropped) refinement.
        """
        if offset is None:
            return residual
        x_off, y_off, z_off = offset
        sign = 1.0 if forward else -1.0
        T_pos = torch.eye(4, device=device, dtype=torch.float32)
        T_neg = torch.eye(4, device=device, dtype=torch.float32)
        T_pos[0, 3], T_pos[1, 3], T_pos[2, 3] = (
            sign * float(x_off),
            sign * float(y_off),
            sign * float(z_off),
        )
        T_neg[0, 3], T_neg[1, 3], T_neg[2, 3] = (
            -sign * float(x_off),
            -sign * float(y_off),
            -sign * float(z_off),
        )
        return T_pos @ residual @ T_neg

    def _residual_to_final(residual: Tensor, stp: _GridSetup, to_base: Tensor | None) -> Tensor:
        """Cropped residual on ``stp``'s grid → the caller's base→native pull.

        ``align_matrix`` is the base→source map that already carries the cmass
        shift the source was resampled through. ``to_base`` (full base voxel →
        work voxel) undoes a decimated optimisation grid: the source side of the
        matrix is native voxels either way, so only the base side needs mapping,
        and right-multiplying does it exactly.
        """
        final = stp.align_matrix @ _crop_conj(residual, stp.crop_offset)
        return final if to_base is None else final @ to_base

    # Free source_native from GPU during optimization — it's only needed for the
    # final resample. Can be large (e.g., 320³ anat = 131 MB). A movie recorder holds
    # its own device copy, which is what -movie costs.
    if source_native.shape != base.shape:
        source_native = source_native.cpu()

    movie = _movie.get()
    if movie is not None:
        movie.set_map(lambda m, stp=setup, tb=full_to_work: _residual_to_final(m, stp, tb))
        movie.stage("start")
        # Where the headers alone put the source: often barely inside the base's field
        # of view, or outside it altogether, which is the thing the cmass shift exists
        # to fix and the first thing to look at when an alignment fails. Conjugating a
        # pure translation by the crop offset returns it unchanged, so the un-shifted
        # placement is exactly the residual that undoes the shift.
        un_cmass = torch.eye(4, device=device)
        un_cmass[:3, 3] = -torch.as_tensor(setup.cmass_shift, device=device, dtype=torch.float32)
        movie.capture_residual(un_cmass, "as the headers place it", pinned=True)
        if np.any(setup.cmass_shift != 0.0):
            t = setup.cmass_shift
            movie.capture_residual(
                torch.eye(4, device=device),
                f"cmass shift ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) vox",
                pinned=True,
            )

    # Stage 2: coarse search to seed the refinement. Everything from here searches
    # the residual on base_opt, so rotations pivot at its centre (see _pivot).
    _pivot.set(_grid_frame(base_opt.shape, setup.ctx.base_voxdims, device))
    if not config.twopass:
        trial_params_list = [init_params.cpu().numpy().copy()]
    elif sample is not None:
        # Blok costs: joint (translation+rotation) subsampled coarse search, at
        # full resolution (no decimation) — see _coarse_search_joint.
        cached = info.pop("reuse_coarse", None) if info is not None else None
        grid = (base_opt.shape, setup.crop_offset, tuple(setup.cmass_shift))
        if cached is not None and cached[0] == grid:
            trial_params_list = cached[1]
            if verb >= 1:
                print("  Reusing joint coarse poses for the alternate finish")
        else:
            trial_params_list = _deterministic(_coarse_search_joint)(
                base_opt, source_opt, sample, ctx, config, bounds, device, verb
            )
            if info is not None and config.cost.lower() == "auto-lpc":
                info["coarse"] = (grid, [p.copy() for p in trial_params_list])
            # Release the coarse pass's multi-GiB scratch blocks for other GPU/MPS jobs.
            empty_device_cache(device)
    else:
        # Other costs: the split translation→rotation sweep on a downsampled grid.
        search = setup.search_shape or tuple(base_opt.shape)
        min_dim = min(base_opt.shape)
        max_ds = 2 if ctx.name in _HIST_COSTS else 4
        if min_dim >= 128:
            ds_factor = max_ds
        elif min_dim >= 64:
            ds_factor = min(2, max_ds)
        else:
            ds_factor = 1

        if ds_factor > 1:
            base_ds = _downsample_3d(_smooth_to_resolution(base_opt, ds_factor), ds_factor)
            source_ds = _downsample_3d(_smooth_to_resolution(source_opt, ds_factor), ds_factor)
            weight_ds = _downsample_3d(weight_opt, ds_factor) if weight_opt is not None else None

            coarse_init = init_params.clone()
            coarse_init[:3] /= ds_factor

            if verb >= 1:
                print(f"  Coarse resolution ({base_ds.shape}, {ds_factor}x downsample):")

            voxdims_coarse = tuple(v * ds_factor for v in voxdims)
            # Its own grid, its own centre: the two centres correspond under the
            # decimation, so scaling the translations back by ds_factor stays exact.
            with _pivot_at(base_ds.shape, setup.ctx.base_voxdims, device):
                best_list = _deterministic(_coarse_search)(
                    base_ds,
                    source_ds,
                    weight_ds,
                    config,
                    ctx,
                    voxdims_coarse,
                    coarse_init[:3],
                    device,
                    verb,
                    tuple(
                        d if f == n else round(f / ds_factor)
                        for d, f, n in zip(base_ds.shape, search, base_opt.shape, strict=True)
                    ),
                )

            trial_params_list = []
            for p in best_list:
                p_np = p.cpu().numpy().copy()
                p_np[:3] *= ds_factor
                trial_params_list.append(p_np)

            del base_ds, source_ds, weight_ds
        else:
            best_list = _deterministic(_coarse_search)(
                base_opt,
                source_opt,
                weight_opt,
                config,
                ctx,
                voxdims,
                init_params[:3],
                device,
                verb,
                search,
            )
            trial_params_list = [p.cpu().numpy().copy() for p in best_list]

    auto = config.cost.lower().startswith("auto")
    if auto:
        _auto_finish(ctx, config.cost)

    if movie is not None and config.twopass:
        movie.stage("coarse")
        n_trials = len(trial_params_list)
        for k, p_trial in enumerate(trial_params_list):
            # The last one is usually the insurance seed (AFNI's pinit): identity
            # residual, i.e. "trust the cmass shift and no rotation".
            tag = " (identity)" if np.allclose(p_trial, _identity_physical()) else ""
            movie.capture(p_trial, f"candidate {k + 1}/{n_trials}{tag}", pinned=True)

    # Stage 3: Progressive refinement (Adam GPU + Powell polish)
    if verb >= 1:
        print("Refinement phase:")

    # The starts (AFNI's null set) join at the sharp stage, never the blurred one.
    late_seeds = [] if not config.twopass else [_identity_physical()]
    if other_start is not None:
        late_seeds.append(other_start)
    work_trials: list = []
    with _recording_cost_trace(save_cost_trace_path is not None) as cost_trace:
        best_params_phys, best_refine_cost = _refine_progressive(
            base_opt,
            source_opt,
            weight_opt,
            trial_params_list,
            config,
            ctx,
            voxdims,
            bounds,
            device,
            verb,
            sample=sample,
            late_seeds=late_seeds,
            out_trials=work_trials,
        )
    if cost_trace is not None and save_cost_trace_path is not None:
        cost_trace.save(save_cost_trace_path)
        if verb >= 1:
            print(f"  Saved cost trace: {save_cost_trace_path} ({len(cost_trace.rows)} steps)")

    if auto:  # the second rung keeps the pure finish
        config = replace(config, cost=f"auto-{ctx.name}")
        if info is not None:
            info["finish"] = config.cost
    best_t = torch.tensor(best_params_phys, dtype=torch.float32, device=device)
    final_matrix = _residual_to_final(_p2m_fns()[0](best_t), setup, full_to_work)

    if full_to_work is not None:
        # --- resolution ladder, second rung ---------------------------------
        # The coarse search and the basin-widening stage ran on the work grid,
        # which is all they need: they are looking for the right *basin*. The
        # sharp stage is what sets the final precision, and it is worth the
        # base's own resolution -- measured on a 1 mm anat / 1.6 mm EPI pair,
        # finishing on the work grid cost 1.6% of the full-resolution lpc while
        # finishing here costs a few seconds. Same prep code on both rungs, so
        # the fit means the same thing on either side of the hand-off.
        if verb >= 1:
            print(f"Final stage at base resolution {tuple(base_out.shape)}:")
        # Decimating the base to the work grid blurs it: on ds006926 (3 mm EPI, 1 mm
        # T1) lpc near the answer read ~0.05 on the 3 mm grid, flat enough that every
        # work-grid trial ran to the bounds, while the base grid reads 0.43 there. So
        # the winner is picked HERE, among the work-grid best, its runner-up and the
        # raw starts (AFNI judges its null set at full resolution, unblurred too).
        # Matrices first: the work-grid params read about the work grid's pivot.
        carry = [best_params_phys] + [p for _, p in work_trials[1 : _LADDER_RUNNERS_UP + 1]]
        carry += list(late_seeds)
        carry_mats = [
            _residual_to_final(
                _p2m_fns()[0](torch.tensor(p, dtype=torch.float32, device=device)),
                setup,
                full_to_work,
            )
            for p in carry
        ]
        setup = _prepare_grid(
            base_out,
            base_header_out,
            source_native,
            source_header,
            # flipdrop: the outline steers the search (flip, robust) and is left out of
            # the final rung (drop, precise), as +ZZ drops its helper terms at the end.
            replace(
                config,
                base_mask=full_mask,
                lpc_edge="drop" if config.lpc_edge == "flipdrop" else config.lpc_edge,
            ),
            device,
            verb,
            save_automask_path=save_automask_path,
            save_weight_path=save_weight_path,
        )
        if auto:
            _auto_finish(setup.ctx, config.cost)
        if movie is not None:
            movie.set_map(lambda m, stp=setup: _residual_to_final(m, stp, None))
            movie.set_prefix("base grid")
        # The hand-off is a matrix, so it re-reads as params about the NEW grid's
        # centre -- a fit means the same transform on either side.
        _pivot.set(_grid_frame(setup.base_opt.shape, setup.ctx.base_voxdims, device))
        inv_align = plinalg.inv(setup.align_matrix)
        rung_trials = [
            _p2m_fns()[2](_crop_conj(inv_align @ m, setup.crop_offset, forward=False)).cpu().numpy()
            for m in carry_mats
        ]
        best_params_phys, best_refine_cost = _refine_progressive(
            setup.base_opt,
            setup.source_opt,
            setup.weight_opt,
            rung_trials,
            config,
            setup.ctx,
            setup.voxdims,
            setup.bounds,
            device,
            verb,
            sample=setup.sample,
            skip_blur=True,
        )
        best_t = torch.tensor(best_params_phys, dtype=torch.float32, device=device)
        final_matrix = _residual_to_final(_p2m_fns()[0](best_t), setup, None)
        # Downstream (the final-cost report) now reads the base grid directly.
        base, weight, ctx, voxdims, sample = (
            setup.base,
            setup.weight,
            setup.ctx,
            setup.voxdims,
            setup.sample,
        )
        full_to_work = None
        source_native = source_native.to(device)

    if info is not None:
        lim = config.coarse_range * config.range_scale
        info["rot_at_bound"] = bool(np.max(np.abs(np.asarray(best_params_phys)[3:6])) >= lim - 0.5)
        info["footprint_overlap"] = _footprint_overlap(
            setup, tuple(source_native.shape), final_matrix
        )
        if verb >= 1 and setup.start_footprint is not None:
            print(f"  Footprint overlap (fitted vs sampled): {info['footprint_overlap']:.2f}")
        info["score"] = lambda mats, st=setup, src=source_native: _common_scores(st, src, mats)
    if (verb >= 1 or info is not None) and cost_name in _BLOK_COSTS:
        own = _common_scores(setup, source_native, [final_matrix])
        if info is not None and own is not None:
            info["own_score"] = abs(own[0])
            info["own_signed"] = own[0]  # lpc: negative where it correlates positively
        if verb >= 1 and own is not None and (msg := _weak_fit_warning(ctx.name, abs(own[0]))):
            print(msg)

    if movie is not None:
        # The matrix the output is resampled with, so this frame IS the saved volume
        # (up to -final's interpolation) -- the movie ends on what the tool produced.
        movie.set_prefix("")
        movie.stage("")
        movie.capture_matrix(final_matrix, f"final  cost {best_refine_cost:.6f}", pinned=True)

    # AFNI-style final-fit parameter report. The final matrix is voxel base->
    # source; convert to AFNI DICOM mm when both affines are known so the numbers
    # are directly comparable to 3dAllineate, otherwise report in voxel space.
    if verb >= 1:
        from .affine import decompose_affine_sdu, format_final_fit_params, voxel_matrix_to_dicom

        if base_header_out is not None and source_header is not None:
            m_report = voxel_matrix_to_dicom(
                final_matrix, base_header_out["affine"], source_header["affine"]
            )
            space = "DICOM mm"
        else:
            m_report = final_matrix
            space = "voxel index"
        print(format_final_fit_params(decompose_affine_sdu(m_report), space=space))

    # Final output: single-step resampling from native source
    # Bring source_native back to GPU if it was offloaded
    source_native = source_native.to(device)

    # Optional diagnostic: write the source positioned by the cmass shift alone
    # (no refinement), so the placement can be eyeballed and reproduced or
    # hand-tuned via -cmass_direct.
    if save_cmass_path is not None:
        from .io import save_image

        if config.final_interp == "wsinc5":
            cmass_warped = apply_affine_wsinc5(source_native, cmass_final, base_out.shape)
        else:
            cmass_warped = apply_affine(
                source_native, cmass_final, base_out.shape, zero_outside=True
            )
        save_image(cmass_warped, save_cmass_path, header_info=base_header_out)
        if verb >= 1:
            print(f"  Saved cmass-shifted source: {save_cmass_path}")
    if config.final_interp == "wsinc5":
        if verb >= 1:
            print("Applying final wsinc5 interpolation...")
        warped = apply_affine_wsinc5(source_native, final_matrix, base_out.shape)
    else:
        warped = apply_affine(source_native, final_matrix, base_out.shape, zero_outside=True)

    if verb >= 1:
        # For blok costs, report the in-mask cost the optimiser actually achieved
        # (returned from refinement) — it's computed on the brain match points,
        # not the whole grid, so it isn't diluted by background bloks, and it's
        # free (no extra full-grid blok lattice to build). Other costs print the
        # full-grid value of the final warp.
        if cost_name in _BLOK_COSTS and sample is not None:
            print(f"Final cost ({config.cost}, in-mask): {best_refine_cost:.6f}")
        else:
            # Scored on the optimisation grid, where `weight` and `voxdims` live;
            # re-warping there costs one linear resample of a small volume.
            cost_warped = (
                warped
                if full_to_work is None
                else apply_affine(
                    source_native,
                    final_matrix @ plinalg.inv(full_to_work),
                    base.shape,
                    zero_outside=True,
                )
            )
            final_cost = _compute_cost(base, cost_warped, weight, ctx, voxdims)
            print(f"Final cost: {final_cost.item():.6f}")

    return final_matrix, warped
