"""Main warping engine - the heart of qwarp_torch.

This module implements IW3D_warpomatic() and IW3D_improve_warp() from
AFNI's mri_nwarp.c in PyTorch, with GPU-parallel batch processing.

Algorithm:
1. Level 0: global warp (full image patch, progressive basis complexity)
2. Levels 1..N: shrinking patches with 50% overlap
3. Within each level: 3D checkerboard decomposition into 8 phases
4. Within each phase: ALL patches optimized in parallel. They are *nearly* disjoint
   -- same-parity patches still share the voxel where they abut -- so write-backs go
   through `_dedup_last_wins` (or a serial loop) to stay deterministic.
   on GPU using batched Adam optimizer with autograd
5. After each phase: update global warp, proceed to next phase

Key speedups vs serial version:
  - Checkerboard batching: 8-50x (process B patches per GPU call)
  - Adam optimizer: 3-5x fewer evaluations than Powell (autograd gradients)
  - Fused 3-channel grid_sample: 2-3x less kernel overhead
  - No CPU-GPU sync in hot loop (all tensor ops, no .item())
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .._compile import safe_compile
from ..memory import gn_normal_eqs_voxel_chunk, plan_nonlinear_memory
from ..utils import _prefers_cuda_batching, accum_dtype, cpu_if_mps, linalg_device

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None

from fastfuncstuff import policy_linalg as plinalg

from .basis import (
    build_3d_basis_cubic,
    build_3d_basis_quintic,
    build_3d_basis_sincc,
    compute_half_widths_cubic,
    evaluate_patch_warp,
    evaluate_patch_warp_batched,
)
from .cost import (
    BatchedIncrementalCorrelation,
    IncrementalCorrelation,
    _auto_clip,
    _clip_weight,
    _make_kernel_1d,
    apply_incor_clip,
    batched_lpa_cost,
    incor_clipate,
)
from .cost_blok import (
    assign_bloks,
    lpa_value_pairs,
    lpc_value_pairs,
    prepare_blok_pairs,
    prepare_local_pearson_pairs,
)
from .cost_blok_brain import BrainLocalPearson
from .interp import (
    _compose_cpu_applies,
    batched_compose_and_interpolate,
    batched_compose_and_interpolate_multi,
    batched_interp_3ch_packed,
    batched_sample_scaled,
    batched_trilinear_interpolate,
    linear_slope,
    no_gather_compile,
    trilinear_interpolate,
    warp_image,
)
from .mask import cross_fill_no_data, data_coverage_mask, looks_skull_stripped
from .metrics import PATCH_METRICS, batched_patch_cost
from .optimizer import (
    BatchOptStats,
    optimize_warp_params_batched,
    optimize_warp_params_gauss_newton,
    optimize_warp_params_torch,
)
from .penalty import (
    basis_differences,
    compute_hexahedron_energy,
    compute_penalty_batched,
    hexahedron_penalty_energy,
    penalty_newton,
    penalty_value_and_grad,
)
from .weight import (
    _thd_cliplevel,
    add_background_band,
    compute_weight_image,
    flatten_brightness,
)

try:
    from .gn_triton import gn_normal_eqs_triton
except Exception:  # pragma: no cover - Triton is optional and CUDA-only
    gn_normal_eqs_triton = None

# Set when a fused launch actually fails on this machine (see _gn_accumulate).
_gn_triton_unavailable = False


def _set_gn_triton_unavailable(message: str) -> None:
    """Latch the fused normal equations off for the rest of the process, once."""
    global _gn_triton_unavailable
    if not _gn_triton_unavailable:
        _gn_triton_unavailable = True
        print(f"** {message}")


# Cache for torch.compile'd building-block functions (stable identity, compiled once)
_compile_cache: dict[str, Callable[..., Any]] = {}


def _maybe_compile(
    fn: Callable[..., Any], name: str, device: torch.device, do_compile: bool
) -> Callable[..., Any]:
    """Return a compiled version of fn for CUDA, caching by name.

    Uses :func:`safe_compile` so an inductor/clang failure degrades to eager for the
    rest of the process (never crashes a run) and the shared PCH policy is applied.
    The name-keyed cache is process-global, so a building block compiled once is
    reused across every volume/frame -- warmup is paid a single time and amortized
    over an entire 4-D series (the timeseries win; see principles/torch.compile.md)."""
    if device.type != "cuda" or not do_compile:
        return fn
    if name not in _compile_cache:
        _compile_cache[name] = safe_compile(fn, dynamic=True)
    return _compile_cache[name]


@contextmanager
def _tf32_matmul(enable: bool) -> Generator[None]:
    """Temporarily allow TF32 tensor-core float32 matmul, restoring on exit.

    Scoped -- never a process-global default -- so the qwarp fast path can use tensor
    cores without shifting float32 matmul precision in other tools (allineate/GLM),
    which would break their reference-parity benchmarks. Safe for this solver: the
    TF32-affected matmuls only assemble the Gauss-Newton step, which is accepted only
    if the exact NCC cost (computed in full float32, no matmul) improves -- so reduced
    step precision can at worst waste an iteration, never corrupt the result."""
    if not enable:
        yield
        return
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn


@dataclass
class QwarpConfig:
    """Configuration for the qwarp algorithm."""

    minpatch: int = 25
    """Minimum patch size (odd number, >= 5). Controls detail level."""

    work_margin: int | None = None
    """Blank voxels to leave around the brain on every face of the work grid.

    ``None`` keeps AFNI's rule, which leaves a fraction of the *matrix* blank and
    so normalises the brain to about three quarters of the box whatever came in.
    A number here measures the same margin from the brain support instead, and
    crops the faces that already have more air than that -- every level's cost is
    linear in work-grid voxels, and on a large-FOV volume most of those voxels are
    air. See :func:`_compute_support_padding`.
    """

    blur_base: float = 2.345
    """Fixed base-image blur FWHM in voxels. Matches AFNI's default."""

    blur_source: float = 2.345
    """Fixed source-image blur FWHM in voxels. Matches AFNI's default."""

    pblur_base: float = 0.0
    """Progressive base blur fraction of geometric patch width (0 = off)."""

    pblur_source: float = 0.0
    """Progressive source blur fraction of geometric patch width (0 = off)."""

    use_quintic: bool = False
    """Use quintic (5th order) basis at final level (3dQwarp's -Qfinal)."""

    quintic_only: bool = False
    """Use the quintic basis at every level (-Qonly). AFNI patch sweep only."""

    interp: str = "linear"
    """Image interpolation used when sampling the source during cost evaluation
    (warped_source). AFNI 3dQwarp optimizes with linear; higher-order kernels
    (cubic/quintic/heptic/wsinc5) cost more for ~no output-quality gain because
    output sharpness comes from `final_interp`, not estimation. The fused per-patch
    inner loop is always linear regardless of this setting."""

    final_interp: str = "wsinc5"
    """Image interpolation for the final warped output (single pass over the
    original source through the total warp). Defaults to wsinc5 like 3dQwarp."""

    use_lite: bool = True
    """Use 'lite' (reduced parameter) basis functions."""

    workhard: tuple[int, int] | None = None
    """(start_lev, end_lev) inclusive range for double-pass optimization, or None
    to disable. end_lev < 0 means "through the last level"."""

    superhard: tuple[int, int] | None = None
    """Like :attr:`workhard`, with each of the two passes run twice (3dQwarp's hidden
    -superhard). AFNI patch sweep only."""

    cost_method: str = "pearclp"
    """Cost function: 'pearclp' (clipped Pearson), 'pearson', 'lpc' / 'lpa'
    (AFNI-faithful local Pearson over a single global truncated-octahedron blok
    lattice, matching 3dQwarp -- lpc negates, lpa takes |.|), or 'lpa_alt' (the
    older Gaussian/box separable-convolution local Pearson)."""

    blok_rad: float = 6.54321
    """Blok radius in voxels for the lpc/lpa cost. Matches 3dQwarp's fixed tohd
    radius (create_INCORR_BLOK_set(..., GA_BLOK_TOHD, 6.54321))."""

    lpc_ppow: float = 1.0
    """AFNI ppow exponent on |Fisher-z| in the local-Pearson aggregation."""

    penalty_factor: float = 0.033
    """Base Jacobian-energy penalty factor. Matches AFNI's Hpen_fbase=0.033."""

    coverage: bool = False
    """Treat exact-zero and non-finite voxels as missing data: no weight there, and each
    image's hole filled from the other for the fit (never the output). Without it tissue
    is stretched into slices the source never acquired, as 3dQwarp also does. A
    skull-stripped image's background is left alone: that edge is real."""

    flatten_sigma: tuple[float, float, float] | None = None
    """Fit images divided by their own local mean, a Gaussian of this many voxels along
    (x, y, z). Pearson allows one gain for the whole image, so a smooth brightness
    difference is otherwise explained by bending tissue. None: off. Never the output."""

    background_band: int = 15
    """Voxels of empty background around a masked (skull-stripped) base that the
    automatic weight keeps at the median brain weight; 0 disables it. Not AFNI:
    3dQwarp's weight is zero there, which lets Gauss-Newton squeeze tissue past
    the template edge at no cost. A base whose background is not exactly zero
    gets no band. Wider than 15 measured no further gain on anat->MNI."""

    hybrid_polish_iters: int = 10
    """Adam steps after the Gauss-Newton pass when ``optimizer="hybrid"``. Short by
    design: GN has already done the travelling, this only recovers what the
    least-squares surrogate could not see."""

    polish_grad: str = "autograd"
    """How the hybrid polish gets its gradient. ``"autograd"``: backpropagation
    through the warp, which switches every fused kernel off and makes the polish
    most of a hybrid run. ``"analytic"``: the Gauss-Newton Jacobian times the
    cost's per-voxel derivative, plus the fused penalty gradient
    (``penalty_value_and_grad``); drops the global warp's Jacobian, as GN does."""

    hybrid_polish_maxlev: int | None = None
    """Last level that gets the hybrid polish; finer levels run Gauss-Newton alone.
    ``None`` polishes every level. The polish runs under autograd, which bypasses
    the fused kernels, so it is most of a hybrid run's time; and what it buys over
    GN alone is at the coarse levels, where GN's surrogate stops short on the big
    patches."""

    gn_iters: int = 8
    """Gauss-Newton iterations at the *finest* levels, where a phase holds tens of
    thousands of patches and an iteration is expensive.

    Measured as a binding ceiling, not a generous one: at 8 iterations the loop was
    still improving the cost in 88-93% of patch groups. Raising it costs time
    linearly, so the ceiling is scaled by how cheap the level is -- see
    :attr:`gn_iters_coarse`."""

    gn_iters_coarse: int = 8
    """Gauss-Newton ceiling where a phase holds few patches. Equal to
    :attr:`gn_iters` by default, i.e. the taper is off.

    The idea it implements is sound and was measured: residual left at a coarse
    level does not stay there, so spending more iterations early should reduce what
    the fine levels have to undo. Raising this to 32 does improve the result --
    ls 0.2320 against 0.2363, about four times the run-to-run noise.

    It is off because the premise that coarse levels are *cheap* turned out to be
    false. A coarse phase holds 16 patches against a fine phase's 67000, but each
    patch is correspondingly enormous, and every level covers the same volume; the
    measured per-level times are nearly flat (4.9, 5.3, 4.9, 3.1, 2.8, 2.5, 2.5,
    2.6, 3.2, 5.5, 9.9 s). So the taper is not a free lunch, it is a straight trade:
    +108% runtime for +1.9% on ls. Worth it for a final warp, not for a tuning
    sweep, so it is a choice rather than a default."""

    gn_stop_rule: str = "first_reject"
    """When the Gauss-Newton loop ends. ``"first_reject"`` (the original rule): as
    soon as every patch was rejected or gained < tol in the same iteration, so one
    all-reject round ends the fit -- with 1-6 patches at level 0 and levels 1-3 it
    routinely ends after 2 iterations. ``"freeze"``: a rejection raises the
    damping and retries; a patch stops only on an accepted step that gains < tol or
    at the damping cap (AFNI's NEWUOA likewise keeps going past failed trials).
    Opt-in until measured on the label cohort."""

    gn_iters_lev0: int | None = None
    """Gauss-Newton budget per basis at level 0, the single global patch. ``None``
    keeps the ordinary ceiling (:attr:`gn_iters_coarse`, 8). AFNI gives NEWUOA
    ``8*npar+31`` evaluations there; one B=1 GN iteration is one volume pass, so 30
    iterations cost about one fine level."""

    ball_constraint: bool = False
    """AFNI's BALLOPT: once a level's patch has a side under 15 voxels (19 for the
    quintic bases), constrain each patch's parameters to an L2 ball of radius
    :data:`BALL_PARAM_MAX` instead of the per-parameter box, for that level and every
    finer one (AFNI never switches back). The ball allows single coefficients 2-6x
    larger than the box but a smaller total norm. Gauss-Newton path only; opt-in
    until measured."""

    weight_afni: bool = False
    """3dQwarp's weight, box and blur taps: blur the weight with a *sigma* of 4.5 (ffs used
    FWHM 4.5), erode with AFNI's peel-and-redilate (ffs: a plain 6-connected
    erosion, a voxel smaller everywhere), and take the patch ladder's box from
    ``MRI_autobbox`` (cluster + peel, no clip) instead of the nonzero extent. With
    AFNI's wider weight the brain edge may be covered without
    :attr:`background_band`; re-ask that once this is measured. Opt-in."""

    incor_afni: bool = False
    """AFNI's INCOR scoring. For lpa and lpc under ``gn_target="cost"``: its bloks across a
    patch's edge, slip included (:class:`cost_blok_brain.BrainLocalPearson`). For the global correlations: pearclp clips at
    ``THD_cliplevel(0.321)`` and the 0.987 quantile (capped at 6.543x the bottom),
    replaces values slightly *beyond* the clip and divides a clipped voxel's weight
    by 1 + its clipped coordinates (``INCOR_clipate``); pearclp and pearson then
    score atanh(r), which reweights the correlation against the penalty by
    1/(1 - r^2). ffs's pearclp clamps at the 1st/99th percentiles at full weight and
    scores raw r. Batched path only; opt-in until measured."""

    noneg: str = "off"
    """Zero the images' negative values first: ``"all"`` (3dQwarp's -noneg), ``"off"``, or
    ``"leftover"``, only in an image where they hold under 2% of the total, as sharp
    resampling leaves (0.7% at most in 36 brain pairs) and an MP2RAGE or demeaned image does
    not. One is enough to make 3dQwarp, and so ``incor_afni``, drop pearclp for the plain
    correlation."""

    gn_target: str = "patch"
    """What the Gauss-Newton step heads for, with the plain correlations. ``"patch"``:
    the patch's own zero-normalised residual, the penalty left to accept/reject.
    ``"cost"``: the exact gradient of the reported cost -- the correlation over the
    whole volume, clips and Fisher z included, plus the penalty -- so the step and
    the score agree."""

    gn_step_search: bool = False
    """Try the Gauss-Newton step at full, half and quarter length each iteration
    and keep whichever gives the lowest true cost (correlation + penalty) per patch.
    The GN model is built from the correlation residual alone, so a plain step can be
    accepted while raising the penalty -- a suspected cause of ffs warps being
    rougher than 3dQwarp's (det J < 0.5 in 12.4% of voxels against 4.8%). Costs two
    extra cost evaluations per iteration; opt-in until measured."""

    penalty_carry: bool = False
    """3dQwarp's running penalty. It works the energy field out once per level, then after
    each patch stores that patch's energies as seen from inside the patch, where the
    edge voxels lack their outer neighbours, and never refreshes them. The errors add up
    over the level (NIREP level 8: a total 20x the warp's own), and since the penalty is
    the fourth root of that total, each new distortion costs several times less. Off, the
    total is the warp's own at every phase."""

    lev0_schedule: str = "ffs"
    """Bases and bounds of the global level 0. ``"ffs"``: cubic_lite, cubic,
    quintic_lite, all under the per-parameter box. ``"afni"``: 3dQwarp's order and
    bounds -- sincc and cubic_lite under the box, then cubic, quintic_lite and the full
    quintic (81 parameters) under the L2 ball. The last does next to nothing on patches
    under ~9 million voxels, as in 3dQwarp (:data:`AFNI_BASIS_BYTES`)."""

    patch_sweep: str = "ffs"
    """How each level's patches are laid out. ``"ffs"``: a lattice from the bottom of
    the box, the last patch pulled back inside it. ``"afni"``: 3dQwarp's sweep --
    odd levels from the bottom, even levels from the top; a last patch within a
    quarter width of the edge is stretched to it rather than followed by another;
    pulled-back patches run in phases after the rest, so they see their neighbour's
    update as AFNI's serial sweep does. Under ``"ffs"`` a pulled-back patch shares a
    phase with the same-parity patch it overlaps by up to a quarter width, both are
    solved against the old warp, and the later write erases the earlier one: a seam,
    measured as det J <= 0 already at level 2 on NIREP. Single-volume path only;
    opt-in until measured."""

    gn_coarse_patches: int = 2000
    """Patch count at which the coarse ceiling applies in full; above it the budget
    tapers toward :attr:`gn_iters` as the square root of the patch count."""

    cc_radius: int = 4
    """Neighbourhood half-width for ``cost_method="lncc"``. Clamped per level so the
    window fits inside the patch -- an oversized window makes every voxel see the same
    whole-patch statistics, silently turning the local metric into a global one."""

    mind_radius: float = 1.0
    """Patch radius for the MIND / MIND-SSC descriptors."""

    penalty_first_level: int = 3
    """First level to apply penalty (no penalty before this). Matches AFNI's
    Hpen_first_lev=3; on first activation the factor is halved."""

    shrink: float = 0.749999
    """Patch shrinkage factor between levels."""

    max_level: int = 666
    """Maximum refinement level."""

    start_level: int = 0
    """Starting level (0 = global)."""

    start_patch: int = 0
    """Start the ladder at the first level whose patch is this wide (voxels), or 0.

    A ladder index is the wrong unit for a caller who knows the scale they want to
    work at: the level that lands on a 9-voxel patch depends on the autobox width
    and the shrink factor, so asking for "level 10" is asking for an answer to a
    calculation this function is already doing. Callers resuming a fit that has
    already solved the coarse deformation -- the optiwarp hand-off above all --
    want a patch size. Overrides :attr:`start_level` when set."""

    warp_flags: int = 0
    """Bit flags: 1=no-x-disp, 2=no-y-disp, 4=no-z-disp."""

    axis_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Per-axis displacement scaling (0-1). E.g., (0.2, 0.8, 0.3) = mostly Y."""

    verb: int = 1
    """Verbosity level (0=quiet, 1=normal, 2=detailed)."""

    optimizer: str = "gn"
    """Per-patch optimizer, for **both** the ME-scaled polish and the ordinary warp:
    'gn' (Levenberg-damped Gauss-Newton with an analytic image-gradient Jacobian,
    the default) or 'adam' (autodiff, any cost).

    'gn' is the default because it is faster *and* better wherever it applies, and
    it degrades to 'adam' automatically where it does not (see gn_capable), so the
    choice costs nothing on the costs it cannot serve. On the benchmark's
    anat->MNI lpa fit it is 140.8s -> 22.7s with r against AFNI's anatQQ going
    0.8302 -> 0.8305. The reason is structural: Adam needs a backward pass per
    step and converges in ~60 iterations per level, while GN builds (JtJ, Jtr)
    from the steepest-descent images with no backward at all and converges in ~8.
    ('hybrid' adds a short Adam polish after GN; measured *worse* on lpa --
    44.1s and r=0.8218 -- because Adam is unreliable on this cost's rough
    surface. It remains available for costs where the surrogate leaves a gap.)

    'gn' needs a least-squares surrogate, which the correlation costs have -- the
    plain ones through a patch-wide zero-normalised residual, lpa, lncc and lpc
    through a locally normalised one. lpc reaches it by flipping the sign of the
    residual, since its optimum is anti-correlation. It falls back to adam for the
    descriptor costs, which have no residual form at all.

    Measured on a 193^3 T1->MNI fit against AFNI 3dQwarp's 543.2s: pearclp 35.0s ->
    13.1s, lpa 96.7s -> 15.9s, lncc 131.5s -> 15.0s. On lpa it is also *better* than
    adam on every independent metric. Every step is accepted or rejected on the true
    cost, so the surrogate steers but the reported functional still decides."""

    batch_optimizer_lr: float = 0.008
    """Learning rate for the batched Adam optimizer."""

    batch_optimizer_iters: int = 60
    """Max iterations for batched Adam optimizer per phase."""

    batch_optimizer_tol: float = 1e-4
    """Per-patch relative-improvement threshold below which a patch counts as
    'stalled'. Lower => patches keep optimizing longer (more warp, slower)."""

    batch_optimizer_patience: int = 5
    """Consecutive stalled steps before a patch is considered converged. The
    batch loop stops only once every patch has converged (or hits the iter cap)."""

    batch_optimizer_iters_lev0: int = 120
    """Max Adam iterations for the single global level-0 patch, on every device.
    Only the Adam optimizer reads it; Gauss-Newton's level-0 budget is
    :attr:`gn_iters_lev0`."""

    hfactor_q: float = 1.0
    """AFNI-style Hfactor shrinkage for *fine* patches: at the lev=1 patch size
    Hfactor=1.0, and as patches shrink Hfactor decreases toward hfactor_q.
    Values below 1 tighten the per-patch displacement bound at deep levels;
    AFNI's default 1.0 disables the mechanism. Range [0.1, 1.0]."""

    maxdisp: float = 0.0
    """Maximum allowed displacement in voxels. 0 = no limit (default).
    If set, displacement fields are clamped after each level."""

    lpa_sigma: float = 4.0
    """Kernel parameter (voxels) for LPA local neighborhoods.
    For ``lpa_kernel="gauss"``: Gaussian sigma (effective radius ~3*sigma).
    For ``lpa_kernel="box"``: half-width radius (cube side = 2*r+1)."""

    lpa_kernel: str = "gauss"
    """Kernel type for LPA neighborhoods: ``"gauss"`` or ``"box"``."""

    level_stop_tol: float = 0.0
    """Early stopping: if a level improves cost by less than this fraction, stop
    refining further. 0 = disabled (default). E.g. 0.0001 stops when improvement
    drops below 0.01% of current cost."""

    reject_worse_levels: bool = False
    """If a refinement level makes the global cost worse, restore the previous
    level's warp and stop refining. The finest levels over-warp first, so once a
    level degrades the fit, going finer rarely recovers it. Off by default
    (AFNI-style 'always run every level'); the global-cost readout it keys on is
    a coarse proxy that can trip on volumes near the threshold, and in the
    source-batched path that made a couple of volumes bifurcate to a different
    (whole-level) warp than their solo qwarp run. Set True to re-enable."""

    compile: bool = False
    """Use torch.compile for building-block functions (CUDA only).
    Requires warmup on first volume; may not help for small patches."""

    pyramid_factor: int = 1
    """Coarse-to-fine resolution pyramid factor (1 = off, the default).
    When >1, the coarse levels are solved on a volume downsampled by this
    factor per axis, then the warp is upsampled to seed full-resolution
    refinement of the fine levels. The coarse levels are the GPU-compute
    bottleneck on large (e.g. 1mm anatomical) volumes -- an N× downsample is
    ~N³ less work there. Opt-in because aggressive downsampling can change the
    warp; validate against the non-pyramid result. Only applies when
    start_level==0 and no initial warp is supplied."""

    level_callback: Callable[..., None] | None = None
    """Optional callback fired after each level completes. Signature:
    ``cb(level: int, xd: Tensor, yd: Tensor, zd: Tensor, warped_source: Tensor)``.
    Tensors are on the padded grid in whatever device the warp ran on; the
    callee is responsible for cropping and moving to CPU if needed. Used to
    save per-level intermediate warps and warped images."""

    movie_recorder: Any = None
    """Optional :class:`~fastfuncstuff.viz.warp_movie.WarpMovieRecorder` on the
    UNPADDED base grid. :func:`qwarp` declares the padding to it; frames are captured
    after each checkerboard phase and pinned at each level's end."""


@dataclass
class WarpState:
    """Internal state during warp optimization."""

    xd: Tensor = field(default_factory=lambda: torch.empty(0))
    yd: Tensor = field(default_factory=lambda: torch.empty(0))
    zd: Tensor = field(default_factory=lambda: torch.empty(0))
    warp_3ch: Tensor = field(default_factory=lambda: torch.empty(0))
    warped_source: Tensor = field(default_factory=lambda: torch.empty(0))

    nx: int = 0
    ny: int = 0
    nz: int = 0
    cost: float = 666.666
    patches_done: int = 0
    patches_skipped: int = 0
    last_level: int = 0  # highest refinement level executed (for pyramid hand-off)

    # One entry per pyramid level: patch size, the cost either side of it, how long
    # it took, and how many patches ran. Recorded because the levels are a
    # *trajectory*, not independent settings -- a run at minpatch 5 passes through
    # 25, 19, 13 and 9 on the way down, so one run already contains the answer to
    # "was going finer worth it?" that testing each minpatch separately pays for
    # five times over. See `qwarp_level_gains`.
    level_log: list[dict] = field(default_factory=list)

    # Gradient of the source volume, stacked (3, nz, ny, nx). Built on first use by
    # the Gauss-Newton path and kept, because without -pblur it is the same for every
    # patch of every level and rebuilding it per phase would cost more than the solve
    # it feeds. Keyed on the source tensor it was taken from: with -pblur the source
    # is re-blurred per level, and a stale gradient left GN solving for an image the
    # cost was not scoring (accept/reject kept it correct, only slow).
    source_grad_3ch: Tensor = field(default_factory=lambda: torch.empty(0))
    source_grad_of: Tensor | None = None

    # The energy field of ``QwarpConfig.penalty_carry``; None when it is off.
    carried_energy: Tensor | None = None

    # Per-level optimizer-budget telemetry (batched path only); reset each level.
    opt_steps_weighted: int = 0  # sum over batches of steps_run * B
    opt_patches_counted: int = 0  # patches that went through the batched optimizer
    opt_hit_budget: int = 0  # patches still improving at the iteration cap

    def set_warp(self, xd: Tensor, yd: Tensor, zd: Tensor) -> None:
        """Pack a displacement field once and expose its channels as writable views."""
        self.warp_3ch = torch.stack((xd, yd, zd))
        self.xd, self.yd, self.zd = self.warp_3ch.unbind(0)

    def packed_warp(self) -> Tensor:
        """Return packed storage, repairing it after whole-field replacement."""
        packed = self.warp_3ch
        shares_storage = (
            packed.ndim == 4
            and packed.shape[0] == 3
            and packed[0].data_ptr() == self.xd.data_ptr()
            and packed[1].data_ptr() == self.yd.data_ptr()
            and packed[2].data_ptr() == self.zd.data_ptr()
        )
        if not shares_storage:
            self.set_warp(self.xd, self.yd, self.zd)
        return self.warp_3ch


@dataclass
class PatchSpec:
    """Specification for one patch in the grid."""

    ibot: int
    itop: int
    jbot: int
    jtop: int
    kbot: int
    ktop: int
    gi: int  # grid index for checkerboard coloring
    gj: int
    gk: int
    snapped: int = 0
    """Axes (bits x=1, y=2, z=4) along which the patch was pulled back from the sweep's
    regular step to stay inside the box, so it overlaps its same-parity neighbour
    there by more than the shared seam voxel. AFNI's serial
    sweep handles that for free; a batched phase would solve both against the same old
    warp and let the later write erase the earlier one, so these get phases of their
    own (see :func:`_checkerboard_phases`)."""


Padding3D = tuple[int, int, int] | tuple[int, int, int, int, int, int]


def _padding_faces(padding: Padding3D) -> tuple[int, int, int, int, int, int]:
    """Return `(x-, x+, y-, y+, z-, z+)`, accepting legacy symmetric padding."""
    if len(padding) == 3:
        px, py, pz = padding
        return px, px, py, py, pz, pz
    return padding


def _compute_support_padding(
    base: Tensor,
    minimum_xyz: tuple[int, int, int] = (9, 9, 9),
    initial_warp: tuple[Tensor, Tensor, Tensor] | None = None,
    margin_xyz: tuple[int, int, int] | None = None,
    afni_box: bool = False,
) -> tuple[int, int, int, int, int, int]:
    """qwarp work-grid geometry relative to the base's support, per volume face.

    Matches the zero-padding rule in AFNI `3dQwarp.c`: threshold at
    `0.33 * THD_cliplevel(base, 0.22)`, find the support box, then add only the
    shortfall needed to leave `rintf(0.1234 * dimension) + 1` blank slices, with
    at least three newly padded slices on every face. An initial warp enlarges the
    minimum from displacement inside the fixed-image support only; unconstrained
    values in air cannot inflate the work grid.

    ``afni_box`` measures the box as 3dQwarp does, around the largest cluster after an
    erosion (``MRI_autobbox``). Boxing every bright voxel lets ghosts and noise around an
    unstripped EPI stretch the grid, and with it the size and number of patches.

    ``margin_xyz`` replaces that rule with an explicit number of blank voxels to
    leave on each face, and drops the "at least three more" floor -- so a face
    that already has *more* air than asked for comes back **negative**, meaning
    crop rather than pad. AFNI's rule is a fraction of the matrix, which
    normalises the brain to about three quarters of the box whatever the input
    was; that is scale-free and safe, but on a large-FOV volume it keeps a rind
    of air that every level then pays for in voxels. Cropping to the support and
    padding from *there* is the same geometry measured from the brain instead.
    """
    if base.ndim != 3:
        raise ValueError(f"base must be 3-D, got shape {tuple(base.shape)}")
    nz, ny, nx = base.shape
    clip = 0.33 * _thd_cliplevel(base, 0.22)
    support = (base >= clip) & (base != 0)
    if afni_box:
        from .autobox import autobox_mask

        support = autobox_mask(support.float(), clip=False)
    if not bool(support.any()):
        i0 = j0 = k0 = 0
        i1, j1, k1 = nx - 1, ny - 1, nz - 1
    else:
        kz = torch.where(support.any(dim=(1, 2)))[0]
        jy = torch.where(support.any(dim=(0, 2)))[0]
        ix = torch.where(support.any(dim=(0, 1)))[0]
        k0, k1 = int(kz[0]), int(kz[-1])
        j0, j1 = int(jy[0]), int(jy[-1])
        i0, i1 = int(ix[0]), int(ix[-1])

    if initial_warp is not None:
        if any(tuple(component.shape) != tuple(base.shape) for component in initial_warp):
            raise ValueError("initial warp components must match the unpadded base shape")
        active = (slice(k0, k1 + 1), slice(j0, j1 + 1), slice(i0, i1 + 1))
        minimum_xyz = tuple(
            max(floor, int(torch.ceil(component[active].detach().abs().max()).item()) + 3)
            for floor, component in zip(minimum_xyz, initial_warp, strict=True)
        )
    if margin_xyz is None:
        tx = max(int(round(0.1234 * nx)) + 1, minimum_xyz[0])
        ty = max(int(round(0.1234 * ny)) + 1, minimum_xyz[1])
        tz = max(int(round(0.1234 * nz)) + 1, minimum_xyz[2])
        floor = 3
    else:
        tx, ty, tz = (max(m, n) for m, n in zip(margin_xyz, minimum_xyz, strict=True))
        floor = None

    faces = (
        tx - i0,
        tx - (nx - 1 - i1),
        ty - j0,
        ty - (ny - 1 - j1),
        tz - k0,
        tz - (nz - 1 - k1),
    )
    if floor is None:
        return faces
    x0, x1, y0, y1, z0, z1 = (max(floor, f) for f in faces)
    return x0, x1, y0, y1, z0, z1


def _pad_volume(
    vol: Tensor,
    pad_x: int | tuple[int, int],
    pad_y: int | tuple[int, int],
    pad_z: int | tuple[int, int],
) -> Tensor:
    """Zero-pad a 3D volume symmetrically."""
    # F.pad order: (x_left, x_right, y_left, y_right, z_left, z_right)
    import torch.nn.functional as F

    px0, px1 = (pad_x, pad_x) if isinstance(pad_x, int) else pad_x
    py0, py1 = (pad_y, pad_y) if isinstance(pad_y, int) else pad_y
    pz0, pz1 = (pad_z, pad_z) if isinstance(pad_z, int) else pad_z
    return F.pad(vol, (px0, px1, py0, py1, pz0, pz1), mode="constant", value=0)


def _pad_volume_faces(vol: Tensor, padding: Padding3D) -> Tensor:
    px0, px1, py0, py1, pz0, pz1 = _padding_faces(padding)
    return _pad_volume(vol, (px0, px1), (py0, py1), (pz0, pz1))


def _extend_volume_faces(vol: Tensor, padding: Padding3D) -> Tensor:
    """:func:`_pad_volume_faces` with the edge values carried outwards, for a warp field:
    zeros past an edge that moves are a cliff, which the penalty takes for a huge fold."""
    px0, px1, py0, py1, pz0, pz1 = _padding_faces(padding)
    for axis, (lo, hi) in enumerate(((pz0, pz1), (py0, py1), (px0, px1))):
        n = vol.shape[axis]
        at = torch.arange(-lo, n + hi, device=vol.device).clamp(0, n - 1)
        vol = vol.index_select(axis, at)
    return vol


def _crop_padding(vol: Tensor, padding: Padding3D, shape: tuple[int, int, int]) -> Tensor:
    """Undo ``_pad_volume_faces``, returning a tensor on the original ``(nz, ny, nx)``.

    A face may be negative, meaning the work grid was *cropped* in from the input
    on that side rather than padded out; undoing it pads the missing slices back
    with zeros. For a warp field that is the right filler -- outside the work box
    nothing was estimated, so nothing moves.
    """
    faces = _padding_faces(padding)
    px0, px1, py0, py1, pz0, pz1 = faces
    nz, ny, nx = shape
    if min(faces) >= 0:
        return vol[..., pz0 : pz0 + nz, py0 : py0 + ny, px0 : px0 + nx]
    return _pad_volume(vol, (-px0, -px1), (-py0, -py1), (-pz0, -pz1))


def _blur_for_patch(
    vol: Tensor,
    fixed_fwhm: float,
    progressive_fraction: float,
    patch_shape: tuple[int, int, int],
    afni: bool = False,
) -> Tensor:
    """Return AFNI's registration-only blur for one patch level (``afni``: with its taps).

    ``patch_shape`` is ``(nz, ny, nx)``.  AFNI defines progressive FWHM as the
    fraction times the geometric mean patch width, then combines it in quadrature
    with the fixed FWHM. Negative fixed values select its ball-median filter.
    """
    from .weight import _gaussian_smooth_3d, _median_filter_ball

    nz, ny, nx = patch_shape
    progressive_fraction = min(0.25, max(0.0, progressive_fraction))
    if progressive_fraction > 0.0:
        if nz >= 5:
            progressive_fwhm = progressive_fraction * (nx * ny * nz) ** (1.0 / 3.0)
        else:
            progressive_fwhm = progressive_fraction * math.sqrt(nx * ny)
    else:
        progressive_fwhm = 0.0

    # AFNI substitutes 0.1 when progressive blur is requested with a zero fixed
    # blur, preserving Gaussian (rather than median) mode without materially
    # changing the requested progressive width.
    fixed = 0.1 if progressive_fraction > 0.0 and fixed_fwhm == 0.0 else fixed_fwhm
    sign = 1.0 if fixed >= 0.0 else -1.0
    actual_fwhm = sign * math.hypot(progressive_fwhm, fixed)
    if actual_fwhm >= 0.5:
        return _gaussian_smooth_3d(vol, actual_fwhm / 2.355, afni=afni)
    if actual_fwhm <= -1.0:
        return _median_filter_ball(vol, -actual_fwhm)
    return vol


def _compute_qwarp_weight(base: Tensor, afni: bool = False) -> Tensor:
    """AFNI 3dQwarp's default ``mri_weightize`` pipeline.

    ``afni`` fixes the places it departed from 3dQwarp: the blur is a sigma of
    4.5 (ffs read it as a FWHM, sigma 1.91), the erosion is AFNI's peel with
    re-dilation rather than a plain one, which was a voxel smaller everywhere, and
    the median leaves the zeros around the brain out.
    """
    return compute_weight_image(
        base,
        gauss_fwhm=4.5,
        median_radius=2.25,
        clusterize=True,
        hist_cliplevel=True,
        edge_before_smoothing=True,
        gauss_sigma=4.5 if afni else None,
        erode="afni" if afni else "6conn",
        afni_filters=afni,
    )


def qwarp(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None = None,
    mask: Tensor | None = None,
    initial_warp: tuple[Tensor, Tensor, Tensor] | None = None,
    config: QwarpConfig | None = None,
    device: torch.device | None = None,
    pad: bool = True,
    level_log: list[dict] | None = None,
    padding: Padding3D | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute nonlinear warp from source to base image.

    ``level_log``, if given, is filled with one record per pyramid level: patch
    size, the cost either side of it, and how long it took. An out-parameter rather
    than a fifth return value so existing callers are untouched.

    This is the main entry point, equivalent to IW3D_warp_s2bim().

    AFNI-style internal padding is applied by default. The returned warp field
    covers the padded grid (larger than input), while the warped image is
    cropped back to the original size.

    Args:
        base: (nz, ny, nx) base/target image.
        source: (nz, ny, nx) source image to warp.
        weight: Optional (nz, ny, nx) weight image. Auto-generated if None.
        mask: Optional (nz, ny, nx) byte mask. Derived from weight if None.
        initial_warp: Optional (xd, yd, zd) tuple of initial displacement fields.
        config: QwarpConfig settings. Uses defaults if None.
        device: Torch device. Inferred from base if None.
        pad: Apply AFNI-style internal zero-padding (default True).
        padding: Optional precomputed padding shared with planning and output I/O.
            When supplied, qwarp uses it verbatim instead of deriving it again.

    Returns:
        (warped_image, warp_xd, warp_yd, warp_zd):
          - warped_image: (nz, ny, nx) source warped to match base (original size).
          - warp_xd/yd/zd: (nz_pad, ny_pad, nx_pad) displacement fields on
            padded grid, in voxel units. Larger than input to allow edge warping.
    """
    if config is None:
        config = QwarpConfig()
    if device is None:
        device = base.device

    # Enable TF32 for matmuls on Ampere+ GPUs (free perf, ~1e-5 precision)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    base = base.float().to(device)
    source = source.float().to(device)
    nz_orig, ny_orig, nx_orig = base.shape
    base, source = (_drop_negatives(v, config.noneg) for v in (base, source))
    if config.incor_afni and config.cost_method == "pearclp":
        if float(base.min()) < 0 or float(source.min()) < 0:
            if config.verb >= 1:
                print("Negative values in the images: plain Pearson, as 3dQwarp does (see -noneg)")
            config = replace(config, cost_method="pearson")
    if initial_warp is not None and any(
        tuple(component.shape) != tuple(base.shape) for component in initial_warp
    ):
        raise ValueError("initial warp components must match the unpadded base shape")

    source_out = source  # what gets resampled; base and source below are only for the fit
    base_in = base
    cover = None
    if config.coverage:
        covers = [data_coverage_mask(v) for v in (base, source)]
        covers = [None if looks_skull_stripped(c) else c for c in covers]
    if config.flatten_sigma is not None:
        sig = config.flatten_sigma
        base, source = (flatten_brightness(v, 1.0, [1 / x for x in sig]) for v in (base, source))
    if config.coverage:
        base, source, cover = cross_fill_no_data(base, source, *covers)

    if padding is None:
        padding = (
            _compute_support_padding(
                base_in,
                initial_warp=initial_warp,
                margin_xyz=(config.work_margin,) * 3 if config.work_margin is not None else None,
                afni_box=config.weight_afni,
            )
            if pad
            else (0, 0, 0)
        )
    elif not pad and any(padding):
        raise ValueError("explicit nonzero padding conflicts with pad=False")
    padding = _padding_faces(padding)
    do_pad = any(padding)

    if do_pad:
        base_p = _pad_volume_faces(base, padding)
        source_p = _pad_volume_faces(source, padding)
        if config.verb >= 1:
            px0, px1, py0, py1, pz0, pz1 = padding
            print(
                f"qwarp_torch: padding x={px0}/{px1}, y={py0}/{py1}, z={pz0}/{pz1} => "
                f"{base_p.shape[2]}x{base_p.shape[1]}x{base_p.shape[0]}"
            )
    else:
        base_p = base
        source_p = source

    nz, ny, nx = base_p.shape
    predicted, available = plan_nonlinear_memory((nz, ny, nx), device, "qwarp")
    if predicted > available and config.verb >= 1:
        print(
            f"WARNING: estimated qwarp peak {predicted / 2**30:.1f} GiB exceeds "
            f"the {available / 2**30:.1f} GiB safe memory budget; enable the pyramid or use CPU."
        )

    if weight is None:
        weight_p = add_background_band(
            _compute_qwarp_weight(base_p, afni=config.weight_afni), base_p, config.background_band
        )
    else:
        weight_p = (
            _pad_volume_faces(weight.float().to(device), padding)
            if do_pad
            else weight.float().to(device)
        )

    if mask is None:
        mask_p = (weight_p > 0).byte()
    else:
        mask_p = (
            _pad_volume_faces(mask.byte().to(device).float(), padding).byte()
            if do_pad
            else mask.byte().to(device)
        )

    if cover is not None:
        # The padding is not missing data: its weight is the band that keeps tissue in.
        missing = (~cover).float().to(device)
        if do_pad:
            missing = _pad_volume_faces(missing, padding)
        weight_p = weight_p * (1 - missing)
        mask_p = mask_p * (missing == 0)

    state = WarpState(nx=nx, ny=ny, nz=nz)

    if initial_warp is not None:
        # Pad the initial warp if needed
        if do_pad:
            state.xd = _extend_volume_faces(initial_warp[0].float().to(device), padding)
            state.yd = _extend_volume_faces(initial_warp[1].float().to(device), padding)
            state.zd = _extend_volume_faces(initial_warp[2].float().to(device), padding)
        else:
            state.xd = initial_warp[0].float().to(device)
            state.yd = initial_warp[1].float().to(device)
            state.zd = initial_warp[2].float().to(device)
        state.warped_source = warp_image(source_p, state.xd, state.yd, state.zd, mode=config.interp)
    else:
        state.xd = torch.zeros(nz, ny, nx, device=device)
        state.yd = torch.zeros(nz, ny, nx, device=device)
        state.zd = torch.zeros(nz, ny, nx, device=device)
        state.warped_source = source_p.clone()

    recorder = config.movie_recorder
    if recorder is not None:
        from fastfuncstuff.viz.warp_movie import FieldFrame

        px0, _, py0, _, pz0, _ = padding
        # Pyramid octaves are align_corners=False resizes of the padded grid.
        recorder.set_frame(
            FieldFrame(offset=(pz0, py0, px0), full_shape=(nz, ny, nx), mapping="centres")
        )
        recorder.capture_displacement(
            (state.xd, state.yd, state.zd),
            label="initial warp" if initial_warp is not None else "start",
            pinned=True,
        )

    if config.pyramid_factor > 1 and initial_warp is None and config.start_level == 0:
        _warpomatic_pyramid(base_p, source_p, weight_p, mask_p, state, config, device)
    else:
        _warpomatic(base_p, source_p, weight_p, mask_p, state, config, device)
    if recorder is not None:
        recorder.set_context("")
    if level_log is not None:
        level_log.extend(state.level_log)

    source_out_p = source_p
    if source_out is not source:
        source_out_p = _pad_volume_faces(source_out, padding) if do_pad else source_out
    # Final warped image: apply warp to unpadded source, crop to original size.
    # Single pass through the total warp; final_interp (wsinc5 by default, like
    # 3dQwarp) is where output sharpness comes from. Keep the gather eager so a
    # one-shot CPU resample never pays a mid-call torch.compile warmup.
    with no_gather_compile():
        warped_full = warp_image(
            source_out_p, state.xd, state.yd, state.zd, mode=config.final_interp
        )
    warped = _crop_padding(warped_full, padding, (nz_orig, ny_orig, nx_orig))

    # Return full padded warp field (caller/io.py handles grid info)
    return warped, state.xd, state.yd, state.zd


_MIN_BLOK_DATA = 0.1  # share of a blok that must hold data; see _drop_empty_bloks


def _drop_empty_bloks(index: Tensor, nblok: int, base: Tensor) -> Tensor:
    """Blok indices with the nearly empty bloks set to -1 (ignored).

    Masking missing slices leaves bloks at the hole's corners that are all background
    band but for a few voxels. Their correlation swings on those voxels, so their
    gradient dwarfs the rest, every step is rejected and the fit returns no warp: seen
    with 3 data voxels in a blok of 614."""
    flat = index.reshape(-1).long()
    used = flat >= 0
    ids = flat[used]
    data = (base.reshape(-1)[used] != 0).float()
    total = torch.zeros(nblok, device=index.device).index_add_(0, ids, torch.ones_like(data))
    held = torch.zeros(nblok, device=index.device).index_add_(0, ids, data)
    empty = held < _MIN_BLOK_DATA * total
    return (
        torch.where(used & empty[flat.clamp_min(0)], -1, flat).reshape(index.shape).to(index.dtype)
    )


# ---------------------------------------------------------------------------
# Patch grid and checkerboard decomposition
# ---------------------------------------------------------------------------


def _generate_patch_grid(
    ibbb: int,
    ittt: int,
    jbbb: int,
    jttt: int,
    kbbb: int,
    kttt: int,
    xwid: int,
    ywid: int,
    zwid: int,
    xdel: int,
    ydel: int,
    zdel: int,
) -> list[PatchSpec]:
    """Enumerate all patch positions in the sweep grid."""
    patches = []
    gi = 0
    ibot = ibbb
    while ibot <= ittt:
        itop = min(ibot + xwid - 1, ittt)
        if itop >= ittt:
            ibot = itop + 1 - xwid

        gj = 0
        jbot = jbbb
        while jbot <= jttt:
            jtop = min(jbot + ywid - 1, jttt)
            if jtop >= jttt:
                jbot = jtop + 1 - ywid

            gk = 0
            kbot = kbbb
            while kbot <= kttt:
                ktop = min(kbot + zwid - 1, kttt)
                if ktop >= kttt:
                    kbot = ktop + 1 - zwid

                patches.append(
                    PatchSpec(
                        ibot=ibot,
                        itop=itop,
                        jbot=jbot,
                        jtop=jtop,
                        kbot=kbot,
                        ktop=ktop,
                        gi=gi,
                        gj=gj,
                        gk=gk,
                    )
                )

                if ktop >= kttt:
                    break
                kbot += zdel
                gk += 1

            if jtop >= jttt:
                break
            jbot += ydel
            gj += 1

        if itop >= ittt:
            break
        ibot += xdel
        gi += 1

    return patches


def _drop_negatives(vol: Tensor, how: str) -> Tensor:
    """``vol`` with its negative values zeroed, as ``QwarpConfig.noneg`` says."""
    if how == "leftover":
        below, total = vol.clamp(max=0.0).sum(), vol.abs().sum()
        how = "all" if bool(-below < 0.02 * total) else "off"
    if how not in ("all", "off"):
        raise ValueError(f"unknown noneg {how!r}")
    return vol.clamp(min=0.0) if how == "all" else vol


# Named bundles of QwarpConfig fields (``ffs_qwarp -qwarp_recipe``). "default", QwarpConfig
# as it stands: Dice level with 3dQwarp's but rougher (log det J sd 0.50 vs 0.38, det J < 0.5
# in 14% of the brain vs 6%). Between EPI runs (15 pairs, 5 studies, fitted on odd volumes
# and scored on even ones) its error is the lowest: 9.98% against 3dQwarp's 10.30, "afni"
# 10.23 and "anat" 10.13, and it is the fastest there.
# "anat" is "afni" freed to fit T1s better: an eighth of the penalty, two more steps, and
# resampling's negatives zeroed. Chosen on the pairs below (Dice 0.581); on 24 others 0.565
# vs the default's 0.552, with less of the brain past 2x. "afni" copies 3dQwarp, its quirks
# included. Over 12 pairs from
# six labelled sets (-minpatch 9): mean Dice 0.571 vs 0.567, log det J sd 0.390 vs 0.382,
# det J < 0.5 in 6.2% vs 5.7%, and 1.4 mm rms from 3dQwarp's warp, which itself moves by
# 1.0 mm when the source changes in its 7th digit. 12 s on an RTX 5070 Ti (wiki: Matching
# 3dQwarp). Why each is in:
#   patch_sweep      3dQwarp's layout; without it overlapping patches share a batch (seams)
#   gn_stop_rule     retry a rejected GN step instead of ending the phase
#   gn_target        steps towards the cost 3dQwarp scores, penalty included. Towards the
#                    patch's own correlation GN stopped short (level 3 image r .714 vs
#                    AFNI .740) and needed an Adam polish to make up for it
#   gn_iters         where score and roughness come out level with 3dQwarp's, which
#                    stops its optimiser well short of the best score
#   penalty_carry    3dQwarp's running total, which makes new distortion cheaper
#   lev0_schedule    3dQwarp's level-0 bases and ball (level 0 then matches AFNI's Dice)
#   ball_constraint  3dQwarp's L2 ball for patches with a side under 15
#   incor_afni       3dQwarp's pearclp clip and atanh(r) scoring
#   weight_afni, background_band=0   3dQwarp's weight and autobox, no ffs band
QWARP_RECIPES: dict[str, dict[str, object]] = {
    "default": {},
    "afni": {
        "patch_sweep": "afni",
        "gn_stop_rule": "freeze",
        "gn_target": "cost",
        "gn_iters": 6,
        "lev0_schedule": "afni",
        "ball_constraint": True,
        "penalty_carry": True,
        "incor_afni": True,
        "weight_afni": True,
        "background_band": 0,
    },
}
QWARP_RECIPES["anat"] = QWARP_RECIPES["afni"] | {
    "penalty_factor": 0.004,
    "gn_iters": 8,
    "noneg": "leftover",
}


def _afni_sweep_axis(bbb: int, ttt: int, wid: int, step: int, reverse: bool):
    """One axis of 3dQwarp's patch sweep (IW3D_warpomatic): ``(bot, top, snapped)``
    per patch, in sweep order.

    From the bottom: each patch starts ``step`` after the last; one that would cross
    ``ttt`` is pulled back to end there (snapped), and one ending within ``wid // 4``
    of it is stretched to it instead, so no sliver patch follows. ``reverse`` mirrors
    all of it from ``ttt`` down, as AFNI does on even levels."""
    out = []
    if not reverse:
        bot = bbb
        while True:
            top = bot + wid - 1
            if top >= ttt:
                top, nb = ttt, ttt + 1 - wid
                out.append((nb, top, nb < bot))
                return out
            if top >= ttt - wid // 4:
                out.append((bot, ttt, False))
                return out
            out.append((bot, top, False))
            bot += step
    top = ttt
    while True:
        bot = top + 1 - wid
        if bot <= bbb:
            bot, nt = bbb, bbb + wid - 1
            out.append((bot, nt, nt > top))
            return out
        if bot <= bbb + wid // 4:
            out.append((bbb, top, False))
            return out
        out.append((bot, top, False))
        top -= step


def _generate_patch_grid_afni(
    ibbb: int,
    ittt: int,
    jbbb: int,
    jttt: int,
    kbbb: int,
    kttt: int,
    xwid: int,
    ywid: int,
    zwid: int,
    xdel: int,
    ydel: int,
    zdel: int,
    reverse: bool,
) -> list[PatchSpec]:
    """3dQwarp's patch layout for one level (``QwarpConfig.patch_sweep="afni"``).

    Stretched last patches make sizes vary along an axis; the level loop batches
    them by shape. Grid indices count in sweep order, so the checkerboard parity of a
    patch is its distance from where the sweep started."""
    xs = _afni_sweep_axis(ibbb, ittt, xwid, xdel, reverse)
    ys = _afni_sweep_axis(jbbb, jttt, ywid, ydel, reverse)
    zs = _afni_sweep_axis(kbbb, kttt, zwid, zdel, reverse)
    return [
        PatchSpec(
            ibot=i0,
            itop=i1,
            jbot=j0,
            jtop=j1,
            kbot=k0,
            ktop=k1,
            gi=gi,
            gj=gj,
            gk=gk,
            snapped=si | sj << 1 | sk << 2,
        )  # fmt: skip
        for gi, (i0, i1, si) in enumerate(xs)
        for gj, (j0, j1, sj) in enumerate(ys)
        for gk, (k0, k1, sk) in enumerate(zs)
    ]


def _dedup_last_wins(flat_dst: Tensor) -> tuple[Tensor, Tensor]:
    """Collapse a patch write-back index to one entry per target voxel.

    Patches in a checkerboard phase are *nearly* disjoint, not disjoint: the sweep
    steps ``(width-1)//2``, so same-parity patches share the voxel where they abut
    (and more where the sweep snaps the last patch back inside the box). Assigning
    through the raw index is then an ``index_put_`` with duplicate targets, whose
    winner PyTorch leaves unspecified -- two identical runs drift apart by tenths of
    a voxel. AFNI writes its patches serially, so the last patch in lattice order
    wins; a stable sort reproduces that exactly.

    Args:
        flat_dst: ``(N,)`` flat target indices, in lattice (patch) order.

    Returns:
        ``(dst, src)`` -- unique targets and the position in ``flat_dst`` that wins
        each one, so ``vol.view(-1)[dst] = values.reshape(-1)[src]`` is well-defined.
    """
    order = torch.argsort(flat_dst, stable=True)
    sorted_dst = flat_dst[order]
    last = torch.ones_like(sorted_dst, dtype=torch.bool)
    last[:-1] = sorted_dst[1:] != sorted_dst[:-1]
    return sorted_dst[last], order[last]


def _checkerboard_phases(
    patches: list[PatchSpec],
    flat_axis: int | None = None,
) -> list[list[PatchSpec]]:
    """Group patches into 8 checkerboard phases (non-overlapping within each), then
    up to 8 more for snapped patches (:attr:`PatchSpec.snapped`), which run last.

    ``flat_axis`` (grid axis 0=x/1=y/2=z) is one voxel thick in slicewise mode, so
    patches can never overlap along it and splitting on its parity is pure overhead:
    collapsing it halves the phase count and doubles the batch each solve sees.
    """
    # Index 0 holds the regular patches; 1..7 the snapped ones by which axes snapped.
    groups: list[list[list[PatchSpec]]] = [[[] for _ in range(8)] for _ in range(8)]
    for p in patches:
        gi = 0 if flat_axis == 0 else p.gi % 2
        gj = 0 if flat_axis == 1 else p.gj % 2
        gk = 0 if flat_axis == 2 else p.gk % 2
        groups[p.snapped][gi * 4 + gj * 2 + gk].append(p)
    # Snapped patches run after all 8 regular phases, when every patch they overlap
    # has been written -- what AFNI's serial sweep gives them. One group per set of
    # snapped axes: along a snapped axis the group's patches share one index, so the
    # parity colouring on the others keeps them seam-only. Mixing groups would not (an
    # x-snapped and a y-snapped patch of equal parity can overlap on both axes).
    return groups[0] + [ph for g in groups[1:] for ph in g if ph]


def _afni_phases(patches: list[PatchSpec], from_top: bool) -> list[list[PatchSpec]]:
    """:func:`_checkerboard_phases` in the order 3dQwarp's serial sweep visits patches.

    A patch is solved against its neighbours' updates, so which come first changes the
    answer, most at the coarse levels where a phase is one patch. From the bottom x runs
    fastest and z slowest; from the top it is the other way round. Grid indices count from
    where the sweep starts, so within both, lower parity first and snapped patches last.
    """

    def key(p: PatchSpec) -> tuple[tuple[int, ...], tuple[int, ...]]:
        snapped = (p.snapped & 1, p.snapped >> 1 & 1, p.snapped >> 2 & 1)
        parity = (p.gi % 2, p.gj % 2, p.gk % 2)
        return (snapped, parity) if from_top else (snapped[::-1], parity[::-1])

    phases: dict[tuple, list[PatchSpec]] = {}
    for p in patches:
        phases.setdefault(key(p), []).append(p)
    return [phases[k] for k in sorted(phases)]


def _afni_waves(patches: list[PatchSpec], from_top: bool) -> list[list[PatchSpec]]:
    """3dQwarp's one-by-one sweep, exactly, in as few batches as its order allows.

    A patch waits only for the earlier ones it overlaps (by more than the shared seam
    voxel), so patches whose predecessors are all done can go together. More batches than
    :func:`_afni_phases`, which only keeps the order roughly."""
    order = sorted(patches, key=lambda p: (p.gi, p.gj, p.gk) if from_top else (p.gk, p.gj, p.gi))
    lo = np.array([(p.ibot, p.jbot, p.kbot) for p in order])
    hi = np.array([(p.itop, p.jtop, p.ktop) for p in order])
    wave = np.zeros(len(order), dtype=np.int64)
    waves: list[list[PatchSpec]] = []
    for n, patch in enumerate(order):
        shared = np.minimum(hi[:n], hi[n]) - np.maximum(lo[:n], lo[n])
        meets = (shared >= np.minimum(1, hi[n] - lo[n])).all(1)  # an axis of one voxel is shared
        wave[n] = wave[:n][meets].max(initial=-1) + 1
        if wave[n] == len(waves):
            waves.append([])
        waves[wave[n]].append(patch)
    return waves


def _box_sums(vol: Tensor, bounds: Tensor) -> Tensor:
    """Sum of ``vol`` over each box in ``bounds``, in one shot.

    ``bounds`` is ``(P, 6)`` as ``(kbot, ktop, jbot, jtop, ibot, itop)``, inclusive.
    Uses a summed-area table: build the 3-D prefix sum once, then every box is eight
    lookups, so P boxes cost eight gathers instead of P slice-and-reduce pairs.

    The accumulation dtype is raised deliberately -- int64 for an integer volume,
    float64 for a real one. A prefix sum reassociates the additions, and these sums
    are compared against thresholds; at float32 a box near a threshold could land on
    the other side of it and silently change which patches get optimised.
    Floating-point sums return on linalg_device(vol.device), preserving float64
    precision on devices that cannot store it.
    """
    work = linalg_device(vol.device) if vol.is_floating_point() else vol.device
    vol = vol.to(device=work)
    bounds = bounds.to(device=work)
    acc = torch.int64 if not vol.is_floating_point() else torch.float64
    pref = torch.zeros(
        (vol.shape[0] + 1, vol.shape[1] + 1, vol.shape[2] + 1), dtype=acc, device=vol.device
    )
    pref[1:, 1:, 1:] = vol.to(acc).cumsum(0).cumsum(1).cumsum(2)

    k0, k1 = bounds[:, 0], bounds[:, 1] + 1
    j0, j1 = bounds[:, 2], bounds[:, 3] + 1
    i0, i1 = bounds[:, 4], bounds[:, 5] + 1
    return (
        pref[k1, j1, i1]
        - pref[k0, j1, i1]
        - pref[k1, j0, i1]
        - pref[k1, j1, i0]
        + pref[k0, j0, i1]
        + pref[k0, j1, i0]
        + pref[k1, j0, i0]
        - pref[k0, j0, i0]
    )


def _filter_patches(
    patches: list[PatchSpec],
    weight: Tensor,
    mask: Tensor,
    nx: int,
    ny: int,
    nz: int,
) -> list[PatchSpec]:
    """Filter out patches with insufficient weight/mask coverage.

    Vectorised over patches. The obvious loop -- slice each patch, sum, and call
    ``.item()`` -- costs two CPU-GPU synchronisations per patch, and a fine level
    considers hundreds of thousands of patches: profiled at 1.84 million ``.item()``
    calls on one 193^3 fit, which is what left the GPU idle for stretches while
    Python walked the list. Here the whole decision is one summed-area table and a
    single transfer.
    """
    if not patches:
        return []

    keep = [
        p
        for p in patches
        if not (p.itop - p.ibot < 4 and p.jtop - p.jbot < 4 and p.ktop - p.kbot < 4)
    ]
    if not keep:
        return []

    # Coverage thresholds need float64 prefix sums, including on Metal.
    weight = weight.to(device=linalg_device(weight.device))
    mask = mask.to(device=weight.device)
    w_avg = float(weight[mask > 0].mean().item()) if (mask > 0).any() else 1.0
    bounds = torch.tensor(
        [(p.kbot, p.ktop, p.jbot, p.jtop, p.ibot, p.itop) for p in keep],
        device=weight.device,
        dtype=torch.long,
    )
    n_voxels = (
        (bounds[:, 1] - bounds[:, 0] + 1)
        * (bounds[:, 3] - bounds[:, 2] + 1)
        * (bounds[:, 5] - bounds[:, 4] + 1)
    ).to(torch.float64)

    n_masked = _box_sums(mask, bounds).to(torch.float64)
    w_sum = _box_sums(weight, bounds)

    ok = (n_masked >= 0.333 * n_voxels) & (w_sum >= 0.166 * n_voxels * w_avg)
    ok_cpu = ok.cpu().tolist()  # the one synchronisation
    return [p for p, good in zip(keep, ok_cpu, strict=True) if good]


# ---------------------------------------------------------------------------
# Basis type configuration
# ---------------------------------------------------------------------------


# AFNI's ball radii (mri_nwarp.c, the BALLOPT parmax per basis), against the box
# half-widths in _get_basis_config.
BALL_PARAM_MAX = {"cubic_lite": 0.1141, "cubic": 0.0790, "quintic_lite": 0.1111, "quintic": 0.0611}


# Damping and stop rule of the ``gn_target="cost"`` steps: brake hard when a step is
# refused (the penalty is a wall, not a slope), start with the brake half on (a big patch
# has directions the score hardly feels, and a free step runs off along them where
# 3dQwarp's optimiser stays put), and call a patch done when a step gains
# under 1% of what the patch has gained. The stop rule of the other target compares with
# the whole volume's cost, which one small patch never moves by the 1e-5 it asks for.
NEWTON_STEPS = {"lam0": 1.0, "lam_up": 10.0, "lam_down": 0.5, "gain_tolerance": 0.01}

# Levels of up to this many patches follow 3dQwarp's order exactly (_afni_waves).
AFNI_SERIAL_PATCHES = 200

# 3dQwarp's limit for keeping a patch's 3-D basis arrays (hidden -Bmaxmem, 1 GB). Below it the
# full quintic is evaluated by HQwarp_eval_B, which leaves out the half-width scale, so
# that pass can only move things by hundredths of a voxel. Its slow twin has the scale.
AFNI_BASIS_BYTES = 1000 * 2**20


def _ball_applies(basis_type: str, widths: tuple[int, int, int]) -> bool:
    """AFNI's switch to the ball: any patch side under 15, or 19 for quintic.
    Axes of one voxel (a 2-D volume) carry no patch and are ignored."""
    limit = 19 if basis_type.startswith("quintic") else 15
    return any(1 < w < limit for w in widths)


def _afni_half_widths(
    basis_type: str, half_widths: tuple[float, float, float], n_voxels: int
) -> tuple[float, float, float]:
    """3dQwarp's half-widths: none for the full quintic on patches it keeps basis arrays
    for (:data:`AFNI_BASIS_BYTES`)."""
    if basis_type == "quintic" and 27 * 4 * n_voxels <= AFNI_BASIS_BYTES:
        return (1.0, 1.0, 1.0)
    return half_widths


def _in_levels(lev: int, levels: tuple[int, int] | None) -> bool:
    return levels is not None and levels[0] <= lev and (levels[1] < 0 or lev <= levels[1])


def _afni_sweeps(
    config: QwarpConfig, lev: int, final: bool, widths: tuple[int, int, int], ball_on: bool
) -> tuple[list[tuple[bool, str, bool]], bool]:
    """3dQwarp's passes over one level, ``(from_the_top, basis, ball)`` each, and whether
    the ball stays on for the next level (IW3D_warpomatic; its constraint is a switch that
    stays where it was last put).

    Odd levels sweep from the bottom and even ones from the top; -workhard does both,
    -superhard both twice. Working hard starts under the box and turns to the ball for the
    way back."""
    quintic_final = final and config.use_quintic
    quintic = (quintic_final or config.quintic_only) and min(widths) >= 7
    basis = ("quintic" if quintic else "cubic") + ("_lite" if config.use_lite else "")
    superhard = _in_levels(lev, config.superhard)
    hard = superhard or _in_levels(lev, config.workhard)
    small = _ball_applies(basis, widths)
    sweeps = []
    for from_top in (False, True):
        if not hard and from_top != (lev % 2 == 0):
            continue
        if quintic_final or (hard and from_top) or small:
            ball_on = True
        elif hard:
            ball_on = False
        sweeps += [(from_top, basis, ball_on and config.ball_constraint)] * (2 if superhard else 1)
    return sweeps, ball_on


def _get_basis_config(
    basis_type: str,
    nxh: int,
    nyh: int,
    nzh: int,
    device: torch.device,
    hfactor: float = 1.0,
):
    """Get basis functions and parameters for a given type.

    Uses AFNI's BOXOPT param_max values, scaled by hfactor (which decreases
    for larger patches relative to minpatch, following AFNI's Hfactor logic).
    """
    if basis_type == "cubic_lite":
        basis = build_3d_basis_cubic(nxh, nyh, nzh, device, lite=True)
        half_widths = compute_half_widths_cubic(nxh, nyh, nzh)
        param_max = 0.0421
    elif basis_type == "cubic":
        basis = build_3d_basis_cubic(nxh, nyh, nzh, device, lite=False)
        half_widths = compute_half_widths_cubic(nxh, nyh, nzh)
        param_max = 0.0280
    elif basis_type == "quintic_lite":
        basis = build_3d_basis_quintic(nxh, nyh, nzh, device, lite=True)
        half_widths = compute_half_widths_cubic(nxh, nyh, nzh)
        param_max = 0.0267
    elif basis_type == "quintic":
        basis = build_3d_basis_quintic(nxh, nyh, nzh, device, lite=False)
        half_widths = compute_half_widths_cubic(nxh, nyh, nzh)
        param_max = 0.0099
    elif basis_type == "sincc":
        basis = build_3d_basis_sincc(nxh, nyh, nzh, device)
        half_widths = compute_half_widths_cubic(nxh, nyh, nzh)
        param_max = 0.1666
    else:
        raise ValueError(f"Unknown basis type: {basis_type}")

    param_max *= hfactor
    return basis, half_widths, param_max


def _compute_hfactor(patch_size: int, reference_patch_size: int, hfactor_q: float = 1.0) -> float:
    """AFNI-style Hfactor scaling on param_max.

    AFNI's Hfactor_from_patchsize_ratio uses ``prat = psize / psize0``, where
    ``psize0`` is the level-0 global patch width. At finer levels ``prat < 1``,
    tightening the per-patch displacement bound as
    ``hfactor = prat ** (log(hfactor_q) / log(0.1))``.
    """
    import math

    if hfactor_q >= 1.0 or hfactor_q < 0.1 or reference_patch_size <= 0:
        return 1.0
    if patch_size >= reference_patch_size:
        return 1.0
    prat = patch_size / reference_patch_size
    alpha = math.log(hfactor_q) / math.log(0.1)
    return prat**alpha


def _qwarp_clip(config: QwarpConfig, vol: Tensor, weight: Tensor) -> tuple[float, ...] | None:
    """The INCOR clip range for one image: AFNI's ``INCOR_clipate`` 4-tuple under
    ``incor_afni`` with pearclp (none with pearson), else ffs's percentile clamp."""
    if config.incor_afni and config.cost_method == "pearson":
        return None
    if config.incor_afni and config.cost_method == "pearclp":
        return incor_clipate(vol.reshape(-1), weight.reshape(-1))
    return _auto_clip(vol.reshape(-1), weight.reshape(-1))


def _global_correlation(
    base: Tensor,
    warped_source: Tensor,
    weight: Tensor,
    base_clip: tuple[float, ...] | None,
    source_clip: tuple[float, ...] | None,
) -> float:
    """Weighted (optionally clipped) Pearson cost over the whole volume.

    Returns the negated correlation (lower = better), matching state.cost
    convention. Single source of truth for the level-boundary cost readout.
    """
    b_flat = base.reshape(-1)
    s_flat = warped_source.reshape(-1)
    w_flat = weight.reshape(-1)
    b_flat, nb = apply_incor_clip(b_flat, base_clip)
    s_flat, ns = apply_incor_clip(s_flat, source_clip)
    wm = _clip_weight(w_flat * (w_flat > 0).float(), nb, ns)
    sw = plinalg.stable_sum(wm)
    if sw <= 0:
        return 0.0
    # Centred sums with a scale-relative variance floor. The one-pass form
    # E[x^2] - xbar^2 cancels to rounding noise on a constant image, and the
    # noisy covariance over a clamped 1e-20 variance read as a cost of +-500:
    # a zeroed warped source then beat the incumbent or not depending on the
    # BLAS's summation order (passed on AVX512 MKL, failed on a generic path).
    db = b_flat - plinalg.stable_sum(wm * b_flat) / sw
    ds = s_flat - plinalg.stable_sum(wm * s_flat) / sw
    vxx = plinalg.stable_sum(wm * db * db) / sw
    vyy = plinalg.stable_sum(wm * ds * ds) / sw
    eps = torch.finfo(b_flat.dtype).eps
    floor_b = (64 * eps * b_flat.abs().max()) ** 2
    floor_s = (64 * eps * s_flat.abs().max()) ** 2
    if vxx <= floor_b or vyy <= floor_s:
        return 0.0  # a constant image carries no correlation either way
    vxy = plinalg.stable_sum(wm * db * ds) / sw
    return float((-vxy / (vxx * vyy).sqrt()).item())


def _warpomatic_pyramid(
    base: Tensor,
    source: Tensor,
    weight: Tensor,
    mask: Tensor,
    state: WarpState,
    config: QwarpConfig,
    device: torch.device,
) -> None:
    """Multi-octave coarse-to-fine resolution pyramid (opt-in, pyramid_factor>1).

    Builds a halving scale ladder from ``pyramid_factor`` down to full res
    (e.g. 4 -> [4, 2, 1], 2 -> [2, 1]). The global warp is solved at the
    coarsest scale, where the volume is factor**3 smaller -- microtime -- and
    every finer octave is *seeded* by upsampling the previous octave's warp and
    only refines a few levels from the hand-off point. Good seeds mean early
    stopping fires fast at each scale, so the expensive "full schedule at N x"
    of a single-hop pyramid is replaced by "a few seeded levels per octave".

    ``state`` is the full-resolution state (zero warp). All volumes are the
    padded full-resolution grid.
    """
    import torch.nn.functional as F

    nz, ny, nx = base.shape

    # Descending halving ladder down to full resolution.
    scales: list[int] = []
    s = max(1, config.pyramid_factor)
    while s >= 2:
        scales.append(s)
        s //= 2
    scales.append(1)

    def _resize(v: Tensor, size: tuple[int, int, int], is_mask: bool = False) -> Tensor:
        out = F.interpolate(
            v[None, None].float(), size=size, mode="trilinear", align_corners=False
        )[0, 0]
        return (out > 0.5).byte() if is_mask else out

    # prev carries the previous octave's warp + grid + last level reached.
    prev: tuple[Tensor, Tensor, Tensor, int, int, int, int] | None = None
    work: WarpState | None = None

    for scale in scales:
        if scale == 1:
            gz, gy, gx = nz, ny, nx
            b_s, src_s, w_s, m_s = base, source, weight, mask
        else:
            gz = max(16, round(nz / scale))
            gy = max(16, round(ny / scale))
            gx = max(16, round(nx / scale))
            size = (gz, gy, gx)
            b_s = _resize(base, size)
            src_s = _resize(source, size)
            w_s = _resize(weight, size)
            m_s = _resize(mask, size, is_mask=True)

        st = WarpState(nx=gx, ny=gy, nz=gz)
        if prev is None:
            # Coarsest octave: solve the global warp from scratch (microtime).
            st.xd = torch.zeros(gz, gy, gx, device=device)
            st.yd = torch.zeros(gz, gy, gx, device=device)
            st.zd = torch.zeros(gz, gy, gx, device=device)
            st.warped_source = src_s.clone()
            start_level = 0
            if config.verb >= 1:
                print(f"qwarp_torch: pyramid 1/{scale} at {gx}x{gy}x{gz} (global warp)")
        else:
            pxd, pyd, pzd, pgz, pgy, pgx, plast = prev
            # Upsample the seed warp; displacements are voxel units, so scale by
            # the per-axis resolution ratio (~2 between octaves).
            st.xd = _resize(pxd, (gz, gy, gx)) * (gx / pgx)
            st.yd = _resize(pyd, (gz, gy, gx)) * (gy / pgy)
            st.zd = _resize(pzd, (gz, gy, gx)) * (gz / pgz)
            st.warped_source = warp_image(src_s, st.xd, st.yd, st.zd, mode=config.interp)
            # Resume one level coarser than where the previous octave stopped
            # (one-level overlap so no spatial-frequency band is skipped).
            start_level = max(1, plast - 1)
            if config.verb >= 1:
                tag = "full res" if scale == 1 else f"1/{scale}"
                print(
                    f"qwarp_torch: pyramid {tag} at {gx}x{gy}x{gz}, refine from lev={start_level}"
                )

        if config.movie_recorder is not None:
            config.movie_recorder.set_context("" if scale == 1 else f"pyramid 1/{scale}")

        # Recurse with pyramid off. Per-level dumps (-partials/-partial_warps)
        # only fire at full resolution, not on the downsampled octaves.
        cfg_s = replace(
            config,
            pyramid_factor=1,
            start_level=start_level,
            level_callback=(config.level_callback if scale == 1 else None),
        )
        _warpomatic(b_s, src_s, w_s, m_s, st, cfg_s, device)
        prev = (st.xd, st.yd, st.zd, gz, gy, gx, st.last_level)
        work = st

    # Hand the full-resolution result back to the caller's state.
    assert work is not None
    state.xd, state.yd, state.zd = work.xd, work.yd, work.zd
    state.warped_source = work.warped_source
    state.cost = work.cost
    state.last_level = work.last_level


# ---------------------------------------------------------------------------
# Main warpomatic loop
# ---------------------------------------------------------------------------


def _warpomatic(
    base: Tensor,
    source: Tensor,
    weight: Tensor,
    mask: Tensor,
    state: WarpState,
    config: QwarpConfig,
    device: torch.device,
) -> None:
    """Main multi-level patch optimization loop (batched GPU version).

    Implements IW3D_warpomatic() with checkerboard parallel processing.
    """
    nx, ny, nz = state.nx, state.ny, state.nz
    t0 = time.time()
    base_original, source_original = base, source

    do_x = not (config.warp_flags & 1)
    do_y = not (config.warp_flags & 2)
    do_z = not (config.warp_flags & 4)
    do_xyz = (do_x, do_y, do_z)
    axis_w = config.axis_weights

    imin, imax, jmin, jmax, kmin, kmax = _qwarp_autobox(weight, config.weight_afni)

    if config.verb >= 1:
        print(
            f"qwarp_torch: {nx}x{ny}x{nz} volume; "
            f"autobox={imin}..{imax} {jmin}..{jmax} {kmin}..{kmax}"
        )

    # AFNI-faithful local Pearson (lpc/lpa): one global truncated-octahedron
    # blok lattice over the whole grid; each patch is later scored over the
    # bloks that fall inside it. Built once per grid (so once per pyramid octave).
    blok_index_vol = None
    nblok = 0
    if config.cost_method in ("lpc", "lpa"):
        share = 0.321 if config.gn_target == "cost" else 0.456  # 3dQwarp's, 3dAllineate's
        bs = assign_bloks(
            (nz, ny, nx), (1.0, 1.0, 1.0), "tohd", config.blok_rad, mask=(mask > 0), min_share=share
        )
        blok_index_vol = bs.index.reshape(nz, ny, nx)
        nblok = bs.nblok
        if config.coverage:
            blok_index_vol = _drop_empty_bloks(blok_index_vol, nblok, base_original)

    # --- Level 0 bounds (always computed for level 1+ patch sizing) ---
    xwid = (imax - imin) // 8
    ywid = (jmax - jmin) // 8
    zwid = (kmax - kmin) // 8

    ibbb = max(1, imin - xwid)
    jbbb = max(1, jmin - ywid)
    kbbb = max(1, kmin - zwid)
    ittt = min(nx - 2, imax + xwid)
    jttt = min(ny - 2, jmax + ywid)
    kttt = min(nz - 2, kmax + zwid)

    if nz == 1:
        kbbb = kttt = 0

    level0_shape = (kttt - kbbb + 1, jttt - jbbb + 1, ittt - ibbb + 1)
    base_fixed = _blur_for_patch(
        base_original, config.blur_base, 0.0, level0_shape, config.weight_afni
    )
    source_fixed = _blur_for_patch(
        source_original, config.blur_source, 0.0, level0_shape, config.weight_afni
    )
    base = (
        _blur_for_patch(
            base_original, config.blur_base, config.pblur_base, level0_shape, config.weight_afni
        )
        if config.pblur_base > 0.0
        else base_fixed
    )
    source = (
        _blur_for_patch(
            source_original,
            config.blur_source,
            config.pblur_source,
            level0_shape,
            config.weight_afni,
        )
        if config.pblur_source > 0.0
        else source_fixed
    )
    with torch.no_grad():
        state.warped_source = warp_image(source, state.xd, state.yd, state.zd, mode=config.interp)
    base_clip = _qwarp_clip(config, base, weight)
    source_clip = _qwarp_clip(config, source, weight)

    # Compute initial cost so it's never the 666.666 sentinel.
    with torch.no_grad():
        state.cost = _global_correlation(base, state.warped_source, weight, base_clip, source_clip)

    # --- Level 0: global warp (single patch) ---
    if config.start_level == 0:
        first_cost = state.cost
        if config.reject_worse_levels:
            saved_xd, saved_yd, saved_zd = state.xd.clone(), state.yd.clone(), state.zd.clone()

        # Level 0: progressive basis complexity. The resident batched optimizer
        # (B=1) avoids SciPy/Powell's repeated tensor↔NumPy boundary, so it wins
        # wherever grid_sample's backward is native. MPS stayed serial for years
        # because that backward fell to the CPU; torch 2.14 runs it on Metal at
        # ~2.7x the CPU's speed (fwd+bwd, 64³ -> 32³). Keyed to the policy table
        # rather than hardcoded so the serial path comes back if a future torch
        # regresses grid_sample and it lands in utils._MPS_CPU_OPS.
        lev0_bases = ["cubic_lite", "cubic", "quintic_lite"]
        lev0_ball: set[str] = set()
        if config.lev0_schedule == "afni":
            # 3dQwarp: SINCC and CUBIC_LITE under the box, then CUBIC, QUINTIC_LITE
            # and QUINTIC under the ball.
            lev0_bases = ["sincc", "cubic_lite", "cubic", "quintic_lite", "quintic"]
            lev0_ball = {"cubic", "quintic_lite", "quintic"}
        elif config.lev0_schedule != "ffs":
            raise ValueError(f"unknown lev0_schedule {config.lev0_schedule!r}")
        use_batched_lev0 = cpu_if_mps(device, "grid_sample") == device

        if use_batched_lev0:
            lev0_patch = PatchSpec(
                ibot=ibbb,
                itop=ittt,
                jbot=jbbb,
                jtop=jttt,
                kbot=kbbb,
                ktop=kttt,
                gi=0,
                gj=0,
                gk=0,
            )
            nxh0 = ittt - ibbb + 1
            nyh0 = jttt - jbbb + 1
            nzh0 = kttt - kbbb + 1
            kk0, jj0, ii0 = torch.meshgrid(
                torch.arange(nzh0, dtype=torch.float32, device=device),
                torch.arange(nyh0, dtype=torch.float32, device=device),
                torch.arange(nxh0, dtype=torch.float32, device=device),
                indexing="ij",
            )
            ii0_flat, jj0_flat, kk0_flat = ii0.reshape(-1), jj0.reshape(-1), kk0.reshape(-1)

        if config.verb >= 1 and _tqdm is not None:
            pbar = _tqdm(
                lev0_bases,
                desc=f"lev=0 {ibbb}..{ittt} {jbbb}..{jttt} {kbbb}..{kttt}",
                bar_format="{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}",
                leave=True,
            )
        else:
            pbar = lev0_bases
            if config.verb >= 1:
                print(f"lev=0 {ibbb}..{ittt} {jbbb}..{jttt} {kbbb}..{kttt}: ", end="", flush=True)

        for basis_type in pbar:
            if use_batched_lev0:
                basis0, half_widths0, param_max0 = _get_basis_config(
                    basis_type,
                    nxh0,
                    nyh0,
                    nzh0,
                    device,
                    hfactor=1.0,
                )
                if config.lev0_schedule == "afni":
                    half_widths0 = _afni_half_widths(basis_type, half_widths0, nxh0 * nyh0 * nzh0)
                _improve_warp_batched(
                    base,
                    source,
                    weight,
                    mask,
                    state,
                    config,
                    device,
                    [lev0_patch],
                    basis0,
                    half_widths0,
                    param_max0,
                    ii0_flat,
                    jj0_flat,
                    kk0_flat,
                    nxh0,
                    nyh0,
                    nzh0,
                    do_xyz=do_xyz,
                    axis_weights=axis_w,
                    use_penalty=False,
                    pen_fac=0.0,
                    base_clip=base_clip,
                    source_clip=source_clip,
                    max_iter=config.batch_optimizer_iters_lev0,
                    blok_index_vol=blok_index_vol,
                    nblok=nblok,
                    gn_max_iter=config.gn_iters_lev0,
                    ball_radius=BALL_PARAM_MAX[basis_type] if basis_type in lev0_ball else None,
                )
            else:
                _improve_warp_serial(
                    base,
                    source,
                    weight,
                    mask,
                    state,
                    config,
                    device,
                    ibbb,
                    ittt,
                    jbbb,
                    jttt,
                    kbbb,
                    kttt,
                    basis_type=basis_type,
                    do_xyz=do_xyz,
                    axis_weights=axis_w,
                    use_penalty=False,
                    pen_fac=0.0,
                    base_clip=base_clip,
                    source_clip=source_clip,
                    blok_index_vol=blok_index_vol,
                    nblok=nblok,
                )

        # The batched path doesn't set state.cost (only the serial path does),
        # so recompute the global cost for an accurate level-0 readout.
        if use_batched_lev0:
            with torch.no_grad():
                state.cost = _global_correlation(
                    base, state.warped_source, weight, base_clip, source_clip
                )

        # An initial warp is already a fitted solution.  Level 0 re-solves the
        # global deformation and therefore needs the same incumbent protection as
        # every finer level; otherwise an optiwarp/iniwarp hand-off can be lost
        # before the guarded level loop even begins.  Unlike a finer level, a
        # rejected level 0 does not stop refinement: "finer levels over-warp first"
        # says nothing about local patches when the global basis is what lost, and
        # stopping here would skip the whole patch polish of a good hand-off.
        rejected_lev0 = config.reject_worse_levels and state.cost > first_cost + 1e-4
        if rejected_lev0:
            worsened = state.cost
            with torch.no_grad():
                state.xd, state.yd, state.zd = saved_xd, saved_yd, saved_zd
                state.warped_source = warp_image(
                    source, state.xd, state.yd, state.zd, mode=config.interp
                )
            state.cost = first_cost

        if config.verb >= 1:
            elapsed = time.time() - t0
            if _tqdm is not None and isinstance(pbar, _tqdm):
                suffix = (
                    f"cost={first_cost:.5f}=>{worsened:.5f}, rolled back"
                    if rejected_lev0
                    else f"cost={first_cost:.5f}=>{state.cost:.5f}"
                )
                pbar.set_postfix_str(f"{suffix} {elapsed:.1f}s")
                pbar.close()
            else:
                suffix = (
                    f"{first_cost:.5f}=>{worsened:.5f}, rolled back"
                    if rejected_lev0
                    else f"{first_cost:.5f}=>{state.cost:.5f}"
                )
                print(f" done [cost:{suffix}] ({elapsed:.1f}s)")

        if config.level_callback is not None:
            config.level_callback(0, state.xd, state.yd, state.zd, state.warped_source)
        if config.movie_recorder is not None:
            config.movie_recorder.capture_displacement(
                (state.xd, state.yd, state.zd),
                label=(
                    f"lev=0 global worsened, rolled back  cost {state.cost:.5f}"
                    if rejected_lev0
                    else f"lev=0 global  cost {state.cost:.5f}"
                ),
                pinned=True,
            )

    # --- Levels 1..N: progressively smaller patches (batched GPU) ---
    xwid0 = ittt - ibbb + 1
    ywid0 = jttt - jbbb + 1
    zwid0 = kttt - kbbb + 1

    # AFNI scales fine-level bounds against the level-0 global patch width.
    max_patch_lev0 = max(xwid0, ywid0, zwid0)

    ngmin = max(config.minpatch, 5)
    if ngmin % 2 == 0:
        ngmin -= 1

    levdone = False
    ball_on = False
    lev_start = max(1, config.start_level)
    if config.start_patch > 0:
        # Patch width shrinks geometrically (xwid0 * shrink**lev), so solve for the
        # first level at or below the requested width instead of making the caller
        # invert it against an autobox size they cannot see.
        w0 = max(xwid0, ywid0, zwid0)
        lev_p = 1
        while lev_p < config.max_level and int(w0 * config.shrink**lev_p) > config.start_patch:
            lev_p += 1
        lev_start = lev_p

    for lev in range(lev_start, config.max_level + 1):
        if levdone:
            break

        state.last_level = lev

        flev = config.shrink**lev
        xwid = int(xwid0 * flev)
        ywid = int(ywid0 * flev)
        zwid = int(zwid0 * flev)

        if xwid % 2 == 0:
            xwid += 1
        if ywid % 2 == 0:
            ywid += 1
        if zwid % 2 == 0:
            zwid += 1

        dox = xwid >= ngmin and do_x
        doy = ywid >= ngmin and do_y
        doz = zwid >= ngmin and do_z

        if not (dox or doy or doz):
            break

        if xwid < ngmin:
            xwid = min(nx, ngmin)
        if ywid < ngmin:
            ywid = min(ny, ngmin)
        if zwid < ngmin:
            zwid = min(nz, ngmin)

        ftest = max(xwid, ywid, zwid) / ngmin
        if ftest <= 1.0 / config.shrink + 0.0001:
            xwid = min(xwid, ngmin)
            ywid = min(ywid, ngmin)
            zwid = min(zwid, ngmin)
            levdone = True

        xdel = max(1, (xwid - 1) // 2)
        ydel = max(1, (ywid - 1) // 2)
        zdel = max(1, (zwid - 1) // 2)

        ibbb = max(1, imin - xdel // 4 - 1)
        jbbb = max(1, jmin - ydel // 4 - 1)
        kbbb = max(1, kmin - zdel // 4 - 1)
        ittt = min(nx - 2, imax + xdel // 4 + 1)
        jttt = min(ny - 2, jmax + ydel // 4 + 1)
        kttt = min(nz - 2, kmax + zdel // 4 + 1)

        if nz == 1:
            kbbb = kttt = 0

        patch_shape = (zwid, ywid, xwid)
        base = (
            _blur_for_patch(
                base_original, config.blur_base, config.pblur_base, patch_shape, config.weight_afni
            )
            if config.pblur_base > 0.0
            else base_fixed
        )
        source = (
            _blur_for_patch(
                source_original,
                config.blur_source,
                config.pblur_source,
                patch_shape,
                config.weight_afni,
            )
            if config.pblur_source > 0.0
            else source_fixed
        )
        with torch.no_grad():
            state.warped_source = warp_image(
                source, state.xd, state.yd, state.zd, mode=config.interp
            )
        base_clip = _qwarp_clip(config, base, weight)
        source_clip = _qwarp_clip(config, source, weight)
        state.cost = _global_correlation(base, state.warped_source, weight, base_clip, source_clip)

        # Penalty settings. Ramp with ABSOLUTE level (finer patches => stronger
        # anti-over-warp pressure), not levels-into-this-pass: a pyramid or
        # -inilev run resumes at a high lev_start, and the old (lev-lev_start+1)
        # reset the ramp there, under-penalizing the fine levels and letting
        # them over-warp. For a full run (lev_start=1) this is identical.
        pen_lev = lev**0.333
        pen_fff = config.penalty_factor * min(3.21, pen_lev)
        use_pen = pen_fff > 0 and lev >= config.penalty_first_level
        if lev == config.penalty_first_level:
            pen_fff *= 0.5
        state.carried_energy = (
            hexahedron_penalty_energy(state.xd, state.yd, state.zd).contiguous()
            if config.penalty_carry and use_pen
            else None
        )

        # Basis type
        basis_type = "cubic_lite" if config.use_lite else "cubic"
        if levdone and config.use_quintic:
            basis_type = "quintic_lite" if config.use_lite else "quintic"

        # The passes over this level: (phases, order to run them in, basis, ball).
        # END < 0 in -workhard means "through the last level" (the loop self-terminates
        # at minpatch), so -workhard 0 -1 doubles every level as it reads.
        afni_sweep = config.patch_sweep == "afni"
        polish_lev = config.hybrid_polish_maxlev is None or lev <= config.hybrid_polish_maxlev
        _grid_args = (ibbb, ittt, jbbb, jttt, kbbb, kttt, xwid, ywid, zwid, xdel, ydel, zdel)
        sweeps: list[tuple[list[list[PatchSpec]], list[int], str, bool]] = []
        n_valid = n_all = 0
        if afni_sweep:
            passes, ball_on = _afni_sweeps(config, lev, levdone, (xwid, ywid, zwid), ball_on)
        else:
            passes = [
                ((lev + i) % 2 == 1, basis_type, False)
                for i in range(2 if _in_levels(lev, config.workhard) else 1)
            ]
            if config.ball_constraint:
                ball_on = ball_on or _ball_applies(basis_type, (xwid, ywid, zwid))
                passes = [(top, kind, ball_on) for top, kind, _ in passes]
        for i, (from_top, kind, ball) in enumerate(passes):
            if i == 0 or (afni_sweep and from_top != passes[i - 1][0]):
                all_patches = (
                    _generate_patch_grid_afni(*_grid_args, reverse=from_top)
                    if afni_sweep
                    else _generate_patch_grid(*_grid_args)
                )
                valid_patches = _filter_patches(all_patches, weight, mask, nx, ny, nz)
                if not afni_sweep:
                    phases = _checkerboard_phases(valid_patches)
                elif len(valid_patches) <= AFNI_SERIAL_PATCHES:
                    phases = _afni_waves(valid_patches, from_top)
                else:
                    phases = _afni_phases(valid_patches, from_top)
            order = list(range(len(phases)))
            if from_top and not afni_sweep:
                order[:8] = order[:8][::-1]
            sweeps.append((phases, order, kind, ball))
            n_valid += len(valid_patches)
            n_all += len(all_patches)
        basis_type = passes[0][1]

        # Pre-compute shared basis (all patches at this level have same size)
        nxh = xwid
        nyh = ywid
        nzh = zwid
        max_patch = max(nxh, nyh, nzh)
        hfactor = _compute_hfactor(max_patch, max_patch_lev0, config.hfactor_q)
        basis, half_widths, param_max = _get_basis_config(
            basis_type,
            nxh,
            nyh,
            nzh,
            device,
            hfactor=hfactor,
        )
        # Pre-compute shared coordinate grids
        kk_p, jj_p, ii_p = torch.meshgrid(
            torch.arange(nzh, dtype=torch.float32, device=device),
            torch.arange(nyh, dtype=torch.float32, device=device),
            torch.arange(nxh, dtype=torch.float32, device=device),
            indexing="ij",
        )
        ii_flat = ii_p.reshape(-1)
        jj_flat = jj_p.reshape(-1)
        kk_flat = kk_p.reshape(-1)
        shape_cache: dict[tuple, tuple] = {}

        state.patches_done = 0
        state.patches_skipped = n_all - n_valid
        state.opt_steps_weighted = 0
        state.opt_patches_counted = 0
        state.opt_hit_budget = 0
        cost_at_start = state.cost
        # Snapshot the warp so a level that worsens the global cost can be
        # rolled back (see the reject-worse-levels guard at the end of the loop).
        if config.reject_worse_levels:
            saved_xd, saved_yd, saved_zd = state.xd.clone(), state.yd.clone(), state.zd.clone()

        # Progress bar for this level: every pass's patches
        total_patches = n_valid
        lev_desc = f"lev={lev} {xwid}x{ywid}x{zwid}"
        lev_pbar = None
        if config.verb >= 1 and _tqdm is not None:
            lev_pbar = _tqdm(
                total=total_patches,
                desc=lev_desc,
                bar_format="{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}",
                leave=True,
            )
            lev_pbar.set_postfix_str(f"cost={state.cost:.5f}")
        elif config.verb >= 1:
            print(
                f"lev={lev} patch={xwid}x{ywid}x{zwid} patches={n_valid} [{time.time() - t0:.0f}s]",
                end="",
                flush=True,
            )

        for _pass, (phases, phase_order, basis_type, ball) in enumerate(sweeps):
            ball_radius = BALL_PARAM_MAX[basis_type] * hfactor if ball else None
            for phase_idx in phase_order:
                phase_patches = phases[phase_idx]
                if not phase_patches:
                    continue

                if afni_sweep:
                    # Stretched last patches come in up to 8 shapes per phase; each
                    # shape is one batched solve with its own basis (AFNI sets the
                    # basis up per patch), the level's bounds and penalty.
                    by_shape: dict[tuple[int, int, int], list[PatchSpec]] = {}
                    for p in phase_patches:
                        shp = (p.itop - p.ibot + 1, p.jtop - p.jbot + 1, p.ktop - p.kbot + 1)
                        by_shape.setdefault(shp, []).append(p)
                    for (sx, sy, sz), group in by_shape.items():
                        key = (basis_type, sx, sy, sz)
                        if key not in shape_cache:
                            sb, shw, _ = _get_basis_config(
                                basis_type, sx, sy, sz, device, hfactor=hfactor
                            )
                            shw = _afni_half_widths(basis_type, shw, sx * sy * sz)
                            kk_s, jj_s, ii_s = torch.meshgrid(
                                torch.arange(sz, dtype=torch.float32, device=device),
                                torch.arange(sy, dtype=torch.float32, device=device),
                                torch.arange(sx, dtype=torch.float32, device=device),
                                indexing="ij",
                            )
                            shape_cache[key] = (
                                sb, shw, ii_s.reshape(-1), jj_s.reshape(-1), kk_s.reshape(-1),
                            )  # fmt: skip
                        sb, shw, ii_s, jj_s, kk_s = shape_cache[key]
                        _improve_warp_batched(
                            base, source, weight, mask, state, config, device, group,
                            sb, shw, param_max, ii_s, jj_s, kk_s, sx, sy, sz,
                            do_xyz=do_xyz, axis_weights=axis_w, use_penalty=use_pen,
                            pen_fac=pen_fff, base_clip=base_clip, source_clip=source_clip,
                            blok_index_vol=blok_index_vol, nblok=nblok, ball_radius=ball_radius,
                            polish=polish_lev,
                        )  # fmt: skip

                # Split into same-size (batchable) and odd-size patches
                good = [
                    p
                    for p in phase_patches
                    if not afni_sweep
                    and (
                        p.itop - p.ibot + 1 == nxh
                        and p.jtop - p.jbot + 1 == nyh
                        and p.ktop - p.kbot + 1 == nzh
                    )
                ]
                odd = [
                    p
                    for p in phase_patches
                    if not afni_sweep
                    and (
                        p.itop - p.ibot + 1 != nxh
                        or p.jtop - p.jbot + 1 != nyh
                        or p.ktop - p.kbot + 1 != nzh
                    )
                ]

                if good:
                    # BATCHED GPU path (works for B>=1)
                    _improve_warp_batched(
                        base,
                        source,
                        weight,
                        mask,
                        state,
                        config,
                        device,
                        good,
                        basis,
                        half_widths,
                        param_max,
                        ii_flat,
                        jj_flat,
                        kk_flat,
                        nxh,
                        nyh,
                        nzh,
                        do_xyz=do_xyz,
                        axis_weights=axis_w,
                        use_penalty=use_pen,
                        pen_fac=pen_fff,
                        base_clip=base_clip,
                        source_clip=source_clip,
                        blok_index_vol=blok_index_vol,
                        nblok=nblok,
                        ball_radius=ball_radius,
                        polish=polish_lev,
                    )

                # Serial fallback for odd-sized boundary patches
                for p in odd:
                    _improve_warp_serial(
                        base,
                        source,
                        weight,
                        mask,
                        state,
                        config,
                        device,
                        p.ibot,
                        p.itop,
                        p.jbot,
                        p.jtop,
                        p.kbot,
                        p.ktop,
                        basis_type=basis_type,
                        do_xyz=do_xyz,
                        axis_weights=axis_w,
                        use_penalty=use_pen,
                        pen_fac=pen_fff,
                        base_clip=base_clip,
                        source_clip=source_clip,
                        blok_index_vol=blok_index_vol,
                        nblok=nblok,
                    )

                # warped_source already updated in _improve_warp_batched and
                # _improve_warp_serial write-back steps -- no redundant refresh needed

                # Update progress bar
                if lev_pbar is not None:
                    lev_pbar.update(len(phase_patches))

                recorder = config.movie_recorder
                if recorder is not None and recorder.tick():
                    pass_tag = f" pass {_pass + 1}/{len(sweeps)}" if len(sweeps) > 1 else ""
                    recorder.capture_displacement(
                        (state.xd, state.yd, state.zd),
                        label=f"lev={lev} {xwid}x{ywid}x{zwid}{pass_tag}  "
                        f"phase {phase_order.index(phase_idx) + 1}/{len(phase_order)}",
                    )

        # AFNI composes the overlapping patch updates directly; it does not blur
        # the accumulated displacement field between levels.  Refresh only when
        # an explicit displacement clamp changed that field.
        if config.maxdisp > 0:
            with torch.no_grad():
                state.xd.clamp_(-config.maxdisp, config.maxdisp)
                state.yd.clamp_(-config.maxdisp, config.maxdisp)
                state.zd.clamp_(-config.maxdisp, config.maxdisp)
                state.warped_source = warp_image(
                    source, state.xd, state.yd, state.zd, mode=config.interp
                )

        # Compute actual global correlation after this level
        with torch.no_grad():
            state.cost = _global_correlation(
                base, state.warped_source, weight, base_clip, source_clip
            )

        # Reject a level that made the global cost worse: restore the previous
        # level's warp and stop. cost is negated correlation (lower = better),
        # so worsening means it went up. A small epsilon avoids stopping on noise.
        if config.reject_worse_levels and state.cost > cost_at_start + 1e-4:
            worsened = state.cost
            with torch.no_grad():
                state.xd, state.yd, state.zd = saved_xd, saved_yd, saved_zd
                state.warped_source = warp_image(
                    source, state.xd, state.yd, state.zd, mode=config.interp
                )
            state.cost = cost_at_start
            if config.movie_recorder is not None:
                config.movie_recorder.capture_displacement(
                    (state.xd, state.yd, state.zd),
                    label=f"lev={lev} {xwid}x{ywid}x{zwid}  worsened, rolled back",
                    pinned=True,
                )
            if config.verb >= 1:
                msg = (
                    f"lev={lev} worsened cost {cost_at_start:.5f}=>{worsened:.5f}; "
                    f"rolled back and stopping"
                )
                if lev_pbar is not None:
                    lev_pbar.set_postfix_str(msg)
                    lev_pbar.close()
                else:
                    print(f"  {msg}")
            break

        elapsed = time.time() - t0
        # t0 is set once before the level loop (it drives the progress bar), so
        # `elapsed` is time-since-start. The log wants time-in-THIS-level, which is
        # the whole point of the column -- cumulative seconds make every level look
        # more expensive than the last by construction.
        prev_total = state.level_log[-1]["cumulative_seconds"] if state.level_log else 0.0
        state.level_log.append(
            {
                "level": lev,
                "patch": int(xwid),
                "cost_before": float(cost_at_start),
                "cost_after": float(state.cost),
                "seconds": float(elapsed - prev_total),
                "cumulative_seconds": float(elapsed),
                "patches_done": int(state.patches_done),
                "patches_skipped": int(state.patches_skipped),
            }
        )
        if config.verb >= 1:
            # Optimizer-budget readout: mean Adam steps/patch and the share of
            # patches that were still improving when they hit the iter cap (a high
            # % means raising -batch_iters would buy more warp).
            budget_str = ""
            if state.opt_patches_counted > 0:
                mean_iters = state.opt_steps_weighted / state.opt_patches_counted
                hit_pct = 100.0 * state.opt_hit_budget / state.opt_patches_counted
                budget_str = f" iters~{mean_iters:.0f} cap {hit_pct:.0f}%"
            if lev_pbar is not None:
                lev_pbar.set_postfix_str(
                    f"cost={cost_at_start:.5f}=>{state.cost:.5f} "
                    f"({state.patches_done}done {state.patches_skipped}skip){budget_str} {elapsed:.1f}s"
                )
                lev_pbar.close()
            else:
                print(
                    f" done [cost:{cost_at_start:.5f}==>{state.cost:.5f};"
                    f" {state.patches_done} done, {state.patches_skipped} skip]"
                    f"{budget_str} ({elapsed:.1f}s)"
                )

        if config.level_callback is not None:
            config.level_callback(lev, state.xd, state.yd, state.zd, state.warped_source)
        if config.movie_recorder is not None:
            config.movie_recorder.capture_displacement(
                (state.xd, state.yd, state.zd),
                label=f"lev={lev} {xwid}x{ywid}x{zwid} done  cost {state.cost:.5f}",
                pinned=True,
            )

        # Early stopping: if this level barely improved cost, skip finer levels
        if config.level_stop_tol > 0 and cost_at_start < 0:
            improvement = abs(state.cost - cost_at_start)
            threshold = config.level_stop_tol * abs(cost_at_start)
            if improvement < threshold:
                if config.verb >= 1:
                    print(
                        f"  Early stop: improvement {improvement:.6f} < "
                        f"threshold {threshold:.6f} ({config.level_stop_tol:.1e})"
                    )
                break


# ---------------------------------------------------------------------------
# Batched GPU patch optimization (the fast path)
# ---------------------------------------------------------------------------


def _gn_steepest_descent_images_broadcast(g: Tensor, hw: Tensor, bt: Tensor) -> Tensor:
    """Broadcast direction-major GN Jacobian columns on any tensor device."""
    d, b, v = g.shape
    nb = bt.shape[1]
    scaled = (hw * g).permute(1, 2, 0).unsqueeze(-1) * bt[None, :, None, :]
    return scaled.reshape(b, v, d * nb)


def _gn_steepest_descent_images(g: Tensor, hw: Tensor, bt: Tensor) -> Tensor:
    """Assemble direction-major GN Jacobian columns using the measured device path."""
    if _prefers_cuda_batching(g.device):
        return _gn_steepest_descent_images_broadcast(g, hw, bt)
    return torch.cat(
        [(hw[axis] * g[axis]).unsqueeze(-1) * bt for axis in range(g.shape[0])], dim=-1
    )


def _gn_voxel_slices(n_voxels: int, chunk: int) -> Iterator[slice]:
    """Voxel-axis slices for the chunked normal-equation accumulation."""
    for start in range(0, n_voxels, chunk):
        yield slice(start, min(start + chunk, n_voxels))


def _gn_weighted_columns(
    g: Tensor,
    hwbt: Tensor,
    mean_cols: Tensor | None,
    inv_scale: Tensor,
) -> Tensor:
    """The steepest-descent columns, centred and weighted, in one expression.

    Written as a single functional chain rather than a build followed by
    ``sub_``/``div_``/``mul_`` so that a compiled backend emits one kernel: the
    columns are the largest tensor in the level, and eager spends a full
    read-and-write of them on each link of that chain.

    ``hwbt`` is the half-width-scaled basis over this chunk's voxels,
    ``(1, Vc, D, nb)``; the caller builds it, because it carries no patch axis and
    over a whole level-0 grid it would be gigabytes on its own.
    """
    b, v = g.shape[1], g.shape[2]
    cols = (g.permute(1, 2, 0).unsqueeze(-1) * hwbt).reshape(b, v, -1)
    if mean_cols is not None:
        cols = cols - mean_cols
    return cols * inv_scale.unsqueeze(-1)


def _gn_accumulate(
    g: Tensor,
    hw: Tensor,
    bt: Tensor,
    scale: Tensor,
    omega: Tensor,
    res: Tensor,
    mean_cols: Tensor | None,
    chunk: int,
    columns_fn: Callable[..., Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Accumulate ``(hmat, grad)`` over voxel chunks of the steepest-descent images.

    The columns carry a parameter axis on top of the volume, which makes them
    ``D * nb`` times the size of anything else qwarp holds -- gigabytes at the
    level-0 global patch on a sub-millimetre grid, where they were the whole of a
    measured out-of-memory failure. Both normal-equation terms are sums over
    voxels, so the columns are built, consumed and dropped a slab at a time and
    only the ``(B, n, n)`` result stays live.

    They are folded by ``sqrt(omega)`` rather than ``omega`` so that one buffer
    serves both terms: ``J' diag(omega) J`` is ``(J sqrt(omega))'`` times itself,
    and the gradient takes the matching ``sqrt(omega) * res``. Weighting ``J``
    twice over -- once weighted, once not, as the unchunked form did -- needs the
    columns live in two copies at once.

    ``omega`` is a weight image times a 0/1 mask, so the square root is real; the
    clamp guards a caller passing a signed weight, not a tolerance on legitimate
    values.
    """
    d, b, v = g.shape
    ncol = d * bt.shape[1]

    # The fused kernel accumulates both terms straight into the per-patch tile, so
    # it needs no chunking at all -- the chunk only ever existed to bound the
    # columns it does not build. That is most of its advantage at the finest
    # levels, where bounding a 76000-patch phase drove the chunk down to a handful
    # of voxels and the eager path paid a launch per handful.
    if (
        gn_normal_eqs_triton is not None
        and not _gn_triton_unavailable
        and g.device.type == "cuda"
        and g.dtype == torch.float32
        and res.dtype == torch.float32
        and os.environ.get("FFS_GN_NO_TRITON") != "1"
        # No real basis is wider than 81 columns; past a 128-wide tile the kernel's
        # narrow voxel blocks are slower than the eager path.
        and ncol <= 128
    ):
        try:
            return gn_normal_eqs_triton(g, hw, bt, scale, omega, res, mean_cols)
        except AssertionError:
            raise  # a failed assertion is a bug here, not a missing GPU capability
        except Exception as exc:  # pragma: no cover - needs a Triton-hostile GPU
            _set_gn_triton_unavailable(
                f"fused Gauss-Newton normal equations unavailable "
                f"({type(exc).__name__}: {exc}); falling back to the chunked path"
            )

    if (
        g.device.type == "cpu"
        and g.dtype == torch.float32
        and res.dtype == torch.float32
        and not torch.compiler.is_compiling()
    ):
        from .numba_kernels import gn_normal_eqs_cpu

        return gn_normal_eqs_cpu(g, hw, bt, scale, omega, res, mean_cols)

    # Metal (MPS): exact basis-product SGEMM avoids materialising the huge (B, chunk, D*nb)
    # steepest-descent tensor and hits peak MPS SGEMM throughput (1.2x-2.1x faster).
    if (
        g.device.type == "mps"
        and mean_cols is None
        and g.dtype == torch.float32
        and res.dtype == torch.float32
    ):
        nb = bt.shape[1]
        tri_r, tri_c = torch.triu_indices(nb, nb, device=g.device)
        n_prod = int(tri_r.numel())
        n_pairs = d * (d + 1) // 2
        hmat = torch.zeros((b, ncol, ncol), device=g.device, dtype=torch.float32)
        grad = torch.zeros((b, ncol), device=g.device, dtype=torch.float32)
        v_chunk = min(v, max(4096, 10_000_000 // max(n_prod, 1)))
        g_hw = g * hw
        pair_idx = [(d1, d2) for d1 in range(d) for d2 in range(d1, d)]
        for v0 in range(0, v, v_chunk):
            v1 = min(v0 + v_chunk, v)
            bt_c = bt[v0:v1]
            p_mat = bt_c[:, tri_r] * bt_c[:, tri_c]  # (vc, n_prod)
            om = omega[:, v0:v1].clamp_min(0.0)
            inv_s = 1.0 / scale[:, v0:v1]
            om_s = om * inv_s
            om_s2 = om_s * inv_s
            pairs = torch.cat(
                [om_s2 * g_hw[d1, :, v0:v1] * g_hw[d2, :, v0:v1] for d1, d2 in pair_idx],
                dim=0,
            )
            hp = plinalg.stable_mm(pairs, p_mat).reshape(n_pairs, b, n_prod)
            for pi, (d1, d2) in enumerate(pair_idx):
                blk = torch.zeros((b, nb, nb), device=g.device, dtype=torch.float32)
                blk[:, tri_r, tri_c] = hp[pi]
                blk[:, tri_c, tri_r] = hp[pi]
                hmat[:, d1 * nb : (d1 + 1) * nb, d2 * nb : (d2 + 1) * nb] += blk
                if d1 != d2:
                    hmat[:, d2 * nb : (d2 + 1) * nb, d1 * nb : (d1 + 1) * nb] += blk.transpose(1, 2)
            gr = torch.cat(
                [om_s * g_hw[di, :, v0:v1] * res[:, v0:v1] for di in range(d)],
                dim=0,
            )
            grad += plinalg.stable_mm(gr, bt_c).reshape(d, b, nb).permute(1, 0, 2).reshape(b, ncol)
        return hmat, grad

    build = columns_fn if columns_fn is not None else _gn_weighted_columns
    hw_col = hw.reshape(1, 1, d, 1)
    hmat = torch.zeros((b, ncol, ncol), device=g.device, dtype=torch.float32)
    grad = torch.zeros((b, ncol), device=g.device, dtype=torch.float32)
    for sl in _gn_voxel_slices(v, chunk):
        rw = omega[:, sl].clamp_min(0.0).sqrt()
        # Per chunk, not once over V: this is the basis without the patch axis,
        # so over the whole level-0 grid it would itself be gigabytes.
        hwbt = hw_col * bt[sl].unsqueeze(0).unsqueeze(2)
        cols = build(g[:, :, sl], hwbt, mean_cols, rw / scale[:, sl])
        hmat += torch.einsum("bvn,bvm->bnm", cols, cols)
        grad += torch.einsum("bvn,bv->bn", cols, rw * res[:, sl])
        del cols
    return hmat, grad


def _gn_normal_eqs_3d(
    w: Tensor,
    g: Tensor,
    hw: Tensor,
    bt: Tensor,
    omega: Tensor,
    wsum: Tensor,
    base_hat: Tensor,
    columns_fn: Callable[..., Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Zero-normalised-NCC Gauss-Newton normal equations for a 3-D patch warp.

    :func:`_mescaled_gn_normal_eqs` sums it over echoes for the multi-echo,
    phase-encode-only polish. A parameter here is
    (direction, basis function), so the Jacobian gains a column block per active
    direction and the solve is over ``D * nb`` unknowns instead of ``nb``.

    The normalisation is the point. The cost is a *correlation*, so the residual has
    to be taken between zero-mean unit-variance patches; differentiating that
    normalisation is what the ``mdW`` and ``sW`` terms are. Skipping it and
    regressing on raw intensities would solve a least-squares problem the engine is
    not scoring.

    Args:
        w: (B, V) warped patch values at the current parameters.
        g: (D, B, V) source-image gradient sampled at the same locations, one per
            active direction.
        hw: (D, 1, 1) half-width scale per active direction.
        bt: (V, nb) basis, transposed.
        omega: (B, V) per-voxel weight * mask.
        wsum: (B, 1) weight sum per patch.
        base_hat: (B, V) zero-normalised base patches.

    Returns:
        ``hmat`` (B, D*nb, D*nb) and ``grad`` (B, D*nb).
    """
    mw = plinalg.stable_sum(omega * w, -1, keepdim=True) / wsum
    sw = (
        (plinalg.stable_sum(omega * w * w, -1, keepdim=True) / wsum - mw * mw)
        .clamp_min(1e-12)
        .sqrt()
    )
    res = base_hat - (w - mw) / sw  # (B, V)

    d, b, v = g.shape
    ncol = d * bt.shape[1]

    # The weighted patch mean of the steepest-descent images, without ever
    # assembling them: they are an outer product of the gradient with the basis,
    # and the mean is linear, so it contracts straight to (B, D, nb). Centring
    # otherwise forces a whole extra pass over the largest tensor qwarp builds.
    # One (B*D, V) @ (V, nb) product; its V-long inner sums through stable_mm, which
    # cuts them by shape, never by thread count.
    gw = (g * omega.unsqueeze(0)).permute(1, 0, 2).reshape(b * d, v)
    mean_cols = plinalg.stable_mm(gw, bt).reshape(b, d, -1)
    mean_cols = (mean_cols * hw.reshape(1, d, 1) / wsum.unsqueeze(-1)).reshape(b, 1, ncol)

    return _gn_accumulate(
        g,
        hw,
        bt,
        sw.expand(-1, v),
        omega,
        res,
        mean_cols,
        gn_normal_eqs_voxel_chunk(b, v, ncol, g.device),
        columns_fn,
    )


def _gn_normal_eqs_local(
    w: Tensor,
    g: Tensor,
    hw: Tensor,
    bt: Tensor,
    omega: Tensor,
    base_hat: Tensor,
    kernel: Tensor,
    dims: tuple[int, int, int],
    columns_fn: Callable[..., Tensor] | None = None,
    smoothed_weight: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Gauss-Newton normal equations for the **local** Pearson costs.

    Same construction as :func:`_gn_normal_eqs_3d` with one substitution: the
    zero-normalisation uses locally smoothed statistics instead of one mean and one
    standard deviation per patch. Minimising ``sum (a_hat - b_hat)^2`` over locally
    normalised images maximises local correlation, which is what ``lpa`` scores --
    so this is a least-squares surrogate for a cost that has no residual form of its
    own. It is not the reported functional (AFNI aggregates ``z*|z|`` over Fisher-z
    transformed correlations); it only has to point the same way, and the caller
    accepts or rejects every step on the real cost.

    The local mean and standard deviation of the *moving* patch are frozen at the
    current parameters rather than differentiated. That is the standard cheap
    approximation for local-correlation gradients, and it is what keeps the
    Jacobian from needing its own smoothing pass per column -- with ``D*nb`` columns
    over a patch-sized grid, that pass would cost more than the solve it feeds.
    Freezing makes the quadratic model slightly wrong, which under an accept/reject
    loop buys iterations rather than errors.

    Args:
        w: (B, V) warped patch values.
        g: (D, B, V) source gradient at the same locations.
        hw: (D, 1, 1) half-width scale per active direction.
        bt: (V, nb) basis, transposed.
        omega: (B, V) weight * mask.
        base_hat: (B, V) locally normalised base patches.
        kernel: 1-D smoothing kernel defining the neighbourhood.
        dims: (nzh, nyh, nxh) patch shape, so (B, V) can be seen as a grid again.
    """
    from .cost import _batched_separable_smooth_3d

    b, v = w.shape
    nzh, nyh, nxh = dims

    def sm(flat: Tensor) -> Tensor:
        return _batched_separable_smooth_3d(flat.reshape(b, 1, nzh, nyh, nxh), kernel).reshape(b, v)

    sw = sm(omega).clamp_min(1e-10) if smoothed_weight is None else smoothed_weight
    ow = omega * w
    # Smooth (omega*w, omega*w^2) in one batched 2*B pass instead of two separate calls.
    both = torch.cat([ow, ow * w], dim=0).reshape(2 * b, 1, nzh, nyh, nxh)
    both_sm = _batched_separable_smooth_3d(both, kernel).reshape(2, b, v)
    mw = both_sm[0] / sw
    sd = (both_sm[1] / sw - mw * mw).clamp_min(1e-10).sqrt()

    res = base_hat - (w - mw) / sd
    # No patch-wide centring here (the local statistics already did it), so the
    # columns need only one pass; see :func:`_gn_normal_eqs_3d` for why they are
    # chunked at all.
    chunk = gn_normal_eqs_voxel_chunk(b, v, g.shape[0] * bt.shape[1], g.device)
    return _gn_accumulate(g, hw, bt, sd, omega, res, None, chunk, columns_fn)


@dataclass(frozen=True)
class _GnSchedule:
    """How a (cost, optimizer) pair resolves onto the Gauss-Newton machinery."""

    gn_local: bool
    gn_global: bool
    gn_sign: float
    use_gn: bool
    use_hybrid: bool


def resolve_gn_schedule(cost_method: str, optimizer: str) -> _GnSchedule:
    """Pick the optimizer schedule for a cost.

    Gauss-Newton needs a least-squares surrogate, which the correlation costs
    have and the descriptor costs do not; where it does not apply the Adam path
    is used unchanged. lpa, lncc and lpc get the *local* surrogate, the plain
    correlations the global one.

    lpc is the odd one. Its optimum is per-blok **anti**-correlation -- the whole
    point for inverted-contrast EPI<->T1 -- so the ordinary ``base_hat - w_hat``
    residual pulls the patches together and points the surrogate backwards. That
    is why lpc used to decline GN entirely and fall back to Adam. Negating
    base_hat makes the residual ``base_hat + w_hat``, whose least-squares minimum
    sits at correlation -1, which is exactly where lpc wants to be; nothing
    downstream (Jacobian, normal equations, step direction) changes.

    lpc then always takes the *hybrid* schedule, because its surrogate leaves a
    wider gap than lpa's: the sign-flipped residual drives each blok toward -1,
    but the true cost weights bloks by ``z*|z|`` and the quadratic model
    overshoots. Measured on a known 2.13-voxel warp of an inverted-contrast pair,
    scoring the true lpc (higher is better):

        adam           6.97   displacement 2.21   49.8 s
        gn alone       6.05   displacement 2.77    1.3 s
        gn + polish    7.60   displacement 2.02    8.3 s

    The polish costs six seconds and buys back more than Adam had, on both the
    cost and the recovered displacement, for a sixth of Adam's time.
    """
    gn_local = cost_method in ("lpa", "lpa_alt", "lncc", "lpc")
    gn_global = cost_method in ("pearson", "pearclp", "ncc")
    gn_capable = gn_local or gn_global
    return _GnSchedule(
        gn_local=gn_local,
        gn_global=gn_global,
        gn_sign=-1.0 if cost_method == "lpc" else 1.0,
        use_gn=optimizer in ("gn", "hybrid") and gn_capable,
        # Hybrid: Gauss-Newton to get close cheaply, then a short Adam pass on
        # the *reported* cost to close the gap the surrogate leaves. On pearclp,
        # GN lands on AFNI's answer and Adam lands past it.
        use_hybrid=gn_capable
        and (optimizer == "hybrid" or (optimizer == "gn" and cost_method == "lpc")),
    )


def _improve_warp_batched(
    base: Tensor,
    source: Tensor,
    weight: Tensor,
    mask: Tensor,
    state: WarpState,
    config: QwarpConfig,
    device: torch.device,
    patches: list[PatchSpec],
    basis: Tensor,
    half_widths: tuple[float, float, float],
    param_max: float,
    ii_flat: Tensor,
    jj_flat: Tensor,
    kk_flat: Tensor,
    nxh: int,
    nyh: int,
    nzh: int,
    do_xyz: tuple[bool, bool, bool] = (True, True, True),
    axis_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    use_penalty: bool = False,
    pen_fac: float = 0.033333,
    base_clip: tuple[float, float] | None = None,
    source_clip: tuple[float, float] | None = None,
    max_iter: int | None = None,
    blok_index_vol: Tensor | None = None,
    nblok: int = 0,
    gn_max_iter: int | None = None,
    ball_radius: float | None = None,
    polish: bool = True,
) -> None:
    """Optimize ALL patches in one checkerboard phase simultaneously on GPU.

    Also used for the single global level-0 patch (B=1): keeping that
    optimization GPU-resident avoids the per-evaluation CPU<->GPU sync that
    made the serial Powell path dominate the runtime.
    """
    B = len(patches)
    if B == 0:
        return

    nx, ny, nz = state.nx, state.ny, state.nz
    n_basis = basis.shape[0]
    _V = basis.shape[1]

    active_dims = [d for d in range(3) if do_xyz[d]]
    n_active = len(active_dims) * n_basis
    n_total = 3 * n_basis

    if n_active == 0:
        return

    # Patch offsets, built as one host->device transfer rather than three. Every
    # patch in a phase is the same size, so the whole phase is addressable by one
    # flat index and the gathers below are single ops instead of B slices apiece --
    # at a fine level B is tens of thousands, and the per-patch form spent more time
    # in Python launching kernels than the GPU spent running them.
    # Via numpy rather than torch.tensor(list-of-tuples): torch walks a Python
    # sequence element by element, which at tens of thousands of patches was 5.6 ms
    # per phase and 7% of a profiled run. numpy builds the buffer in one pass and
    # torch adopts it.
    origins = torch.from_numpy(
        np.fromiter(
            (c for p in patches for c in (p.kbot, p.jbot, p.ibot)),
            dtype=np.int64,
            count=3 * len(patches),
        ).reshape(len(patches), 3)
    ).to(device)
    kbots = origins[:, 0].to(torch.float32)
    jbots = origins[:, 1].to(torch.float32)
    ibots = origins[:, 2].to(torch.float32)

    # (B, V) index into the flattened volume. ii/jj/kk_flat come from a
    # meshgrid(..., indexing="ij") over (nzh, nyh, nxh) flattened C-order, which is
    # exactly the order `vol[kbot:ktop+1, ...].reshape(-1)` produces, so this gathers
    # the same values in the same order as the slice it replaces.
    _gather_idx = (
        (origins[:, 0:1] + kk_flat.long()) * (ny * nx)
        + (origins[:, 1:2] + jj_flat.long()) * nx
        + (origins[:, 2:3] + ii_flat.long())
    )

    base_patches = base.reshape(-1)[_gather_idx]
    weight_patches = weight.reshape(-1)[_gather_idx]
    mask_patches = mask.reshape(-1)[_gather_idx].float()

    # Cost selection: blok-based local Pearson (lpc/lpa, AFNI-faithful),
    # the older convolution LPA (lpa_alt), or INCOR (pearson/pearclp).
    use_blok = config.cost_method in ("lpc", "lpa")
    use_conv_lpa = config.cost_method == "lpa_alt"
    # The registry's neighbourhood metrics, evaluated per patch. They need the 3-D
    # block back, which a flat (B, V) patch trivially reshapes to.
    use_patch_metric = config.cost_method in PATCH_METRICS
    score_pairs = brain_blok = None
    if use_blok and config.gn_target == "cost":
        assert blok_index_vol is not None
        brain_blok = BrainLocalPearson(
            base, state.warped_source, weight, blok_index_vol, nblok, _gather_idx,
            sign=-1.0 if config.cost_method == "lpc" else 1.0, afni_slip=config.incor_afni,
        )  # fmt: skip
    elif use_blok:
        # use_blok is only set when the caller supplied the blok index volume.
        assert blok_index_vol is not None
        blok_idx_patches = blok_index_vol.reshape(-1)[_gather_idx]
        blok_prep = prepare_blok_pairs(blok_idx_patches, nblok)
        del blok_idx_patches
        score_pairs = prepare_local_pearson_pairs(
            base_patches, weight_patches, blok_prep, config.lpc_ppow
        )
    batch_incor = None
    if not (use_blok or use_conv_lpa or use_patch_metric):
        batch_incor = BatchedIncrementalCorrelation(
            method=config.cost_method,
            base_clip=base_clip,
            source_clip=source_clip,
            fisher_z=config.incor_afni and config.cost_method in ("pearclp", "pearson"),
        )
        patch_slices = [(p.ibot, p.itop, p.jbot, p.jtop, p.kbot, p.ktop) for p in patches]
        batch_incor.precompute_fixed_parts(
            base,
            state.warped_source,
            weight,
            patch_slices,
            base_patches=base_patches,
            weight_patches=weight_patches,
            source_patches=state.warped_source.reshape(-1)[_gather_idx],
        )

    # Pre-compute external penalty if needed (vectorized: global sum minus each patch)
    external_pen = torch.zeros(B, device=device)
    if use_penalty:
        with torch.no_grad():
            energy_global = state.carried_energy
            if energy_global is None:
                energy_global = hexahedron_penalty_energy(state.xd, state.yd, state.zd)
            # float64 like the correlation's totals: see precompute_fixed_parts
            global_energy_sum = energy_global.sum(dtype=accum_dtype(device))
            # Per-patch energy sums via the same summed-area table _filter_patches
            # uses: eight gathers for the whole phase instead of B slice-and-reduce
            # pairs. float64 accumulation because this feeds a penalty compared
            # against a threshold, and a prefix sum reassociates the additions.
            _pen_bounds = torch.stack(
                [
                    origins[:, 0],
                    origins[:, 0] + (nzh - 1),
                    origins[:, 1],
                    origins[:, 1] + (nyh - 1),
                    origins[:, 2],
                    origins[:, 2] + (nxh - 1),
                ],
                dim=1,
            )
            patch_energies = _box_sums(energy_global, _pen_bounds).to(
                device=energy_global.device, dtype=global_energy_sum.dtype
            )
            external_pen = global_energy_sum - patch_energies

    # Axis weight scales
    _ax_scales = torch.tensor(
        [axis_weights[d] for d in active_dims], device=device, dtype=torch.float32
    )

    # Pre-stack global warp as 3-channel volume ONCE (avoids re-stacking
    # every optimizer iteration -- saves ~45 MB of memory copies per iter)
    global_warp_3ch = state.packed_warp()

    # Pre-build expansion matrix: (n_active, n_total) maps active params to
    # full param vector with axis weight scaling. Replaces a Python for-loop
    # + per-call torch.zeros allocation from the hot path.
    expand_mat = torch.zeros(n_active, n_total, device=device)
    idx = 0
    for dim_i in active_dims:
        offset = dim_i * n_basis
        scale = axis_weights[dim_i]
        expand_mat[idx : idx + n_basis, offset : offset + n_basis] = scale * torch.eye(
            n_basis, device=device
        )
        idx += n_basis

    # Pre-compute coordinate base offsets: (B, V), constant per phase
    base_i = ibots[:, None] + ii_flat[None, :]
    base_j = jbots[:, None] + jj_flat[None, :]
    base_k = kbots[:, None] + kk_flat[None, :]

    # Optionally compile stable building-block functions (cached by name, compiled once)
    _eval_warp = _maybe_compile(evaluate_patch_warp_batched, "eval_warp", device, config.compile)
    _compose = _maybe_compile(batched_compose_and_interpolate, "compose", device, config.compile)

    def patch_cost(warped_vals: Tensor) -> Tensor:
        """(B, V) unmasked warped source -> (B,) image cost (lower is better)."""
        if brain_blok is not None:
            return brain_blok.cost(warped_vals)
        warped_vals = warped_vals * mask_patches

        # Batched cost: (B,) (all conventions are higher == better here)
        if use_patch_metric:
            corr = batched_patch_cost(
                config.cost_method,
                base_patches,
                warped_vals,
                weight_patches,
                nzh,
                nyh,
                nxh,
                cc_radius=config.cc_radius,
                mind_radius=config.mind_radius,
            )
        elif score_pairs is not None:
            value = score_pairs(warped_vals)
            corr = -value if config.cost_method == "lpc" else value.abs()
        elif use_conv_lpa:
            corr = batched_lpa_cost(
                base_patches,
                warped_vals,
                weight_patches,
                nzh,
                nyh,
                nxh,
                sigma=config.lpa_sigma,
                kernel_type=config.lpa_kernel,
            )
        else:
            # batch_incor is built exactly when `not (use_blok or use_conv_lpa)`,
            # which is this branch's condition.
            assert batch_incor is not None
            corr = batch_incor.evaluate(base_patches, warped_vals, weight_patches)
        return -corr  # negate for minimization

    # Define the batched cost function (differentiable through autograd)
    def batched_cost(active_params: Tensor) -> Tensor:
        """(B, n_active) -> (B,) costs. Differentiable."""
        # Expand active params to full params with axis weights
        full_params = (
            active_params @ expand_mat
        )  # (B, n_active) @ (n_active, n_total) → (B, n_total)

        # Batched basis evaluation: (B, V) displacements
        hxd, hyd, hzd = _eval_warp(basis, full_params, half_widths, do_xyz)

        # Batched compose + interpolate (fused 4-ch: source + warp in one grid_sample)
        warped_vals, ah_xd, ah_yd, ah_zd = _compose(
            source,
            state.xd,
            state.yd,
            state.zd,
            hxd,
            hyd,
            hzd,
            ii_flat,
            jj_flat,
            kk_flat,
            ibots,
            jbots,
            kbots,
            nx,
            ny,
            nz,
            global_warp_3ch=global_warp_3ch,
            base_i=base_i,
            base_j=base_j,
            base_k=base_k,
        )

        cost = patch_cost(warped_vals)

        # Batched penalty (fully vectorized, no Python loop)
        if use_penalty and pen_fac > 0:
            ah_xd_3d = ah_xd.reshape(B, nzh, nyh, nxh)
            ah_yd_3d = ah_yd.reshape(B, nzh, nyh, nxh)
            ah_zd_3d = ah_zd.reshape(B, nzh, nyh, nxh)
            cost = cost + compute_penalty_batched(
                ah_xd_3d, ah_yd_3d, ah_zd_3d, pen_fac, external_pen
            )

        return cost

    schedule = resolve_gn_schedule(config.cost_method, config.optimizer)
    gn_local, gn_sign = schedule.gn_local, schedule.gn_sign
    use_gn, use_hybrid = schedule.use_gn, schedule.use_hybrid

    if use_gn:
        if state.source_grad_of is not source:
            gz, gy, gx = torch.gradient(source)
            state.source_grad_3ch = torch.stack([gx, gy, gz], dim=0).contiguous()
            state.source_grad_of = source
        source_grad_3ch = state.source_grad_3ch
        # The columns are the largest tensor here and their assembly is a chain of
        # elementwise passes over it; compiled, that chain becomes one kernel.
        gn_columns = _maybe_compile(_gn_weighted_columns, "gn_columns", device, config.compile)
        bt = basis.reshape(basis.shape[0], -1).t().contiguous()  # (V, n_basis)
        hw_active = torch.tensor(
            [half_widths[d] * axis_weights[d] for d in active_dims],
            device=device,
            dtype=torch.float32,
        ).view(-1, 1, 1)
        omega = (weight_patches * mask_patches).to(torch.float32)
        wsum = plinalg.stable_sum(omega, -1, keepdim=True).clamp_min(1e-12)
        gn_kernel = _make_kernel_1d(
            config.lpa_kernel, min(config.lpa_sigma, (min(nzh, nyh, nxh) - 1) / 2.0), device
        )
        if gn_local:
            # The base never moves, so its local statistics are computed once.
            from .cost import _batched_separable_smooth_3d

            def _sm(flat: Tensor) -> Tensor:
                return _batched_separable_smooth_3d(
                    flat.reshape(B, 1, nzh, nyh, nxh), gn_kernel
                ).reshape(B, -1)

            sw_b = _sm(omega).clamp_min(1e-10)
            bm = _sm(omega * base_patches) / sw_b
            bs = (_sm(omega * base_patches * base_patches) / sw_b - bm * bm).clamp_min(1e-10).sqrt()
        else:
            bm = plinalg.stable_sum(omega * base_patches, -1, keepdim=True) / wsum
            bs = (
                (
                    plinalg.stable_sum(omega * base_patches * base_patches, -1, keepdim=True) / wsum
                    - bm * bm
                )
                .clamp_min(1e-12)
                .sqrt()
            )
        # gn_sign is -1 for lpc, which turns the residual into base_hat + w_hat.
        base_hat = gn_sign * (base_patches - bm) / bs

        # Cache winning (warped, ax, ay, az) across GN cost evaluations so accepted steps
        # reuse their composed warp and warped source in gn_normal_eqs and final write-back
        # without re-running _eval_warp + _compose (~40-50% fewer compose passes).
        _last_compose: list[tuple[Tensor, Tensor, Tensor, Tensor] | None] = [None]
        _trial_compose: list[tuple[Tensor, Tensor, Tensor, Tensor] | None] = [None]
        _best_compose: list[tuple[Tensor, Tensor, Tensor, Tensor] | None] = [None]

        def _on_trial_take(take: Tensor | None) -> None:
            cur = _last_compose[0]
            if cur is None:
                return
            if take is None or _trial_compose[0] is None:
                _trial_compose[0] = cur
            else:
                m = take.unsqueeze(-1)
                prev = _trial_compose[0]
                _trial_compose[0] = (
                    torch.where(m, cur[0], prev[0]),
                    torch.where(m, cur[1], prev[1]),
                    torch.where(m, cur[2], prev[2]),
                    torch.where(m, cur[3], prev[3]),
                )

        def _on_accept(better: Tensor) -> None:
            tr = _trial_compose[0]
            if tr is None:
                return
            if _best_compose[0] is None or bool(better.all()):
                _best_compose[0] = tr
            elif device.type == "cpu":
                # The trial is ours to write on: put back the few patches that refused it.
                refused = (~better).nonzero()[:, 0]
                for new, old in zip(tr, _best_compose[0], strict=True):
                    new[refused] = old[refused]
                _best_compose[0] = tr
            else:
                m = better.unsqueeze(-1)
                for new, old in zip(tr, _best_compose[0], strict=True):
                    torch.where(m, new, old, out=new)
                _best_compose[0] = tr

        if config.gn_target not in ("patch", "cost"):
            raise ValueError(f"unknown gn_target {config.gn_target!r}")
        if config.gn_target == "cost" and use_penalty and pen_fac > 0:
            dbasis = basis_differences(basis, (nzh, nyh, nxh))

        def newton_eqs(active_params: Tensor) -> tuple[Tensor, Tensor]:
            """Normal equations of the reported cost (``gn_target="cost"``)."""
            with torch.no_grad():
                cached = _best_compose[0]
                if cached is not None:
                    w_, ax_, ay_, az_ = cached
                else:
                    hxd_, hyd_, hzd_ = _eval_warp(
                        basis, active_params @ expand_mat, half_widths, do_xyz
                    )
                    w_, ax_, ay_, az_ = _compose(
                        source, state.xd, state.yd, state.zd, hxd_, hyd_, hzd_,
                        ii_flat, jj_flat, kk_flat, ibots, jbots, kbots, nx, ny, nz,
                        global_warp_3ch=global_warp_3ch,
                        base_i=base_i, base_j=base_j, base_k=base_k,
                    )  # fmt: skip
                gall = linear_slope(source, ax_ + base_i, ay_ + base_j, az_ + base_k)
                if len(active_dims) < 3:
                    gall = gall[list(active_dims)]
                chunk = gn_normal_eqs_voxel_chunk(B, _V, n_active, device)
                # weights are zero outside the mask, so the source needs no masking here
                if brain_blok is not None:
                    row_w, res = brain_blok.newton_rows(w_)
                    one = torch.ones((1, 1), device=device).expand(B, _V)
                    hmat, grad = _gn_accumulate(
                        gall, hw_active, bt, one, row_w, res, None, chunk, gn_columns
                    )
                elif batch_incor is not None and batch_incor.fused(base_patches, w_, omega):
                    hmat, grad = batch_incor.newton_eqs(
                        base_patches, w_, omega, gall, hw_active, bt
                    )
                else:
                    assert batch_incor is not None
                    _, dcdw, w_eff, curv = batch_incor.evaluate_parts(base_patches, w_, omega)
                    root = curv.sqrt().unsqueeze(1)
                    res = torch.where(w_eff > 0, dcdw / (w_eff.clamp_min(1e-20) * root), 0.0)
                    hmat, grad = _gn_accumulate(
                        gall, hw_active, bt, (1.0 / root).expand_as(w_), w_eff, res, None,
                        chunk, gn_columns,
                    )  # fmt: skip
            if use_penalty and pen_fac > 0:
                shape = (B, nzh, nyh, nxh)
                # Without the curvature the first steps run far into the penalty and are
                # refused: at the finest levels five of eight went that way.
                pslope, pcurv = penalty_newton(
                    ax_.reshape(shape), ay_.reshape(shape), az_.reshape(shape),
                    pen_fac, external_pen, dbasis, hw_active.reshape(-1), active_dims,
                )  # fmt: skip
                grad = grad - pslope
                hmat = hmat + pcurv
            return hmat, grad

        def gn_normal_eqs(active_params: Tensor) -> tuple[Tensor, Tensor]:
            with torch.no_grad():
                cached = _best_compose[0]
                if cached is not None:
                    w_, ax_, ay_, az_ = cached
                    if _compose_cpu_applies(source, global_warp_3ch, base_i, ax_):
                        from .numba_kernels import sample_grad_3ch_cpu

                        gall = sample_grad_3ch_cpu(
                            source_grad_3ch, ax_, ay_, az_, base_i, base_j, base_k
                        )
                    else:
                        sx = (ax_ + base_i).clamp(-0.499, nx - 0.501)
                        sy = (ay_ + base_j).clamp(-0.499, ny - 0.501)
                        sz = (az_ + base_k).clamp(-0.499, nz - 0.501)
                        gall = batched_interp_3ch_packed(source_grad_3ch, sx, sy, sz).permute(
                            1, 0, 2
                        )
                    if len(active_dims) < 3:
                        gall = gall[list(active_dims)]
                    return _gn_dispatch(w_, gall)
                full = active_params @ expand_mat
                hxd_, hyd_, hzd_ = _eval_warp(basis, full, half_widths, do_xyz)
                if _compose_cpu_applies(source, global_warp_3ch, base_i, hxd_):
                    from .numba_kernels import compose_and_sample_cpu

                    # The gradient rides along in the same pass: same positions,
                    # same corner weights, bit-identical to the two-step route.
                    w_, _ax, _ay, _az, gall = compose_and_sample_cpu(
                        source,
                        global_warp_3ch,
                        hxd_,
                        hyd_,
                        hzd_,
                        base_i,
                        base_j,
                        base_k,
                        source_grad_3ch,
                    )
                    assert gall is not None
                    if len(active_dims) < 3:
                        gall = gall[list(active_dims)]
                    return _gn_dispatch(w_, gall)
                w_, ax_, ay_, az_ = _compose(
                    source,
                    state.xd,
                    state.yd,
                    state.zd,
                    hxd_,
                    hyd_,
                    hzd_,
                    ii_flat,
                    jj_flat,
                    kk_flat,
                    ibots,
                    jbots,
                    kbots,
                    nx,
                    ny,
                    nz,
                    global_warp_3ch=global_warp_3ch,
                    base_i=base_i,
                    base_j=base_j,
                    base_k=base_k,
                )
                # Sample the source gradient at the very positions the source was
                # sampled at -- recomputed rather than returned, because it is two
                # adds and a clamp against another grid_sample.
                sx = (ax_ + base_i).clamp(-0.499, nx - 0.501)
                sy = (ay_ + base_j).clamp(-0.499, ny - 0.501)
                sz = (az_ + base_k).clamp(-0.499, nz - 0.501)
                # (B, 3, V) viewed as (3, B, V): the channels arrive packed, and
                # both the fused kernel and the chunked fallback read g by stride,
                # so restacking them would copy three volume-equivalents per
                # iteration for a layout neither one needs.
                gall = batched_interp_3ch_packed(source_grad_3ch, sx, sy, sz).permute(1, 0, 2)
                if len(active_dims) < 3:
                    gall = gall[list(active_dims)]
                # w and g are deliberately *not* masked here. omega is
                # weight * mask, and every term the normal equations build from
                # these two passes through omega or its square root, so a
                # masked voxel contributes zero either way -- while masking
                # first costs four full-size elementwise passes per iteration,
                # on the largest tensors in the level.
                return _gn_dispatch(w_, gall)

        def _gn_dispatch(w_: Tensor, gall: Tensor) -> tuple[Tensor, Tensor]:
            if gn_local:
                return _gn_normal_eqs_local(
                    w_,
                    gall,
                    hw_active,
                    bt,
                    omega,
                    base_hat,
                    gn_kernel,
                    (nzh, nyh, nxh),
                    gn_columns,
                    smoothed_weight=sw_b,
                )
            return _gn_normal_eqs_3d(w_, gall, hw_active, bt, omega, wsum, base_hat, gn_columns)

        def gn_cost(active_params: Tensor) -> Tensor:
            with torch.no_grad():
                full_params = active_params @ expand_mat
                hxd, hyd, hzd = _eval_warp(basis, full_params, half_widths, do_xyz)
                warped_vals, ah_xd, ah_yd, ah_zd = _compose(
                    source,
                    state.xd,
                    state.yd,
                    state.zd,
                    hxd,
                    hyd,
                    hzd,
                    ii_flat,
                    jj_flat,
                    kk_flat,
                    ibots,
                    jbots,
                    kbots,
                    nx,
                    ny,
                    nz,
                    global_warp_3ch=global_warp_3ch,
                    base_i=base_i,
                    base_j=base_j,
                    base_k=base_k,
                )
                _last_compose[0] = (warped_vals, ah_xd, ah_yd, ah_zd)
                cost = patch_cost(warped_vals)
                if use_penalty and pen_fac > 0:
                    cost = cost + compute_penalty_batched(
                        ah_xd.reshape(B, nzh, nyh, nxh),
                        ah_yd.reshape(B, nzh, nyh, nxh),
                        ah_zd.reshape(B, nzh, nyh, nxh),
                        pen_fac,
                        external_pen,
                    )
                return cost

        def polish_value_and_grad(active_params: Tensor) -> tuple[Tensor, Tensor]:
            """Cost and its gradient for the hybrid polish, without autograd through
            the warp: the fused compose, sampler and penalty kernels all stay on.

            ``d cost / d params = J' (d cost / d w) + d penalty / d params``, where J is
            the Gauss-Newton Jacobian (source gradient at the sampled positions times
            the basis, scaled by the half-widths). Like GN's J it treats the composed
            displacement as moving one-for-one with the patch displacement, i.e. it
            drops the global warp's own Jacobian. Only the per-voxel cost, a few
            elementwise passes over (B, V), is differentiated by autograd.
            """
            with torch.no_grad():
                full = active_params @ expand_mat
                hxd_, hyd_, hzd_ = _eval_warp(basis, full, half_widths, do_xyz)
                if _compose_cpu_applies(source, global_warp_3ch, base_i, hxd_):
                    from .numba_kernels import compose_and_sample_cpu

                    w_, ax_, ay_, az_, gall = compose_and_sample_cpu(
                        source, global_warp_3ch, hxd_, hyd_, hzd_,
                        base_i, base_j, base_k, source_grad_3ch,
                    )  # fmt: skip
                    assert gall is not None
                else:
                    w_, ax_, ay_, az_ = _compose(
                        source, state.xd, state.yd, state.zd, hxd_, hyd_, hzd_,
                        ii_flat, jj_flat, kk_flat, ibots, jbots, kbots, nx, ny, nz,
                        global_warp_3ch=global_warp_3ch,
                        base_i=base_i, base_j=base_j, base_k=base_k,
                    )  # fmt: skip
                    sx = (ax_ + base_i).clamp(-0.499, nx - 0.501)
                    sy = (ay_ + base_j).clamp(-0.499, ny - 0.501)
                    sz = (az_ + base_k).clamp(-0.499, nz - 0.501)
                    gall = batched_interp_3ch_packed(source_grad_3ch, sx, sy, sz).permute(1, 0, 2)
            if batch_incor is not None:
                corr, dcdw = batch_incor.evaluate_with_grad(
                    base_patches, w_ * mask_patches, weight_patches
                )
                img, dcdw = -corr, -dcdw * mask_patches
            else:
                with torch.enable_grad():
                    w_leaf = w_.detach().requires_grad_(True)
                    img = patch_cost(w_leaf)
                    (dcdw,) = torch.autograd.grad(img.sum(), w_leaf)
            with torch.no_grad():
                cost = img.detach()
                G = gall[list(active_dims)] * dcdw.unsqueeze(0)  # (nd, B, V)
                if use_penalty and pen_fac > 0:
                    pen, pgrad = penalty_value_and_grad(
                        ax_.reshape(B, nzh, nyh, nxh),
                        ay_.reshape(B, nzh, nyh, nxh),
                        az_.reshape(B, nzh, nyh, nxh),
                        pen_fac,
                        external_pen,
                    )
                    cost = cost + pen
                    G = G + pgrad.reshape(3, B, -1)[list(active_dims)]
                grad = (torch.matmul(G, bt) * hw_active).permute(1, 0, 2).reshape(B, n_active)
            return cost, grad

        # Effort in proportion to what an iteration costs here. A phase of 16
        # patches gets the coarse ceiling outright; one of 67000 gets the base.
        _taper = (config.gn_coarse_patches / max(B, 1)) ** 0.5
        gn_budget = min(
            config.gn_iters_coarse,
            max(config.gn_iters, int(round(config.gn_iters * _taper))),
        )
        if gn_max_iter is not None:
            gn_budget = gn_max_iter
        newton = config.gn_target == "cost" and (batch_incor is not None or brain_blok is not None)
        best_params, _best_costs, opt_stats = optimize_warp_params_gauss_newton(
            newton_eqs if newton else gn_normal_eqs,
            gn_cost,
            B,
            n_active,
            param_max,
            device,
            max_iter=gn_budget,
            stop_rule=config.gn_stop_rule,
            ball_radius=ball_radius,
            step_fracs=(1.0, 0.5, 0.25) if config.gn_step_search else (1.0,),
            **(NEWTON_STEPS if newton else {}),
            on_trial_take=_on_trial_take,
            on_accept=_on_accept,
        )
        _final_cached = _best_compose[0]
        _last_compose[0] = None
        _trial_compose[0] = None
        _best_compose[0] = None
        if use_hybrid and polish and (config.optimizer == "hybrid" or not newton):
            _final_cached = None
            best_params, _best_costs, polish_stats = optimize_warp_params_batched(
                batched_cost,
                B,
                n_active,
                param_max,
                device,
                max_iter=config.hybrid_polish_iters,
                lr=config.batch_optimizer_lr,
                tolerance=config.batch_optimizer_tol,
                patience=config.batch_optimizer_patience,
                init=best_params,
                value_and_grad_fn=polish_value_and_grad
                if config.polish_grad == "analytic"
                else None,
                ball_radius=ball_radius,
            )
            opt_stats = BatchOptStats(
                steps_run=opt_stats.steps_run + polish_stats.steps_run,
                n_patches=B,
                hit_budget=polish_stats.hit_budget,
            )
    else:
        _final_cached = None
        best_params, _best_costs, opt_stats = optimize_warp_params_batched(
            batched_cost,
            B,
            n_active,
            param_max,
            device,
            max_iter=config.batch_optimizer_iters if max_iter is None else max_iter,
            lr=config.batch_optimizer_lr,
            tolerance=config.batch_optimizer_tol,
            patience=config.batch_optimizer_patience,
            ball_radius=ball_radius,
        )
    # Accumulate per-level optimizer-budget telemetry (batched path only).
    state.opt_steps_weighted += opt_stats.steps_run * opt_stats.n_patches
    state.opt_patches_counted += opt_stats.n_patches
    state.opt_hit_budget += opt_stats.hit_budget

    # Apply optimized parameters - update global warp AND warped_source in one pass
    with torch.no_grad():
        if _final_cached is not None:
            warped_vals, ah_xd, ah_yd, ah_zd = _final_cached
            _final_cached = None
        else:
            full_params = best_params @ expand_mat  # reuse pre-built expansion matrix

            hxd, hyd, hzd = _eval_warp(basis, full_params, half_widths, do_xyz)
            warped_vals, ah_xd, ah_yd, ah_zd = _compose(
                source,
                state.xd,
                state.yd,
                state.zd,
                hxd,
                hyd,
                hzd,
                ii_flat,
                jj_flat,
                kk_flat,
                ibots,
                jbots,
                kbots,
                nx,
                ny,
                nz,
                global_warp_3ch=global_warp_3ch,
                base_i=base_i,
                base_j=base_j,
                base_k=base_k,
            )

        # Write back warp AND warped_source. Patches in a phase overlap by a voxel at
        # their seams, so the winner at a shared voxel has to be the last patch in
        # lattice order, matching AFNI -- a raw scatter would leave it unspecified
        # and drift run to run. _dedup_last_wins picks exactly that winner, which is
        # what makes the vectorised form equivalent to the serial loop it replaces
        # rather than merely faster.
        if device.type == "cpu":
            from .numba_kernels import scatter_last_wins_cpu

            scatter_last_wins_cpu(
                (state.xd, state.yd, state.zd, state.warped_source),
                _gather_idx,
                (ah_xd, ah_yd, ah_zd, warped_vals),
            )
        else:
            _w_dst, _w_src = _dedup_last_wins(_gather_idx.reshape(-1))
            for field, vals in (
                (state.xd, ah_xd),
                (state.yd, ah_yd),
                (state.zd, ah_zd),
                (state.warped_source, warped_vals),
            ):
                field.reshape(-1)[_w_dst] = vals.reshape(-1)[_w_src]

        if use_penalty and state.carried_energy is not None:
            shape = (B, nzh, nyh, nxh)
            energy = hexahedron_penalty_energy(
                ah_xd.reshape(shape), ah_yd.reshape(shape), ah_zd.reshape(shape)
            )
            dst, src = _dedup_last_wins(_gather_idx.reshape(-1))
            state.carried_energy.view(-1)[dst] = energy.reshape(-1)[src]

    state.patches_done += B

    if config.verb >= 2:
        # Route through tqdm.write so it doesn't stomp on the level progress bar.
        msg = f"  phase: B={B} cost={state.cost:.5f}"
        if _tqdm is not None:
            _tqdm.write(msg)
        else:
            print(msg)


# ---------------------------------------------------------------------------
# Source-batched (many-to-one) qwarp: N sources sharing one reference
# ---------------------------------------------------------------------------
#
# The single-volume path above batches over the PATCHES of one volume. When the
# volumes are small, one volume's patch count doesn't fill the GPU (measured:
# ~21% util, 2 GB on 100 small EPI volumes). Since all N volumes register to the
# SAME base, they share the patch lattice, weight, mask and blok assignment; only
# the source and the per-volume warp differ. So we can stack N volumes into one
# batch of size N*P and optimize them together, N× the arithmetic per launch.
#
# Correctness contract: qwarp_batch reproduces N independent qwarp() calls to
# sub-voxel. The only thing that couples the batch is gradient clipping, which is
# made per-volume-group in the optimizer (clip_group_size=P); everything else
# (Adam, per-patch convergence, penalty, reject-worse-levels) is
# per-volume, with a per-volume active mask so a volume that would stop early in
# the single path stops here too.


@dataclass
class MultiWarpState:
    """Per-volume warp state for the source-batched path.

    Holds N stacked displacement fields and warped sources on the padded grid.
    Mirrors WarpState but with a leading volume axis; per-volume scalars are
    tensors/lists of length N.
    """

    xd_all: Tensor  # (N, nz, ny, nx)
    yd_all: Tensor
    zd_all: Tensor
    warped_all: Tensor  # (N, nz, ny, nx)

    nx: int = 0
    ny: int = 0
    nz: int = 0

    # Per-level optimizer-budget telemetry (summed across volumes).
    opt_steps_weighted: int = 0
    opt_patches_counted: int = 0
    opt_hit_budget: int = 0
    patches_done: int = 0
    patches_skipped: int = 0


def _improve_warp_batched_multi(
    base: Tensor,
    sources_all: Tensor,
    weight: Tensor,
    mask: Tensor,
    mstate: MultiWarpState,
    config: QwarpConfig,
    device: torch.device,
    active_idx: Tensor,
    patches: list[PatchSpec],
    basis: Tensor,
    half_widths: tuple[float, float, float],
    param_max: float,
    ii_flat: Tensor,
    jj_flat: Tensor,
    kk_flat: Tensor,
    nxh: int,
    nyh: int,
    nzh: int,
    do_xyz: tuple[bool, bool, bool] = (True, True, True),
    axis_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    use_penalty: bool = False,
    pen_fac: float = 0.033333,
    base_clip: tuple[float, float] | None = None,
    source_clip: tuple[float, float] | None = None,
    max_iter: int | None = None,
    blok_index_vol: Tensor | None = None,
    nblok: int = 0,
) -> None:
    """Optimize one checkerboard phase across ALL active volumes at once.

    Batch layout is row-major (volume, patch): rows [v0p0..v0pP, v1p0..v1pP, ...].
    Base/weight/mask/blok are shared (one reference), so they are built once for
    the P patches and tiled over the N active volumes. The source and warp state
    are per-volume via the ``_multi`` compose primitive.
    """
    P = len(patches)
    if P == 0:
        return
    Na = int(active_idx.numel())
    if Na == 0:
        return

    nx, ny, nz = mstate.nx, mstate.ny, mstate.nz
    n_basis = basis.shape[0]

    active_dims = [d for d in range(3) if do_xyz[d]]
    n_active = len(active_dims) * n_basis
    n_total = 3 * n_basis
    if n_active == 0:
        return

    B = Na * P  # flat optimizer batch

    # Shared patch geometry (one reference grid for all volumes). All patches are
    # the same size on a regular lattice, so build a single (P, V) flat gather
    # index and pull base/weight/mask/blok in ONE op each -- the per-patch Python
    # stack() loops were launching hundreds of tiny kernels per phase (P up to a
    # few hundred at fine levels) and starving the GPU (launch-bound, not
    # compute-bound). Same trick vectorizes the penalty and write-back below.
    ibots = torch.tensor([p.ibot for p in patches], device=device, dtype=torch.float32)
    jbots = torch.tensor([p.jbot for p in patches], device=device, dtype=torch.float32)
    kbots = torch.tensor([p.kbot for p in patches], device=device, dtype=torch.float32)
    base_i = ibots[:, None] + ii_flat[None, :]  # (P, V)
    base_j = jbots[:, None] + jj_flat[None, :]
    base_k = kbots[:, None] + kk_flat[None, :]

    # Flat row-major index of every patch voxel into a (nz,ny,nx) volume. Matches
    # the reshape(-1) order of base[kslice, jslice, islice] (k slowest, i fastest).
    flat_idx = (base_k.long() * ny + base_j.long()) * nx + base_i.long()  # (P, V)
    flat_all = flat_idx.reshape(-1)  # (P*V,)

    base_patches = base.reshape(-1)[flat_idx]  # (P, V)
    weight_patches = weight.reshape(-1)[flat_idx]
    mask_patches = mask.reshape(-1)[flat_idx].float()
    base_rep = base_patches.repeat(Na, 1)  # (B, V)
    weight_rep = weight_patches.repeat(Na, 1)  # (B, V)

    # Only the *local* costs (within-patch) are shareable across volumes here:
    # lpc/lpa are scored over the shared blok lattice, lpa_alt is a separable
    # convolution over the patch. INCOR (pearson/pearclp) carries per-volume
    # "outside-patch" fixed statistics, so it can't be tiled -- qwarp_batch
    # guards against those methods before reaching this point.
    use_blok = config.cost_method in ("lpc", "lpa")
    score_pairs = None
    if use_blok:
        assert blok_index_vol is not None
        # (B, V); blok assignment identical per volume, so gather once and tile.
        blok_idx_patches = blok_index_vol.reshape(-1)[flat_idx].repeat(Na, 1)
        blok_prep = prepare_blok_pairs(blok_idx_patches, nblok)
        del blok_idx_patches
        score_pairs = prepare_local_pearson_pairs(base_rep, weight_rep, blok_prep, config.lpc_ppow)

    # Per-volume source + warp for the active subset.
    src = sources_all[active_idx]  # (Na, nz, ny, nx)
    xd_a = mstate.xd_all[active_idx]
    yd_a = mstate.yd_all[active_idx]
    zd_a = mstate.zd_all[active_idx]
    global_warp_3ch = torch.stack([xd_a, yd_a, zd_a], dim=1)  # (Na, 3, nz, ny, nx)

    # External penalty (energy of the rest of each volume's warp), per (vol, patch).
    # Per-volume total energy needs the full-volume jacobian (loop over the few
    # active volumes); the per-patch energy is one gather+sum, not a P loop.
    external_pen = torch.zeros(B, device=device)
    if use_penalty:
        with torch.no_grad():
            for a in range(Na):
                v = int(active_idx[a])
                energy = hexahedron_penalty_energy(
                    mstate.xd_all[v], mstate.yd_all[v], mstate.zd_all[v]
                ).reshape(-1)
                patch_e = plinalg.stable_sum(energy[flat_idx], dim=-1)  # (P,)
                external_pen[a * P : (a + 1) * P] = plinalg.stable_sum(energy) - patch_e

    # Active-param -> full-param expansion with axis weights (shared).
    expand_mat = torch.zeros(n_active, n_total, device=device)
    idx = 0
    for dim_i in active_dims:
        offset = dim_i * n_basis
        scale = axis_weights[dim_i]
        expand_mat[idx : idx + n_basis, offset : offset + n_basis] = scale * torch.eye(
            n_basis, device=device
        )
        idx += n_basis

    def batched_cost(active_params: Tensor) -> Tensor:
        """(B, n_active) -> (B,) costs, row-major (volume, patch). Differentiable."""
        full_params = active_params @ expand_mat  # (B, n_total)
        hxd, hyd, hzd = evaluate_patch_warp_batched(basis, full_params, half_widths, do_xyz)
        # (B, V) -> (Na, P, V) for the source-batched compose
        hxd = hxd.reshape(Na, P, -1)
        hyd = hyd.reshape(Na, P, -1)
        hzd = hzd.reshape(Na, P, -1)
        warped_vals, ah_xd, ah_yd, ah_zd = batched_compose_and_interpolate_multi(
            src,
            global_warp_3ch,
            hxd,
            hyd,
            hzd,
            base_i,
            base_j,
            base_k,
            nx,
            ny,
            nz,
        )
        warped_vals = warped_vals * mask_patches[None]  # (Na, P, V)
        warped_flat = warped_vals.reshape(B, -1)

        if score_pairs is not None:
            value = score_pairs(warped_flat)
            corr = -value if config.cost_method == "lpc" else value.abs()
        else:  # use_conv_lpa
            corr = batched_lpa_cost(
                base_rep,
                warped_flat,
                weight_rep,
                nzh,
                nyh,
                nxh,
                sigma=config.lpa_sigma,
                kernel_type=config.lpa_kernel,
            )
        cost = -corr

        if use_penalty and pen_fac > 0:
            ah_x3d = ah_xd.reshape(B, nzh, nyh, nxh)
            ah_y3d = ah_yd.reshape(B, nzh, nyh, nxh)
            ah_z3d = ah_zd.reshape(B, nzh, nyh, nxh)
            cost = cost + compute_penalty_batched(ah_x3d, ah_y3d, ah_z3d, pen_fac, external_pen)
        return cost

    best_params, _best_costs, opt_stats = optimize_warp_params_batched(
        batched_cost,
        B,
        n_active,
        param_max,
        device,
        max_iter=config.batch_optimizer_iters if max_iter is None else max_iter,
        lr=config.batch_optimizer_lr,
        tolerance=config.batch_optimizer_tol,
        patience=config.batch_optimizer_patience,
        clip_group_size=P,  # each volume clips exactly as its own single-volume run
    )
    mstate.opt_steps_weighted += opt_stats.steps_run * opt_stats.n_patches
    mstate.opt_patches_counted += opt_stats.n_patches
    mstate.opt_hit_budget += opt_stats.hit_budget

    with torch.no_grad():
        full_params = best_params @ expand_mat
        hxd, hyd, hzd = evaluate_patch_warp_batched(basis, full_params, half_widths, do_xyz)
        hxd = hxd.reshape(Na, P, -1)
        hyd = hyd.reshape(Na, P, -1)
        hzd = hzd.reshape(Na, P, -1)
        warped_vals, ah_xd, ah_yd, ah_zd = batched_compose_and_interpolate_multi(
            src,
            global_warp_3ch,
            hxd,
            hyd,
            hzd,
            base_i,
            base_j,
            base_k,
            nx,
            ny,
            nz,
        )
        # Scatter all patches of all active volumes in one indexed assignment per
        # field. (Replaces an Na*P Python loop that fired a tiny kernel per patch.)
        # Patches within a phase are NOT disjoint -- the lattice steps (width-1)//2, so
        # same-parity patches share a voxel at their seams -- and `index_put_` with
        # duplicate targets leaves the winner unspecified. Deduplicate to "last patch in
        # lattice order wins", which is what the solo path's serial patch loop does, so
        # this is both deterministic and the behaviour qwarp_batch is matched against.
        w_dst, w_src = _dedup_last_wins(flat_all)
        rows = active_idx.unsqueeze(1)  # (Na, 1)
        cols = w_dst.unsqueeze(0)  # (1, U)
        mstate.xd_all.view(mstate.xd_all.shape[0], -1)[rows, cols] = ah_xd.reshape(Na, -1)[:, w_src]
        mstate.yd_all.view(mstate.yd_all.shape[0], -1)[rows, cols] = ah_yd.reshape(Na, -1)[:, w_src]
        mstate.zd_all.view(mstate.zd_all.shape[0], -1)[rows, cols] = ah_zd.reshape(Na, -1)[:, w_src]
        mstate.warped_all.view(mstate.warped_all.shape[0], -1)[rows, cols] = warped_vals.reshape(
            Na, -1
        )[:, w_src]

    mstate.patches_done += B


def _warpomatic_multi(
    base: Tensor,
    sources_all: Tensor,
    weight: Tensor,
    mask: Tensor,
    mstate: MultiWarpState,
    config: QwarpConfig,
    device: torch.device,
) -> None:
    """Source-batched multi-level loop; N volumes share one reference.

    Structurally identical to :func:`_warpomatic` but every per-volume decision
    (cost readout, penalty, reject-worse-levels, early stop) is
    made per volume via an ``active`` mask, so each volume follows the same level
    schedule it would under a solo :func:`qwarp` call.
    """
    N = mstate.xd_all.shape[0]
    nx, ny, nz = mstate.nx, mstate.ny, mstate.nz
    t0 = time.time()
    base_original, sources_original = base, sources_all
    do_x = not (config.warp_flags & 1)
    do_y = not (config.warp_flags & 2)
    do_z = not (config.warp_flags & 4)
    do_xyz = (do_x, do_y, do_z)
    axis_w = config.axis_weights

    imin, imax, jmin, jmax, kmin, kmax = _autobox(weight)

    blok_index_vol = None
    nblok = 0
    if config.cost_method in ("lpc", "lpa"):
        bs = assign_bloks((nz, ny, nx), (1.0, 1.0, 1.0), "tohd", config.blok_rad, mask=(mask > 0))
        blok_index_vol = bs.index.reshape(nz, ny, nx)
        nblok = bs.nblok

    # --- Level 0 bounds (also used to size level 1+) ---
    xwid = (imax - imin) // 8
    ywid = (jmax - jmin) // 8
    zwid = (kmax - kmin) // 8
    ibbb = max(1, imin - xwid)
    jbbb = max(1, jmin - ywid)
    kbbb = max(1, kmin - zwid)
    ittt = min(nx - 2, imax + xwid)
    jttt = min(ny - 2, jmax + ywid)
    kttt = min(nz - 2, kmax + zwid)
    if nz == 1:
        kbbb = kttt = 0

    level0_shape = (kttt - kbbb + 1, jttt - jbbb + 1, ittt - ibbb + 1)
    base_fixed = _blur_for_patch(base_original, config.blur_base, 0.0, level0_shape)
    sources_fixed = torch.stack(
        [
            _blur_for_patch(sources_original[v], config.blur_source, 0.0, level0_shape)
            for v in range(N)
        ]
    )
    base = (
        _blur_for_patch(base_original, config.blur_base, config.pblur_base, level0_shape)
        if config.pblur_base > 0.0
        else base_fixed
    )
    sources_all = (
        torch.stack(
            [
                _blur_for_patch(
                    sources_original[v], config.blur_source, config.pblur_source, level0_shape
                )
                for v in range(N)
            ]
        )
        if config.pblur_source > 0.0
        else sources_fixed
    )
    with torch.no_grad():
        for v in range(N):
            mstate.warped_all[v] = warp_image(
                sources_all[v],
                mstate.xd_all[v],
                mstate.yd_all[v],
                mstate.zd_all[v],
                mode=config.interp,
            )
    base_clip = _auto_clip(base.reshape(-1), weight.reshape(-1))
    source_clips = [_auto_clip(sources_all[v].reshape(-1), weight.reshape(-1)) for v in range(N)]

    # Per-volume global cost (negated correlation).
    def _vol_cost(v: int) -> float:
        with torch.no_grad():
            return _global_correlation(
                base, mstate.warped_all[v], weight, base_clip, source_clips[v]
            )

    costs = [_vol_cost(v) for v in range(N)]
    active = torch.ones(N, dtype=torch.bool, device=device)

    # --- Level 0: global warp (single patch), all volumes ---
    if config.start_level == 0:
        lev0_patch = PatchSpec(
            ibot=ibbb,
            itop=ittt,
            jbot=jbbb,
            jtop=jttt,
            kbot=kbbb,
            ktop=kttt,
            gi=0,
            gj=0,
            gk=0,
        )
        nxh0, nyh0, nzh0 = ittt - ibbb + 1, jttt - jbbb + 1, kttt - kbbb + 1
        kk0, jj0, ii0 = torch.meshgrid(
            torch.arange(nzh0, dtype=torch.float32, device=device),
            torch.arange(nyh0, dtype=torch.float32, device=device),
            torch.arange(nxh0, dtype=torch.float32, device=device),
            indexing="ij",
        )
        ii0f, jj0f, kk0f = ii0.reshape(-1), jj0.reshape(-1), kk0.reshape(-1)
        all_idx = torch.arange(N, device=device)

        lev0_iter = ["cubic_lite", "cubic", "quintic_lite"]
        if config.verb >= 1 and _tqdm is not None:
            lev0_iter = _tqdm(
                lev0_iter,
                desc=f"batch[{N}] lev=0",
                leave=True,
                bar_format="{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}",
            )
        for basis_type in lev0_iter:
            basis0, hw0, pmax0 = _get_basis_config(
                basis_type, nxh0, nyh0, nzh0, device, hfactor=1.0
            )
            _improve_warp_batched_multi(
                base,
                sources_all,
                weight,
                mask,
                mstate,
                config,
                device,
                all_idx,
                [lev0_patch],
                basis0,
                hw0,
                pmax0,
                ii0f,
                jj0f,
                kk0f,
                nxh0,
                nyh0,
                nzh0,
                do_xyz=do_xyz,
                axis_weights=axis_w,
                use_penalty=False,
                pen_fac=0.0,
                base_clip=base_clip,
                source_clip=None,
                max_iter=config.batch_optimizer_iters_lev0,
                blok_index_vol=blok_index_vol,
                nblok=nblok,
            )
        costs = [_vol_cost(v) for v in range(N)]
        if config.verb >= 1 and _tqdm is not None and isinstance(lev0_iter, _tqdm):
            lev0_iter.set_postfix_str(f"cost~{sum(costs) / N:.5f} {time.time() - t0:.1f}s")
            lev0_iter.close()

    # --- Levels 1..N ---
    xwid0, ywid0, zwid0 = ittt - ibbb + 1, jttt - jbbb + 1, kttt - kbbb + 1
    max_patch_lev0 = max(xwid0, ywid0, zwid0)
    ngmin = max(config.minpatch, 5)
    if ngmin % 2 == 0:
        ngmin -= 1

    levdone = False
    lev_start = max(1, config.start_level)
    for lev in range(lev_start, config.max_level + 1):
        if levdone or not bool(active.any()):
            break

        flev = config.shrink**lev
        xwid = int(xwid0 * flev)
        ywid = int(ywid0 * flev)
        zwid = int(zwid0 * flev)
        if xwid % 2 == 0:
            xwid += 1
        if ywid % 2 == 0:
            ywid += 1
        if zwid % 2 == 0:
            zwid += 1

        dox = xwid >= ngmin and do_x
        doy = ywid >= ngmin and do_y
        doz = zwid >= ngmin and do_z
        if not (dox or doy or doz):
            break

        if xwid < ngmin:
            xwid = min(nx, ngmin)
        if ywid < ngmin:
            ywid = min(ny, ngmin)
        if zwid < ngmin:
            zwid = min(nz, ngmin)

        ftest = max(xwid, ywid, zwid) / ngmin
        if ftest <= 1.0 / config.shrink + 0.0001:
            xwid = min(xwid, ngmin)
            ywid = min(ywid, ngmin)
            zwid = min(zwid, ngmin)
            levdone = True

        xdel = max(1, (xwid - 1) // 2)
        ydel = max(1, (ywid - 1) // 2)
        zdel = max(1, (zwid - 1) // 2)
        ibbb = max(1, imin - xdel // 4 - 1)
        jbbb = max(1, jmin - ydel // 4 - 1)
        kbbb = max(1, kmin - zdel // 4 - 1)
        ittt = min(nx - 2, imax + xdel // 4 + 1)
        jttt = min(ny - 2, jmax + ydel // 4 + 1)
        kttt = min(nz - 2, kmax + zdel // 4 + 1)
        if nz == 1:
            kbbb = kttt = 0

        patch_shape = (zwid, ywid, xwid)
        base = (
            _blur_for_patch(base_original, config.blur_base, config.pblur_base, patch_shape)
            if config.pblur_base > 0.0
            else base_fixed
        )
        sources_all = (
            torch.stack(
                [
                    _blur_for_patch(
                        sources_original[v],
                        config.blur_source,
                        config.pblur_source,
                        patch_shape,
                    )
                    for v in range(N)
                ]
            )
            if config.pblur_source > 0.0
            else sources_fixed
        )
        active_now = torch.nonzero(active, as_tuple=False).flatten()
        with torch.no_grad():
            for v in active_now.tolist():
                mstate.warped_all[v] = warp_image(
                    sources_all[v],
                    mstate.xd_all[v],
                    mstate.yd_all[v],
                    mstate.zd_all[v],
                    mode=config.interp,
                )
        base_clip = _auto_clip(base.reshape(-1), weight.reshape(-1))
        source_clips = [
            _auto_clip(sources_all[v].reshape(-1), weight.reshape(-1)) for v in range(N)
        ]
        for v in active_now.tolist():
            costs[v] = _vol_cost(v)

        pen_lev = lev**0.333
        pen_fff = config.penalty_factor * min(3.21, pen_lev)
        use_pen = pen_fff > 0 and lev >= config.penalty_first_level
        if lev == config.penalty_first_level:
            pen_fff *= 0.5

        basis_type = "cubic_lite" if config.use_lite else "cubic"
        if levdone and config.use_quintic:
            basis_type = "quintic_lite" if config.use_lite else "quintic"

        nlevr = 1
        if config.workhard is not None:
            wh1, wh2 = config.workhard
            if wh2 < 0:
                wh2 = config.max_level
            if wh1 <= lev <= wh2:
                nlevr = 2

        all_patches = _generate_patch_grid(
            ibbb,
            ittt,
            jbbb,
            jttt,
            kbbb,
            kttt,
            xwid,
            ywid,
            zwid,
            xdel,
            ydel,
            zdel,
        )
        valid_patches = _filter_patches(all_patches, weight, mask, nx, ny, nz)
        phases = _checkerboard_phases(valid_patches)

        nxh, nyh, nzh = xwid, ywid, zwid
        max_patch = max(nxh, nyh, nzh)
        hfactor = _compute_hfactor(max_patch, max_patch_lev0, config.hfactor_q)
        basis, half_widths, param_max = _get_basis_config(
            basis_type,
            nxh,
            nyh,
            nzh,
            device,
            hfactor=hfactor,
        )
        kk_p, jj_p, ii_p = torch.meshgrid(
            torch.arange(nzh, dtype=torch.float32, device=device),
            torch.arange(nyh, dtype=torch.float32, device=device),
            torch.arange(nxh, dtype=torch.float32, device=device),
            indexing="ij",
        )
        ii_flat, jj_flat, kk_flat = ii_p.reshape(-1), jj_p.reshape(-1), kk_p.reshape(-1)

        active_idx = torch.nonzero(active, as_tuple=False).flatten()
        # Snapshot for per-volume reject-worse-levels rollback.
        cost_at_start = list(costs)
        saved = None
        if config.reject_worse_levels:
            saved = (
                mstate.xd_all[active_idx].clone(),
                mstate.yd_all[active_idx].clone(),
                mstate.zd_all[active_idx].clone(),
            )

        n_valid = sum(len(ph) for ph in phases)
        lev_pbar = None
        if config.verb >= 1 and _tqdm is not None:
            lev_pbar = _tqdm(
                total=n_valid * nlevr * int(active_idx.numel()),
                desc=f"batch[{int(active_idx.numel())}] lev={lev} {xwid}x{ywid}x{zwid}",
                bar_format="{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}",
                leave=True,
            )

        for _pass in range(nlevr):
            phase_order = list(range(8))
            if (lev + _pass) % 2 == 1:
                phase_order = phase_order[::-1]
            for phase_idx in phase_order:
                phase_patches = phases[phase_idx]
                if not phase_patches:
                    continue
                good = [
                    p
                    for p in phase_patches
                    if (
                        p.itop - p.ibot + 1 == nxh
                        and p.jtop - p.jbot + 1 == nyh
                        and p.ktop - p.kbot + 1 == nzh
                    )
                ]
                if good:
                    _improve_warp_batched_multi(
                        base,
                        sources_all,
                        weight,
                        mask,
                        mstate,
                        config,
                        device,
                        active_idx,
                        good,
                        basis,
                        half_widths,
                        param_max,
                        ii_flat,
                        jj_flat,
                        kk_flat,
                        nxh,
                        nyh,
                        nzh,
                        do_xyz=do_xyz,
                        axis_weights=axis_w,
                        use_penalty=use_pen,
                        pen_fac=pen_fff,
                        base_clip=base_clip,
                        source_clip=None,
                        blok_index_vol=blok_index_vol,
                        nblok=nblok,
                    )
                # Odd boundary patches (different size) don't batch cleanly across
                # volumes; fall back to per-volume serial for just those.
                odd = [p for p in phase_patches if p not in good]
                for v in active_idx.tolist():
                    svd = _single_state_view(mstate, v)
                    for p in odd:
                        _improve_warp_serial(
                            base,
                            sources_all[v],
                            weight,
                            mask,
                            svd,
                            config,
                            device,
                            p.ibot,
                            p.itop,
                            p.jbot,
                            p.jtop,
                            p.kbot,
                            p.ktop,
                            basis_type=basis_type,
                            do_xyz=do_xyz,
                            axis_weights=axis_w,
                            use_penalty=use_pen,
                            pen_fac=pen_fff,
                            base_clip=base_clip,
                            source_clip=source_clips[v],
                            blok_index_vol=blok_index_vol,
                            nblok=nblok,
                        )
                if lev_pbar is not None:
                    lev_pbar.update(len(phase_patches) * int(active_idx.numel()))

        # Per-volume clamp + cost + reject/early-stop. AFNI does not smooth the
        # accumulated displacement field between levels.
        newly_inactive = []
        with torch.no_grad():
            for ai, v in enumerate(active_idx.tolist()):
                if config.maxdisp > 0:
                    mstate.xd_all[v].clamp_(-config.maxdisp, config.maxdisp)
                    mstate.yd_all[v].clamp_(-config.maxdisp, config.maxdisp)
                    mstate.zd_all[v].clamp_(-config.maxdisp, config.maxdisp)
                    mstate.warped_all[v] = warp_image(
                        sources_all[v],
                        mstate.xd_all[v],
                        mstate.yd_all[v],
                        mstate.zd_all[v],
                        mode=config.interp,
                    )
                new_cost = _vol_cost(v)
                if config.reject_worse_levels and new_cost > cost_at_start[v] + 1e-4:
                    mstate.xd_all[v] = saved[0][ai]
                    mstate.yd_all[v] = saved[1][ai]
                    mstate.zd_all[v] = saved[2][ai]
                    mstate.warped_all[v] = warp_image(
                        sources_all[v],
                        mstate.xd_all[v],
                        mstate.yd_all[v],
                        mstate.zd_all[v],
                        mode=config.interp,
                    )
                    costs[v] = cost_at_start[v]
                    newly_inactive.append(v)
                    continue
                costs[v] = new_cost
                if config.level_stop_tol > 0 and cost_at_start[v] < 0:
                    improvement = abs(new_cost - cost_at_start[v])
                    if improvement < config.level_stop_tol * abs(cost_at_start[v]):
                        newly_inactive.append(v)

        for v in newly_inactive:
            active[v] = False

        if lev_pbar is not None:
            avg = sum(costs) / N
            lev_pbar.set_postfix_str(
                f"cost~{avg:.5f} active={int(active.sum())}/{N} {time.time() - t0:.1f}s"
            )
            lev_pbar.close()


def _single_state_view(mstate: MultiWarpState, v: int) -> WarpState:
    """Wrap one volume's tensors as a WarpState for the serial odd-patch path."""
    s = WarpState(nx=mstate.nx, ny=mstate.ny, nz=mstate.nz)
    s.xd = mstate.xd_all[v]
    s.yd = mstate.yd_all[v]
    s.zd = mstate.zd_all[v]
    s.warped_source = mstate.warped_all[v]
    return s


def qwarp_batch(
    base: Tensor,
    sources: Tensor,
    weight: Tensor | None = None,
    mask: Tensor | None = None,
    config: QwarpConfig | None = None,
    device: torch.device | None = None,
    pad: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Nonlinear-warp a batch of sources onto ONE shared base (many-to-one).

    Equivalent to calling :func:`qwarp` once per source volume against the same
    ``base`` (verified to sub-voxel), but all volumes are optimized together so a
    batch of small volumes fills the GPU instead of running one-at-a-time at low
    utilization. Base-derived quantities (padding, weight, mask, blok lattice)
    are computed once and shared.

    Args:
        base: (nz, ny, nx) shared reference image.
        sources: (N, nz, ny, nx) source volumes to warp to ``base``.
        weight, mask: optional shared (nz, ny, nx) weight/mask (auto if None).
        config: QwarpConfig (defaults if None). ``initial_warp`` / pyramid are
            not supported here; use per-volume :func:`qwarp` for those.
        device: torch device (inferred from base if None).
        pad: AFNI-style internal zero-padding (default True).

    Returns:
        (warped, xd, yd, zd):
          - warped: (N, nz, ny, nx) each source warped to base (original size).
          - xd/yd/zd: (N, nz_pad, ny_pad, nx_pad) displacement fields (voxels).
    """
    if config is None:
        config = QwarpConfig()
    if device is None:
        device = base.device
    if sources.dim() != 4:
        raise ValueError(f"sources must be (N, nz, ny, nx); got {tuple(sources.shape)}")
    if config.cost_method not in ("lpc", "lpa", "lpa_alt"):
        # INCOR (pearson/pearclp) uses per-volume outside-patch statistics that
        # can't be shared across the batch. Those are cheap per-volume anyway.
        raise NotImplementedError(
            f"qwarp_batch supports local costs (lpc/lpa/lpa_alt); "
            f"cost_method={config.cost_method!r} needs per-volume qwarp()."
        )
    if config.pyramid_factor > 1:
        raise NotImplementedError(
            "qwarp_batch does not support the resolution pyramid; use qwarp() per volume."
        )

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    base = base.float().to(device)
    sources = sources.float().to(device)
    N = sources.shape[0]
    nz_orig, ny_orig, nx_orig = base.shape

    padding = (
        _compute_support_padding(
            base, margin_xyz=(config.work_margin,) * 3 if config.work_margin is not None else None
        )
        if pad
        else (0, 0, 0, 0, 0, 0)
    )
    do_pad = any(padding)
    if do_pad:
        base_p = _pad_volume_faces(base, padding)
        sources_p = torch.stack([_pad_volume_faces(sources[v], padding) for v in range(N)])
    else:
        base_p = base
        sources_p = sources
    nz, ny, nx = base_p.shape
    predicted, available = plan_nonlinear_memory((nz, ny, nx), device, "qwarp", n_sources=N)
    if predicted > available and config.verb >= 1:
        print(
            f"WARNING: estimated batched qwarp peak {predicted / 2**30:.1f} GiB exceeds "
            f"the {available / 2**30:.1f} GiB safe memory budget; reduce the source batch."
        )

    if weight is None:
        weight_p = add_background_band(
            _compute_qwarp_weight(base_p), base_p, config.background_band
        )
    else:
        w = weight.float().to(device)
        weight_p = _pad_volume_faces(w, padding) if do_pad else w
    if mask is None:
        mask_p = (weight_p > 0).byte()
    else:
        m = mask.byte().to(device)
        mask_p = _pad_volume_faces(m.float(), padding).byte() if do_pad else m

    mstate = MultiWarpState(
        xd_all=torch.zeros(N, nz, ny, nx, device=device),
        yd_all=torch.zeros(N, nz, ny, nx, device=device),
        zd_all=torch.zeros(N, nz, ny, nx, device=device),
        warped_all=sources_p.clone(),
        nx=nx,
        ny=ny,
        nz=nz,
    )

    _warpomatic_multi(base_p, sources_p, weight_p, mask_p, mstate, config, device)

    # Final warped images: single pass through each total warp with final_interp.
    warped = torch.empty(N, nz_orig, ny_orig, nx_orig, device=device)
    for v in range(N):
        wf = warp_image(
            sources_p[v],
            mstate.xd_all[v],
            mstate.yd_all[v],
            mstate.zd_all[v],
            mode=config.final_interp,
        )
        warped[v] = _crop_padding(wf, padding, (nz_orig, ny_orig, nx_orig))

    return warped, mstate.xd_all, mstate.yd_all, mstate.zd_all


# ---------------------------------------------------------------------------
# Joint multi-echo TE-scaled PE-only polish (locomoco hand-off)
# ---------------------------------------------------------------------------
#
# The multi-echo 3-D-EPI partition/PE wiggle scales linearly with echo time: one
# shared displacement field ``w`` (echo-1 scale) and echo ``e`` sees ``alpha_e * w``
# with ``alpha_e = TE_e / TE_1`` FIXED (not fitted). locomoco estimates ``w`` well
# but leaves a residual its cross-correlation/flow search can't resolve. This polish
# seeds that ``w`` and refines it with a few fine nonlinear levels under the JOINT
# objective ``sum_e lpa(warp(source_e, alpha_e*w), base_e)`` -- one PE-only field,
# every echo constraining it at its own TE scale (late echoes see the big shift,
# early echoes carry the SNR). Single-echo is the E=1, alpha=[1] special case.
#
# This is NOT qwarp_batch (which solves N *independent* warps). Here all echoes
# share ONE parameter set; only the sampled displacement is scaled per echo.


def _weighted_pearson_patches(base: Tensor, warped: Tensor, weight: Tensor) -> Tensor:
    """Weighted Pearson correlation over the last axis, per leading index.

    ``base``/``warped`` are ``(..., V)`` and ``weight`` broadcasts to them; returns
    ``(...)`` correlations. Same-modality patch NCC for the qwarp polish -- cheap
    (a few weighted reductions), differentiable, and linear enough to admit a
    Gauss-Newton update later. Variances are floored (never zeroed) so a flat patch
    gives r=0 with a finite gradient rather than a NaN."""
    sw = weight.sum(-1).clamp_min(1e-6)
    mx = (weight * base).sum(-1) / sw
    my = (weight * warped).sum(-1) / sw
    vx = (weight * base * base).sum(-1) / sw - mx * mx
    vy = (weight * warped * warped).sum(-1) / sw - my * my
    cxy = (weight * base * warped).sum(-1) / sw - mx * my
    return cxy / (vx.clamp_min(1e-12) * vy.clamp_min(1e-12)).sqrt()


def _alpha_per_channel(alpha: Tensor, n_echo: int, device: torch.device) -> Tensor:
    """Normalise a per-echo scaling into a per-CHANNEL one, ``(3, E)``.

    Accepts ``(E,)`` — one law shared by every displacement channel, the single-encode-
    axis case — or ``(3, E)``, one law per xyz channel. Two encode axes need the latter:
    the primary phase encode is flat across echoes while the partition scales with TE, so
    collapsing them to one vector would apply the wrong law to one of the two channels.
    Inactive channels get 1.0, which is inert because their displacement stays zero.
    """
    a = alpha.float().to(device)
    if a.ndim == 1:
        if a.shape[0] != n_echo:
            raise ValueError(f"alpha must be ({n_echo},) or (3, {n_echo}); got {tuple(a.shape)}.")
        return a[None].expand(3, n_echo).contiguous()
    if a.shape != (3, n_echo):
        raise ValueError(f"alpha must be ({n_echo},) or (3, {n_echo}); got {tuple(a.shape)}.")
    return a.contiguous()


def _mescaled_gn_normal_eqs(
    w: Tensor,
    g: Tensor,
    a4hw: Tensor,
    bt: Tensor,
    omega: Tensor,
    wsum: Tensor,
    base_hat: Tensor,
) -> tuple[Tensor, Tensor]:
    """Joint multi-echo zero-normalised-NCC Gauss-Newton normal equations.

    The echoes share ONE field, displaced along each encode axis by ``alpha_a,e``
    times it, so the joint system is the sum over echoes of each echo's own system
    with that axis's half-width scaled by ``alpha_a,e``. Built from the shared
    :func:`_gn_normal_eqs_3d`, so the multi-echo polish runs the same (fused) normal
    equations as ffs_qwarp rather than a copy of them.

    ``A`` encode axes are solved JOINTLY: the parameter vector is axis-major
    (``[axis0 basis coeffs, axis1 basis coeffs]``), so ``hmat`` is the coupled
    ``(A·nb)²`` system rather than ``A`` independent ones -- two single-axis fits would
    each absorb the other axis's displacement wherever the patch gradient is oblique.

    Args:
        w: ``(E, B, V)`` warped patch values at the current params.
        g: ``(A, E, B, V)`` per-axis image gradient sampled at the same locations.
        a4hw: ``(A, E, 1, 1, 1)`` per-axis, per-echo ``alpha_a,e * hw_a``.
        bt: ``(V, nb)`` basis transpose.
        omega: ``(1, B, V)`` per-voxel weight*mask.
        wsum: ``(1, B, 1)`` weight sum per patch.
        base_hat: ``(E, B, V)`` zero-normalised reference patches.

    Returns:
        ``hmat`` ``(B, A·nb, A·nb)`` and ``grad`` ``(B, A·nb)``, with ``grad`` signed
        so the step solves ``hmat @ delta = -grad``.
    """
    n_ax, n_echo = g.shape[0], g.shape[1]
    hmat: Tensor | None = None
    grad: Tensor | None = None
    for e in range(n_echo):
        h_e, g_e = _gn_normal_eqs_3d(
            w[e], g[:, e], a4hw[:, e].reshape(n_ax, 1, 1), bt, omega[0], wsum[0], base_hat[e]
        )
        # The shared residual is base - warped; this solver's is warped - base.
        hmat = h_e if hmat is None else hmat + h_e
        grad = -g_e if grad is None else grad - g_e
    assert hmat is not None and grad is not None
    return hmat, grad


@dataclass
class _MEPhasePlan:
    """Frame-invariant per-phase gather for the ME-scaled polish.

    Everything here depends only on the fixed geometry (patch lattice + base
    references), so it is built once and reused across all frames of a series.
    ``gather_idx`` is the flat ``(B, V)`` index into ``vol.reshape(-1)`` -- one
    advanced-index op replaces the per-patch ``torch.stack`` loop.

    Patches in one checkerboard phase are NOT quite disjoint: the lattice steps
    ``(width-1)//2``, so same-parity patches abut with a one-voxel overlap (more where
    the sweep snaps the last patch back inside the box). Writing the solved warp
    straight through ``gather_idx`` therefore hits duplicate targets, and
    ``index_put_`` leaves the winner unspecified -- run-to-run drift of a few tenths of
    a voxel. ``write_dst``/``write_src`` are the deduplicated write: one entry per
    target voxel, taking the last patch in lattice order, which is what AFNI's serial
    patch-by-patch overwrite does."""

    gather_idx: Tensor  # (B, V) long
    write_dst: Tensor  # (U,) unique flat targets
    write_src: Tensor  # (U,) positions into the flattened (B*V) patch values
    ibots: Tensor  # (B,) float patch origins
    jbots: Tensor
    kbots: Tensor
    base_i: Tensor  # (B, V) voxel coords
    base_j: Tensor
    base_k: Tensor
    weight_patches: Tensor  # (B, V)
    mask_patches: Tensor  # (B, V)
    base_echo_patches: Tensor  # (E, B, V)
    blok_prep: object | None  # BlokPairs for lpc/lpa; None for ncc
    B: int


@dataclass
class _MELevelPlan:
    nxh: int
    nyh: int
    nzh: int
    basis: Tensor
    half_widths: tuple[float, float, float]
    param_max: float
    ii_flat: Tensor
    jj_flat: Tensor
    kk_flat: Tensor
    expand_mat: Tensor
    phases: list[_MEPhasePlan]
    # Which displacement channels this level solves for. Per LEVEL, not per plan: an
    # encode axis whose field is smooth is refined down to a coarse patch and then
    # dropped, while a patchy one keeps going. See ``axis_minpatch``.
    do_xyz: tuple[bool, bool, bool] = (True, True, True)


@dataclass
class _MEScaledPlan:
    pad: tuple[int, int, int, int, int, int]  # x-, x+, y-, y+, z-, z+
    do_pad: bool
    orig: tuple[int, int, int]  # nz_orig, ny_orig, nx_orig
    padded: tuple[int, int, int]  # nz, ny, nx
    pe_grid_axes: tuple[int, ...]
    do_xyz: tuple[bool, bool, bool]
    n_active: int
    levels: list[_MELevelPlan]
    use_ncc: bool
    slicewise_axis: int | None = None


def _build_mescaled_plan(
    base_echoes: Tensor,
    pe_grid_axes: Sequence[int],
    weight: Tensor | None,
    mask: Tensor | None,
    config: QwarpConfig,
    device: torch.device,
    n_levels: int,
    pad: bool,
    slicewise_axis: int | None = None,
    axis_minpatch: Sequence[int] | None = None,
) -> _MEScaledPlan:
    """Precompute all frame-invariant structure for the ME-scaled polish.

    Padded base references, weight/mask, blok lattice, patch lattice, per-level
    basis, and the vectorised per-phase gathers of the base/weight/mask patches.
    A series calls this ONCE and reuses it for every frame; the per-frame solve
    (:func:`_solve_mescaled_frame`) then only touches the moving data.

    ``slicewise_axis`` (grid axis 0=x/1=y/2=z) makes the patches 2-D: one voxel
    thick along that axis, with the basis functions that modulate along it dropped.
    That is the right geometry for 2-D multi-slice acquisitions, where each slice is
    sampled at its own instant and the field is genuinely discontinuous through
    plane -- a cubic patch spanning ``minpatch`` slices would smooth across
    acquisition times. Must differ from every encode axis (they have to lie in-plane).

    ``pe_grid_axes`` is one or two displacement channels; a bare int is accepted as the
    single-axis spelling.

    ``axis_minpatch`` gives each encode axis its OWN finest patch width, in
    ``pe_grid_axes`` order: axis ``k`` is solved only at levels whose patch is at least
    ``axis_minpatch[k]`` wide, and drops out of the Gauss-Newton system below that. The
    primary PE field of an EPI is smooth and is fully described by a coarse patch, while
    the partition-direction field is small and local; refining both to the same width
    spends the fine levels fitting noise into the axis that has no structure left there,
    and the coupled solve lets that leak into the axis that does. ``None`` keeps every
    axis active at every level.
    """
    pe_grid_axes = (pe_grid_axes,) if isinstance(pe_grid_axes, int) else tuple(pe_grid_axes)
    if slicewise_axis is not None:
        if slicewise_axis not in (0, 1, 2):
            raise ValueError(f"slicewise_axis must be 0, 1, 2 or None; got {slicewise_axis}.")
        if slicewise_axis in pe_grid_axes:
            raise ValueError(
                f"slicewise_axis ({slicewise_axis}) must differ from every encode axis "
                f"({list(pe_grid_axes)}): the encode directions must lie inside the patch "
                f"plane to be solvable."
            )
    base_echoes = base_echoes.float().to(device)
    E = base_echoes.shape[0]
    nz_orig, ny_orig, nx_orig = base_echoes.shape[1:]

    base_mean = base_echoes.mean(0)
    padding = (
        _compute_support_padding(
            base_mean,
            margin_xyz=(config.work_margin,) * 3 if config.work_margin is not None else None,
        )
        if pad
        else (0, 0, 0, 0, 0, 0)
    )
    do_pad = any(padding)

    base_p = (
        torch.stack([_pad_volume_faces(base_echoes[e], padding) for e in range(E)])
        if do_pad
        else base_echoes
    )
    nz, ny, nx = base_p.shape[1:]

    if weight is None:
        # The joint multi-echo EPI polish is not AFNI 3dQwarp: its low-resolution
        # base and axis-restricted objective rely on the broader smooth weight.
        weight_p = compute_weight_image(base_p.mean(0))
    else:
        w = weight.float().to(device)
        weight_p = _pad_volume_faces(w, padding) if do_pad else w
    if mask is None:
        mask_p = (weight_p > 0).byte()
    else:
        m = mask.byte().to(device)
        mask_p = _pad_volume_faces(m.float(), padding).byte() if do_pad else m

    do_xyz = (0 in pe_grid_axes, 1 in pe_grid_axes, 2 in pe_grid_axes)
    if axis_minpatch is not None and len(axis_minpatch) != len(pe_grid_axes):
        raise ValueError(
            f"axis_minpatch has {len(axis_minpatch)} entries but there are "
            f"{len(pe_grid_axes)} encode axes."
        )
    # Per-channel floor, indexed the way do_xyz is: 0 for a channel nobody solves.
    min_by_channel = [0, 0, 0]
    if axis_minpatch is not None:
        for ax, mp in zip(pe_grid_axes, axis_minpatch, strict=True):
            min_by_channel[ax] = int(mp)
    use_ncc = config.cost_method == "ncc"
    if use_ncc:
        blok_index_vol = None
        nblok = 0
    else:
        bs = assign_bloks((nz, ny, nx), (1.0, 1.0, 1.0), "tohd", config.blok_rad, mask=(mask_p > 0))
        blok_index_vol = bs.index.reshape(nz, ny, nx)
        nblok = bs.nblok

    imin, imax, jmin, jmax, kmin, kmax = _autobox(weight_p)

    ngmin = max(config.minpatch, 5)
    if ngmin % 2 == 0:
        ngmin -= 1
    widths: list[int] = []
    w = ngmin
    n_lev = max(1, n_levels)
    coarsest_needed = max(min_by_channel)
    while True:
        widths.append(w)
        w = int(round(w / config.shrink))
        if w % 2 == 0:
            w += 1
        # The ladder ends at the requested depth UNLESS a coarse-stopping axis would
        # otherwise never be solved at all: it has to see at least one level wide
        # enough for it, or the caller silently gets a single-axis fit.
        if len(widths) >= n_lev and widths[-1] >= coarsest_needed:
            break
        if len(widths) >= 32:  # a runaway guard; shrink < 1 makes this unreachable
            break
    widths = widths[::-1]  # coarsest first
    reference_patch_size = widths[0]

    basis_type = "cubic_lite" if config.use_lite else "cubic"
    ny_nx = ny * nx
    base_p_flat = base_p.reshape(E, -1)
    weight_flat = weight_p.reshape(-1)
    mask_flat = mask_p.float().reshape(-1)
    blok_flat = blok_index_vol.reshape(-1).long() if blok_index_vol is not None else None

    levels: list[_MELevelPlan] = []
    n_active = 0

    # Only the axes the patch actually spans constrain its size: in slicewise mode a
    # 2-slice run is legal, since the through-plane extent is 1 by construction.
    axis_limit = (nx - 2, ny - 2, nz - 2)
    spanned = [d for d in range(3) if d != slicewise_axis]

    for pw in widths:
        pw = min(pw, *(axis_limit[d] for d in spanned))
        if pw % 2 == 0:
            pw -= 1
        if pw < 5:
            continue
        # An axis stops being refined once the patch is narrower than its own floor.
        lvl_do = tuple(do_xyz[d] and pw >= min_by_channel[d] for d in range(3))
        active_dims = [d for d in range(3) if lvl_do[d]]
        if not active_dims:
            continue
        wid = [pw, pw, pw]
        if slicewise_axis is not None:
            wid[slicewise_axis] = 1
        xwid, ywid, zwid = wid
        # A width-1 axis has del 1, so the lattice steps one slice at a time.
        xdel, ydel, zdel = (max(1, (w - 1) // 2) for w in wid)

        ibbb = max(1, imin - xdel // 4 - 1)
        jbbb = max(1, jmin - ydel // 4 - 1)
        kbbb = max(1, kmin - zdel // 4 - 1)
        ittt = min(nx - 2, imax + xdel // 4 + 1)
        jttt = min(ny - 2, jmax + ydel // 4 + 1)
        kttt = min(nz - 2, kmax + zdel // 4 + 1)
        if nz == 1:
            kbbb = kttt = 0

        hfactor = _compute_hfactor(pw, reference_patch_size, config.hfactor_q)
        basis, half_widths, param_max = _get_basis_config(
            basis_type, xwid, ywid, zwid, device, hfactor=hfactor
        )
        if slicewise_axis is not None:
            # Hermite b1 is zero at the patch centre, so on a width-1 axis every basis
            # function that modulates along it collapses to an identically-zero row --
            # a null column in the Jacobian. Drop them; what remains IS the 2-D
            # in-plane tensor basis (cubic_lite 4->3, cubic 8->4).
            basis = basis[basis.abs().amax(dim=1) > 0].contiguous()
        n_basis = basis.shape[0]
        n_active = len(active_dims) * n_basis
        n_total = 3 * n_basis
        expand_mat = torch.zeros(n_active, n_total, device=device)
        col = 0
        for dim_i in active_dims:
            off = dim_i * n_basis
            expand_mat[col : col + n_basis, off : off + n_basis] = torch.eye(n_basis, device=device)
            col += n_basis

        kk_p, jj_p, ii_p = torch.meshgrid(
            torch.arange(zwid, dtype=torch.float32, device=device),
            torch.arange(ywid, dtype=torch.float32, device=device),
            torch.arange(xwid, dtype=torch.float32, device=device),
            indexing="ij",
        )
        ii_flat, jj_flat, kk_flat = ii_p.reshape(-1), jj_p.reshape(-1), kk_p.reshape(-1)
        # Flat local offset within a patch (row-major (z,y,x)), shared by all patches.
        local_off = (kk_flat.long() * ny_nx + jj_flat.long() * nx + ii_flat.long())[None, :]

        all_patches = _generate_patch_grid(
            ibbb, ittt, jbbb, jttt, kbbb, kttt, xwid, ywid, zwid, xdel, ydel, zdel
        )
        valid = _filter_patches(all_patches, weight_p, mask_p, nx, ny, nz)
        checker = _checkerboard_phases(valid, slicewise_axis)

        phase_plans: list[_MEPhasePlan] = []
        for phase_idx in range(8):
            pp = [
                p
                for p in checker[phase_idx]
                if (p.itop - p.ibot + 1 == xwid)
                and (p.jtop - p.jbot + 1 == ywid)
                and (p.ktop - p.kbot + 1 == zwid)
            ]
            if not pp:
                continue
            B = len(pp)
            ib = torch.tensor([p.ibot for p in pp], device=device)
            jb = torch.tensor([p.jbot for p in pp], device=device)
            kb = torch.tensor([p.kbot for p in pp], device=device)
            patch_base = (kb * ny_nx + jb * nx + ib)[:, None]  # (B,1)
            gather_idx = patch_base + local_off  # (B, V) long
            write_dst, write_src = _dedup_last_wins(gather_idx.reshape(-1))
            ibf, jbf, kbf = ib.float(), jb.float(), kb.float()
            phase_plans.append(
                _MEPhasePlan(
                    gather_idx=gather_idx,
                    write_dst=write_dst,
                    write_src=write_src,
                    ibots=ibf,
                    jbots=jbf,
                    kbots=kbf,
                    base_i=ibf[:, None] + ii_flat[None, :],
                    base_j=jbf[:, None] + jj_flat[None, :],
                    base_k=kbf[:, None] + kk_flat[None, :],
                    weight_patches=weight_flat[gather_idx],
                    mask_patches=mask_flat[gather_idx],
                    base_echo_patches=base_p_flat[:, gather_idx],
                    blok_prep=(
                        None if use_ncc else prepare_blok_pairs(blok_flat[gather_idx], nblok)
                    ),
                    B=B,
                )
            )

        levels.append(
            _MELevelPlan(
                nxh=xwid,
                nyh=ywid,
                nzh=zwid,
                basis=basis,
                half_widths=half_widths,
                param_max=param_max,
                ii_flat=ii_flat,
                jj_flat=jj_flat,
                kk_flat=kk_flat,
                expand_mat=expand_mat,
                phases=phase_plans,
                do_xyz=lvl_do,
            )
        )

    return _MEScaledPlan(
        pad=padding,
        do_pad=do_pad,
        orig=(nz_orig, ny_orig, nx_orig),
        padded=(nz, ny, nx),
        pe_grid_axes=tuple(pe_grid_axes),
        do_xyz=do_xyz,
        n_active=n_active,
        levels=levels,
        use_ncc=use_ncc,
        slicewise_axis=slicewise_axis,
    )


def _improve_warp_batched_mescaled(
    phase: _MEPhasePlan,
    level: _MELevelPlan,
    source_echoes: Tensor,
    alpha: Tensor,
    state: WarpState,
    config: QwarpConfig,
    device: torch.device,
    do_xyz: tuple[bool, bool, bool],
    use_penalty: bool,
    pen_fac: float,
    max_iter: int,
    use_ncc: bool,
) -> None:
    """Optimize one checkerboard phase against the JOINT multi-echo scaled cost.

    The free parameters are ONE shared PE-only field; the cost samples every echo
    at ``alpha_e * (shared displacement)`` and sums the correlation. Gathers are
    precomputed in ``phase`` (frame-invariant); only the moving ``source_echoes``
    and the current ``state`` warp change per frame."""
    B = phase.B
    if B == 0 or level.expand_mat.shape[0] == 0:
        return
    E = source_echoes.shape[0]
    nx, ny, nz = state.nx, state.ny, state.nz
    nxh, nyh, nzh = level.nxh, level.nyh, level.nzh
    basis, half_widths = level.basis, level.half_widths
    ii_flat, jj_flat, kk_flat = level.ii_flat, level.jj_flat, level.kk_flat
    expand_mat = level.expand_mat
    ibots, jbots, kbots = phase.ibots, phase.jbots, phase.kbots
    base_i, base_j, base_k = phase.base_i, phase.base_j, phase.base_k
    weight_patches, mask_patches = phase.weight_patches, phase.mask_patches
    base_echo_patches = phase.base_echo_patches

    _blok_value = lpc_value_pairs if config.cost_method == "lpc" else lpa_value_pairs

    external_pen = torch.zeros(B, device=device)
    if use_penalty:
        with torch.no_grad():
            energy_g = hexahedron_penalty_energy(state.xd, state.yd, state.zd).reshape(-1)
            external_pen = plinalg.stable_sum(energy_g) - plinalg.stable_sum(
                energy_g[phase.gather_idx], dim=-1
            )

    global_warp_3ch = torch.stack([state.xd, state.yd, state.zd], dim=0)
    # Per-CHANNEL, per-echo scaling: with two encode axes the laws differ (primary PE is
    # flat across echoes, partition scales with TE), so one shared alpha_e would apply the
    # wrong law to one of the two channels. (3, E) with 1.0 on inactive channels.
    alpha_ch = _alpha_per_channel(alpha, E, device)
    scale_e = alpha_ch.t().contiguous()  # (E, 3): echo e's factor on each axis

    # Optional torch.compile of the stable building blocks. The plan geometry is
    # frame-invariant, so shapes are identical across every frame of the series and
    # the (process-global, name-keyed) cache pays warmup exactly once -- the whole
    # point of compiling the timeseries path. See principles/torch.compile.md.
    _eval_warp = _maybe_compile(evaluate_patch_warp_batched, "eval_warp", device, config.compile)
    _compose_fn = _maybe_compile(batched_compose_and_interpolate, "compose", device, config.compile)

    # Looked up at call time, not bound here, so a test can spy on it.
    def _gn_normal_eqs(*args):
        return _mescaled_gn_normal_eqs(*args)

    def _sample_echoes(ah_xd: Tensor, ah_yd: Tensor, ah_zd: Tensor) -> Tensor:
        """(B,) mean -corr over echoes for the shared displacement ``ah``."""
        if use_ncc:
            # All echoes sampled at alpha_e*ah in one pass.
            warped = batched_sample_scaled(
                source_echoes, scale_e, ah_xd, ah_yd, ah_zd, base_i, base_j, base_k
            )
            warped = warped * mask_patches[None]
            r = _weighted_pearson_patches(base_echo_patches, warped, weight_patches[None])
            return (-r).mean(0)
        cost = torch.zeros(B, device=device)
        for e in range(E):
            ae = alpha[e]
            sx = (base_i + ae * ah_xd).clamp(-0.499, nx - 0.501)
            sy = (base_j + ae * ah_yd).clamp(-0.499, ny - 0.501)
            sz = (base_k + ae * ah_zd).clamp(-0.499, nz - 0.501)
            w_e = batched_trilinear_interpolate(source_echoes[e], sx, sy, sz) * mask_patches
            corr_e = _blok_value(
                base_echo_patches[e], w_e, weight_patches, phase.blok_prep, config.lpc_ppow
            )
            cost = cost - corr_e
        return cost / E

    def _compose(hxd: Tensor, hyd: Tensor, hzd: Tensor):
        return _compose_fn(
            source_echoes[0],
            state.xd,
            state.yd,
            state.zd,
            hxd,
            hyd,
            hzd,
            ii_flat,
            jj_flat,
            kk_flat,
            ibots,
            jbots,
            kbots,
            nx,
            ny,
            nz,
            global_warp_3ch=global_warp_3ch,
            base_i=base_i,
            base_j=base_j,
            base_k=base_k,
        )

    def batched_cost(active_params: Tensor) -> Tensor:
        full_params = active_params @ expand_mat
        hxd, hyd, hzd = _eval_warp(basis, full_params, half_widths, do_xyz)
        # ah = shared TOTAL displacement w (patch increment composed with global w).
        _wv, ah_xd, ah_yd, ah_zd = _compose(hxd, hyd, hzd)
        cost = _sample_echoes(ah_xd, ah_yd, ah_zd)
        if use_penalty and pen_fac > 0:
            cost = cost + compute_penalty_batched(
                ah_xd.reshape(B, nzh, nyh, nxh),
                ah_yd.reshape(B, nzh, nyh, nxh),
                ah_zd.reshape(B, nzh, nyh, nxh),
                pen_fac,
                external_pen,
            )
        return cost

    def _gn_solve(gn_iters: int) -> Tensor:
        """Batched Levenberg-Marquardt on the normalised-NCC cost, over 1-2 encode axes.

        The warp is linear in the params (``d = hw*(p@B)``), so the residual
        Jacobian is ``(alpha_e/sW) * gradS · (hw·Bᵀ)`` -- an analytic image-gradient
        term, no autograd. Per patch we assemble the tiny ``(A·nb)×(A·nb)`` normal
        equations (summed over echoes AND coupled across axes, weighted, mean-centred =
        zero-normalised LK), take a damped step, and accept it only if the exact NCC
        cost improves (per-patch damping ``lam`` up on reject, down on accept).

        With two axes the parameter vector is axis-major and the two blocks are solved
        COUPLED, not as two independent single-axis fits -- see
        :func:`_mescaled_gn_normal_eqs`. The LM damping already regularises the
        near-singular case, which here is a patch whose gradient is oblique to both
        axes (the aperture problem at patch scale)."""
        bmat = basis  # (nb, V)
        bt = bmat.t()  # (V, nb)
        nb = bmat.shape[0]
        n_ax = len(active_dims)
        hw_ax = [float(half_widths[d]) for d in active_dims]
        # The echoes, then ∂S/∂(voxel) along each active axis per echo, in one stack:
        # all are sampled at the same scaled positions, so one pass reads them all.
        vols = torch.empty((1 + n_ax, *source_echoes.shape), device=device)
        vols[0] = source_echoes
        for k, d in enumerate(active_dims):
            ax_d = (2, 1, 0)[d] + 1
            torch.sub(
                torch.roll(source_echoes, -1, ax_d),
                torch.roll(source_echoes, 1, ax_d),
                out=vols[1 + k],
            ).mul_(0.5)
        vols = vols.view(-1, *source_echoes.shape[1:])  # ((1+A)*E, nz, ny, nx)
        scale_all = scale_e.repeat(1 + n_ax, 1)
        omega = (weight_patches * mask_patches)[None]  # (1, B, V)
        wsum = omega.sum(-1, keepdim=True).clamp_min(1e-6)  # (1, B, 1)
        a4hw = torch.stack(
            [alpha_ch[d].view(E, 1, 1, 1) * hw_ax[k] for k, d in enumerate(active_dims)]
        )  # (A, E, 1, 1, 1)

        base = base_echo_patches  # (E, B, V)
        mB = (omega * base).sum(-1, keepdim=True) / wsum
        sB = ((omega * base * base).sum(-1, keepdim=True) / wsum - mB * mB).clamp_min(1e-12).sqrt()
        base_hat = (base - mB) / sB

        def _forward(p: Tensor, with_grad: bool = False):
            chans = [None, None, None]
            for k, d in enumerate(active_dims):
                chans[d] = hw_ax[k] * (p[:, k * nb : (k + 1) * nb] @ bmat)  # (B, V)
            zero = torch.zeros(p.shape[0], bmat.shape[1], device=p.device, dtype=p.dtype)
            hxd, hyd, hzd = (c if c is not None else zero for c in chans)
            _wv, ax, ay, az = _compose(hxd, hyd, hzd)
            if not with_grad:
                return batched_sample_scaled(
                    source_echoes, scale_e, ax, ay, az, base_i, base_j, base_k
                ), None  # (E,B,V)
            out = batched_sample_scaled(vols, scale_all, ax, ay, az, base_i, base_j, base_k)
            out = out.view(1 + n_ax, E, *out.shape[1:])
            return out[0], out[1:]  # (E,B,V), (A,E,B,V)

        def _cost(w: Tensor) -> Tensor:
            mW = (omega * w).sum(-1, keepdim=True) / wsum
            sW = ((omega * w * w).sum(-1, keepdim=True) / wsum - mW * mW).clamp_min(1e-12).sqrt()
            res = (w - mW) / sW - base_hat
            return ((omega * res * res).sum(-1) / wsum.squeeze(-1)).sum(0)  # (E,B)->(B,)

        p = torch.zeros(B, n_ax * nb, device=device)
        w0, *_ = _forward(p)
        best_cost = _cost(w0)
        best_p = p.clone()
        lam = torch.full((B,), 1e-2, device=device)
        for _it in range(gn_iters):
            w, g = _forward(best_p, with_grad=True)
            hmat, grad = _gn_normal_eqs(w, g, a4hw, bt, omega, wsum, base_hat)
            diag = torch.diagonal(hmat, dim1=-2, dim2=-1).clamp_min(1e-9)
            amat = hmat + lam[:, None, None] * torch.diag_embed(diag)
            delta = plinalg.solve(amat, -grad.unsqueeze(-1)).squeeze(-1)
            p_new = (best_p + delta).clamp(-param_max, param_max)
            wn, *_ = _forward(p_new)
            cost_new = _cost(wn)
            improved = cost_new < best_cost
            best_p = torch.where(improved[:, None], p_new, best_p)
            best_cost = torch.where(improved, cost_new, best_cost)
            lam = torch.where(improved, lam * 0.5, lam * 4.0).clamp(1e-8, 1e8)
        return best_p

    active_dims = [d for d in range(3) if do_xyz[d]]
    param_max = level.param_max
    if use_ncc and config.optimizer == "gn":
        with torch.no_grad():
            best_params = _gn_solve(min(max_iter, 6))
    else:
        best_params, _bc, _stats = optimize_warp_params_batched(
            batched_cost,
            B,
            level.expand_mat.shape[0],
            level.param_max,
            device,
            max_iter=max_iter,
            lr=config.batch_optimizer_lr,
            tolerance=config.batch_optimizer_tol,
            patience=config.batch_optimizer_patience,
        )

    with torch.no_grad():
        full_params = best_params @ expand_mat
        hxd, hyd, hzd = _eval_warp(basis, full_params, half_widths, do_xyz)
        _wv, ah_xd, ah_yd, ah_zd = _compose(hxd, hyd, hzd)
        # Patches in a phase overlap by a voxel at their seams, so write through the
        # deduplicated index (last patch wins) -- a raw scatter would be nondeterministic.
        dst, src = phase.write_dst, phase.write_src
        state.xd.view(-1)[dst] = ah_xd.reshape(-1)[src]
        state.yd.view(-1)[dst] = ah_yd.reshape(-1)[src]
        state.zd.view(-1)[dst] = ah_zd.reshape(-1)[src]
    state.patches_done += B


def _solve_mescaled_frame(
    plan: _MEScaledPlan,
    source_echoes: Tensor,
    seed_field: Tensor | None,
    alpha: Tensor,
    config: QwarpConfig,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Solve one frame's ME-scaled PE-only polish against a prebuilt ``plan``."""
    padding = plan.pad
    nz, ny, nx = plan.padded
    nz_orig, ny_orig, nx_orig = plan.orig
    E = source_echoes.shape[0]

    source_echoes = source_echoes.float().to(device)
    source_p = (
        torch.stack([_pad_volume_faces(source_echoes[e], padding) for e in range(E)])
        if plan.do_pad
        else source_echoes
    )

    state = WarpState(nx=nx, ny=ny, nz=nz)
    state.xd = torch.zeros(nz, ny, nx, device=device)
    state.yd = torch.zeros(nz, ny, nx, device=device)
    state.zd = torch.zeros(nz, ny, nx, device=device)
    if seed_field is not None:
        # One (nz,ny,nx) seed per encode axis, in plan.pe_grid_axes order; a bare 3-D
        # tensor is the single-axis spelling.
        seeds = [seed_field] if seed_field.ndim == 3 else list(seed_field)
        if len(seeds) != len(plan.pe_grid_axes):
            raise ValueError(
                f"seed_field has {len(seeds)} field(s) but there are "
                f"{len(plan.pe_grid_axes)} encode axes."
            )
        for ax, sd in zip(plan.pe_grid_axes, seeds, strict=True):
            sdd = sd.float().to(device)
            sd_p = _pad_volume_faces(sdd, padding) if plan.do_pad else sdd
            (state.xd, state.yd, state.zd)[ax][...] = sd_p

    for level in plan.levels:
        # The penalty's h**0.25 term has infinite gradient at an all-zero field, which
        # would poison the batch gradient; enable it only once the field has content
        # (deferred one level only in the unseeded case -- a real seed is nonzero).
        use_pen = float((state.xd.pow(2) + state.yd.pow(2) + state.zd.pow(2)).sum()) > 0.0
        for phase in level.phases:
            _improve_warp_batched_mescaled(
                phase,
                level,
                source_p,
                alpha,
                state,
                config,
                device,
                level.do_xyz,
                use_penalty=use_pen,
                pen_fac=config.penalty_factor,
                max_iter=config.batch_optimizer_iters,
                use_ncc=plan.use_ncc,
            )

    warped = torch.empty(E, nz_orig, ny_orig, nx_orig, device=device)
    alpha_ch = _alpha_per_channel(alpha, E, device)
    for e in range(E):
        # Each CHANNEL carries its own law: with two encode axes a single alpha_e would
        # scale the flat primary-PE channel by the partition's TE ratio.
        ax_e, ay_e, az_e = (float(alpha_ch[d, e]) for d in range(3))
        wf = warp_image(
            source_p[e],
            ax_e * state.xd,
            ay_e * state.yd,
            az_e * state.zd,
            mode=config.final_interp,
        )
        warped[e] = _crop_padding(wf, padding, (nz_orig, ny_orig, nx_orig))

    fields = torch.stack(
        [
            _crop_padding((state.xd, state.yd, state.zd)[ax], padding, (nz_orig, ny_orig, nx_orig))
            for ax in plan.pe_grid_axes
        ]
    )  # (A, nz, ny, nx)
    return warped, fields.contiguous()


def qwarp_pe_scaled_polish(
    base_echoes: Tensor,
    source_echoes: Tensor,
    pe_grid_axis: int | Sequence[int],
    alpha: Tensor | None = None,
    seed_field: Tensor | None = None,
    weight: Tensor | None = None,
    mask: Tensor | None = None,
    config: QwarpConfig | None = None,
    device: torch.device | None = None,
    n_levels: int = 2,
    pad: bool = True,
    slicewise_axis: int | None = None,
    axis_minpatch: Sequence[int] | None = None,
) -> tuple[Tensor, Tensor]:
    """Polish a seed PE displacement field with joint multi-echo TE-scaled qwarp.

    One shared PE-only field ``w`` is refined over ``n_levels`` fine patch levels
    (ending at ``config.minpatch``) under the joint objective
    ``sum_e lpa(warp(source_e, alpha_e*w), base_e)``. This is the qwarp "polish"
    hand-off for locomoco: seed ``w`` with locomoco's estimate and let a couple of
    fine nonlinear levels remove the residual it could not resolve. Single-echo is
    ``E=1, alpha=[1]``.

    Args:
        base_echoes: ``(E, nz, ny, nx)`` per-echo reference (one TR, all echoes).
        source_echoes: ``(E, nz, ny, nx)`` per-echo moving volume to align.
        pe_grid_axis: which displacement channel carries PE — 0=x (fastest, ``nx``),
            1=y (``ny``), 2=z (``nz``); the other channels are held at zero. A PAIR
            (e.g. ``(0, 1)``) solves both encode axes jointly — one coupled
            ``(A·nb)²`` Gauss-Newton system per patch, not two independent fits.
        alpha: ``(E,)`` fixed per-echo TE scaling (echo-1 relative), or ``(3, E)`` to
            give each xyz channel ITS OWN law — required with two encode axes, where
            the primary PE is flat across echoes and the partition scales with TE.
            ``None`` => ones (flat scaling / single echo).
        seed_field: ``(nz, ny, nx)`` seed PE displacement (voxels), or ``(A, nz, ny, nx)``
            one per encode axis. ``None`` => zeros.
        weight, mask: optional shared ``(nz, ny, nx)`` weight/mask (auto if None).
        config: :class:`QwarpConfig`; ``minpatch`` sets the finest level and
            ``cost_method`` must be ``lpc``/``lpa``.
        n_levels: number of fine levels (coarsest is ~``minpatch/shrink**(n-1)``).
        pad: AFNI-style internal zero-padding (default True).
        slicewise_axis: grid axis (0=x, 1=y, 2=z) to make patches 2-D across -- one
            voxel thick with an in-plane-only basis, so nothing is smoothed through
            plane. Use it for 2-D multi-slice acquisitions (each slice has its own
            acquisition instant); ``None`` keeps the isotropic 3-D patches, right for
            3-D-acquired EPI. Must differ from ``pe_grid_axis``.
        axis_minpatch: per-encode-axis finest patch width, in ``pe_grid_axis`` order.
            An axis drops out of the solve at levels finer than its own entry, so a
            smooth primary-PE field can stop at a coarse patch while the patchy
            partition field keeps refining. ``None`` refines every axis everywhere.

    Returns:
        ``(warped, field)`` where ``warped`` is ``(E, nz, ny, nx)`` each source warped
        by ``alpha_e * w``, and ``field`` is ``(A, nz, ny, nx)`` — the polished
        displacement per encode axis (voxels), in ``pe_grid_axis`` order — both cropped
        back to the original grid.
    """
    if config is None:
        config = QwarpConfig()
    if config.cost_method not in ("ncc", "lpc", "lpa"):
        raise ValueError(
            f"qwarp_pe_scaled_polish uses ncc (patch Pearson) or lpc/lpa (blok-local); "
            f"got cost_method={config.cost_method!r}."
        )
    axes = [pe_grid_axis] if isinstance(pe_grid_axis, int) else list(pe_grid_axis)
    if not axes or len(axes) > 2:
        raise ValueError(f"pe_grid_axis takes 1 or 2 axes; got {pe_grid_axis}.")
    if any(a not in (0, 1, 2) for a in axes) or len(set(axes)) != len(axes):
        raise ValueError(f"encode axes must be distinct values in 0/1/2; got {pe_grid_axis}.")
    if source_echoes.dim() != 4 or base_echoes.dim() != 4:
        raise ValueError("base_echoes/source_echoes must be (E, nz, ny, nx).")

    if device is None:
        device = base_echoes.device
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    E = source_echoes.shape[0]
    alpha = torch.ones(E, device=device) if alpha is None else alpha.float().to(device)

    plan = _build_mescaled_plan(
        base_echoes,
        axes,
        weight,
        mask,
        config,
        device,
        n_levels,
        pad,
        slicewise_axis,
        axis_minpatch,
    )
    return _solve_mescaled_frame(plan, source_echoes, seed_field, alpha, config, device)


def qwarp_pe_scaled_polish_series(
    base_echoes: Tensor,
    source_series: Tensor,
    seed_series: Tensor,
    pe_grid_axis: int | Sequence[int],
    alpha: Tensor | None = None,
    weight: Tensor | None = None,
    mask: Tensor | None = None,
    config: QwarpConfig | None = None,
    device: torch.device | None = None,
    n_levels: int = 2,
    show_progress: bool = True,
    slicewise_axis: int | None = None,
    axis_minpatch: Sequence[int] | None = None,
) -> tuple[Tensor, Tensor]:
    """Per-frame joint multi-echo TE-scaled PE-only polish over a 4-D series.

    Applies the joint scaled polish to every frame ``t`` independently: each frame's
    echoes are aligned to the shared per-echo reference under the joint scaled
    objective, seeded by ``seed_series[..., t]``. This is the real-data hand-off from
    locomoco -- one shared PE field per frame, refined against every echo at its own TE.

    The geometry (patch lattice, basis, per-phase base/weight/mask gathers) is fixed
    across frames, so it is built ONCE via :func:`_build_mescaled_plan` and reused;
    each frame only pays the moving-data padding + the optimizer. This is the bulk of
    the per-frame speed -- the reused setup was ~2/3 of a from-scratch call.

    Args:
        base_echoes: ``(E, nz, ny, nx)`` per-echo reference template (motion-free).
        source_series: ``(E, nz, ny, nx, T)`` per-echo moving series.
        seed_series: ``(nz, ny, nx, T)`` per-frame seed PE displacement (voxels,
            echo-1 scale) -- e.g. locomoco's shared field ``w`` -- or
            ``(A, nz, ny, nx, T)``, one per encode axis.
        pe_grid_axis: PE displacement channel (0=x, 1=y, 2=z), or a pair of them to
            solve both encode axes jointly; see :func:`qwarp_pe_scaled_polish`.
        alpha: ``(E,)`` per-echo TE scaling, or ``(3, E)`` for a per-channel law (needed
            with two encode axes). ``None`` => ones.
        weight, mask: optional shared ``(nz, ny, nx)`` weight/mask (auto if None).
        config: :class:`QwarpConfig`; ``cost_method`` must be ``ncc``/``lpc``/``lpa``.
        n_levels: fine levels per frame.
        show_progress: draw a persistent tqdm bar over frames.
        slicewise_axis: 2-D slicewise patches across this grid axis; see
            :func:`qwarp_pe_scaled_polish`.
        axis_minpatch: per-encode-axis finest patch width; see
            :func:`qwarp_pe_scaled_polish`.

    Returns:
        ``(warped, field)`` with ``warped`` ``(E, nz, ny, nx, T)`` and ``field``
        ``(A, nz, ny, nx, T)`` the polished per-frame displacement per encode axis.
    """
    if source_series.dim() != 5:
        raise ValueError(
            f"source_series must be (E, nz, ny, nx, T); got {tuple(source_series.shape)}"
        )
    E, nz, ny, nx, T = source_series.shape
    axes = [pe_grid_axis] if isinstance(pe_grid_axis, int) else list(pe_grid_axis)
    n_ax = len(axes)
    if seed_series.dim() == 4:
        seed_series = seed_series[None]  # the single-axis spelling
    if seed_series.shape != (n_ax, nz, ny, nx, T):
        raise ValueError(
            f"seed_series must be (nz, ny, nx, T)={(nz, ny, nx, T)} or "
            f"(A, nz, ny, nx, T)={(n_ax, nz, ny, nx, T)}; got {tuple(seed_series.shape)}"
        )
    if config is None:
        config = QwarpConfig()
    if device is None:
        device = base_echoes.device
    alpha = torch.ones(E, device=device) if alpha is None else alpha.float().to(device)

    # Build the frame-invariant geometry + base/weight/mask gathers ONCE.
    plan = _build_mescaled_plan(
        base_echoes,
        axes,
        weight,
        mask,
        config,
        device,
        n_levels,
        True,
        slicewise_axis,
        axis_minpatch,
    )

    warped = torch.empty(E, nz, ny, nx, T)
    field = torch.empty(n_ax, nz, ny, nx, T)

    frames = range(T)
    if show_progress and _tqdm is not None and T > 1:
        frames = _tqdm(frames, desc="qwarp polish", leave=True)

    # The opt-in fast path (config.compile) also enables TF32 tensor cores for the
    # solve's float32 matmuls -- scoped here, never leaking to other tools.
    use_tf32 = bool(config.compile) and device.type == "cuda"
    with _tf32_matmul(use_tf32):
        for t in frames:
            w_t, f_t = _solve_mescaled_frame(
                plan, source_series[..., t], seed_series[..., t], alpha, config, device
            )
            warped[..., t] = w_t.cpu()
            field[..., t] = f_t.cpu()  # (A, nz, ny, nx)

    return warped, field


# ---------------------------------------------------------------------------
# Serial patch optimization (for level 0 and edge cases)
# ---------------------------------------------------------------------------


def _improve_warp_serial(
    base: Tensor,
    source: Tensor,
    weight: Tensor,
    mask: Tensor,
    state: WarpState,
    config: QwarpConfig,
    device: torch.device,
    ibot: int,
    itop: int,
    jbot: int,
    jtop: int,
    kbot: int,
    ktop: int,
    basis_type: str = "cubic_lite",
    do_xyz: tuple[bool, bool, bool] = (True, True, True),
    axis_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    use_penalty: bool = False,
    pen_fac: float = 0.033333,
    base_clip: tuple[float, float] | None = None,
    source_clip: tuple[float, float] | None = None,
    blok_index_vol: Tensor | None = None,
    nblok: int = 0,
) -> bool:
    """Optimize the warp over one patch (serial, for lev=0 and edge cases)."""
    nx, ny, nz = state.nx, state.ny, state.nz

    ibot = max(0, min(ibot, nx - 1))
    itop = max(0, min(itop, nx - 1))
    jbot = max(0, min(jbot, ny - 1))
    jtop = max(0, min(jtop, ny - 1))
    kbot = max(0, min(kbot, nz - 1))
    ktop = max(0, min(ktop, nz - 1))

    nxh = itop - ibot + 1
    nyh = jtop - jbot + 1
    nzh = ktop - kbot + 1
    n_voxels = nxh * nyh * nzh

    if nxh < 5 and nyh < 5 and nzh < 5:
        state.patches_skipped += 1
        return False

    w_patch = weight[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1]
    m_patch = mask[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1]
    n_masked = int(m_patch.sum().item())
    w_sum = float(w_patch.sum().item())
    w_avg = float(weight[mask > 0].mean().item()) if (mask > 0).any() else 1.0

    if n_masked < 0.333 * n_voxels or w_sum < 0.166 * n_voxels * w_avg:
        state.patches_skipped += 1
        return False

    basis, half_widths, param_max = _get_basis_config(basis_type, nxh, nyh, nzh, device)
    n_basis_per_dim = basis.shape[0]

    active_dims = [d for d in range(3) if do_xyz[d]]
    n_active_params = len(active_dims) * n_basis_per_dim
    n_total_params = 3 * n_basis_per_dim

    if n_masked < 5 * n_active_params:
        state.patches_skipped += 1
        return False

    b_local = base[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1].reshape(-1)
    w_local = weight[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1].reshape(-1)

    if b_local.max() == b_local.min():
        state.patches_skipped += 1
        return False

    # Blok local-Pearson (lpc/lpa) is scored on this single patch (B=1) so odd
    # boundary patches match the batched path; other methods use INCOR.
    use_blok_serial = config.cost_method in ("lpc", "lpa")
    incor = None
    blok_prep_s = None
    if use_blok_serial:
        blok_idx_s = blok_index_vol[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1].reshape(-1)[
            None, :
        ]
        blok_prep_s = prepare_blok_pairs(blok_idx_s, nblok)
        _blok_value_s = lpc_value_pairs if config.cost_method == "lpc" else lpa_value_pairs
    else:
        incor = IncrementalCorrelation(method=config.cost_method)
        if base_clip is not None and source_clip is not None:
            incor.set_clips(base_clip, source_clip)
        weight_for_fixed = weight.clone()
        weight_for_fixed[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1] = 0.0
        incor.add_fixed(
            base.reshape(-1),
            state.warped_source.reshape(-1),
            weight_for_fixed.reshape(-1),
        )

    pen_external = 0.0
    if use_penalty:
        je_global, se_global = compute_hexahedron_energy(state.xd, state.yd, state.zd)
        je_ext = je_global.clone()
        se_ext = se_global.clone()
        je_ext[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1] = 0.0
        se_ext[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1] = 0.0
        pen_external = float((je_ext + se_ext).sum().item())

    global_xd = state.xd
    global_yd = state.yd
    global_zd = state.zd

    # Pre-compute coordinate grids (reuse across evaluations)
    kk_p, jj_p, ii_p = torch.meshgrid(
        torch.arange(nzh, dtype=torch.float32, device=device),
        torch.arange(nyh, dtype=torch.float32, device=device),
        torch.arange(nxh, dtype=torch.float32, device=device),
        indexing="ij",
    )

    def cost_function(params: Tensor) -> float:
        full_params = torch.zeros(n_total_params, device=device)
        idx = 0
        for dim_i in active_dims:
            offset = dim_i * n_basis_per_dim
            scale = axis_weights[dim_i]
            full_params[offset : offset + n_basis_per_dim] = (
                params[idx : idx + n_basis_per_dim] * scale
            )
            idx += n_basis_per_dim

        hxd, hyd, hzd = evaluate_patch_warp(basis, full_params, half_widths, do_xyz)
        hxd_3d = hxd.reshape(nzh, nyh, nxh)
        hyd_3d = hyd.reshape(nzh, nyh, nxh)
        hzd_3d = hzd.reshape(nzh, nyh, nxh)

        xq = (ibot + ii_p + hxd_3d).clamp(0, nx - 1)
        yq = (jbot + jj_p + hyd_3d).clamp(0, ny - 1)
        zq = (kbot + kk_p + hzd_3d).clamp(0, nz - 1)

        axd_interp = trilinear_interpolate(
            global_xd, xq.reshape(-1), yq.reshape(-1), zq.reshape(-1)
        ).reshape(nzh, nyh, nxh)
        ayd_interp = trilinear_interpolate(
            global_yd, xq.reshape(-1), yq.reshape(-1), zq.reshape(-1)
        ).reshape(nzh, nyh, nxh)
        azd_interp = trilinear_interpolate(
            global_zd, xq.reshape(-1), yq.reshape(-1), zq.reshape(-1)
        ).reshape(nzh, nyh, nxh)

        ah_xd = hxd_3d + axd_interp
        ah_yd = hyd_3d + ayd_interp
        ah_zd = hzd_3d + azd_interp

        src_x = (ah_xd + ii_p + ibot).clamp(-0.499, nx - 0.501)
        src_y = (ah_yd + jj_p + jbot).clamp(-0.499, ny - 0.501)
        src_z = (ah_zd + kk_p + kbot).clamp(-0.499, nz - 0.501)

        warped_vals = trilinear_interpolate(
            source, src_x.reshape(-1), src_y.reshape(-1), src_z.reshape(-1)
        )

        m_flat = m_patch.reshape(-1).float()
        warped_vals = warped_vals * m_flat

        if use_blok_serial:
            corr = float(
                _blok_value_s(
                    b_local[None], warped_vals[None], w_local[None], blok_prep_s, config.lpc_ppow
                )[0]
            )
        else:
            # incor is built exactly when `not use_blok_serial`, this branch's
            # condition; it's a captured closure variable so ty can't narrow
            # it across the outer `if use_blok_serial` the way it would inline.
            assert incor is not None
            corr = incor.evaluate(b_local, warped_vals, w_local)
        cost = -corr

        if use_penalty:
            from .penalty import compute_penalty

            pen = compute_penalty(ah_xd, ah_yd, ah_zd, pen_fac, pen_external)
            cost += pen

        return cost

    best_params, best_cost = optimize_warp_params_torch(
        cost_function,
        n_active_params,
        param_max,
        device,
        max_iter=8 * n_active_params + 31,
    )

    # Apply optimized parameters
    full_params = torch.zeros(n_total_params, device=device)
    idx = 0
    for dim_i in active_dims:
        offset = dim_i * n_basis_per_dim
        scale = axis_weights[dim_i]
        full_params[offset : offset + n_basis_per_dim] = (
            best_params[idx : idx + n_basis_per_dim] * scale
        )
        idx += n_basis_per_dim

    hxd, hyd, hzd = evaluate_patch_warp(basis, full_params, half_widths, do_xyz)
    hxd_3d = hxd.reshape(nzh, nyh, nxh)
    hyd_3d = hyd.reshape(nzh, nyh, nxh)
    hzd_3d = hzd.reshape(nzh, nyh, nxh)

    xq = (ibot + ii_p + hxd_3d).clamp(0, nx - 1)
    yq = (jbot + jj_p + hyd_3d).clamp(0, ny - 1)
    zq = (kbot + kk_p + hzd_3d).clamp(0, nz - 1)

    axd_interp = trilinear_interpolate(
        global_xd, xq.reshape(-1), yq.reshape(-1), zq.reshape(-1)
    ).reshape(nzh, nyh, nxh)
    ayd_interp = trilinear_interpolate(
        global_yd, xq.reshape(-1), yq.reshape(-1), zq.reshape(-1)
    ).reshape(nzh, nyh, nxh)
    azd_interp = trilinear_interpolate(
        global_zd, xq.reshape(-1), yq.reshape(-1), zq.reshape(-1)
    ).reshape(nzh, nyh, nxh)

    ah_xd = hxd_3d + axd_interp
    ah_yd = hyd_3d + ayd_interp
    ah_zd = hzd_3d + azd_interp

    state.xd[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1] = ah_xd
    state.yd[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1] = ah_yd
    state.zd[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1] = ah_zd

    src_x = (ah_xd + ii_p + ibot).clamp(-0.499, nx - 0.501)
    src_y = (ah_yd + jj_p + jbot).clamp(-0.499, ny - 0.501)
    src_z = (ah_zd + kk_p + kbot).clamp(-0.499, nz - 0.501)

    warped_patch = trilinear_interpolate(
        source, src_x.reshape(-1), src_y.reshape(-1), src_z.reshape(-1)
    ).reshape(nzh, nyh, nxh)

    state.warped_source[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1] = warped_patch
    state.cost = best_cost
    state.patches_done += 1

    if config.verb >= 2:
        print(
            f"     {basis_type} patch {ibot}..{itop} {jbot}..{jtop} {kbot}..{ktop}"
            f" : cost={best_cost:.5f}"
        )

    return True


def _qwarp_autobox(weight: Tensor, afni: bool) -> tuple[int, int, int, int, int, int]:
    """The box the patch ladder is built on. ``afni``: 3dQwarp's ``MRI_autobbox``
    on the weight (nonzero, cluster, peel, cluster; no clip), which can drop thin
    weight that a plain nonzero box keeps."""
    if afni:
        from .autobox import autobox_bounds

        try:
            return autobox_bounds(weight, clip=False)
        except ValueError:
            pass  # an empty weight: fall back to the whole volume below
    return _autobox(weight)


def _autobox(weight: Tensor) -> tuple[int, int, int, int, int, int]:
    """Find bounding box of nonzero weights."""
    nz, ny, nx = weight.shape
    nonzero = (weight > 0).nonzero(as_tuple=True)

    if len(nonzero[0]) == 0:
        return 0, nx - 1, 0, ny - 1, 0, nz - 1

    imin = int(nonzero[2].min().item())
    imax = int(nonzero[2].max().item())
    jmin = int(nonzero[1].min().item())
    jmax = int(nonzero[1].max().item())
    kmin = int(nonzero[0].min().item())
    kmax = int(nonzero[0].max().item())

    return imin, imax, jmin, jmax, kmin, kmax
