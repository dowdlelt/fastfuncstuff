"""Symmetric Normalization (SyN) nonlinear registration on the GPU.

A second nonlinear-registration backend alongside :mod:`fastfuncstuff.processing.warp`
(the AFNI-3dQwarp engine). This one implements ANTs-style **SyN**: dense displacement
fields, fluid + elastic Gaussian regularization, and the defining *symmetric midpoint*
formulation. Where 3dQwarp optimizes shrinking overlapping patches, SyN drives two
half-transforms that meet the fixed and moving images at a common midpoint, which makes
the registration inverse-consistent (registering F->M yields the inverse of M->F) and
yields a free inverse warp plus the two halfway warps.

Algorithm (greedy SyN, as shipped by ANTs ``antsRegistration -t SyN[...]``):

  Maintain two displacement fields on the *middle* grid, each with a maintained inverse:
    phi_f : middle -> fixed   (inverse inv_f : fixed -> middle)
    phi_m : middle -> moving  (inverse inv_m : moving -> middle)

  Per iteration, at the current pyramid level:
    1. Pull fixed/moving to the middle:  Fmid = F(phi_f),  Mmid = M(phi_m).
    2. Evaluate the image metric between Fmid and Mmid and take its gradient w.r.t.
       *both* half-fields (one backward pass over a symmetric cost gives the two
       symmetric updates automatically).
    3. Fluid regularization: Gaussian-smooth the update fields (``update_var``).
    4. Step: phi_f += s*u_f, phi_m += s*u_m, normalized so the max step is ``grad_step``.
    5. Elastic regularization: Gaussian-smooth the total fields (``total_var``, default 0).
    6. Invertibility: recompute each inverse and re-derive the forward from it (the
       symmetrizing step that keeps both fields diffeomorphic and inverse-consistent).
    7. Axis constraints: zero the X/Y/Z component of every field for -noX/Y/Zdis.

  Final moving->fixed warp (to resample moving into fixed space) = inv_f then phi_m.
  Inverse (fixed->moving)                                         = inv_m then phi_f.

Displacement convention matches the rest of the project (see ``processing/interp.py``):
output voxel ``(i,j,k)`` samples its source at ``(i+xd, j+yd, k+zd)`` in **voxel units**.

The image metric is evaluated through PyTorch autograd, so the project's existing cost
primitives (``cost.lpa_correlation`` / ``cost.lpc_correlation`` / ``cost.pearson_correlation``)
plug in as SyN metrics with no new gradient math; CC and MSE are expressed in the same
differentiable form. See ``../fmri_wiki/concepts/SyN.md``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from fastfuncstuff.memory import plan_nonlinear_memory
from fastfuncstuff.units import voxel_scale
from fastfuncstuff.utils import _prefers_cuda_batching

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover - tqdm is a hard dep in practice
    _tqdm = None

from .ants_metrics import (
    ANTS_METRICS,
    ants_intensities,
    ants_update,
    combine_updates,
    rest_at_zero,
)
from .bspline_field import BSplineFieldSmoother, mesh_for_knots
from .cost import (
    LocalCorrelationCPU,
    _fused_on_cpu,
    _packed_lpa_correlation,
    _packed_lpc_correlation,
    _separable_smooth_3d,
    _smoothed_weighted_moments_3d,
    pearson_correlation,
)
from .interp import (
    _grid_sample_3d,
    batched_interp_3ch_multi,
    warp_image,
)
from .mask import cross_fill_no_data
from .nwarpforge import NonlinearWarp, compose_warp_then_warp
from .penalty import HPEN_CUT, compute_jacobian_energy, penalty_energy

if TYPE_CHECKING:
    from fastfuncstuff.viz.warp_movie import WarpMovieRecorder

_EPS = 1e-6

# A displacement field as a (xd, yd, zd) triple, each (nz, ny, nx) in voxel units.
Field = tuple[Tensor, Tensor, Tensor]
Knots = float | tuple[int, int, int]

# Bit flags shared with the qwarp engine's warp_flags (no-displacement per axis).
NO_X_DISP = 1
NO_Y_DISP = 2
NO_Z_DISP = 4

# The engine's own short names, plus everything the shared registry declares
# differentiable. One list, so a metric added to the registry is immediately
# available to optimise with and not only to score.
_ENGINE_METRICS = ("cc", "lpa", "lpc", "pearson", "mse")


def _all_metrics() -> tuple[str, ...]:
    from .metrics import differentiable_metrics

    return tuple(dict.fromkeys((*_ENGINE_METRICS, *differentiable_metrics())))


METRICS = _all_metrics()

# mi and demons exist only as ANTs' update fields, so only SyN can run them; METRICS is
# shared with the optical-flow engine, which needs a differentiable cost.
SYN_METRICS = tuple(dict.fromkeys((*METRICS, *ANTS_METRICS)))


# The fold guard's own target: the flow/SyN solvers damp an update wherever the
# prospective det(J) would fall below this, and refuse to snapshot an iterate whose
# minimum is under it. Declared here rather than in `warpqc` -- which is the module
# that has to interpret it -- because warpqc imports from optiwarp which imports
# from here, so this is the bottom of that chain.
FOLD_GUARD_FLOOR = 0.05


@dataclass
class SynConfig:
    """Configuration for the SyN engine.

    The defaults are antsRegistration's SyN stage as antsRegistrationSyN.sh runs it --
    ``-t SyN[0.1,3,0] -m CC[f,m,1,4] -c [100x70x50x20,1e-6,10] -f 8x4x2x1 -s 3x2x1x0vox``
    -- in ANTs' own units, and the engine follows ITK's SyNImageRegistrationMethod step
    for step (see ../fmri_wiki/concepts/SyN.md, "Parity with antsRegistration": Dice
    0.6237 against ANTs' 0.6240 on 48 NIREP pairs, transported-label agreement 0.981).
    :data:`LEGACY_SYN` holds the engine as it was before that, for callers whose
    settings were tuned against it.
    """

    metric: str = "cc"
    """Image metric: 'cc' (neighborhood cross-correlation, the ANTs SyN default),
    'lpa'/'lpc' (the project's local Pearson costs; lpc is NOT the cross-contrast choice
    for a free warp -- it bends the brain outline, 22-30 mm on synthetic identity pairs;
    use 'ngf' or 'mind'),
    'pearson' (global), or 'mse' (squared difference, same-modality sanity)."""

    cc_radius: int = 4
    """Neighborhood half-width (voxels) for the CC metric; window is (2r+1)^3."""

    mi_bins: int = 32
    """Histogram bins for the 'mi' metric: the last number of ANTs' MI[f,m,1,32]."""

    axis_weight: tuple[float, float, float] = (1.0, 1.0, 1.0)
    """How much of the metric's force along x, y, z is kept (ANTs -g 1x1x0). Applied before
    the update is smoothed and scaled, so 0.5 is not half the motion: it is half the pull
    against the other axes. The warp_flags switch an axis off altogether."""

    metric_weight: float = 1.0
    """Weight of the main pair when there are further :class:`SynChannel` pairs."""

    winsorize: tuple[float, float] = (0.0, 1.0)
    """Quantiles both images are clipped at before the metric sees them (ANTs -w; (0, 1)
    clips nothing). The written image is not clipped."""

    histogram_match: bool = False
    """Match the moving image's histogram to the fixed one's for the metric (ANTs -u 1)."""

    lpa_sigma: float = 4.0
    """Neighborhood size (voxels) for the lpa/lpc metrics (Gaussian sigma or box radius)."""

    lpa_kernel: str = "gauss"
    """Neighborhood kernel for lpa/lpc: 'gauss' or 'box'."""

    grad_step: float = 0.1
    """Max per-iteration displacement (voxels of the level) after update-field
    normalization: ANTs' SyN[gradientStep]. Smaller is safer, larger converges faster."""

    update_var: float | tuple[float, ...] = 3.0
    """Fluid regularization: the **variance** (voxels^2) of the Gaussian smoothing the
    per-iteration update field -- ANTs' SyN[,updateFieldVarianceInVoxelSpace], same units
    (ITK passes it to ``GaussianOperator::SetVariance``), so 3 is sigma 1.732. Until
    2026-11-26 this was a sigma; old values square to the new ones. A single value
    applies to every level; a per-level tuple (one per shrink factor) overrides it.

    Note the units already do most of the work: it is in **voxels of the level's
    own grid**, so a constant value is 4x the physical sigma at shrink=4 that it is
    at shrink=1. The physical smoothing therefore scales with the pyramid for free, which
    is why ANTs specifies this in voxel space and holds it constant. Per-level control
    is an extension over that, for the case where coarse and fine levels genuinely want
    different priors -- the coarse-level regularisation is what was carrying the quality
    on NIREP na02->na01 -- not a correction to it."""

    total_var: float | tuple[float, ...] = 0.0
    """Elastic regularization: variance (voxels^2) of the Gaussian smoothing the
    accumulated field, 0 = off -- ANTs' SyN[,,totalFieldVarianceInVoxelSpace]. Scalar or
    per-level, as :attr:`update_var`. (A sigma until 2026-11-26.)

    Measured on NIREP na02->na01, a constant 1-2 here is badly counterproductive
    (LNCC 0.374 against 0.549): it re-smooths the *accumulated* field on every
    iteration, so the warp decays as fast as it is built. If it is useful at all it will
    be at one level, which is what the per-level form is for."""

    update_knots: Knots = 0.0
    """Smooth the update field with a B-spline lattice instead, as ANTs' BSplineSyN[,26]:
    the knot distance at the first level in voxels, or the spans per axis (x, y, z) there.
    Halved (doubled) at every level. 0 = the Gaussian of :attr:`update_var`."""

    total_knots: Knots = 0.0
    """The same for the accumulated field, in place of :attr:`total_var`."""

    spline_order: int = 3

    shrink_factors: tuple[int, ...] = (8, 4, 2, 1)
    """Per-level isotropic downsample factor (ANTs -f). Coarse-to-fine."""

    smoothing_sigmas: tuple[float, ...] = (3.0, 2.0, 1.0, 0.0)
    """Per-level Gaussian pre-smoothing sigma in voxels (ANTs -s ...vox)."""

    iterations: tuple[int, ...] = (100, 70, 50, 20)
    """Per-level iteration **ceiling** -- ANTs' -c, whose default this is.

    The note below is from the legacy engine (:data:`LEGACY_SYN`, ceiling 300x210x120),
    whose stop rule could not fire on a steady descent; ITK's rule
    (:attr:`convergence_rule`) does, and ANTs' own ceilings apply.

    Deliberately set about 3x higher than the level actually needs, because this is
    not a quality knob to be tuned: too few iterations is always wrong, and too many
    is free. Early stopping ends a level once its cost has flattened, and best-iterate
    restore means even exhaustion cannot return a worse warp than the minimum seen. So
    the only thing a low ceiling can do is cut a level off while it is still improving.

    That was not hypothetical. At the previous default of (100, 70, 40) the finest
    level ran to its cap of 40 and stopped; given room it ran 47 and kept improving —
    the shipped default was starving it, invisibly, because a level that hits its cap
    looks exactly like one that finished. Raising the ceiling cost 15% of the runtime
    on that pair and nothing at all on the flow engine, which stopped at [12, 14, 37]
    either way.

    If :attr:`~formwarp.LevelStats.starved` ever comes back true, this is too low.
    """

    invert_iters: int = 8
    """Fixed-point iterations for displacement-field inversion."""

    invert_step_tol: float = 0.05
    """Final fixed-point correction (voxels) above which the inverse is not trusted.

    The iteration contracts or it does not; outside the contraction radius the per-sweep
    correction stops shrinking rather than the answer slowly improving, so a large final
    step means more sweeps would not have helped. Used to skip the symmetrization round
    trip, whose input is that inverse."""

    convergence_window: int = 10
    """Iterations in the trailing window used to detect convergence (ANTs -c
    convergenceWindowSize). The window's cost trend (slope) decides when a level
    has stopped improving. Set <=0 to disable early stopping (run all iterations)."""

    convergence_threshold: float = 1e-6
    """Convergence slope threshold (ANTs -c convergenceThreshold). A level stops
    once the (range-normalized) downward slope of cost over the window falls below
    this — i.e. the cost has flattened. Larger = stop sooner."""

    best_patience: int = 0
    """Stop a level once the kept (best legal) cost has not improved for this many
    iterations; 0 (the default) disables it.

    Opt-in because it is not result-preserving on real data. The level returns the best
    *legal* iterate (:attr:`fold_aware_best`), and on T1 -> MNI fits legality flickers:
    the worst half-field voxel's det(J) wanders around :attr:`jac_floor` (and around
    zero) while the image cost falls smoothly, so iterates go illegal and come back
    legal *and better* -- after gaps of up to 80 iterations at shrink 2 (MNI unit 615:
    +0.044 lpa lost at any patience <= 30). It is the right stop when legality is
    monotone (e.g. with :attr:`fold_guard` on); see ``illegal_iters`` in the level log."""

    fold_penalty: float = 0.0
    """Strength of the **soft** anti-folding penalty added to the cost; 0 (ANTs: none)
    disables it. The legacy engine defaulted to 0.033333.

    AFNI's ``IW3D_load_energy`` penalty (``processing/penalty.py``, shared with qwarp's
    ``-penfac``), and the default because forbidding folds outright is the wrong shape
    of answer. Its deadband is what makes it right here: ``je = (det(J) - 1)^2`` against
    ``HPEN_CUT = 1.0``, so a voxel costs nothing until it has inverted or more than
    doubled in volume. Compressing a large ventricle to a small one is anatomy, not a
    defect, and this leaves it free -- ``det(J) = 1e-4`` is not charged at all, while
    ``det(J) < 0`` is. Being differentiable, it steers the update rather than vetoing
    it, so it can discourage the streaks of folded field that make an unconstrained warp
    useless without ever being able to wedge a level.

    For reference, ANTs SyN has no fold control whatsoever -- its update is
    ``field += update * gradstep`` followed by a Gaussian smooth, and regularization is
    the whole mechanism. AFNI's soft penalty is the middle road, and it is the one we
    already had a primitive for."""

    guard_floor: float = FOLD_GUARD_FLOOR
    """``det(J)`` the hard guard holds each half-field to, when :attr:`fold_guard` is on.

    At the default this is the fold threshold, so the guard does what its name says and
    only stops actual inversion. Raised, it stops being a fold guard and becomes a
    **compression limit** -- and that turns out to be the more useful thing on
    same-modality data. On NIREP na02->na01, ``guard_floor=0.3`` (no voxel may compress
    past 3.3x) scores LNCC 0.615 against 0.549 for the penalty alone, because
    near-conformality is a good prior for matching one brain to another. It is a bad
    prior wherever real anatomy compresses hard -- a large ventricle matched to a small
    one -- which is exactly why it is a knob and not a default.

    Note this is a limit on *volume change*, not on validity: a warp is perfectly legal
    below it. Anything at or under :attr:`jac_floor` is what is actually broken."""

    guard_refuses: bool = False
    """Whether the hard guard may drop a step outright, or only damp it locally.

    Refusing throws away the whole step, including every part of it that was fine;
    damping backs off only around the voxels at fault. Measured on NIREP na02->na01 at
    ``guard_floor=0.3``, refusing cost LNCC 0.520 against 0.587 for damping alone, and
    damping still ended with zero folded voxels and min det(J) +0.144 -- so the refusal
    was buying nothing it did not already have. Both levels converge without it and
    neither does with it.

    Kept as a knob because the argument for refusing is real where a fold is genuinely
    inadmissible: damping is best-effort and can leave harm behind, refusing cannot."""

    fold_guard: float = 0.0
    """Per-round shrink (0..1) applied by the **hard** local damping; 0 turns it off.

    Off by default. A hard guard is the right tool when a fold is genuinely inadmissible
    -- ``ffs_blipflip``'s single-axis distortion fields, say -- and the wrong default
    everywhere else: measured on NIREP na02->na01, guarding at ``invert_floor`` fought
    47,788 voxels of legitimate compression (1.08% of the brain, which routinely
    compresses more than 3.4x) to prevent 13 actual folds, and in doing so throttled the
    finest level to a standstill. Enable it deliberately, per case.

    SyN has no fold control at all other than ``update_var``/``total_var``, which are
    global: the only way to stop a handful of voxels inverting was to blur the entire
    field, paying fit everywhere for a defect in a few places. This tests each half
    field's Jacobian before accepting a step and halves the step only in the
    neighbourhood that would breach :attr:`invert_floor`. When nothing would, it costs
    two determinants per iteration and changes nothing."""

    jac_floor: float = FOLD_GUARD_FLOOR
    """``det(J)`` at or below which a field counts as folded.

    This is the shared *definition* -- the same number optiwarp and warpqc report
    against -- and it decides legality (:attr:`fold_aware_best`), not how hard the
    guard damps. The guard works to the stricter :attr:`invert_floor`, because a field
    that merely avoids folding is still one the inverter cannot handle. Judged on each
    half field rather than on the composed warp: the halves are what
    ``invert_displacement_field`` has to invert, and an inverted half is where a folded
    composite comes from."""

    fold_damp_rounds: int = 6
    """Maximum local-damping retries per iteration before the step is refused."""

    invert_floor: float = 0.3
    """``det(J)`` the SyN loop keeps its half-fields above: the fold guard damps to
    this, and the symmetrization round trip is discarded if it lands below it.

    Deliberately stricter than :attr:`jac_floor`, because it answers a different
    question. ``jac_floor`` asks "has this field folded" -- the reportable property,
    shared with the other solvers and with warpqc. This asks "can
    :func:`invert_displacement_field` still invert it", which SyN needs of *every*
    iterate, because it re-derives both halves from their inverses each time round.

    The fixed-point iteration ``e(x) = -d(x + e(x))`` contracts only while
    ``max|grad d| < 1``, and past that
    more iterations buy nothing at all -- measured residuals of 0.02 voxels at
    ``max|grad d|=0.75`` against 7.2 voxels at 2.25, unchanged from 8 sweeps to 64.
    Non-folding is the weaker condition, so a field the fold guard is perfectly happy
    with can still come back from ``invert(invert(.))`` wrecked.

    That is not hypothetical either: on NIREP na02->na01 at level 2, one round trip
    took min det(J) from 0.477 to 0.195 with the fold guard reporting no damping
    whatsoever, and the next iteration folded outright and never recovered. See
    :attr:`~LevelStats.sym_rejected`.

    Damping the *step* to the same floor is the other half of that. Guarding on
    ``jac_floor`` let the metric walk each half-field down to 0.05 and park it there --
    a floor used as a target -- which is both the un-invertible regime above and thin
    enough that the trilinear resize onto the next level alone (0.0503 -> 0.0450) put
    it under, handing the finer level a field that was illegal before its first step.
    """

    metric_gradient: str = "auto"
    """How the update field is computed: 'exact', 'local', or 'auto' (local for the metrics
    ANTs has -- cc, mi, mse, demons -- and exact for every other).

    'exact' is the autograd gradient of the windowed-CC cost: every voxel collects a
    term from each of the (2r+1)^3 windows that contain it. 'local' is what ANTs'
    ``antsRegistration`` does (ITK ``ANTSNeighborhoodCorrelationImageToImageMetricv4``):
    only the window centred on the voxel, times the central-difference gradient of the
    warped image. ``ants_metrics.py`` has the same for ANTs' other metrics.

    The difference matters because the update is normalised by its maximum. Measured on
    NIREP na16 -> na09 at identity, the exact gradient peaks outside the brain, at
    13,600x its in-brain mean at shrink 8 (ANTs' local form: 19x), so after scaling the
    brain hardly moves."""

    step_norm: str = "per_half"
    """How the step is scaled to :attr:`grad_step`: 'joint' (the largest combined
    two-half displacement is grad_step) or 'per_half' (each half's largest is
    grad_step, as ITK's ``SyNImageRegistrationMethod::ScaleUpdateField`` does). With
    symmetric halves 'joint' moves each by up to 1/sqrt(2) as far."""

    update_rule: str = "compose"
    """'additive': ``phi += step``, inverses re-derived by :attr:`inverter`. 'compose':
    ITK ``SyNImageRegistrationMethod`` -- each half's *inverse* (image -> middle) has
    the other image's scaled update composed onto it, ``D(x) + u(x + D(x))``, and the
    half is re-derived by inverting that (requires ``inverter='itk'``)."""

    inverter: str = "itk"
    """'fixed_point': :attr:`invert_iters` undamped sweeps from ``-d``, round trip kept
    only if it converged and did no harm. 'itk': ITK ``InvertDisplacementFieldImageFilter``
    as SyN calls it -- warm-started from the previous inverse, damped (0.75 then 0.5,
    per-voxel capped), up to 20 sweeps until max error 0.1 or mean 0.001 voxel, zero on
    the volume faces -- and the forward always re-derived from the inverse."""

    pin_boundary: bool = True
    """Zero the smoothed update field on the volume faces, as ITK's
    ``GaussianSmoothDisplacementField`` does whenever its variance is positive."""

    convergence_rule: str = "itk"
    """'window': :func:`_convergence_value` (the window normalised by its own range, so
    it never fires on a steady descent). 'itk': ITK ``WindowConvergenceMonitoringFunction``
    -- the window divided by the level's running total of |cost| and the end slope of a
    straight-line fit over it, which does fire on a descent that has slowed. ANTs on
    NIREP na16 -> na09 stopped at 27/100 and 29/70 iterations by it."""

    pyramid: str = "itk"
    """Level grids. 'corners': ceil(n / f) voxels stretched so the first and last land on
    the full grid's first and last, and each level warps its own shrunk images. 'itk':
    ITK ``ShrinkImageFilter`` geometry, as antsRegistration uses -- floor(n / f) voxels
    at spacing exactly f, centred -- and, as ``DownsampleImagesForMetricDerivatives``
    does, every iteration samples the *full-resolution* smoothed images at the level's
    displaced points (zero outside). Interpolating the shrunk image instead matches ANTs
    at identity and drifts from it as soon as the points move (measured: 9% larger
    displacement after three level-1 iterations)."""

    image_kernel: str = "recursive"
    """Blur of the images before each level: 'recursive' is ITK's
    ``SmoothingRecursiveGaussianImageFilter``, a fourth-order recursion that only comes
    close to a Gaussian (0.2% rms); 'sampled' is a truncated sampled Gaussian, nearer the
    true one. The difference is visible in the warp: 0.08 mm on a NIREP pair at 2 mm."""

    field_kernel: str = "discrete"
    """Kernel for the update/total field smoothing: 'sampled' (a sampled Gaussian of
    sigma ``update_var``) or 'discrete' (ITK ``GaussianOperator``: the discrete Gaussian
    exp(-t) I_n(t) with variance t = sigma^2, cut at 0.001 lost mass, which is what ITK
    SyN smooths with). The discrete kernel is peakier -- centre 0.243 against 0.230 at
    variance 3 -- so the max-normalised step comes out ~4% shorter."""

    restore_best: bool = False
    """Return each level's lowest-cost (legal) iterate. False returns the last one, as
    ITK SyN does."""

    fold_aware_best: bool = True
    """Require a state to be fold-free before it can become the best-so-far. Without
    it the snapshot is decided by the image metric alone, and folding *improves* the
    image metric — so the mechanism that makes over-running safe selects the folded
    state."""

    void_guard: float = 1.0
    """Strength (0..1) of the no-data-boundary guard: how much of the void-normal
    component of each update is removed near a coverage boundary. 0 disables it.
    Only has an effect when the caller supplies coverage masks."""

    warp_flags: int = 0
    """Bit flags: 1=no-x-disp, 2=no-y-disp, 4=no-z-disp (matches qwarp)."""

    final_interp: str = "wsinc5"
    """Interpolation kernel for the final warped output (reuses warp_image's kernels,
    like 3dQwarp's final pass). Estimation iterations always use linear interpolation."""

    verb: int = 1
    """Verbosity (0=quiet, 1=normal, 2=detailed)."""


LEGACY_SYN: dict = {
    "grad_step": 0.25,
    "update_var": 9.0,  # sigma 3
    "total_var": 0.0,
    "shrink_factors": (4, 2, 1),
    "smoothing_sigmas": (2.0, 1.0, 0.0),
    "iterations": (300, 210, 120),
    "fold_penalty": 0.033333,
    "metric_gradient": "exact",
    "step_norm": "joint",
    "update_rule": "additive",
    "inverter": "fixed_point",
    "pin_boundary": False,
    "convergence_rule": "window",
    "pyramid": "corners",
    "image_kernel": "sampled",
    "field_kernel": "sampled",
    "restore_best": True,
}
"""The engine before ANTs parity (2026-11-26), as :class:`SynConfig` overrides --
``replace(SynConfig(), **LEGACY_SYN)``, or ``ffs_formwarp -style legacy``. For callers
whose settings were chosen against it (autoproc's nonlinear steps)."""


_LOCAL_METRICS = ("cc", *ANTS_METRICS)


def _uses_local_gradient(config: SynConfig) -> bool:
    return config.metric_gradient == "local" or (
        config.metric_gradient == "auto" and config.metric in _LOCAL_METRICS
    )


@dataclass
class SynChannel:
    """A further image pair driving the same warp, as another ``-m`` does for ANTs."""

    fixed: Tensor
    """(nz, ny, nx) on the base grid."""

    moving: Tensor
    """(nz, ny, nx) on the base grid, aligned with the main moving image."""

    metric: str = "cc"
    """'cc', 'mi', 'mse' or 'demons'."""

    weight: float = 1.0
    """Share of the force, against :attr:`SynConfig.metric_weight` and the other channels."""

    cc_radius: int = 4
    mi_bins: int = 32


# ---------------------------------------------------------------------------
# Small primitives
# ---------------------------------------------------------------------------


def _warp_diff(
    source: Tensor,
    xd: Tensor,
    yd: Tensor,
    zd: Tensor,
    voxel_grid: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Differentiable linear warp: output[p] = source[p + d(p)].

    A grad-friendly companion to :func:`interp.warp_image_linear` (which masks
    out-of-bounds samples in place and is meant for the non-autograd path). Here we
    rely on grid_sample's border padding so the whole thing stays in the autograd
    graph w.r.t. the displacement fields.
    """
    if (
        source.device.type == "cpu"
        and source.dtype == xd.dtype == yd.dtype == zd.dtype == torch.float32
        and not source.requires_grad
        and not torch.compiler.is_compiling()
    ):
        from .numba_kernels import WarpLinearCPU

        return WarpLinearCPU.apply(source, xd, yd, zd)
    if (
        source.device.type == "mps"
        and source.dtype == torch.float32
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in (source, xd, yd, zd)))
    ):
        from ..metal_kernels import warp_image_metal

        return warp_image_metal(source, (xd, yd, zd), replicate=True)
    nz, ny, nx = source.shape
    device = source.device
    dtype = source.dtype
    if voxel_grid is None:
        kk, jj, ii = torch.meshgrid(
            torch.arange(nz, dtype=dtype, device=device),
            torch.arange(ny, dtype=dtype, device=device),
            torch.arange(nx, dtype=dtype, device=device),
            indexing="ij",
        )
    else:
        kk, jj, ii = voxel_grid
    x = ii + xd
    y = jj + yd
    z = kk + zd
    gx = 2.0 * x / (nx - 1) - 1.0 if nx > 1 else x * 0.0
    gy = 2.0 * y / (ny - 1) - 1.0 if ny > 1 else y * 0.0
    gz = 2.0 * z / (nz - 1) - 1.0 if nz > 1 else z * 0.0
    grid = torch.stack([gx, gy, gz], dim=-1)[None]
    vol5d = source[None, None]
    return _grid_sample_3d(vol5d, grid)[0, 0]


def _local_cc_cost(a: Tensor, b: Tensor, radius: int, weight: Tensor) -> Tensor:
    """ANTs neighborhood cross-correlation as a differentiable scalar (lower=better).

    Local windowed CC over a (2r+1)^3 box, summed (the N-per-window factor cancels
    out of ``cov^2/(varA*varB)``), so we compute it from normalized box means. The
    autograd gradient of this is the exact local-CC update field that the fluid
    smoothing then regularizes.

    The window statistics are **weighted**. Weighting only the outer sum decides which
    windows count but not what goes into one, so a window near the edge of the mask
    still averages in everything the mask was meant to exclude: the no-data void, and
    the air beside the brain. Both wreck the gradient exactly where the deformation is
    largest -- a void cross-filled from the other image correlates perfectly and
    inflates the local CC, so real misalignment in the rest of the window produces a
    weak update, and the tissue at the boundary refuses to move. Accumulating every
    box under ``w`` instead means a boundary window measures only its valid part: full
    drive from the real tissue, nothing from the void or the air. With ``w`` constant
    this is algebraically identical to the unweighted form.
    """
    moments = _smoothed_weighted_moments_3d(a, b, weight, float(radius), "box")
    wn = moments[0].clamp(min=_EPS)
    am = moments[1] / wn
    bm = moments[2] / wn
    cov = moments[5] / wn - am * bm
    va = (moments[3] / wn - am * am).clamp(min=_EPS)
    vb = (moments[4] / wn - bm * bm).clamp(min=_EPS)
    cc = cov * cov / (va * vb)  # in [0, 1], higher = better
    return -(weight * cc).sum() / weight.sum().clamp(min=_EPS)


_LOCAL_CC_EPS = 2.220446049250313e-16


def _itk_gradient(vol: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """(gx, gy, gz) as ITK's metrics take them at a voxel centre.

    ``CentralDifferenceImageFunction::Evaluate`` interpolates half a voxel to either side
    and gives up (zero) when a side is outside the image, whose extent is
    ``[-0.5, n - 0.5)``: closed below, open above. So the first face has half its one-sided
    difference and the last face has nothing. The faces themselves never move, but the
    smoothing carries that force inwards, and on a coarse grid it is worth 3% of the cost
    within a few steps."""
    gz = torch.zeros_like(vol)
    gy = torch.zeros_like(vol)
    gx = torch.zeros_like(vol)
    if vol.shape[0] > 1:
        gz[1:-1] = 0.5 * (vol[2:] - vol[:-2])
        gz[0] = 0.5 * (vol[1] - vol[0])
    if vol.shape[1] > 1:
        gy[:, 1:-1] = 0.5 * (vol[:, 2:] - vol[:, :-2])
        gy[:, 0] = 0.5 * (vol[:, 1] - vol[:, 0])
    if vol.shape[2] > 1:
        gx[..., 1:-1] = 0.5 * (vol[..., 2:] - vol[..., :-2])
        gx[..., 0] = 0.5 * (vol[..., 1] - vol[..., 0])
    return gx, gy, gz


def _tilt(axes: np.ndarray | None, sizes: Sequence[float] | None) -> np.ndarray | None:
    """ITK's view of a tilted grid: ``Q[d, i]``, how many "voxels" along scanner axis ``d``
    one voxel along ``i`` is, or None where that is one for one.

    ``axes`` has the voxel axes as columns in scanner space. ITK measures a vector by its
    scanner components, each over the voxel size of the grid axis *of the same number*. For
    a tilted scan with uneven voxels that is no length anyone would choose, and for a
    sagittal one it divides by the wrong axis's size; ANTs' step and its inversion follow it."""
    if axes is None:
        return None
    s = np.asarray(sizes if sizes is not None else (1.0, 1.0, 1.0), dtype=np.float64)
    q = np.asarray(axes, dtype=np.float64) * s[None, :] / s[:, None]
    a = np.abs(q)
    whole = np.abs(a - np.round(a)).max() < 1e-5 and (np.round(a).sum(0) == 1).all()
    return None if whole and (np.round(a).sum(1) == 1).all() else q


def _tilted_gradient(vol: Tensor, tilt: np.ndarray) -> Field:
    """:func:`_itk_gradient` of a tilted grid. ITK steps half a voxel along the *scanner's*
    axes and interpolates there, so its gradient is not ours turned: it is a little smoother.
    Returned along the voxel axes, on the same scale."""
    step = 0.5 * np.linalg.inv(tilt)
    if vol.device.type == "cpu" and not torch.compiler.is_compiling():
        from .numba_kernels import tilted_gradient_cpu

        return tilted_gradient_cpu(vol, step, tilt.T)
    if vol.device.type == "mps" and vol.dtype == torch.float32:
        from ..metal_kernels import tilted_gradient_metal

        return tilted_gradient_metal(vol, step, tilt.T)
    nz, ny, nx = vol.shape
    zz, yy, xx = torch.meshgrid(
        *(torch.arange(n, dtype=vol.dtype, device=vol.device) for n in vol.shape), indexing="ij"
    )
    out = [torch.zeros_like(vol) for _ in range(3)]
    for d in range(3):
        sides, inside = [], torch.ones_like(vol, dtype=torch.bool)
        for sign in (1.0, -1.0):
            at = [g + sign * float(o) for g, o in zip((xx, yy, zz), step[:, d], strict=True)]
            for p, n in zip(at, (nx, ny, nz), strict=True):
                inside &= (p >= -0.5 - _FACE) & (p < n - 0.5 - _FACE)
            grid = torch.stack(
                [2 * p / max(n - 1, 1) - 1 for p, n in zip(at, (nx, ny, nz), strict=True)], -1
            )
            sides.append(
                F.grid_sample(
                    vol[None, None], grid[None], padding_mode="border", align_corners=True
                )
            )
        diff = (sides[0] - sides[1])[0, 0] * inside
        for i in range(3):
            out[i] += float(tilt[d, i]) * diff
    return out[0], out[1], out[2]


# A step that ends exactly on a face is a coin toss of rounding in ITK; ours is always the same.
_FACE = 1e-6


def _box_sum_3d_separable(stack: Tensor, radius: int) -> Tensor:
    """Exact zero-padded 3-D box sum over ``(1, C, D, H, W)`` via three 1-D passes.

    Replaces O(k^3) 3-D avg_pool3d (729 taps at r=4) with 3x1-D passes (27 taps,
    8.7x faster on Metal, bit-exact to CPU). Uses cat on depth when D < k to avoid
    torch 2.14 MPS depth-only F.pad trap.
    """
    if radius <= 0:
        return stack
    k = 2 * radius + 1
    out = stack
    for dim, ksize, pad3 in (
        (2, (k, 1, 1), (radius, 0, 0)),
        (3, (1, k, 1), (0, radius, 0)),
        (4, (1, 1, k), (0, 0, radius)),
    ):
        if out.shape[dim] >= k:
            out = F.avg_pool3d(out, ksize, stride=1, padding=pad3) * float(k)
        else:
            zshape = list(out.shape)
            zshape[dim] = radius
            zeros = out.new_zeros(zshape)
            out = F.avg_pool3d(torch.cat((zeros, out, zeros), dim=dim), ksize, stride=1) * float(k)
    return out


def _local_cc_update(
    f: Tensor,
    m: Tensor,
    weight: Tensor,
    radius: int,
    n_box: Tensor | None = None,
    tilt: np.ndarray | None = None,
    scratch: dict | None = None,
) -> tuple[Tensor, Field, Field]:
    """ANTs' neighbourhood-CC value and its centre-window update fields for both halves.

    Window sums are over the in-bounds voxels only (zero padding plus a count), as ANTs'
    scan does. Per voxel, the moving half gets
    ``2 sFM / (sFF sMM) * (f~ - sFM / sMM * m~) * grad(m)`` and the fixed half the same
    with the roles swapped -- the derivative of the voxel's own window, ignoring the
    other windows it belongs to. Returns ``(cost, u_fixed, u_moving)``, cost = -mean r^2
    over weighted voxels, a degenerate (flat) window counting as r^2 = 1 like ANTs.

    The images are on [0, 1] (:func:`ants_metrics.ants_intensities`) with their background at
    exactly 0 (:func:`ants_metrics.rest_at_zero`), because "flat" is an absolute variance and
    the blurred background sits right at it: a threshold that followed the images' own
    maximum moved with every step and cost 0.03 mm.

    ``tilt`` (:func:`_tilt`) takes the gradients ITK's way on a tilted grid. ``scratch``: one
    dict for a run of calls lets the CPU keep its working memory.
    """

    def tilted(out: tuple[Tensor, Field, Field]) -> tuple[Tensor, Field, Field]:
        # The fused kernels leave each half's factor in x, for these gradients.
        if tilt is None:
            return out
        cost, (cf, _, _), (cm, _, _) = out
        gf, gm = _tilted_gradient(f, tilt), _tilted_gradient(m, tilt)
        return cost, (cf * gf[0], cf * gf[1], cf * gf[2]), (cm * gm[0], cm * gm[1], cm * gm[2])

    bare = tilt is not None
    if f.device.type == "cpu" and not torch.compiler.is_compiling():
        from .numba_kernels import local_cc_update_cpu

        return tilted(
            local_cc_update_cpu(f, m, weight, radius, _LOCAL_CC_EPS, n_box, bare, scratch)
        )
    if f.device.type == "mps" and f.dtype == torch.float32:
        from ..metal_kernels import local_cc_update_metal

        return tilted(local_cc_update_metal(f, m, weight, radius, _EPS, _LOCAL_CC_EPS, n_box, bare))

    w = weight
    wf = w * f
    wm = w * m
    if n_box is None:
        stack = torch.stack((w, wf, wm, wf * f, wm * m, wf * m))[None]
        sums = _box_sum_3d_separable(stack, radius)[0]
        n, sf, sm, sff, smm, sfm = sums.unbind(0)
    else:
        stack = torch.stack((wf, wm, wf * f, wm * m, wf * m))[None]
        sums = _box_sum_3d_separable(stack, radius)[0]
        n = n_box
        sf, sm, sff, smm, sfm = sums.unbind(0)
    n_safe = n.clamp(min=_EPS)
    mean_f, mean_m = sf / n_safe, sm / n_safe
    vff = sff - sf * mean_f
    vmm = smm - sm * mean_m
    vfm = sfm - sf * mean_m
    # ANTs' tests: a window's r^2 is 1 unless |sFF sMM| > eps, and its derivative is zero
    # unless sFF > eps and sMM > eps, with eps the double epsilon.
    thr = _LOCAL_CC_EPS
    ok = (vff > thr) & (vmm > thr) & (w > 0)
    raw_prod = vff * vmm
    prod = raw_prod.clamp(min=torch.finfo(f.dtype).tiny)
    # Require both variances positive: float32 cancellation on a flat bright window
    # can make vff slightly negative while vmm > 0, giving raw_prod < 0 with
    # |raw_prod| > thr, which previously clamped prod to tiny (~1e-38)
    # and blew r^2 up to ~1e13.
    r2_ok = (vff > 0) & (vmm > 0) & (raw_prod > thr)
    r2 = torch.where(r2_ok, vfm * vfm / prod, torch.ones_like(prod))
    common = 2.0 * vfm / prod
    fa, ma = f - mean_f, m - mean_m
    zero = torch.zeros_like(f)
    coef_m = torch.where(ok, common * (fa - vfm / vmm.clamp(min=thr) * ma), zero)
    coef_f = torch.where(ok, common * (ma - vfm / vff.clamp(min=thr) * fa), zero)
    gmx, gmy, gmz = _itk_gradient(m) if tilt is None else _tilted_gradient(m, tilt)
    gfx, gfy, gfz = _itk_gradient(f) if tilt is None else _tilted_gradient(f, tilt)
    valid = (w > 0) & (n > 0)
    cost = -(r2 * valid).sum() / valid.sum().clamp(min=1)
    return (
        cost,
        (coef_f * gfx, coef_f * gfy, coef_f * gfz),
        (coef_m * gmx, coef_m * gmy, coef_m * gmz),
    )


def _fused_local_corr_args(
    a: Tensor, metric: str, cc_radius: int, lpa_sigma: float, lpa_kernel: str
) -> tuple[float, str] | None:
    """(extent, kernel) for :class:`cost.LocalCorrelationCPU` when it serves ``metric``
    here -- cc and lpa, float32 on the CPU, outside torch.compile -- else None."""
    if a.device.type != "cpu" or a.dtype != torch.float32 or torch.compiler.is_compiling():
        return None
    if metric == "cc":
        return float(cc_radius), "box"
    if metric == "lpa":
        return float(lpa_sigma), lpa_kernel
    return None


def image_metric(
    a: Tensor,
    b: Tensor,
    weight: Tensor,
    metric: str = "cc",
    cc_radius: int = 4,
    lpa_sigma: float = 4.0,
    lpa_kernel: str = "gauss",
    smoothed_weight: Tensor | None = None,
) -> Tensor:
    """Scalar image metric (lower = better) between two same-grid images.

    All metrics route through autograd-friendly ops, so the project's existing cost
    primitives serve directly as registration metrics (SyN update fields here, and
    convergence monitoring for the optical-flow engine).
    """
    fused = _fused_local_corr_args(a, metric, cc_radius, lpa_sigma, lpa_kernel)
    if fused is not None:
        return LocalCorrelationCPU.apply(a, b, weight, smoothed_weight, *fused, metric)
    if metric == "cc":
        return _local_cc_cost(a, b, cc_radius, weight)
    if metric == "mse":
        return (weight * (a - b) ** 2).sum() / weight.sum().clamp(min=_EPS)
    if metric == "lpa":
        return -_packed_lpa_correlation(a, b, weight, lpa_sigma, lpa_kernel)
    if metric == "lpc":
        return -_packed_lpc_correlation(a, b, weight, lpa_sigma, lpa_kernel)
    if metric == "pearson":
        return -pearson_correlation(a.reshape(-1), b.reshape(-1), weight.reshape(-1))
    # Anything else is looked up in the shared registry, so a metric declared
    # differentiable there is optimisable here without being re-listed. Imported
    # lazily: metrics.py reaches back into this module for the LNCC kernel, and a
    # module-level import would close the loop.
    from .metrics import METRICS as _REG
    from .metrics import differentiable_cost

    if metric in _REG:
        return differentiable_cost(metric, a, b, weight, cc_radius=cc_radius)
    raise ValueError(f"unknown metric {metric!r}; choose from {METRICS}")


def _pad_linear1(vol: Tensor) -> Tensor:
    """Pad a volume by one voxel on all six faces, by linear extrapolation.

    Chosen so a central difference taken across the pad reproduces the one-sided
    difference ``penalty.py:_central_diff_batched`` uses at a face: with the pad set to
    ``2*v0 - v1``, ``0.5*(v1 - pad) == v1 - v0``. Singleton axes
    are constant, matching the dense derivative's zero on those axes.
    """
    for dim in (-3, -2, -1):
        n = vol.shape[dim]
        if n == 1:
            lo = hi = vol.narrow(dim, 0, 1)
        else:
            lo = 2.0 * vol.narrow(dim, 0, 1) - vol.narrow(dim, 1, 1)
            hi = 2.0 * vol.narrow(dim, n - 1, 1) - vol.narrow(dim, n - 2, 1)
        vol = torch.cat((lo, vol, hi), dim=dim)
    return vol


def _gather_linear1_patches(vol: Tensor, centres: Tensor) -> Tensor:
    """Gather 3x3x3 patches with exactly the sequential linear-pad arithmetic.

    The eight source values per patch sample are tiny compared with padding full
    fields for ~100 offenders. Evaluate z, then y, then x extrapolation: expanding
    a corner into one weighted sum would reassociate rounding. A singleton axis
    is constant, matching the zero derivative in the dense penalty primitive.
    """
    step = torch.arange(-1, 2, device=centres.device)
    offsets = torch.stack(torch.meshgrid(step, step, step, indexing="ij"), dim=-1)
    neighbours = centres[:, None, :] + offsets.reshape(1, 27, 3)
    indices = []
    outside = []
    for axis, n in enumerate(vol.shape):
        coord = neighbours[..., axis]
        edge = coord.clamp(0, n - 1)
        other = torch.where(coord < 0, 1, n - 2).clamp(0, n - 1)
        indices.append(torch.stack((edge, other), dim=-1))
        outside.append(((coord < 0) | (coord >= n)) & (n > 1))
    z, y, x = indices
    values = vol[z[..., :, None, None], y[..., None, :, None], x[..., None, None, :]]
    values = torch.where(
        outside[0][..., None, None],
        2.0 * values[..., 0, :, :] - values[..., 1, :, :],
        values[..., 0, :, :],
    )
    values = torch.where(
        outside[1][..., None], 2.0 * values[..., 0, :] - values[..., 1, :], values[..., 0, :]
    )
    values = torch.where(outside[2], 2.0 * values[..., 0] - values[..., 1], values[..., 0])
    return values.reshape(-1, 3, 3, 3)


def _fold_penalty(fields: Field, config: SynConfig) -> Tensor:
    """AFNI's warp-distortion energy for one half-field, as a differentiable scalar.

    Reuses ``penalty.py`` -- the same primitive behind qwarp's ``-penfac`` -- rather
    than growing a second notion of what a bad warp looks like. The ``^0.25`` on the
    total pairs with the 4th power inside :func:`penalty_energy` so that one dominant
    voxel contributes its excess directly: the result behaves as a soft maximum over the
    worst offender, not an average over every voxel that merely deformed.
    """

    # The deadband makes this gradient extremely sparse and there is no point paying for
    # it densely. Measured at the finest level on NIREP na02->na01, the penalty is
    # nonzero on every iteration but owes on a mean of 106 voxels out of 19.7M (max
    # 1,396) -- and a dense autograd pass costs 236 ms against 50 ms for the forward
    # alone, so 4.8x of the work exists to differentiate voxels that contribute exactly
    # zero. Find the offenders without a graph, then rebuild the penalty differentiably
    # on 3x3x3 patches around just those.
    f0 = fields[0]
    if f0.device.type == "cpu" and f0.dtype == torch.float32 and not torch.compiler.is_compiling():
        from .numba_kernels import jacobian_cpu

        owing_mask = jacobian_cpu(*fields, cut=HPEN_CUT)[1]
        assert owing_mask is not None
        owing = torch.nonzero(owing_mask, as_tuple=False)
    else:
        with torch.no_grad():
            je, se = compute_jacobian_energy(*(f.detach() for f in fields))
            owing = torch.nonzero(penalty_energy(je, se) > 0, as_tuple=False)
        del je, se
    if owing.numel() == 0:
        # Routed through every field, so the graph shape does not depend on the data --
        # a bare zero would detach the penalty on the iterations it costs nothing (most
        # of them at the coarse levels) and autograd would then reject the unused leaf.
        return (fields[0].sum() + fields[1].sum() + fields[2].sum()) * 0.0

    # A central difference reaches one voxel, so a 3x3x3 patch is all the Jacobian at
    # the centre depends on -- taken from a linearly extrapolated pad, so that a face
    # voxel gets the same one-sided difference the dense path gives it. Clamping instead
    # (replicate padding) halves the derivative there, and on a field whose extremes sit
    # at the edges that is most of the penalty.
    patches = [_gather_linear1_patches(f, owing) for f in fields]

    # Same formulas as the dense path, on (N, 3, 3, 3): only the centre voxel of each
    # patch has a true central difference, and the centre is the one we asked about.
    je, se = compute_jacobian_energy(*patches)
    total = penalty_energy(je[:, 1, 1, 1], se[:, 1, 1, 1]).sum()
    # ``x ** 0.25`` has an infinite derivative at zero, so the clamp is needed to keep
    # the backward finite -- but on its own it leaves a constant floor on the cost for a
    # warp that owes nothing. Gating on the indicator removes the floor and keeps the
    # gradient at zero exactly where the energy is (every voxel inside the deadband
    # contributes no gradient anyway).
    return config.fold_penalty * total.clamp(min=_EPS) ** 0.25 * (total > 0)


def _metric_cost(
    a: Tensor, b: Tensor, weight: Tensor, config: SynConfig, smoothed_weight: Tensor | None = None
) -> Tensor:
    """SyN-config wrapper around :func:`image_metric`."""
    return image_metric(
        a,
        b,
        weight,
        metric=config.metric,
        cc_radius=config.cc_radius,
        lpa_sigma=config.lpa_sigma,
        lpa_kernel=config.lpa_kernel,
        smoothed_weight=smoothed_weight,
    )


_DISCRETE_GAUSS_CACHE: dict[tuple[float, str, torch.dtype, float], Tensor] = {}


def _discrete_gaussian_kernel(
    variance: float, device: torch.device, dtype: torch.dtype, max_error: float = 0.001
) -> Tensor:
    """ITK ``GaussianOperator::GenerateCoefficients``: exp(-t) I_n(t) by the Bessel
    recurrence, out to where the kept mass reaches ``1 - max_error``, normalised."""
    key = (float(variance), str(device), dtype, float(max_error))
    cached = _DISCRETE_GAUSS_CACHE.get(key)
    if cached is not None:
        return cached
    t = torch.tensor(variance, dtype=torch.float64)
    coeff = [float(torch.special.i0e(t)), float(torch.special.i1e(t))]
    total = coeff[0] + 2.0 * coeff[1]
    i = 2
    while total < 1.0 - max_error:
        nxt = coeff[i - 2] - 2.0 * (i - 1) / variance * coeff[i - 1]
        if nxt <= 0.0:
            break
        coeff.append(nxt)
        total += 2.0 * nxt
        i += 1
    full = coeff[:0:-1] + coeff
    out = torch.tensor(full, dtype=torch.float64).div_(total).to(device=device, dtype=dtype)
    if len(_DISCRETE_GAUSS_CACHE) > 64:
        _DISCRETE_GAUSS_CACHE.clear()
    _DISCRETE_GAUSS_CACHE[key] = out
    return out


_RECURSIVE_GAUSS_CACHE: dict[tuple, Tensor] = {}


def _recursive_gaussian_kernel(sigma: float, device: torch.device, dtype: torch.dtype) -> Tensor:
    """The impulse response of ITK's ``RecursiveGaussianImageFilter`` (order zero).

    ITK runs a causal and an anticausal fourth-order recursion (Deriche's coefficients as
    Farneback and Westin 2006 fitted them), each started as if the edge value went on for
    ever. That is a convolution with this symmetric kernel on a replicated edge, which
    runs on any device; it is cut where the response is below 1e-9 of its peak."""
    key = (float(sigma), str(device), dtype)
    cached = _RECURSIVE_GAUSS_CACHE.get(key)
    if cached is not None:
        return cached
    a1, b1, w1, l1 = 1.3530, 1.8151, 0.6681, -1.3932
    a2, b2, w2, l2 = -0.3531, 0.0902, 2.0787, -1.3732
    s1, c1, e1 = math.sin(w1 / sigma), math.cos(w1 / sigma), math.exp(l1 / sigma)
    s2, c2, e2 = math.sin(w2 / sigma), math.cos(w2 / sigma), math.exp(l2 / sigma)
    num = [
        a1 + a2,
        e2 * (b2 * s2 - (a2 + 2 * a1) * c2) + e1 * (b1 * s1 - (a1 + 2 * a2) * c1),
        2 * e1 * e2 * ((a1 + a2) * c2 * c1 - b1 * c2 * s1 - b2 * c1 * s2)
        + a2 * e1 * e1
        + a1 * e2 * e2,
        e2 * e1 * e1 * (b2 * s2 - a2 * c2) + e1 * e2 * e2 * (b1 * s1 - a1 * c1),
    ]
    den = [
        -2 * (e2 * c2 + e1 * c1),
        4 * c2 * c1 * e1 * e2 + e1 * e1 + e2 * e2,
        -2 * c1 * e1 * e2 * e2 - 2 * c2 * e2 * e1 * e1,
        e1 * e1 * e2 * e2,
    ]
    half: list[float] = []
    for i in range(max(8, math.ceil(16.0 * sigma))):
        h = num[i] if i < 4 else 0.0
        half.append(h - sum(d * half[i - 1 - j] for j, d in enumerate(den) if i - 1 - j >= 0))
    full = torch.tensor(half[:0:-1] + half, dtype=torch.float64)
    out = (full / full.sum()).to(device=device, dtype=dtype)
    if len(_RECURSIVE_GAUSS_CACHE) > 64:
        _RECURSIVE_GAUSS_CACHE.clear()
    _RECURSIVE_GAUSS_CACHE[key] = out
    return out


def _blur(volumes: Field | tuple[Tensor], kernel: Tensor) -> tuple[Tensor, ...]:
    """Each volume correlated with one symmetric ``kernel`` along its three axes, edges
    repeated; an axis one voxel long is left alone."""
    from .cost import _conv1d_along_axis

    if _fused_on_cpu(*volumes):
        from .volume_cpu import smooth3d_cpu

        taps = kernel.to(torch.float64).numpy()
        axes = [taps if n > 1 else None for n in volumes[0].shape]
        return tuple(torch.from_numpy(smooth3d_cpu(v.contiguous().numpy(), axes)) for v in volumes)
    vol = torch.stack(volumes)[None]
    for axis in (2, 3, 4):
        if vol.shape[axis] > 1:
            vol = _conv1d_along_axis(vol, kernel, axis, len(volumes))
    return vol[0].unbind(0)


def _smooth_image(vol: Tensor, sigma: float, kernel: str = "sampled") -> Tensor:
    """Blur one image for a pyramid level (no-op if sigma<=0)."""
    if sigma <= 0:
        return vol
    if kernel != "recursive":
        return _separable_smooth_3d(vol, sigma)
    return _blur((vol,), _recursive_gaussian_kernel(sigma, vol.device, vol.dtype))[0]


def _smooth_field(
    xd: Tensor, yd: Tensor, zd: Tensor, sigma: float, kernel: str = "sampled"
) -> Field:
    """Gaussian-smooth each component of a displacement field (no-op if sigma<=0)."""
    if sigma <= 0:
        return xd, yd, zd
    if kernel == "discrete":
        k = _discrete_gaussian_kernel(sigma * sigma, xd.device, xd.dtype)
        x, y, z = _blur((xd, yd, zd), k)
        return x, y, z
    if xd.device.type == "cpu":  # one at a time there: a bank only adds a copy
        return tuple(_separable_smooth_3d(c, sigma) for c in (xd, yd, zd))  # type: ignore[return-value]
    packed = torch.stack((xd, yd, zd), dim=0)[None]
    smoothed = _separable_smooth_3d(packed, sigma, kernel_type="gauss")[0]
    return smoothed[0], smoothed[1], smoothed[2]


def _regularize_field(field: Field, sigma: float, config: SynConfig) -> Field:
    """One Gaussian regularization of an update or total field, as the style asks.

    With the ITK pieces on this is ``GaussianSmoothDisplacementField``: below a variance
    of 0.5 the smoothed field is mixed back with the unsmoothed one, ``1 - v/0.5`` of the
    former, and the volume faces are set to zero. Both apply to either field, and only when
    there is a variance at all."""
    if sigma <= 0:
        return field
    out = _smooth_field(*field, sigma, config.field_kernel)
    variance = sigma * sigma
    if config.field_kernel == "discrete" and variance < 0.5:
        keep = 1.0 - variance / 0.5
        out = (
            torch.lerp(field[0], out[0], keep),
            torch.lerp(field[1], out[1], keep),
            torch.lerp(field[2], out[2], keep),
        )
    return _zero_faces(out, inplace=True) if config.pin_boundary else out


def _void_guard_field(cover: Tensor, sigma: float = 2.0) -> tuple[Tensor, ...] | None:
    """Local outward normal of a no-data region, plus a band weight around it.

    Returns ``(nx, ny, nz, band)`` on ``cover``'s grid, or None if there is no void.

    The point is that the constraint at a coverage boundary is **directional**, and
    treating it isotropically throws away good deformation. Where a slab of missing
    data sits below the brain, motion *down into it* is the artifact -- but an in-plane
    shift along that same boundary is perfectly legitimate anatomy, and often exactly
    what the registration needs. ``-noZdis`` gets this right by accident when the void
    happens to be axis-aligned and nothing else in the volume needs z. Deriving the
    normal from the coverage mask itself gets it right in general: it constrains the
    one direction that reaches into the void, wherever the boundary is and however it
    is oriented, and leaves the two tangential directions completely free.

    The band weight is the normalized gradient magnitude, so the constraint is
    strongest exactly at the boundary and fades smoothly to nothing in the interior --
    no hard cutoff to tune, and identically zero for a volume with full coverage.
    """
    c = _separable_smooth_3d(cover.float(), sigma, kernel_type="gauss")
    gz, gy, gx = torch.gradient(c)  # array dims are (z, y, x)
    mag = torch.sqrt(gx * gx + gy * gy + gz * gz)
    peak = mag.max()
    if float(peak) < _EPS:
        return None  # fully covered: nothing to guard against
    inv = 1.0 / mag.clamp(min=_EPS)
    return gx * inv, gy * inv, gz * inv, (mag / peak).clamp(0.0, 1.0)


def _apply_void_guard(xd: Tensor, yd: Tensor, zd: Tensor, guard, strength: float) -> Field:
    """Remove the void-normal component of an update field, scaled by the band weight."""
    nx, ny, nz, band = guard
    k = strength * band * (xd * nx + yd * ny + zd * nz)
    return xd - k * nx, yd - k * ny, zd - k * nz


def _apply_axis_flags(xd: Tensor, yd: Tensor, zd: Tensor, flags: int) -> Field:
    """Zero the X/Y/Z displacement component per the no-disp bit flags."""
    if flags & NO_X_DISP:
        xd = torch.zeros_like(xd)
    if flags & NO_Y_DISP:
        yd = torch.zeros_like(yd)
    if flags & NO_Z_DISP:
        zd = torch.zeros_like(zd)
    return xd, yd, zd


def invert_displacement_field(
    xd: Tensor,
    yd: Tensor,
    zd: Tensor,
    n_iter: int = 8,
    voxel_grid: tuple[Tensor, Tensor, Tensor] | None = None,
    *,
    return_step: bool = False,
) -> tuple[Tensor, ...]:
    """Approximate inverse of a displacement field by fixed-point iteration.

    For a field ``d`` (output->source), the inverse ``e`` satisfies
    ``e(x) = -d(x + e(x))``. Iterating from ``e0 = -d`` converges for the smooth,
    small-to-moderate fields SyN produces. Sampling uses trilinear interpolation.

    ``return_step`` appends the size of the final sweep's correction. It is free --
    both iterates are already in hand -- and it is the honest convergence signal: the
    iteration contracts only while ``max|grad d| < 1``, and outside that the step stops
    shrinking instead of the result getting slowly better.
    """
    if xd.device.type == "cpu" and xd.dtype == torch.float32 and not torch.compiler.is_compiling():
        from .numba_kernels import invert_displacement_field_cpu

        ex, ey, ez, step = invert_displacement_field_cpu(xd, yd, zd, n_iter)
        return (ex, ey, ez, step) if return_step else (ex, ey, ez)
    nz, ny, nx = xd.shape
    device = xd.device
    if voxel_grid is None:
        kk, jj, ii = torch.meshgrid(
            torch.arange(nz, dtype=torch.float32, device=device),
            torch.arange(ny, dtype=torch.float32, device=device),
            torch.arange(nx, dtype=torch.float32, device=device),
            indexing="ij",
        )
    else:
        kk, jj, ii = voxel_grid
    ex = -xd
    ey = -yd
    ez = -zd
    field = torch.stack([xd, yd, zd], dim=0)[None]
    step = torch.zeros((), device=device, dtype=xd.dtype)
    # One sampling grid, refilled in place each sweep with the same arithmetic, in the
    # same order, as trilinear_interpolate_multi's normalisation -- so the result is
    # bit-identical to calling it. Its (N, C) return layout cost a transpose out and the
    # unbind here a transpose back, plus a dozen full-volume temporaries per sweep:
    # 0.28 s of a 0.47 s sweep on CPU at 193x229x193.
    n_points = nz * ny * nx
    grid = torch.empty((1, 1, 1, n_points, 3), device=device, dtype=xd.dtype)
    grid_cols = grid.view(n_points, 3)
    axes = ((ii, nx), (jj, ny), (kk, nz))
    for sweep in range(n_iter):
        for col, ((base, n), disp) in enumerate(zip(axes, (ex, ey, ez), strict=True)):
            g = grid_cols[:, col]
            g.copy_(base.reshape(-1)).add_(disp.reshape(-1))
            if n > 1:
                g.mul_(2.0).div_(n - 1).sub_(1.0)
            else:
                g.mul_(0.0)
        sampled = _grid_sample_3d(field, grid).reshape(3, nz, ny, nx)
        dx, dy, dz = sampled.unbind(0)
        if sweep == n_iter - 1:
            step = torch.maximum(
                torch.maximum((-dx - ex).abs().max(), (-dy - ey).abs().max()),
                (-dz - ez).abs().max(),
            )
        ex = -dx
        ey = -dy
        ez = -dz
    return (ex, ey, ez, step) if return_step else (ex, ey, ez)


def _sample_field_zeros(
    field: Field,
    xd: Tensor,
    yd: Tensor,
    zd: Tensor,
    voxel_grid: tuple[Tensor, Tensor, Tensor] | None = None,
    field_stacked: Tensor | None = None,
) -> Field:
    """Trilinear sample of a 3-component field at ``p + d(p)``, zero outside."""
    if xd.device.type == "cpu" and field_stacked is None and not torch.compiler.is_compiling():
        from .numba_kernels import sample_field_zeros_cpu

        return sample_field_zeros_cpu(field, xd, yd, zd)
    nz, ny, nx = xd.shape
    if voxel_grid is None:
        kk, jj, ii = torch.meshgrid(
            *(torch.arange(n, dtype=xd.dtype, device=xd.device) for n in (nz, ny, nx)),
            indexing="ij",
        )
    else:
        kk, jj, ii = voxel_grid
    norm = lambda c, n: 2.0 * c / (n - 1) - 1.0 if n > 1 else c * 0.0  # noqa: E731
    grid = torch.stack([norm(ii + xd, nx), norm(jj + yd, ny), norm(kk + zd, nz)], dim=-1)[None]
    src = field_stacked if field_stacked is not None else torch.stack(field)[None]
    out = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    return out[0], out[1], out[2]


def _zero_faces(field: Field, *, inplace: bool = False) -> Field:
    out = []
    for c in field:
        c = c if inplace else c.clone()
        c[0], c[-1] = 0.0, 0.0
        c[:, 0], c[:, -1] = 0.0, 0.0
        c[..., 0], c[..., -1] = 0.0, 0.0
        out.append(c)
    return out[0], out[1], out[2]


def _compose_update(
    update: Field,
    warping: Field,
    scale: float = 1.0,
    voxel_grid: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Field:
    """ITK ``ComposeDisplacementFieldsImageFilter``: ``w(x) + scale * u(x + w(x))``."""
    if warping[0].device.type == "mps" and warping[0].dtype == torch.float32:
        from ..metal_kernels import compose_field_metal

        return compose_field_metal(update, warping, scale)
    if warping[0].device.type == "cpu" and not torch.compiler.is_compiling():
        from .numba_kernels import compose_scaled_cpu

        return compose_scaled_cpu(update, warping, scale)
    s = _sample_field_zeros(update, *warping, voxel_grid=voxel_grid)
    x, y, z = (w + scale * c for w, c in zip(warping, s, strict=True))
    return x, y, z


def _ruler(tilt: np.ndarray | None) -> tuple[float, ...]:
    """``(xx, yy, zz, xy, xz, yz)`` such that a displacement's squared length, as ITK takes
    it on a tilted grid (:func:`_tilt`), is ``xx x^2 + ... + xy x y + ...``."""
    if tilt is None:
        return (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
    g = tilt.T @ tilt
    return tuple(float(v) for v in (*np.diag(g), 2 * g[0, 1], 2 * g[0, 2], 2 * g[1, 2]))


def _square_length(d: Field, ruler: tuple[float, ...]) -> Tensor:
    x, y, z = d
    a, b, c, ab, ac, bc = ruler
    if not (ab or ac or bc):
        return a * x**2 + b * y**2 + c * z**2
    return a * x**2 + b * y**2 + c * z**2 + ab * x * y + ac * x * z + bc * y * z


def _peak_length(d: Field, ruler: tuple[float, ...] = _ruler(None)) -> float:
    """Length of the longest vector of a field."""
    if d[0].device.type == "cpu":
        from .numba_kernels import field_peak_cpu

        return field_peak_cpu(d, ruler)
    if d[0].device.type == "mps" and d[0].dtype == torch.float32:
        from ..metal_kernels import field_peak_metal

        return field_peak_metal(d, ruler)
    return float(_square_length(d, ruler).max().sqrt())


def _invert_field_itk(
    d: Field,
    init: Field | None,
    max_iter: int = 20,
    mean_tol: float = 1e-3,
    max_tol: float = 0.1 * (1.0 - 1e-6),
    voxel_grid: tuple[Tensor, Tensor, Tensor] | None = None,
    ruler: tuple[float, ...] = _ruler(None),
) -> Field:
    """ITK ``InvertDisplacementFieldImageFilter`` with SyN's settings (see SynConfig.inverter).

    ``max_tol`` is ITK's 0.1 voxel a hair short, because SyN's usual step is also 0.1: the
    first inversion starts exactly on the tolerance, and rounding would pick between one
    sweep and two (7% of the first step). ANTs, in double precision, takes two."""
    if d[0].device.type == "cpu" and not torch.compiler.is_compiling():
        from .numba_kernels import invert_field_itk_cpu

        return invert_field_itk_cpu(d, init, max_iter, mean_tol, max_tol, ruler)
    if d[0].device.type == "mps" and d[0].dtype == torch.float32:
        from ..metal_kernels import invert_field_itk_metal

        return invert_field_itk_metal(d, init, max_iter, mean_tol, max_tol, ruler)
    nz, ny, nx = d[0].shape
    if voxel_grid is None:
        voxel_grid = torch.meshgrid(
            *(torch.arange(n, dtype=d[0].dtype, device=d[0].device) for n in (nz, ny, nx)),
            indexing="ij",
        )
    d_stacked = torch.stack(d)[None]
    e: Field = init if init is not None else (torch.zeros_like(d[0]),) * 3
    for it in range(max_iter):
        s = _sample_field_zeros(d, *e, voxel_grid=voxel_grid, field_stacked=d_stacked)
        cx, cy, cz = e[0] + s[0], e[1] + s[1], e[2] + s[2]
        norms = torch.sqrt(_square_length((cx, cy, cz), ruler))
        max_n, mean_n = torch.stack((norms.max(), norms.mean())).tolist()
        eps = 0.75 if it == 0 else 0.5
        factor = torch.where(
            norms > eps * max_n, eps * max_n / norms.clamp(min=1e-30), torch.ones_like(norms)
        )
        scale = eps * factor
        e = _zero_faces(
            (e[0] - scale * cx, e[1] - scale * cy, e[2] - scale * cz),
            inplace=True,
        )
        if max_n <= max_tol or mean_n <= mean_tol:
            break
    return e


def _invert_displacement_field_pair_batched(
    first: Field,
    second: Field,
    n_iter: int = 8,
    voxel_grid: tuple[Tensor, Tensor, Tensor] | None = None,
) -> tuple[Field, Field, Tensor]:
    """Invert two independent fields through one batched sampling stream."""
    nz, ny, nx = first[0].shape
    device = first[0].device
    if voxel_grid is None:
        kk, jj, ii = torch.meshgrid(
            torch.arange(nz, dtype=first[0].dtype, device=device),
            torch.arange(ny, dtype=first[0].dtype, device=device),
            torch.arange(nx, dtype=first[0].dtype, device=device),
            indexing="ij",
        )
    else:
        kk, jj, ii = voxel_grid

    fields = torch.stack((torch.stack(first), torch.stack(second)))
    kk, jj, ii = (coord.to(dtype=fields.dtype) for coord in (kk, jj, ii))
    ex, ey, ez = -fields[:, 0], -fields[:, 1], -fields[:, 2]
    step = torch.zeros((), device=fields.device, dtype=fields.dtype)
    for sweep in range(n_iter):
        sx = (ii.unsqueeze(0) + ex).reshape(2, 1, -1)
        sy = (jj.unsqueeze(0) + ey).reshape(2, 1, -1)
        sz = (kk.unsqueeze(0) + ez).reshape(2, 1, -1)
        dx, dy, dz = batched_interp_3ch_multi(fields, sx, sy, sz)
        nx_, ny_, nz_ = (
            -dx.reshape(2, nz, ny, nx),
            -dy.reshape(2, nz, ny, nx),
            -dz.reshape(2, nz, ny, nx),
        )
        # How far the last sweep still moved. A contraction has this shrinking towards
        # zero; a field outside the contraction radius has it stuck at some finite
        # size, which is the signal that iterating further is pointless.
        if sweep == n_iter - 1:
            step = torch.maximum(
                torch.maximum((nx_ - ex).abs().max(), (ny_ - ey).abs().max()),
                (nz_ - ez).abs().max(),
            )
        ex, ey, ez = nx_, ny_, nz_

    return (ex[0], ey[0], ez[0]), (ex[1], ey[1], ez[1]), step


def _invert_displacement_field_pair(
    first: Field,
    second: Field,
    n_iter: int = 8,
    voxel_grid: tuple[Tensor, Tensor, Tensor] | None = None,
) -> tuple[Field, Field, Tensor]:
    """Invert two fields using the measured implementation for their device.

    Also returns the size of the final fixed-point step, which is how far from
    converged the iteration still was. See :func:`_syn_level` for what reads it.
    """
    if _prefers_cuda_batching(first[0].device):
        return _invert_displacement_field_pair_batched(first, second, n_iter, voxel_grid)
    ax, ay, az, a_step = invert_displacement_field(
        *first, n_iter=n_iter, voxel_grid=voxel_grid, return_step=True
    )
    bx, by, bz, b_step = invert_displacement_field(
        *second, n_iter=n_iter, voxel_grid=voxel_grid, return_step=True
    )
    return (ax, ay, az), (bx, by, bz), torch.maximum(a_step, b_step)


# ---------------------------------------------------------------------------
# Multiresolution helpers
# ---------------------------------------------------------------------------


def _per_level(value: float | tuple[float, ...], n_levels: int, name: str) -> tuple[float, ...]:
    """Broadcast a scalar to every level, or check a per-level sequence's length."""
    if isinstance(value, (int, float)):
        return (float(value),) * n_levels
    out = tuple(float(v) for v in value)
    if len(out) != n_levels:
        raise ValueError(
            f"{name} has {len(out)} values but there are {n_levels} levels; give one "
            f"value for every shrink factor, or a single value for all of them"
        )
    return out


def _shrunk_shape(shape: tuple[int, int, int], factor: int) -> tuple[int, int, int]:
    nz, ny, nx = shape
    return (
        max(1, (nz + factor - 1) // factor),
        max(1, (ny + factor - 1) // factor),
        max(1, (nx + factor - 1) // factor),
    )


def _resize_volume(vol: Tensor, target: tuple[int, int, int]) -> Tensor:
    """Trilinear-resample a (nz,ny,nx) volume to ``target`` shape."""
    if tuple(vol.shape) == target:
        return vol
    out = F.interpolate(vol[None, None], size=target, mode="trilinear", align_corners=True)
    return out[0, 0]


def _resize_field(xd: Tensor, yd: Tensor, zd: Tensor, target: tuple[int, int, int]) -> Field:
    """Resample a displacement field to ``target`` and rescale displacements.

    Displacements are in voxel units, so a change of grid spacing scales each
    component by the per-axis size ratio.
    """
    nz, ny, nx = xd.shape
    tz, ty, tx = target
    if (nz, ny, nx) == target:
        return xd, yd, zd
    sx = (tx - 1) / (nx - 1) if nx > 1 else 1.0
    sy = (ty - 1) / (ny - 1) if ny > 1 else 1.0
    sz = (tz - 1) / (nz - 1) if nz > 1 else 1.0
    rx = _resize_volume(xd, target) * sx
    ry = _resize_volume(yd, target) * sy
    rz = _resize_volume(zd, target) * sz
    return rx, ry, rz


Factors = tuple[int, int, int]


def _axis_factors(factor: int, spacing: Sequence[float] | None) -> Factors:
    """The (z, y, x) shrink of one level, ANTs' ``CalculateShrinkFactorsPerDimension``.

    The finest axis takes the whole factor and each other one the factor that brings it
    nearest that voxel size (the smaller of two equals), so 2 x 2 x 5 mm at 4 becomes
    8 x 8 x 10 and not 8 x 8 x 20. ``spacing`` is (dx, dy, dz)."""
    if spacing is None:
        return factor, factor, factor
    sizes = [float(s) for s in spacing]
    fine = sizes.index(min(sizes))
    goal = sizes[fine] * factor
    out = []
    for n, s in enumerate(sizes):
        best = factor
        if n != fine:
            for f in range(factor - 1, 0, -1):
                if abs(s * f - goal) <= abs(s * best - goal):
                    best = f
        out.append(best)
    return out[2], out[1], out[0]


def _itk_level_shape(shape: tuple[int, int, int], factors: Factors) -> tuple[int, int, int]:
    nz, ny, nx = (max(1, n // f) for n, f in zip(shape, factors, strict=True))
    return nz, ny, nx


def _itk_sample(
    volumes: tuple[Tensor, ...], out_shape: tuple[int, int, int], step: Sequence[float]
) -> tuple[Tensor, ...]:
    """Trilinear samples of ``volumes`` on a centred grid of ``out_shape`` whose voxels are
    ``step`` (z, y, x) source voxels apart (border-clamped). The grids line up, so an axis at
    a time does it, and no position is rounded through grid_sample's -1 to 1."""

    def points(axis: int, index):
        n_src, n_out = volumes[0].shape[axis], out_shape[axis]
        return (n_src - 1) / 2.0 + (index - (n_out - 1) / 2.0) * step[axis]

    if _fused_on_cpu(*volumes):
        from .volume_cpu import resample_linear_cpu

        at = [points(a, np.arange(n)) for a, n in enumerate(out_shape)]
        return tuple(
            torch.from_numpy(resample_linear_cpu(v.contiguous().numpy(), at)) for v in volumes
        )
    out = torch.stack(volumes)
    for axis, n_out in enumerate(out_shape):
        last = out.shape[axis + 1] - 1
        p = points(axis, torch.arange(n_out, dtype=out.dtype, device=out.device)).clamp(0, last)
        i = p.floor()
        w = (p - i).view([-1 if a == axis else 1 for a in range(3)])
        i = i.long()
        out = torch.lerp(
            out.index_select(axis + 1, i), out.index_select(axis + 1, (i + 1).clamp(max=last)), w
        )
    return out.unbind(0)


def _level_positions(
    full_shape: Sequence[int], xd: Tensor, yd: Tensor, zd: Tensor, factors: Factors
) -> list[Tensor]:
    """Where a level grid's displaced points fall on the full grid, (z, y, x) in voxels."""
    out = []
    for ax, (n_src, n_out, d, f) in enumerate(
        zip(full_shape, xd.shape, (zd, yd, xd), factors, strict=True)
    ):
        shape = [1, 1, 1]
        shape[ax] = n_out
        idx = torch.arange(n_out, dtype=xd.dtype, device=xd.device).reshape(shape)
        out.append((n_src - 1) / 2.0 + (idx + d - (n_out - 1) / 2.0) * f)
    return out


def _warp_level_from_full(
    full: Tensor, xd: Tensor, yd: Tensor, zd: Tensor, factors: Factors, beyond: float = 0.0
) -> Tensor:
    """Sample a full-resolution image at an ITK level grid's points displaced by
    ``(xd, yd, zd)`` (level voxels), its edge value for half a voxel past it and
    ``beyond`` after that: ITK SyN's
    ``DownsampleImagesForMetricDerivatives`` resampling. Differentiable in the field."""
    if not torch.compiler.is_compiling() and not (
        torch.is_grad_enabled() and any(t.requires_grad for t in (full, xd, yd, zd))
    ):
        if full.device.type == "cpu":
            from .numba_kernels import warp_level_cpu

            return warp_level_cpu(full, xd, yd, zd, factors, beyond)
        if full.device.type == "mps" and full.dtype == torch.float32:
            from ..metal_kernels import warp_image_metal

            return warp_image_metal(full, (xd, yd, zd), factors, beyond=beyond)
    pos, inside = [], torch.ones_like(xd)
    for p, n in zip(_level_positions(full.shape, xd, yd, zd, factors), full.shape, strict=True):
        pos.append(2.0 * p / (n - 1) - 1.0 if n > 1 else p * 0.0)
        inside = inside * ((p >= -0.5) & (p < n - 0.5))
    grid = torch.stack([pos[2], pos[1], pos[0]], dim=-1)[None]
    out = F.grid_sample(
        full[None, None], grid, mode="bilinear", padding_mode="border", align_corners=True
    )[0, 0]
    return torch.where(inside > 0, out, beyond)


def _warp_mask(mask: Tensor, field: Field, factors: Factors) -> Tensor:
    """A full-grid mask at a level's displaced points: nearest voxel, halves upwards, and
    nothing outside the grid, as ITK resamples a metric mask at every step."""
    index = torch.zeros(field[0].shape, dtype=torch.long, device=mask.device)
    inside = torch.ones(field[0].shape, dtype=torch.bool, device=mask.device)
    for p, n in zip(_level_positions(mask.shape, *field, factors), mask.shape, strict=True):
        i = torch.floor(p + 0.5).long()
        inside &= (i >= 0) & (i < n)
        index = index * n + i.clamp(0, n - 1)
    return (mask.reshape(-1)[index] > 0) & inside


def _itk_to_level(vol: Tensor, factors: Factors) -> Tensor:
    shape: tuple[int, int, int] = tuple(vol.shape)  # type: ignore[assignment]
    return _itk_sample((vol,), _itk_level_shape(shape, factors), factors)[0]


def _itk_field_between(
    field: Field, have: Factors, want: Factors, full_shape: tuple[int, int, int]
) -> Field:
    """Move a level field (voxel units of its own grid) onto another ITK level grid."""
    target = _itk_level_shape(full_shape, want)
    if tuple(field[0].shape) == target and have == want:
        return field
    step = [w / h for w, h in zip(want, have, strict=True)]
    x, y, z = _itk_sample(field, target, step)
    return x / step[2], y / step[1], z / step[0]


# ---------------------------------------------------------------------------
# One pyramid level
# ---------------------------------------------------------------------------


@dataclass
class LevelStats:
    """What one pyramid level actually did — the telemetry behind ``-search``.

    Both engines run to an iteration cap, monitor a metric, and keep the best
    iterate rather than the last. That makes over-running *safe*, which is good, but
    it also makes it invisible: a level that found its answer at iteration 4 and then
    burned 96 more looks exactly like a level that needed all 100. Recording where
    the best iterate actually landed is what separates the two, and it turns "how
    many iterations should we use" from a guess into a reading:

    * ``best_iter`` far below ``iters_run`` — the level over-ran and fell back. The
      extra iterations bought nothing; the convergence test is too lax.
    * ``best_iter`` at the end with ``hit_cap`` — the level was starved. It was still
      improving when it ran out, so the cap is the binding constraint.
    """

    iters_run: int
    best_iter: int
    n_iter_cap: int
    early_stopped: bool
    best_cost: float = float("nan")
    damped_iters: int = 0  # iterations where the anti-fold guard had to intervene
    refused_iters: int = 0
    """Iterations whose step was refused outright: the fold guard could not damp it
    down to a legal field within ``fold_damp_rounds``, so the field was left alone."""

    sym_rejected: int = 0
    """Iterations whose symmetrization round trip was discarded because the inverter
    did not converge on this field (see :attr:`SynConfig.invert_floor`). The forward
    halves stay as the step left them and the inverses come from the single inversion,
    which is consistent with them; only the extra re-derivation is dropped."""

    fold_fallback: bool = False
    """The field this level kept is folded: no iterate was legal, so the best illegal one
    was kept, or the level keeps its last iterate (ANTs) and that one is.

    Usually means the level above handed down an already-folded field, which the
    guard cannot undo — it damps updates, it does not repair history. A config that
    reports this is one whose whole schedule is too aggressive, not one that merely
    took a bad step."""

    illegal_iters: int = 0
    """Iterations whose (pre-step) fields failed the legality test, so they could not
    become the kept result however low their cost."""

    patience_stopped: bool = False
    """The level ended because the kept cost stopped improving (``best_patience``)."""

    cost_trace: list[float] = field(default_factory=list, repr=False)
    legal_trace: list[bool] = field(default_factory=list, repr=False)
    jac_min_trace: list[float] = field(default_factory=list, repr=False)
    """Per-iteration image cost, legality and min half-field det(J): the record behind ``best_iter``, for
    checking stop rules offline. Not part of :meth:`as_dict`."""

    @property
    def hit_cap(self) -> bool:
        return self.iters_run >= self.n_iter_cap

    @property
    def starved(self) -> bool:
        """Still improving when the iteration cap stopped it."""
        return self.hit_cap and self.best_iter >= self.iters_run - 1

    @property
    def wasted_iters(self) -> int:
        """Iterations run after the one that was ultimately kept."""
        return max(0, self.iters_run - 1 - self.best_iter)

    def describe(self) -> str:
        bits = [f"{self.iters_run} iters", f"best @{self.best_iter}"]
        if self.starved:
            bits.append("STARVED (still improving at the cap)")
        elif self.wasted_iters:
            bits.append(f"{self.wasted_iters} wasted")
        if self.damped_iters:
            bits.append(f"{self.damped_iters} fold-damped")
        if self.refused_iters:
            bits.append(f"{self.refused_iters} refused")
        if self.sym_rejected:
            bits.append(f"{self.sym_rejected} unsymmetrized")
        if self.illegal_iters:
            bits.append(f"{self.illegal_iters} illegal")
        if self.patience_stopped:
            bits.append("stopped: no legal improvement")
        if self.fold_fallback:
            bits.append("FOLDED (det J below the floor in the field kept)")
        bits.append(f"best cost {self.best_cost:.5f}")
        return ", ".join(bits)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("cost_trace", None)
        d.pop("legal_trace", None)
        d.pop("jac_min_trace", None)
        d.update(hit_cap=self.hit_cap, starved=self.starved, wasted_iters=self.wasted_iters)
        return d


def _grad3(vol: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Central-difference spatial gradient of a (nz,ny,nx) volume, per voxel index.

    Returns ``(gx, gy, gz)`` — the derivative along the last, middle and first axis
    respectively, matching the (x, y, z) displacement component order used everywhere
    else in the project. Edges use a one-sided difference via replicate padding.
    """
    if _fused_on_cpu(vol):
        from .volume_cpu import grad3_cpu

        return grad3_cpu(vol)
    gz = torch.zeros_like(vol)
    gy = torch.zeros_like(vol)
    gx = torch.zeros_like(vol)
    if vol.shape[0] > 2:
        gz[1:-1] = 0.5 * (vol[2:] - vol[:-2])
        gz[0] = vol[1] - vol[0]
        gz[-1] = vol[-1] - vol[-2]
    if vol.shape[1] > 2:
        gy[:, 1:-1] = 0.5 * (vol[:, 2:] - vol[:, :-2])
        gy[:, 0] = vol[:, 1] - vol[:, 0]
        gy[:, -1] = vol[:, -1] - vol[:, -2]
    if vol.shape[2] > 2:
        gx[..., 1:-1] = 0.5 * (vol[..., 2:] - vol[..., :-2])
        gx[..., 0] = vol[..., 1] - vol[..., 0]
        gx[..., -1] = vol[..., -1] - vol[..., -2]
    return gx, gy, gz


def jacobian_determinant(xd: Tensor, yd: Tensor, zd: Tensor) -> Tensor:
    """Determinant of the transform Jacobian ``I + grad(d)`` per voxel.

    Values <= 0 mark folded (non-injective) voxels; this is the diagnostic that says
    whether a flow field stayed anatomically plausible.
    """
    if xd.device.type == "cpu" and xd.dtype == torch.float32 and not torch.compiler.is_compiling():
        if not (xd.requires_grad or yd.requires_grad or zd.requires_grad):
            from .numba_kernels import jacobian_cpu

            return jacobian_cpu(xd, yd, zd)[0]
    dxx, dxy, dxz = _grad3(xd)
    dyx, dyy, dyz = _grad3(yd)
    dzx, dzy, dzz = _grad3(zd)
    j11, j12, j13 = 1.0 + dxx, dxy, dxz
    j21, j22, j23 = dyx, 1.0 + dyy, dyz
    j31, j32, j33 = dzx, dzy, 1.0 + dzz
    return (
        j11 * (j22 * j33 - j23 * j32)
        - j12 * (j21 * j33 - j23 * j31)
        + j13 * (j21 * j32 - j22 * j31)
    )


def _sparse_region(flag: Tensor, pad: int) -> tuple[slice, slice, slice] | None:
    """Bounding box of ``flag``'s true entries, grown by ``pad``; None if there are none.

    The guard's inputs are extremely sparse -- a few hundred voxels out of millions --
    and every operation downstream of them has a bounded reach, so the box is what makes
    "recompute the parts that changed" expressible with the dense kernels we already
    have. It costs one device sync to read the extents, which is repaid many times over
    by not touching the rest of the volume.
    """
    idx = torch.nonzero(flag, as_tuple=False)
    if idx.numel() == 0:
        return None
    lo = (idx.amin(0) - pad).clamp(min=0).tolist()
    hi = (idx.amax(0) + pad + 1).tolist()
    z, y, x = (slice(int(a), min(int(b), n)) for a, b, n in zip(lo, hi, flag.shape, strict=True))
    return z, y, x


def _fold_damping_mask(jac: Tensor, floor: float, strength: float, radius: float = 1.0) -> Tensor:
    """A smooth 0..1 field: how much of the step to give back, per voxel.

    Dilate-then-smooth rather than smooth-alone. A Gaussian applied straight to an
    isolated bad voxel peaks at a fraction of 1, so the damping would be weakest
    exactly where a fold *starts* — and folds start as one voxel. Dilating first puts
    a solid core over the offending neighbourhood, and the smoothing only softens its
    edge. Measured at these settings: a lone folded voxel reaches 0.97 of full
    strength and a solid cluster 1.00, against 0.33 and 0.76 for smoothing alone.

    The soft edge is not cosmetic: scaling an update discontinuously writes a step
    into the displacement field, which is a fresh source of the defect being repaired.
    """
    return _fold_damping_mask_and_region(jac, floor, strength, radius)[0]


def _fold_damping_mask_dense(
    jac: Tensor, floor: float | Tensor, strength: float, radius: float
) -> Tensor:
    """The mask itself, over whatever it is given -- the whole volume or one box."""
    bad = (jac < floor).to(jac.dtype)[None, None]
    core = torch.nn.functional.max_pool3d(bad, kernel_size=5, stride=1, padding=2)[0, 0]
    return (strength * _separable_smooth_3d(core, radius, kernel_type="gauss")).clamp(0.0, 1.0)


# Below this many voxels the guard's dense kernels are cheaper than localising them.
# _sparse_region costs two device syncs (nonzero, then reading the extents) and those do
# not shrink with the volume, while the work they save does. Measured on the damping mask
# with offenders scattered worst-case: dense wins by 1.8x at 1.0M voxels and 1.03x at
# 2.5M, sparse by 1.15x at 4.8M and above. Skipping the coarse levels matters -- they run
# the most iterations, and paying the syncs there cost more than the finest level saved
# (a whole run went 106.3 -> 112.6 s before this).
_SPARSE_GUARD_MIN_VOXELS = 4_000_000


def _fold_damping_mask_and_region(
    jac: Tensor, floor: float | Tensor, strength: float, radius: float = 1.0
) -> tuple[Tensor, tuple[slice, slice, slice] | None]:
    """:func:`_fold_damping_mask`, also returning the box outside which it is zero.

    The caller needs that box anyway, to know what its step changed, and deriving it
    here is free -- asking for it separately would be a second ``nonzero`` and a second
    sync. ``None`` means "not localised": nothing was damped, or the volume is small
    enough that the whole of it is the answer.
    """
    if jac.numel() < _SPARSE_GUARD_MIN_VOXELS:
        return _fold_damping_mask_dense(jac, floor, strength, radius), None
    # Dilate-then-smooth reaches at most (pool radius + Gaussian radius) voxels, so
    # everything outside a box that far from any offending voxel is identically zero.
    # Computing it there anyway is a max_pool3d and a separable blur over the whole
    # volume for the sake of a few hundred voxels -- 124 ms an iteration, measured.
    reach = 2 + max(1, int(3.0 * radius + 0.5))
    region = _sparse_region(jac < floor, reach)
    out = torch.zeros_like(jac)
    if region is None:
        return out, region
    out[region] = _fold_damping_mask_dense(jac[region], floor, strength, radius)
    return out, region


def _grow_region(
    region: tuple[slice, slice, slice], pad: int, shape: torch.Size
) -> tuple[slice, slice, slice]:
    """Widen a box by ``pad`` on every side, clipped to the volume."""
    z, y, x = (
        slice(max(0, r.start - pad), min(n, r.stop + pad))
        for r, n in zip(region, shape, strict=True)
    )
    return z, y, x


def _jacobian_refreshed_in(
    fields: Field, base: Tensor, region: tuple[slice, slice, slice]
) -> Tensor:
    """``base`` with ``det(J)`` recomputed inside ``region``, which must bound every change.

    Reads one voxel wider than it writes, so every determinant it keeps was built from a
    true central difference; the one-sided row that a sub-volume produces at its own edge
    is read and discarded. Where the region already sits against a face of the volume
    there is nothing to widen into, and the one-sided difference there is the same one
    the full-volume call would use.
    """
    shape = fields[0].shape
    read = tuple(
        slice(max(0, r.start - 1), min(n, r.stop + 1)) for r, n in zip(region, shape, strict=True)
    )
    det = jacobian_determinant(*(f[read] for f in fields))
    inner = tuple(
        slice(r.start - d.start, r.start - d.start + (r.stop - r.start))
        for r, d in zip(region, read, strict=True)
    )
    out = base.clone()
    out[region] = det[inner]
    return out


def _additive_step_with_fold_guard(
    prev: Field, update: Field, total_var: float, config: SynConfig, prev_jac: Tensor
) -> tuple[Field, Tensor, int, bool]:
    """Add ``update`` to ``prev``, backing off locally wherever that would fold.

    The elastic smoothing happens inside, because the guard has to judge the field the
    level will actually keep, and building it twice would be the only alternative.

    ``prev_jac`` is the determinant of ``prev``, which the caller already holds. It is
    what lets the guard *refuse*: if damping cannot clear the floor within
    ``fold_damp_rounds``, taking the least-folded candidate anyway writes a fold into a
    field that was legal, and no later iteration can undo it -- ``fold_aware_best``
    then rejects every subsequent iterate and the level silently keeps whatever it held
    before the fold. Standing still is strictly better than that. The exception is a
    ``prev`` that was already folded (inherited from a coarser level), where the
    least-folded candidate is a real improvement and refusing would freeze the level.
    """

    def _apply(u: Field) -> tuple[Field, Tensor]:
        cand = (prev[0] + u[0], prev[1] + u[1], prev[2] + u[2])
        cand = _smooth_field(cand[0], cand[1], cand[2], total_var, config.field_kernel)
        return cand, jacobian_determinant(*cand)

    ux, uy, uz = update
    cand, jac = _apply((ux, uy, uz))
    if config.fold_guard <= 0:
        return cand, jac, 0, False

    floor = config.guard_floor

    def harm(candidate_jac: Tensor) -> float:
        """Total folding, as det(J) summed over the voxels under the floor.

        One number drives which voxels to damp, when to stop, which round to keep and
        whether to step at all. Using a different statistic for any of them is what
        went wrong before: selecting the best round by global ``min()`` pinned it to the
        undamped candidate whenever the minimum sat on a voxel the local damping could
        not reach, so the round that had actually repaired the damage was computed and
        then discarded, and the exit test kept reading the stale one. An extreme order
        statistic over millions of voxels answers "is anything bad anywhere", which is
        never the question -- the question is whether this step made things worse.
        """
        return float(torch.clamp(floor - candidate_jac, min=0.0).sum())

    prev_harm = harm(prev_jac)
    best_cand, best_jac, best_harm, damped = cand, jac, harm(jac), 0
    while best_harm > prev_harm and damped < config.fold_damp_rounds:
        mask, damped_region = _fold_damping_mask_and_region(best_jac, floor, config.fold_guard)
        keep = 1.0 - mask
        # The update only changes where it was damped, so the determinant only changes
        # within a voxel of that -- and the mask already knows where that was.
        # Recomputing all 19.7M of them every round was 179 ms an iteration. Elastic
        # smoothing would spread the change by its own radius, so that case keeps the
        # whole-volume path rather than growing a second reach to get wrong.
        region = None
        if total_var <= 0 and damped_region is not None:
            region = _grow_region(damped_region, 1, best_jac.shape)
        ux, uy, uz = ux * keep, uy * keep, uz * keep
        if region is None:
            cand, jac = _apply((ux, uy, uz))
        else:
            cand = (prev[0] + ux, prev[1] + uy, prev[2] + uz)
            jac = _jacobian_refreshed_in(cand, jac, region)
        damped += 1
        if (this_harm := harm(jac)) < best_harm:
            best_cand, best_jac, best_harm = cand, jac, this_harm

    # Comparing against ``prev_harm`` rather than against zero is what keeps this
    # satisfiable from any starting state: a level that inherited a folded field can
    # still step, so long as it does not fold it further.
    if best_harm > prev_harm and config.guard_refuses:
        return prev, prev_jac, damped, True
    return best_cand, best_jac, damped, False


def _convergence_value(
    costs: list[float], window: int, *, relative_to_initial: bool = False
) -> float:
    """Trailing-window convergence measure (ANTs WindowConvergenceMonitoringFunction).

    Fits a line to the last ``window`` cost values (range-normalized to [0,1] so the
    measure is metric-scale-free) and returns the downward slope: positive while the
    cost is still falling, ~0 or negative once it flattens, rises, or oscillates.
    A level is "converged" when this drops below the convergence threshold.

    ``relative_to_initial`` uses a fixed cost scale instead of the trailing range.
    Optical flow can improve monotonically by arbitrarily small amounts; normalizing
    each window's range would keep its slope large even after useful progress ends.
    """
    w = costs[-window:]
    n = len(w)
    if n < 2:
        return 0.0
    y = torch.tensor(w, dtype=torch.float64)
    rng = (y.max() - y.min()).item()
    if rng < 1e-12:
        return 0.0  # perfectly flat -> converged
    scale = max(abs(costs[0]), 1e-12) if relative_to_initial else rng
    y = (y - y.min()) / scale
    x = torch.arange(n, dtype=torch.float64)
    x = x - x.mean()
    slope = (x * (y - y.mean())).sum() / (x * x).sum()
    return float(-slope)


def _convergence_value_itk(costs: list[float], window: int) -> float:
    """ITK ``WindowConvergenceMonitoringFunction::GetConvergenceValue``.

    The last ``window`` costs, each divided by the sum of |cost| over the whole level so
    far, are fitted on a [0, 1] abscissa by a linear B-spline with two control points --
    ITK's ``BSplineScatteredDataPointSetToImageFilter``, i.e. the Lee-Wolberg-Shin
    approximation, not least squares -- and minus its slope is returned.

    ITK moves the last point in from the end of its interval by 1e-4 (its spline epsilon
    times the 0.1 grid step). That tilts even a constant profile, by 3.2e-5 over the step
    number, which is nothing early on and more than half the usual 1e-6 threshold by step
    50: without it a level stopped 4 to 10 steps short of ANTs.
    """
    if len(costs) < window:
        return float("inf")
    total = sum(abs(c) for c in costs)
    if total <= 0:
        return 0.0
    u = [n / (window - 1) for n in range(window)]
    u[-1] -= 1e-4
    phi = []
    for basis in ((lambda t: 1.0 - t), (lambda t: t)):
        num = den = 0.0
        for t, c in zip(u, costs[-window:], strict=True):
            b = basis(t)
            num += b**3 * (c / total) / ((1.0 - t) ** 2 + t**2)
            den += b**2
        phi.append(num / den)
    return -(phi[1] - phi[0])


def _weigh_axes(
    u: Field,
    weight: tuple[float, float, float],
    axes: np.ndarray | None,
    voxel: tuple[float, float, float] | None,
) -> Field:
    """Keep a share of each axis's push: the grid's axes, or with ``axes`` the scanner's, as
    ANTs' ``-g`` does."""
    if axes is None:
        return weight[0] * u[0], weight[1] * u[1], weight[2] * u[2]
    s = np.asarray(voxel if voxel is not None else (1.0, 1.0, 1.0))
    mix = (np.asarray(axes).T @ np.diag(weight) @ np.asarray(axes)) * s[None, :] / s[:, None]
    a, b, c = mix.tolist()
    return (
        a[0] * u[0] + a[1] * u[1] + a[2] * u[2],
        b[0] * u[0] + b[1] * u[1] + b[2] * u[2],
        c[0] * u[0] + c[1] * u[1] + c[2] * u[2],
    )


def _syn_level(
    fixed: Tensor,
    moving: Tensor,
    weight: Tensor,
    fields: tuple[Field, Field, Field, Field],
    n_iter: int,
    config: SynConfig,
    level_tag: str = "",
    guard: tuple[Tensor, ...] | None = None,
    recorder: WarpMovieRecorder | None = None,
    full_images: tuple[Tensor, Tensor, Factors] | None = None,
    beyond: tuple[float, float] = (0.0, 0.0),
    channels: Sequence[tuple[SynChannel, SynChannel | None, tuple[float, float]]] = (),
    voxel: tuple[float, float, float] | None = None,
    masks: tuple[Tensor | None, Tensor | None] = (None, None),
    splines: tuple[BSplineFieldSmoother | None, BSplineFieldSmoother | None] = (None, None),
    axes: np.ndarray | None = None,
) -> tuple[tuple[Field, Field, Field, Field], LevelStats]:
    """Run up to ``n_iter`` symmetric SyN updates at one resolution.

    ``full_images`` = (fixed, moving, factor) makes every warp sample those
    full-resolution images at this level's displaced points (``pyramid='itk'``)
    instead of interpolating the shrunk ``fixed``/``moving``, and ``beyond`` is what those
    two hold outside their grid. ``channels`` holds each further pair twice, on this
    level's grid and smoothed at full resolution (or None), and its own ``beyond``.
    ``voxel`` is this level's (x, y, z) voxel size, or None for cubic. ``masks`` are the
    fixed and moving images' own, on the full grid; they are warped with their images.
    ``splines`` smooth the update and total fields in place of the Gaussians. ``axes``: the
    voxel axes in scanner space, to treat a tilted grid as ITK does (:func:`_tilt`).

    ``fields`` is ``(phi_f, inv_f, phi_m, inv_m)`` as (xd, yd, zd) triples on this
    grid. Returns the **best-cost** fields seen, not the last: greedy SyN overshoots
    its optimum (cost falls, then rises/oscillates), so we snapshot the lowest-cost
    state and restore it. This makes "run to exhaustion" safe — extra iterations can
    never return a worse warp than the minimum. Early stopping (a trailing-window cost
    trend) ends the level once it has flattened; disable it (convergence_window<=0) to
    always run the full ``n_iter``.
    """
    (fxd, fyd, fzd), (ifxd, ifyd, ifzd), (mxd, myd, mzd), (imxd, imyd, imzd) = fields
    # formwarp() resolves the per-level forms before calling; a level sees one number.
    # ANTs' units: variances, in voxels^2 of this level's grid.
    update_var = math.sqrt(max(float(config.update_var), 0.0))  # type: ignore[arg-type]
    total_var = math.sqrt(max(float(config.total_var), 0.0))  # type: ignore[arg-type]
    flags = config.warp_flags
    window = config.convergence_window
    patience = config.best_patience
    nz, ny, nx = fixed.shape
    voxel_grid = torch.meshgrid(
        torch.arange(nz, dtype=fixed.dtype, device=fixed.device),
        torch.arange(ny, dtype=fixed.dtype, device=fixed.device),
        torch.arange(nx, dtype=fixed.dtype, device=fixed.device),
        indexing="ij",
    )

    def _snapshot() -> tuple[Field, Field, Field, Field]:
        # References, not clones: every step rebinds the fields to new tensors and
        # nothing in the loop writes into one in place, so a held reference cannot
        # change. Cloning was 12 full volumes per new best -- nearly every iteration
        # at the finest level, where the best keeps moving.
        return (
            (fxd, fyd, fzd),
            (ifxd, ifyd, ifzd),
            (mxd, myd, mzd),
            (imxd, imyd, imzd),
        )

    # Two running bests: the lowest-cost *legal* state, and the lowest-cost state of
    # any kind. The second is a fallback, not a preference -- a level can inherit an
    # already-folded field from the level above, in which case nothing it produces is
    # legal and refusing to return anything would fail a run that is merely imperfect.
    best_cost, best_fields, best_iter = float("inf"), _snapshot(), 0
    any_cost, any_fields, any_iter = float("inf"), _snapshot(), 0
    costs: list[float] = []
    legals: list[bool] = []
    jac_mins: list[float] = []
    patience_stopped = False
    # A third of a finest-level step on Metal, so only where an iterate is judged or damped
    # by it. A level that keeps its last field looks at that one, once, at the end.
    need_jac_per_iter = (
        config.update_rule != "compose"
        or config.fold_guard > 0
        or config.fold_penalty > 0
        or (config.fold_aware_best and (config.restore_best or patience > 0))
    )
    if need_jac_per_iter:
        jac_f = jacobian_determinant(fxd, fyd, fzd)
        jac_m = jacobian_determinant(mxd, myd, mzd)
    else:
        jac_f = jac_m = torch.ones(1)
    n_damped = n_refused = n_sym_rejected = 0

    if config.update_rule == "compose" and config.inverter != "itk":
        raise ValueError("update_rule='compose' needs inverter='itk'")
    if any(s is not None for s in splines) and config.update_rule != "compose":
        raise ValueError("update_knots and total_knots need update_rule='compose'")
    local_grad = _uses_local_gradient(config)
    asked = [config.metric, *(c.metric for c, *_ in channels)]
    if local_grad and any(m not in _LOCAL_METRICS for m in asked):
        raise ValueError(f"metric_gradient='local' has {', '.join(_LOCAL_METRICS)}; got {asked}")
    if not local_grad and (channels or config.metric in ("mi", "demons")):
        raise ValueError(
            "several image pairs, and the mi and demons metrics, need ANTs' own update "
            "(metric_gradient 'auto' or 'local')"
        )

    # The weight sits on the midpoint grid and never moves, so its filtered copy -- one
    # of the six local-correlation moments -- is the same every iteration.
    smoothed_weight = None
    if not local_grad:
        fused = _fused_local_corr_args(
            weight, config.metric, config.cc_radius, config.lpa_sigma, config.lpa_kernel
        )
        if fused is not None:
            smoothed_weight = _separable_smooth_3d(weight, fused[0], kernel_type=fused[1])

    # Cache constant weight box sum once per level for local CC.
    n_box: dict[int, Tensor] = {}
    scratch: dict = {}

    def per_mm(v: Field) -> Field:
        # ANTs' forces are gradients per mm, and a displacement of so many mm is fewer
        # voxels along a long one: this runs once for each, so uneven voxels weigh 1/s^2.
        return v if voxel is None else (v[0] / voxel[0], v[1] / voxel[1], v[2] / voxel[2])

    tilt = _tilt(axes, voxel)
    ruler = _ruler(tilt)

    def gradient(v: Tensor) -> Field:
        return per_mm(_itk_gradient(v) if tilt is None else _tilted_gradient(v, tilt))

    def regularize_total(v: Field) -> Field:
        return _regularize_field(v, total_var, config) if splines[1] is None else splines[1](v)

    mean_sq = 1.0 if voxel is None else sum(s * s for s in voxel) / 3.0
    masked = masks[0] is not None or masks[1] is not None

    def force(
        f: Tensor,
        m: Tensor,
        weight: Tensor,
        support: tuple[Tensor, Tensor] | None,
        metric: str,
        radius: int,
        bins: int,
    ) -> tuple[Tensor, Field, Field]:
        if metric != "cc":
            return ants_update(f, m, weight, metric, gradient, bins, mean_sq, support)
        if masked:
            cost, uf, um = _local_cc_update(f, m, weight, radius, None, tilt, scratch)
            return cost, per_mm(uf), per_mm(um)
        if radius not in n_box:
            if weight.device.type == "cpu" and not torch.compiler.is_compiling():
                from .numba_kernels import box_sum_3d_cpu

                n_box[radius] = box_sum_3d_cpu(weight[None], radius)[0]
            else:
                n_box[radius] = _box_sum_3d_separable(weight[None, None], radius)[0, 0]
        cost, uf, um = _local_cc_update(f, m, weight, radius, n_box[radius], tilt, scratch)
        return cost, per_mm(uf), per_mm(um)

    bar = None
    if _tqdm is not None and config.verb >= 1 and n_iter >= 5:
        bar = _tqdm(total=n_iter, desc=f"SyN {level_tag}", leave=True)

    factors = full_images[2] if full_images is not None else (1, 1, 1)

    def warp(level_img: Tensor, full_img: Tensor | None, d: Field, out: float) -> Tensor:
        if full_img is not None:
            return _warp_level_from_full(full_img, d[0], d[1], d[2], factors, out)
        return _warp_diff(level_img, d[0], d[1], d[2], voxel_grid)

    full_f, full_m = full_images[:2] if full_images is not None else (None, None)

    converged = False
    for _ in range(n_iter):
        if converged:
            break
        # Leaf copies for this step's gradient.
        leaves = [t.detach().requires_grad_(True) for t in (fxd, fyd, fzd, mxd, myd, mzd)]
        lf, lm = leaves[:3], leaves[3:]

        if local_grad:
            with torch.no_grad():
                w_now, support = weight, None
                if masked:
                    everywhere = weight > 0
                    in_f, in_m = (
                        everywhere if k is None else _warp_mask(k, d, factors)
                        for k, d in zip(masks, ((fxd, fyd, fzd), (mxd, myd, mzd)), strict=True)
                    )
                    support = (in_f, in_m)
                    w_now = weight * (in_f & in_m)
                parts = [
                    force(
                        warp(fixed, full_f, (fxd, fyd, fzd), beyond[0]),
                        warp(moving, full_m, (mxd, myd, mzd), beyond[1]),
                        w_now,
                        support,
                        config.metric,
                        config.cc_radius,
                        config.mi_bins,
                    )
                ]
                for ch, full, (out_f, out_m) in channels:
                    parts.append(
                        force(
                            warp(ch.fixed, full.fixed if full else None, (fxd, fyd, fzd), out_f),
                            warp(ch.moving, full.moving if full else None, (mxd, myd, mzd), out_m),
                            w_now,
                            support,
                            ch.metric,
                            ch.cc_radius,
                            ch.mi_bins,
                        )
                    )
                cost, local_f, local_m = combine_updates(
                    parts, [config.metric_weight, *(ch.weight for ch, *_ in channels)]
                )
        else:
            fmid = warp(fixed, full_f, (lf[0], lf[1], lf[2]), beyond[0])
            mmid = warp(moving, full_m, (lm[0], lm[1], lm[2]), beyond[1])
            cost = _metric_cost(fmid, mmid, weight, config, smoothed_weight)
        # The image term is what the level is judged and best-restored on; the penalty
        # only steers the step. Folding lowers the image metric, so scoring the two
        # together would let a folded iterate win on a total the penalty was meant to
        # stop -- and would make costs from different fold_penalty settings
        # incomparable.
        cost_val = cost.item()
        if config.fold_penalty > 0:
            pen = _fold_penalty(tuple(lf), config) + _fold_penalty(tuple(lm), config)
            cost = pen if local_grad else cost + pen
        costs.append(cost_val)
        if recorder is not None and recorder.tick():
            # moving->fixed is mid->fixed's inverse half, then moving's half: the same
            # composition formwarp() builds for the final warp.
            recorder.capture(
                [[(ifxd, ifyd, ifzd), (mxd, myd, mzd)]],
                label=f"it {len(costs) - 1}  cost {cost_val:.5f}",
            )

        # The cost reflects the current (pre-update) fields -- snapshot them as best.
        # ``jac_f``/``jac_m`` are the determinants of exactly those fields: whichever
        # branch the previous iteration took, it left behind the determinant of the
        # field it actually kept, so nothing is recomputed here.
        jac_min = min(float(jac_f.min()), float(jac_m.min()))
        legal = not config.fold_aware_best or jac_min >= config.jac_floor
        legals.append(legal)
        jac_mins.append(jac_min)
        if cost_val < any_cost:
            any_cost, any_iter = cost_val, len(costs) - 1
            any_fields = _snapshot()
        if cost_val < best_cost and legal:
            best_cost, best_iter = cost_val, len(costs) - 1
            best_fields = _snapshot()

        if bar is not None:
            bar.update(1)
            bar.set_postfix(cost=f"{cost_val:.5f}", best=f"{best_cost:.5f}")

        # Early stop once the windowed cost trend has flattened (or turned upward).
        if window > 0 and len(costs) >= window:
            conv = (
                _convergence_value_itk(costs, window)
                if config.convergence_rule == "itk"
                else _convergence_value(costs, window)
            )
            if conv < config.convergence_threshold:
                # ITK measures, steps, and only then tests: the level ends on the field
                # this last step makes, not on the one just measured.
                if config.convergence_rule != "itk":
                    break
                converged = True
        # Nothing after the kept iterate is ever returned, so once it has stood for
        # ``patience`` iterations the rest of the level is work for nothing. Only once a
        # legal best exists: a level that inherits a folded field keeps going in the
        # hope of becoming legal, and falls back to the best illegal iterate otherwise.
        if patience > 0 and best_cost < float("inf") and len(costs) - 1 - best_iter >= patience:
            patience_stopped = True
            break

        if local_grad:
            (ufx, ufy, ufz), (umx, umy, umz) = local_f, local_m
            if config.fold_penalty > 0:
                pg = torch.autograd.grad(cost, leaves)
                gx, gy, gz = per_mm((pg[0], pg[1], pg[2]))
                ufx, ufy, ufz = ufx - gx, ufy - gy, ufz - gz
                gx, gy, gz = per_mm((pg[3], pg[4], pg[5]))
                umx, umy, umz = umx - gx, umy - gy, umz - gz
        else:
            grads = torch.autograd.grad(cost, leaves)
            # Descent direction (cost is lower=better) for each half-field.
            ufx, ufy, ufz = -grads[0], -grads[1], -grads[2]
            umx, umy, umz = -grads[3], -grads[4], -grads[5]
            ufx, ufy, ufz = per_mm((ufx, ufy, ufz))
            umx, umy, umz = per_mm((umx, umy, umz))

        if config.axis_weight != (1.0, 1.0, 1.0):
            ufx, ufy, ufz = _weigh_axes((ufx, ufy, ufz), config.axis_weight, axes, voxel)
            umx, umy, umz = _weigh_axes((umx, umy, umz), config.axis_weight, axes, voxel)
        ufx, ufy, ufz = per_mm((ufx, ufy, ufz))
        umx, umy, umz = per_mm((umx, umy, umz))

        # Fluid regularization of the update fields.
        if splines[0] is None:
            ufx, ufy, ufz = _regularize_field((ufx, ufy, ufz), update_var, config)
            umx, umy, umz = _regularize_field((umx, umy, umz), update_var, config)
        else:
            # A mask is a confidence here, resampled linearly; the metric takes it nearest.
            # The force along the moving image's gradient gets the fixed image's, and the
            # other way round: it is the fixed half that it moves.
            trust = [
                None if k is None else _warp_level_from_full(k.to(ufx.dtype), *d, factors)
                for k, d in zip(masks, ((fxd, fyd, fzd), (mxd, myd, mzd)), strict=True)
            ]
            ufx, ufy, ufz = splines[0]((ufx, ufy, ufz), trust[1])
            umx, umy, umz = splines[0]((umx, umy, umz), trust[0])

        # Then drop whatever of that update points into a no-data region, leaving the
        # two tangential directions untouched. After the smoothing, so the fluid step
        # cannot reintroduce a normal component from a neighbour.
        if guard is not None:
            ufx, ufy, ufz = _apply_void_guard(ufx, ufy, ufz, guard, config.void_guard)
            umx, umy, umz = _apply_void_guard(umx, umy, umz, guard, config.void_guard)

        # A locked axis is locked in the update itself. Zeroing only the forward halves
        # afterwards leaves the compose rule's inverses -- which the update is composed
        # onto, and which the saved warp and the warped image are made of -- free to move
        # along it (a y-only EPI fit leaked 3 mm along x and z). A restricted update stays
        # restricted through composing, smoothing and inverting.
        if flags:
            ufx, ufy, ufz = _apply_axis_flags(ufx, ufy, ufz, flags)
            umx, umy, umz = _apply_axis_flags(umx, umy, umz, flags)

        # Normalize the update so the largest displacement step is grad_step.
        # sqrt after max: one scalar instead of a volume, and bit-identical
        # because IEEE sqrt is monotone and correctly rounded.
        if config.step_norm == "per_half":
            # No floor under the peak, as in ITK: a force smoothed as widely as BSplineSyN's
            # is under 1e-6 within a few steps, and a floor there quietly shortened them.
            scale_f, scale_m = (
                config.grad_step / (_peak_length(u, ruler) or 1.0)
                for u in ((ufx, ufy, ufz), (umx, umy, umz))
            )
        else:
            norm_sq = ufx**2 + ufy**2 + ufz**2 + umx**2 + umy**2 + umz**2
            scale_f = scale_m = config.grad_step / max(float(norm_sq.max().sqrt()), _EPS)

        if config.update_rule == "compose":
            # ITK SyN: the moving image's update moves the fixed half and vice versa,
            # composed onto each half's image->middle field, then both re-derived.
            inv_f_tmp = regularize_total(
                _compose_update((umx, umy, umz), (ifxd, ifyd, ifzd), scale_m, voxel_grid=voxel_grid)
            )
            inv_m_tmp = regularize_total(
                _compose_update((ufx, ufy, ufz), (imxd, imyd, imzd), scale_f, voxel_grid=voxel_grid)
            )
            how = {"voxel_grid": voxel_grid, "ruler": ruler}
            fxd, fyd, fzd = _invert_field_itk(inv_f_tmp, (fxd, fyd, fzd), **how)
            ifxd, ifyd, ifzd = _invert_field_itk((fxd, fyd, fzd), inv_f_tmp, **how)
            mxd, myd, mzd = _invert_field_itk(inv_m_tmp, (mxd, myd, mzd), **how)
            imxd, imyd, imzd = _invert_field_itk((mxd, myd, mzd), inv_m_tmp, **how)
            if flags:
                fxd, fyd, fzd = _apply_axis_flags(fxd, fyd, fzd, flags)
                mxd, myd, mzd = _apply_axis_flags(mxd, myd, mzd, flags)
            if need_jac_per_iter:
                jac_f = jacobian_determinant(fxd, fyd, fzd)
                jac_m = jacobian_determinant(mxd, myd, mzd)
            continue

        # Step + elastic regularization, with the local anti-fold backoff applied to
        # each half field. Both happen inside the guard: it has to judge the field the
        # level will keep, so it builds it once and hands it back.
        (fxd, fyd, fzd), jac_f, df, rf = _additive_step_with_fold_guard(
            (fxd, fyd, fzd),
            (scale_f * ufx, scale_f * ufy, scale_f * ufz),
            total_var,
            config,
            jac_f,
        )
        (mxd, myd, mzd), jac_m, dm, rm = _additive_step_with_fold_guard(
            (mxd, myd, mzd),
            (scale_m * umx, scale_m * umy, scale_m * umz),
            total_var,
            config,
            jac_m,
        )
        n_damped += 1 if (df or dm) else 0
        n_refused += 1 if (rf or rm) else 0

        if flags:
            fxd, fyd, fzd = _apply_axis_flags(fxd, fyd, fzd, flags)
            mxd, myd, mzd = _apply_axis_flags(mxd, myd, mzd, flags)
            jac_f = jacobian_determinant(fxd, fyd, fzd)
            jac_m = jacobian_determinant(mxd, myd, mzd)

        if config.inverter == "itk":
            ifxd, ifyd, ifzd = _invert_field_itk(
                (fxd, fyd, fzd), (ifxd, ifyd, ifzd), voxel_grid=voxel_grid
            )
            fxd, fyd, fzd = _invert_field_itk(
                (ifxd, ifyd, ifzd), (fxd, fyd, fzd), voxel_grid=voxel_grid
            )
            imxd, imyd, imzd = _invert_field_itk(
                (mxd, myd, mzd), (imxd, imyd, imzd), voxel_grid=voxel_grid
            )
            mxd, myd, mzd = _invert_field_itk(
                (imxd, imyd, imzd), (mxd, myd, mzd), voxel_grid=voxel_grid
            )
            if need_jac_per_iter:
                jac_f = jacobian_determinant(fxd, fyd, fzd)
                jac_m = jacobian_determinant(mxd, myd, mzd)
            continue

        # Re-derive inverses, then re-derive forwards from them (symmetrize).
        (ifxd, ifyd, ifzd), (imxd, imyd, imzd), inv_step = _invert_displacement_field_pair(
            (fxd, fyd, fzd), (mxd, myd, mzd), config.invert_iters, voxel_grid
        )
        # The round trip is only worth taking if the inverse it is built from converged.
        # When the field is outside the contraction radius the fixed point stops
        # shrinking, and the re-derived forward is then guaranteed to fail the check
        # below -- so this is not a heuristic, it is declining to compute a result we
        # would discard. It is not a small saving either: at the finest level the round
        # trip was rejected on every single iteration, at 114 ms a time.
        if float(inv_step) > config.invert_step_tol:
            n_sym_rejected += 1
        else:
            sym_f, sym_m, _ = _invert_displacement_field_pair(
                (ifxd, ifyd, ifzd), (imxd, imyd, imzd), config.invert_iters, voxel_grid
            )
            # Keep it only if it did no harm. This is the one operation in the loop that
            # rewrites the field without the fold guard ever seeing the result, and its
            # accuracy collapses on exactly the fields the guard still calls legal
            # (SynConfig.invert_floor). Rejecting costs nothing correctness-wise: the
            # inverses above are the inverses of the fields we then keep.
            sym_jac_f = jacobian_determinant(*sym_f)
            sym_jac_m = jacobian_determinant(*sym_m)
            floor = min(config.invert_floor, float(jac_f.min()), float(jac_m.min()))
            if min(float(sym_jac_f.min()), float(sym_jac_m.min())) >= floor:
                (fxd, fyd, fzd), (mxd, myd, mzd) = sym_f, sym_m
                jac_f, jac_m = sym_jac_f, sym_jac_m
            else:
                n_sym_rejected += 1

    if bar is not None:
        bar.close()

    fold_fallback = best_cost == float("inf") and any_cost < float("inf")
    if fold_fallback:
        best_cost, best_fields, best_iter = any_cost, any_fields, any_iter
    if not config.restore_best:
        best_fields, best_iter = _snapshot(), len(costs) - 1
        if not need_jac_per_iter:
            jac_mins[-1] = min(
                float(jacobian_determinant(*d).min()) for d in ((fxd, fyd, fzd), (mxd, myd, mzd))
            )
            legals[-1] = jac_mins[-1] >= config.jac_floor
            fold_fallback = config.fold_aware_best and not legals[-1]

    stats = LevelStats(
        iters_run=len(costs),
        best_iter=best_iter,
        n_iter_cap=n_iter,
        early_stopped=len(costs) < n_iter,
        damped_iters=n_damped,
        refused_iters=n_refused,
        sym_rejected=n_sym_rejected,
        best_cost=best_cost,
        fold_fallback=fold_fallback,
        illegal_iters=legals.count(False),
        patience_stopped=patience_stopped,
        cost_trace=costs,
        legal_trace=legals,
        jac_min_trace=jac_mins,
    )
    if config.verb >= 1:
        print(f"  {level_tag}: {stats.describe()}")

    # Every iteration's cost was non-finite, so best-restore handed back the fields we
    # started with: this level did nothing, and the run would go on to write an
    # identity warp as though it had succeeded. Fail loudly instead -- the cause is in
    # the inputs (non-finite voxels, an all-constant image, an empty mask), not here.
    if any_cost == float("inf"):
        raise ValueError(
            f"{level_tag}: metric was non-finite on every iteration, so no warp could be "
            "estimated. Check the base/source for NaN/Inf or constant-valued data, and "
            "that the metric mask/weight is not empty."
        )

    return best_fields, stats


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


@dataclass
class SynResult:
    """Outputs of :func:`formwarp`. All fields are (nz, ny, nx) in voxel units."""

    warped: Tensor
    """Moving image resampled into fixed space (original size)."""

    fwd: tuple[Tensor, Tensor, Tensor]
    """moving->fixed total warp (use this to resample moving into fixed space)."""

    inv: tuple[Tensor, Tensor, Tensor]
    """fixed->moving total warp (the inverse)."""

    fixed_to_mid: tuple[Tensor, Tensor, Tensor] = field(
        default_factory=lambda: (torch.empty(0),) * 3
    )
    """phi_f: middle->fixed half-warp."""

    moving_to_mid: tuple[Tensor, Tensor, Tensor] = field(
        default_factory=lambda: (torch.empty(0),) * 3
    )
    """phi_m: middle->moving half-warp."""

    mid_to_fixed: tuple[Tensor, Tensor, Tensor] = field(
        default_factory=lambda: (torch.empty(0),) * 3
    )
    """inv_f: fixed->middle half-warp (inverse of phi_f)."""

    mid_to_moving: tuple[Tensor, Tensor, Tensor] = field(
        default_factory=lambda: (torch.empty(0),) * 3
    )
    """inv_m: moving->middle half-warp (inverse of phi_m)."""

    levels: list[LevelStats] = field(default_factory=list)
    """Per-level convergence telemetry: iterations run, which one was kept, whether the
    level was starved or over-ran, and how often the fold guard intervened."""


def formwarp(
    fixed: Tensor,
    moving: Tensor,
    weight: Tensor | None = None,
    mask: Tensor | None = None,
    fixed_cover: Tensor | None = None,
    moving_cover: Tensor | None = None,
    config: SynConfig | None = None,
    device: torch.device | None = None,
    recorder: WarpMovieRecorder | None = None,
    channels: Sequence[SynChannel] = (),
    spacing: Sequence[float] | None = None,
    fixed_mask: Tensor | None = None,
    moving_mask: Tensor | None = None,
    axes: np.ndarray | None = None,
) -> SynResult:
    """Register ``moving`` to ``fixed`` with symmetric SyN.

    Args:
        fixed: (nz, ny, nx) fixed/target image (the ``-base``).
        moving: (nz, ny, nx) moving image to deform (the ``-source``).
        weight: Optional (nz, ny, nx) weight image (metric emphasis). Defaults to ones.
        mask: Optional (nz, ny, nx) mask; restricts the metric to mask>0.
        fixed_cover: Optional (nz, ny, nx) mask of where ``fixed`` holds real data.
        moving_cover: Optional (nz, ny, nx) mask of where ``moving`` holds real data.
            Both are excluded from the metric *and* cross-filled (see below).
        config: :class:`SynConfig`. Uses defaults if None.
        device: Torch device. Inferred from ``fixed`` if None.
        recorder: Optional :class:`~fastfuncstuff.viz.warp_movie.WarpMovieRecorder`
            on the full grid. Captures the moving image through the composed half-warps
            during each level, plus each level's returned (best) fields, pinned.
        channels: Further :class:`SynChannel` pairs that drive the same warp. Only the
            main ``moving`` is resampled into the result, and only the main pair's cost
            decides when a level stops (as in ANTs).
        spacing: Voxel size (dx, dy, dz). When they differ, each level shrinks the axes
            towards cubic and the force is per mm, as in ANTs; None takes them as equal.
            Steps and smoothing stay in voxels.
        fixed_mask, moving_mask: Where each image counts for the metric, on the base grid
            (ANTs ``-x``). They move with their images, unlike ``mask`` and ``weight``,
            which stay put on the middle grid.
        axes: (3, 3) unit vectors, the voxel axes as columns in scanner space (RAS or LPS
            alike). Given, a tilted grid is treated as ITK treats it (:func:`_tilt`) and
            ``axis_weight`` means the scanner's axes; None works along the voxel axes.

    Returns:
        :class:`SynResult` with the moving->fixed warp, its inverse, the warped image,
        and the four SyN half-warps.
    """
    if config is None:
        config = SynConfig()
    if device is None:
        device = fixed.device
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    fixed = fixed.float().to(device)
    moving = moving.float().to(device)
    full_shape = tuple(fixed.shape)  # type: ignore[assignment]
    predicted, available = plan_nonlinear_memory(full_shape, device, "formwarp")
    if predicted > available and config.verb >= 1:
        print(
            f"WARNING: estimated SyN peak {predicted / 2**30:.1f} GiB exceeds "
            f"the {available / 2**30:.1f} GiB safe memory budget; use stronger shrink factors."
        )

    # Non-finite voxels have to go before the metric ever sees them. NaN survives the
    # CC box filter and every other smoothing here, spreading to the whole window, so
    # a single NaN slab makes the cost NaN on iteration 1 -- and then no iteration
    # beats the initial best, so every level returns the identity warp and the tool
    # writes a plausible-looking file having done nothing. Zeroing them is not a data
    # change we can avoid either way: grid_sample would smear the NaN across each
    # interpolation neighbourhood on the final warp pass regardless. Callers should
    # pair this with a coverage mask (mask/weight) so the zeroed rim doesn't become a
    # phantom edge in its own right; see mask.data_coverage_mask.
    n_bad = int((~torch.isfinite(fixed)).sum().item() + (~torch.isfinite(moving)).sum().item())
    if n_bad:
        if config.verb >= 1:
            pct = 100.0 * n_bad / (2 * fixed.numel())
            print(
                f"WARNING: {n_bad:,} non-finite voxels ({pct:.1f}% of base+source) "
                "treated as no-data (set to 0)"
            )
        fixed = torch.nan_to_num(fixed, nan=0.0, posinf=0.0, neginf=0.0)
        moving = torch.nan_to_num(moving, nan=0.0, posinf=0.0, neginf=0.0)

    if weight is not None:
        weight = weight.float().to(device)
    if mask is not None:
        mask = mask.float().to(device)

    # Exclude each image's no-data region from the metric and cross-fill it from the
    # other image, so the void presents no edge for the warp to chase. The fill is for
    # the METRIC ONLY -- ``moving`` is untouched, so the warped output below keeps
    # honest zeros where the source had no data. See mask.cross_fill_no_data.
    f_metric, m_metric = fixed, moving

    def scaled(f: Tensor, m: Tensor, metric: str) -> tuple[Tensor, Tensor, tuple[float, float]]:
        a, b = ants_intensities(f, m, config.winsorize, config.histogram_match)
        if metric != "cc":
            return a, b, (0.0, 0.0)
        (a, out_a), (b, out_b) = rest_at_zero(a, f), rest_at_zero(b, m)
        return a, b, (out_a, out_b)

    beyond = (0.0, 0.0)
    if _uses_local_gradient(config):
        f_metric, m_metric, beyond = scaled(fixed, moving, config.metric)
    elif config.histogram_match or config.winsorize != (0.0, 1.0):
        raise ValueError(
            "winsorize and histogram_match go with ANTs' metrics (cc, mi, mse, demons)"
        )
    f_metric, m_metric, cover = cross_fill_no_data(f_metric, m_metric, fixed_cover, moving_cover)
    pairs = []
    for ch in channels:
        cf, cm = (torch.nan_to_num(v.float().to(device)) for v in (ch.fixed, ch.moving))
        if tuple(cf.shape) != full_shape or tuple(cm.shape) != full_shape:
            raise ValueError(f"a further image pair is not on the base grid {full_shape}")
        cf, cm, out = scaled(cf, cm, ch.metric)
        cf, cm, _ = cross_fill_no_data(cf, cm, fixed_cover, moving_cover)
        pairs.append((replace(ch, fixed=cf, moving=cm), out))
    if cover is not None:
        # Fold the shared support into whichever restriction the caller supplied.
        if weight is not None:
            weight = weight * cover.float()
        else:
            mask = cover.float() if mask is None else mask * cover.float()

    n_levels = len(config.shrink_factors)
    if not (len(config.smoothing_sigmas) == len(config.iterations) == n_levels):
        raise ValueError("shrink_factors, smoothing_sigmas and iterations must have equal length")
    update_vars = _per_level(config.update_var, n_levels, "update_var")
    total_vars = _per_level(config.total_var, n_levels, "total_var")

    # Half-fields on the full grid, refined coarse-to-fine. zero == identity.
    zeros = lambda: torch.zeros(full_shape, device=device)  # noqa: E731
    phi_f = (zeros(), zeros(), zeros())
    inv_f = (zeros(), zeros(), zeros())
    phi_m = (zeros(), zeros(), zeros())
    inv_m = (zeros(), zeros(), zeros())
    level_stats: list[LevelStats] = []

    itk_pyramid = config.pyramid == "itk"
    if spacing is not None and max(spacing) - min(spacing) <= 1e-4 * min(spacing):
        spacing = None
    if not itk_pyramid:
        spacing = None  # the legacy grids are the same factor on every axis
    metric_masks = tuple(
        None if v is None else (v.to(device) > 0) for v in (fixed_mask, moving_mask)
    )
    if any(v is not None for v in metric_masks) and not _uses_local_gradient(config):
        raise ValueError("fixed_mask and moving_mask go with ANTs' metrics; use mask or weight")
    prev_factors = _axis_factors(config.shrink_factors[0], spacing)
    for lev in range(n_levels):
        factor = config.shrink_factors[lev]
        sigma = config.smoothing_sigmas[lev]
        n_iter = config.iterations[lev]
        factors = _axis_factors(factor, spacing)
        if itk_pyramid:
            target = _itk_level_shape(full_shape, factors)  # type: ignore[arg-type]

            def to_level(v: Tensor, _f: Factors = factors) -> Tensor:
                return _itk_to_level(v, _f)
        else:
            target = _shrunk_shape(full_shape, factor)  # type: ignore[arg-type]

            def to_level(v: Tensor, _t: tuple[int, int, int] = target) -> Tensor:
                return _resize_volume(v, _t)

        # Pre-smooth (anti-alias) then shrink the images for this level.
        def presmooth(v: Tensor, _s: float = sigma) -> Tensor:
            return _smooth_image(v, _s, config.image_kernel)

        f_smooth, m_smooth = presmooth(f_metric), presmooth(m_metric)
        f_lvl, m_lvl = to_level(f_smooth), to_level(m_smooth)
        lvl_pairs = []
        for ch, out in pairs:
            full = replace(ch, fixed=presmooth(ch.fixed), moving=presmooth(ch.moving))
            on_level = replace(ch, fixed=to_level(full.fixed), moving=to_level(full.moving))
            lvl_pairs.append((on_level, full if itk_pyramid else None, out))

        if weight is not None:
            w_lvl = to_level(weight).clamp(min=0.0)
        elif mask is not None:
            w_lvl = (to_level(mask) > 0.5).float()
        else:
            w_lvl = torch.ones(target, device=device)

        # Bring the running fields onto this level's grid.
        if itk_pyramid:
            phi_f, inv_f, phi_m, inv_m = (
                _itk_field_between(fld, prev_factors, factors, full_shape)  # type: ignore[arg-type]
                for fld in (phi_f, inv_f, phi_m, inv_m)
            )
        else:
            phi_f = _resize_field(*phi_f, target)
            inv_f = _resize_field(*inv_f, target)
            phi_m = _resize_field(*phi_m, target)
            inv_m = _resize_field(*inv_m, target)

        def level_spline(
            knots: Knots, _lev: int = lev, _shape=target
        ) -> BSplineFieldSmoother | None:
            if not any(knots) if isinstance(knots, tuple) else knots <= 0:
                return None
            if isinstance(knots, tuple):
                spans = list(knots)
            else:
                sizes = spacing or (1.0, 1.0, 1.0)
                gap = knots * (voxel_scale(sizes) if spacing else 1.0)
                spans = mesh_for_knots(full_shape, sizes, gap)
            mesh = [k << _lev for k in spans]
            return BSplineFieldSmoother(_shape, mesh, config.spline_order, device, fixed.dtype)

        prev_factors = factors
        if n_iter <= 0:  # ANTs' "x0": the level's grid, and nothing done on it
            level_stats.append(LevelStats(0, 0, 0, early_stopped=False))
            continue

        if config.verb >= 1:
            print(
                f"formwarp: level {lev + 1}/{n_levels} shrink={factor} "
                f"smooth={sigma:g}vox grid={target[2]}x{target[1]}x{target[0]} "
                f"iters={n_iter} metric={config.metric}"
            )

        # Rebuilt per level: the normal is a grid-relative quantity, so it has to be
        # measured on the grid the updates actually live on.
        guard = None
        if cover is not None and config.void_guard > 0.0:
            guard = _void_guard_field(to_level(cover.float()))

        # The level sees one resolved value for each; everything below reads a scalar.
        level_config = replace(config, update_var=update_vars[lev], total_var=total_vars[lev])

        if recorder is not None:
            recorder.set_context(f"L{lev + 1}/{n_levels} shrink {factor}")
        (phi_f, inv_f, phi_m, inv_m), stats = _syn_level(
            f_lvl,
            m_lvl,
            w_lvl,
            (phi_f, inv_f, phi_m, inv_m),
            n_iter,
            level_config,
            level_tag=f"L{lev + 1}",
            guard=guard,
            recorder=recorder,
            full_images=(f_smooth, m_smooth, factors) if itk_pyramid else None,
            beyond=beyond,
            channels=lvl_pairs,
            voxel=None
            if spacing is None
            else (
                spacing[0] * factors[2] / min(spacing),
                spacing[1] * factors[1] / min(spacing),
                spacing[2] * factors[0] / min(spacing),
            ),
            masks=metric_masks,  # type: ignore[arg-type]
            splines=(level_spline(config.update_knots), level_spline(config.total_knots)),
            axes=axes,
        )
        level_stats.append(stats)
        if recorder is not None:
            recorder.capture(
                [[inv_f, phi_m]],
                label=f"best @ it {stats.best_iter}  cost {stats.best_cost:.5f}",
                pinned=True,
            )

    # Restore to full resolution if the finest level was still shrunk.
    if itk_pyramid:
        phi_f, inv_f, phi_m, inv_m = (
            _itk_field_between(fld, prev_factors, (1, 1, 1), full_shape)  # type: ignore[arg-type]
            for fld in (phi_f, inv_f, phi_m, inv_m)
        )
    else:
        phi_f = _resize_field(*phi_f, full_shape)  # type: ignore[arg-type]
        inv_f = _resize_field(*inv_f, full_shape)  # type: ignore[arg-type]
        phi_m = _resize_field(*phi_m, full_shape)  # type: ignore[arg-type]
        inv_m = _resize_field(*inv_m, full_shape)  # type: ignore[arg-type]

    # Compose the half-warps into total transforms.
    #   moving->fixed (resample moving into fixed grid): apply inv_f (fixed->middle)
    #     then phi_m (middle->moving).
    #   fixed->moving (inverse): apply inv_m (moving->middle) then phi_f (middle->fixed).
    dummy_hdr: dict = {}
    fwd = compose_warp_then_warp(NonlinearWarp(*inv_f, dummy_hdr), NonlinearWarp(*phi_m, dummy_hdr))
    inv = compose_warp_then_warp(NonlinearWarp(*inv_m, dummy_hdr), NonlinearWarp(*phi_f, dummy_hdr))
    fwd_t = (fwd.xd, fwd.yd, fwd.zd)
    inv_t = (inv.xd, inv.yd, inv.zd)

    # Final warped image: one pass of the original moving through the total warp,
    # with the high-order final kernel (sharpness), like qwarp's final pass.
    warped = warp_image(moving, fwd_t[0], fwd_t[1], fwd_t[2], mode=config.final_interp)

    return SynResult(
        warped=warped,
        fwd=fwd_t,
        inv=inv_t,
        fixed_to_mid=phi_f,
        moving_to_mid=phi_m,
        mid_to_fixed=inv_f,
        mid_to_moving=inv_m,
        levels=level_stats,
    )
