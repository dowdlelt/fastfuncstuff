"""GPU-accelerated motion correction for fMRI/fNIRS timeseries.

Gauss-Newton weighted least squares (GN-WLS) rigid-body registration,
matching AFNI's 3dvolreg algorithm. Optional LPA cost via Powell optimizer.

Produces AFNI-compatible output files (.1D, .aff12.1D).
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from fastfuncstuff.memory import (
    compute_moco_resample_batch_size,
    make_vram_debugger,
    moco_resample_bytes,
)

# Suppress PyTorch internal deprecation warnings from torch.compile
warnings.filterwarnings("ignore", message=".*torch._prims_common.check.*", category=FutureWarning)

from fastfuncstuff.utils import MPS_DEVICE, hugepage_empty  # noqa: E402

from .affine import (  # noqa: E402
    _build_homo_coords,
    apply_affine_interp,
    apply_affine_interp_batched,
    apply_affine_wsinc5,
    dicom_matrix_to_voxel,
    identity_params,
    params_to_matrix,
    params_to_matrix_batched,
    resample_affine_fast,
    voxel_matrix_to_dicom,
)
from .cost import _separable_smooth_3d, lpa_correlation  # noqa: E402
from .interp import _separable_resample_3d, no_gather_compile, warp_image  # noqa: E402
from .prefiltered_interp import TAPS  # noqa: E402
from .shear import (  # noqa: E402
    FOURIER_POLY,
    batched_shear_available,
    shear_gn_rhs_cpu,
    shear_resample,
    shear_resample_batched,
    split_fourier_mode,
)

try:  # Triton kernel is CUDA-only; absence must not break CPU/MPS installs
    from .shear_triton import shear_resample_triton
except Exception:  # pragma: no cover - triton not installed
    shear_resample_triton = None
from fastfuncstuff import policy_linalg as plinalg  # noqa: E402

from .weight import compute_weight_image  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration & result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MocoConfig:
    """Configuration for motion correction."""

    base_index: int = 0  # Reference volume index (0 = first)
    cost: str = "wls"  # "wls", "lpa", or "quad"
    # linear|cubic|quintic|heptic|wsinc5|fourier|fourier3d. fourier: see
    # shear.FOURIER_AXES; paths that cannot shear fall back to heptic.
    interp: str = "heptic"  # during estimation
    final_interp: str = "wsinc5"  # for the output
    max_iter: int = 23  # Per-volume GN iterations (matches 3dvolreg -maxite)
    twopass: bool = False  # Coarse blur + fine pass
    # Estimation-only Gaussian FWHM in VOXELS (see _estimation_view). Off by
    # default: 1.5 was best for motion parameters on complex-magnitude truth,
    # but on real runs it left slightly more motion-locked variance.
    blur_fwhm: float = 0.0
    # Estimation-only Gaussian along the slice axis (k), sigma in slices; None =
    # auto (1.0 with interp="fourier", else 0). See _slice_lowpass_sigma.
    slice_lowpass: float | None = None
    dxy_thresh: float = 0.01  # Translation convergence, voxels (3dvolreg -x_thresh)
    dph_thresh: float = 0.02  # Rotation convergence, degrees (3dvolreg -rot_thresh)
    chain_init: bool = (
        False  # Warm-start from previous volume (opt-in; under-detects TR-to-TR motion)
    )
    automask: bool = False  # Use automask for weighting
    weight_automask: bool = False  # automask × continuous weight (best of both)
    lpa_sigma: float = 4.0  # Kernel param for LPA cost (sigma or radius)
    lpa_kernel: str = "gauss"  # "gauss" or "box"
    powell_maxfev: int = 100  # Max function evals for LPA Powell
    fixed_iter: bool = False  # Fast mode: skip convergence, run exactly max_iter
    compile: bool = True  # Use torch.compile for hot path (CUDA only)
    use_shear: bool = True  # Shear-based rigid resample (AFNI THD_rota_vol): estimation + final
    # WLS: voxels whose sample leaves the source grid take no weight (slabs moved
    # by more than the edge band). Default WLS paths only: -fixed_iter, the masked
    # non-shear path, lpa and quad keep the resampler's zero fill.
    valid_overlap: bool = True
    skip_resample: bool = False  # Estimate only: skip Pass 2 (no aligned output produced)
    device: str | None = None
    verb: int = 1
    debug_memory: bool = False
    quad_filter_size: int = 7
    quad_center_freq: float = math.pi / 3.0
    quad_bandwidth: float = 2.0

    # -reweight: data-driven weight refinement pre-pass (see moco_reweight.py).
    reweight: bool = False
    reweight_tolerance: float = 1.1  # no penalty within this multiple of the global ratio
    reweight_min_motion: float = 0.05  # guard: skip if global motion below this
    # When set, use these directly instead of recomputing (used by the recursive
    # global/preweight estimate so it reuses the full estimation path without
    # rebuilding the weight or the expensive derivative images).
    weight_override: Tensor | None = None
    derivs_override: Tensor | None = None

    # Slice-timing-aware estimation (space-time realignment, application-loop 1a).
    # When slice_times is set, moco_spacetime() alternates joint slice-timing +
    # motion correction with re-estimation, so motion is estimated on data with
    # the slice-timing-vs-BOLD confound removed. See [[Space-time realignment]].
    slice_times: list[float] | None = None
    st_tr: float | None = None  # TR (seconds); required with slice_times
    st_tzero: float | None = None  # reference time; default = mean(slice_times)
    st_tinterp: str = "cubic"  # temporal kernel: linear|cubic|wsinc5|wsinc9
    st_iters: int = 2  # outer refinement iterations (1 == tshift-then-moco)


@dataclass
class MocoResult:
    """Result from motion correction."""

    aligned: Tensor  # (nt, nz, ny, nx) corrected timeseries
    params: np.ndarray  # (nt, 6) rigid params per volume [dx,dy,dz,rz,rx,ry]
    matrices_vox: Tensor  # (nt, 4, 4) voxel-space matrices
    matrices_dicom: np.ndarray  # (nt, 4, 4) DICOM-space matrices
    max_displacement: np.ndarray  # (nt,) max displacement in mm
    rms_before: np.ndarray  # (nt,) weighted RMS before alignment
    rms_after: np.ndarray  # (nt,) weighted RMS after alignment
    n_iters: np.ndarray  # (nt,) iterations per volume

    # Populated only when -reweight ran (else None).
    weight_orig: Tensor | None = None  # (nz, ny, nx) original weight
    weight_refined: Tensor | None = None  # (nz, ny, nx) reweighted weight
    patch_labels: Tensor | None = None  # (nz, ny, nx) legacy-named downweighted mask
    params_preweight: np.ndarray | None = None  # (nt, 6) params under original weight
    reweight_applied: bool = False  # False if the low-motion guard skipped it


# ---------------------------------------------------------------------------
# Derivative images (computed once from base)
# ---------------------------------------------------------------------------


def _rigid_params(device, dtype) -> Tensor:
    """Return (12,) identity params for rigid body (scales=1, shear=0)."""
    return identity_params(device=device, dtype=dtype)


def centered_rigid_p2m(
    shape: tuple[int, int, int], voxel_sizes: tuple[float, float, float] | None = None
):
    """``params_to_matrix`` (and batched) with the rotation pivot at the grid centre.

    ``params_to_matrix`` rotates about voxel index (0,0,0), a corner of the
    volume. As a GN parametrization that is poor: a corner rotation is a centre
    rotation plus a translation with a ~100-voxel lever, so the rotation and
    translation Jacobian columns are nearly collinear -- the ill-conditioning the
    float64 normal equations were added to survive -- and every additive step
    carries more nonlinearity. 3dvolreg pivots at the centre (THD_rota3D);
    doing the same halved moco's GN iterations and its gap to 3dvolreg.

    Only the parametrization moves: the matrices returned are ordinary
    voxel-index pulls, so everything downstream of ``matrices_vox`` is unchanged.

    ``voxel_sizes`` (dx, dy, dz) puts the rotation in millimetres: the pull is
    ``D^-1 R D`` in index space. A head moves rigidly in mm, so a rotation built
    in index space is, on anisotropic voxels, a rotation plus a stretch and shear
    of about angle x anisotropy -- singular values 0.9989..1.0011 on a 0.9 deg
    run at 2.5x2.5x2.75 mm, where 3dvolreg's are exactly 1. Translations stay in
    voxels, which is exact. ``None`` keeps the index-space rotation.
    """
    nz, ny, nx = shape
    c64 = torch.tensor([(nx - 1) / 2.0, (ny - 1) / 2.0, (nz - 1) / 2.0], dtype=torch.float64)
    vs = None if voxel_sizes is None else torch.tensor(voxel_sizes, dtype=torch.float64)

    def _rot(L: Tensor) -> Tensor:
        if vs is None:
            return L
        v = vs.to(device=L.device, dtype=L.dtype)
        return L * v / v[:, None]  # D^-1 L D

    def p2m(params: Tensor) -> Tensor:
        M = params_to_matrix(params)
        c = c64.to(device=M.device, dtype=M.dtype)
        L = _rot(M[:3, :3])
        t = M[:3, 3] + c - L @ c
        return torch.cat([torch.cat([L, t[:, None]], dim=1), M[3:]], dim=0)

    def p2m_batched(params: Tensor) -> Tensor:
        M = params_to_matrix_batched(params)
        c = c64.to(device=M.device, dtype=M.dtype)
        L = _rot(M[:, :3, :3])
        t = M[:, :3, 3] + c - L @ c
        return torch.cat([torch.cat([L, t[:, :, None]], dim=2), M[:, 3:]], dim=1)

    return p2m, p2m_batched


def _coarse_config(config: MocoConfig) -> MocoConfig:
    """The -twopass coarse stage's solver settings, as 3dvolreg runs them.

    3dvolreg's first pass interpolates LINEARLY on the blurred volumes and
    doubles its convergence thresholds (VL_twoblur * VL_dxy/VL_dph): heptic
    buys nothing on a 4 mm-blurred image, and the coarse result only seeds the
    fine pass. Linear is 2 taps per 1D shear pass against heptic's 8.
    """
    return replace(
        config,
        interp="linear",
        dxy_thresh=2.0 * config.dxy_thresh,
        dph_thresh=2.0 * config.dph_thresh,
    )


def compute_derivative_images(
    base: Tensor,
    device: torch.device,
    verb: int = 0,
    use_shear: bool = False,
    p2m_batched_fn=params_to_matrix_batched,
    trans_delta: float = 0.07,
    rot_delfac: float = 1.5,
) -> Tensor:
    """Compute 6 spatial derivative images of the base via central differences.

    Uses wsinc5 interpolation for accuracy. Computed once and reused for all
    volumes and iterations.

    Args:
        base: (nz, ny, nx) reference volume on device.
        device: torch device.
        verb: verbosity level.
        use_shear: resample via the 4-way shear decomposition (AFNI's
            THD_rota3D) rather than a scattered 3D gather. 12 full-volume
            wsinc5 resamples cost ~5.6s the gather way and ~1.0s this way on a
            104x104x66 grid, before any compile.

    Returns:
        (6, nz*ny*nx) derivative images flattened.

    ``trans_delta`` (voxels) and ``rot_delfac`` set the finite-difference steps,
    as 3dvolreg's -delta does (rotation step 2*rot_delfac/(nx+ny+nz) rad). These
    are SECANT derivatives on purpose: 3dvolreg uses 0.7 for both. The defaults
    are the historical values (0.07 looks like a dropped zero from 0.70) kept for
    other callers; moco passes 3dvolreg's.
    """
    nz, ny, nx = base.shape
    dtype = base.dtype

    # Deltas from AFNI mri_3dalign.c
    rot_delta = 2.0 * rot_delfac / (nx + ny + nz)  # radians
    rot_delta_deg = math.degrees(rot_delta)

    deltas = torch.tensor(
        [
            trans_delta,
            trans_delta,
            trans_delta,
            rot_delta_deg,
            rot_delta_deg,
            rot_delta_deg,
        ],
        device=device,
        dtype=dtype,
    )

    # Build 12 param sets: 6 params × 2 (plus/minus)
    all_params = []
    for k in range(6):
        p_plus = _rigid_params(device, dtype)
        p_plus[k] += deltas[k]
        all_params.append(p_plus)

        p_minus = _rigid_params(device, dtype)
        p_minus[k] -= deltas[k]
        all_params.append(p_minus)

    param_batch = torch.stack(all_params)  # (12, 12)
    matrices = p2m_batched_fn(param_batch)  # (12, 4, 4)

    # Resample all 12 at once using wsinc5 for accuracy
    if verb >= 2:
        print("  Computing 12 derivative resamples (wsinc5)...")

    derivs = torch.zeros(6, nz * ny * nx, device=device, dtype=dtype)

    if use_shear and batched_shear_available(device, "wsinc5") and device.type == "cpu":
        # All twelve in one batched call (one volume per thread); the rotation
        # lanes are single-axis and take padded three-shear plans there.
        res, valid = shear_resample_batched(
            base[None].expand(12, nz, ny, nx), matrices, base.shape, "wsinc5"
        )
        for i in (~valid).nonzero(as_tuple=True)[0].tolist():  # essentially never
            res[i] = apply_affine_wsinc5(base, matrices[i], base.shape)
        derivs = (res[0::2] - res[1::2]).reshape(6, -1)
        return derivs / (2.0 * deltas[:, None])

    def _accumulate() -> None:
        for i in range(12):
            if use_shear:
                resampled = shear_resample(base, matrices[i], base.shape, "wsinc5")
                if resampled is None:  # degenerate decomposition; essentially never
                    resampled = apply_affine_wsinc5(base, matrices[i], base.shape)
            else:
                resampled = apply_affine_wsinc5(base, matrices[i], base.shape)
            k = i // 2
            if i % 2 == 0:  # plus
                derivs[k] += resampled.reshape(-1)
            else:  # minus
                derivs[k] -= resampled.reshape(-1)

    if use_shear:
        # Deliberately NOT one-shot here. These 12 resamples run through the same
        # 1D shear pass the GN loop is about to hammer, so the seconds they spend
        # eager are exactly the evidence that the compile will pay off -- letting
        # them feed the budget makes the estimation loop compile sooner.
        _accumulate()
    else:
        # Twelve full-volume resamples, run once per process and never again. Left to
        # the resampler's own eager-vs-compiled heuristic they look like the opening
        # of a long loop, so it compiles here and the warmup (~2.9s, and not amortized
        # by inductor's cache across separate CLI invocations) lands on a step whose
        # eager cost is ~0.5s. Declare the one-shot instead.
        with no_gather_compile():
            _accumulate()

    # Central difference: (I+ - I-) / (2 * delta)
    for k in range(6):
        derivs[k] /= 2.0 * deltas[k]

    return derivs


# ---------------------------------------------------------------------------
# Gauss-Newton WLS solver
# ---------------------------------------------------------------------------


def _gather_mode(interp: str) -> str:
    """The kernel a general (gather) resampler uses for ``interp``: it has no
    Fourier kernel, so the Fourier modes take their polynomial."""
    return split_fourier_mode(interp)[1]


def _shear_resample_fn(
    source: Tensor,
    matrix: Tensor,
    coords: Tensor,
    interp: str,
    output_shape: tuple[int, int, int],
) -> Tensor:
    """``resample_affine_fast`` signature, backed by the 4-way shear.

    ``coords`` is unused by the shear (it works on whole rows, not a scattered
    point list) but is kept so this drops into the GN solvers' ``resample_fn``
    slot -- and is what the fallback needs when a decomposition comes back
    degenerate, which requires a rotation large enough to need the unimplemented
    180-degree flip branch and so does not happen for motion correction.
    """
    warped = shear_resample(source, matrix, tuple(output_shape), interp)
    if warped is None:
        poly = split_fourier_mode(interp)[1]
        warped = resample_affine_fast(source, matrix, coords, poly, output_shape)
    return warped


def _weighted_rms(base: Tensor, source: Tensor, weight: Tensor) -> float:
    """Compute weighted RMS difference between two volumes."""
    diff = base - source
    w_sum = plinalg.stable_sum(weight).clamp(min=1e-10)
    rms = (plinalg.stable_sum(weight * diff * diff) / w_sum).sqrt()
    return float(rms.item())


def _weight_box_corners(weight: Tensor) -> Tensor | None:
    """(4, 8) homogeneous (x, y, z, 1) index corners of the weight's nonzero box.

    A rigid map sends that box's interior inside its mapped corners' hull, so
    when every mapped corner lies inside the source grid no weighted sample can
    come from outside it (see :func:`_leaves_source`). None for an empty weight.
    """
    nz = (weight > 0).nonzero()
    if nz.numel() == 0:
        return None
    lo, hi = nz.min(0).values.flip(0), nz.max(0).values.flip(0)  # (x, y, z)
    corners = torch.tensor(
        [[(hi if (c >> a) & 1 else lo)[a].item() for a in range(3)] + [1.0] for c in range(8)],
        device=weight.device,
        dtype=weight.dtype,
    )
    return corners.t()


def _leaves_source(mats: Tensor, corners: Tensor, shape: tuple[int, int, int]) -> Tensor:
    """(B,) True where a matrix maps part of the weighted box outside the source grid."""
    nz, ny, nx = shape
    src = (mats if mats.ndim == 3 else mats[None]) @ corners  # (B, 4, 8)
    hi = torch.tensor([nx - 1, ny - 1, nz - 1], device=src.device, dtype=src.dtype)[None, :, None]
    return ((src[:, :3] < 0) | (src[:, :3] > hi)).any(dim=(1, 2))


def _supported(ones_warped: Tensor) -> Tensor:
    """Voxels whose sample point lies inside the source, from a ones volume resampled
    with LINEAR taps (1 exactly when both neighbours are inside). Not the estimation
    kernel's own taps: a heptic reaches 4 voxels, and requiring all of them inside
    dropped most of a 16-slice slab and worsened the fit. Both devices zero-fill
    the outer taps identically, so the sample point is the criterion that matters."""
    return (ones_warped - 1).abs() < 1e-4


def _trust_step(dp: Tensor) -> Tensor:
    """Scale a (..., 6) GN step to at most 1 voxel / 1 degree per iteration.

    Used only while the support restriction is active: with a third of a thin
    slab dropped, the in-plane rotations are barely constrained, a full step
    overshoots, the support shifts with it and the fit runs away (20+ degrees on
    a synthetic 16-slice slab moved 5 slices under -twopass). The converged
    answer is unchanged; only the path to it is.
    """
    big = torch.maximum(dp[..., :3].abs().amax(-1), dp[..., 3:6].abs().amax(-1))
    return dp * (1.0 / big.clamp_min(1.0)).unsqueeze(-1)


def _weight_where_supported(
    weight_flat, matrix, source, coords, interp, shape, resample_fn, corners
) -> Tensor:
    """``weight_flat`` without the voxels whose sample under ``matrix`` left the
    source -- for comparing two transforms' costs on the data each one sees."""
    if corners is None or not bool(_leaves_source(matrix, corners, shape)[0]):
        return weight_flat
    sup = _supported(resample_fn(torch.ones_like(source), matrix, coords, "linear", shape))
    return weight_flat * sup.reshape(-1)


def _support_restricted(
    weight_flat: Tensor, WJ: Tensor, JtWJ: Tensor, sup: Tensor
) -> tuple[Tensor, Tensor | None]:
    """Weight and normal matrix with the voxels whose sample left the source removed.

    A sample from outside the source grid is the resampler's fill (zero), not
    data: compared with the base it is a large, meaningless residual. On a thin
    slab moved by a few slices that is a third of the volume, the fit turns
    ill-conditioned, and the batched CUDA and per-volume CPU solvers settled up
    to 0.7 mm / deg apart on the same stack (ds004539 cross-run). Only the lost
    voxels' share leaves the Gram (``_gram_normal_eq`` is ``WJ @ WJ.T``), so this
    costs little. Returns ``(weight, None)`` when nothing weighted was lost.
    """
    lost = (weight_flat > 0) & ~sup
    if not bool(lost.any()):
        return weight_flat, None
    return weight_flat * sup, JtWJ - _gram_normal_eq(WJ[:, lost], WJ.device)


def _unweighted_rms(base: Tensor, source: Tensor) -> float:
    """Compute unweighted RMS difference (matching AFNI 3dvolreg)."""
    diff = base - source
    rms = (diff * diff).mean().sqrt()
    return float(rms.item())


def _prefer_wls_incumbent(
    base_flat: Tensor,
    source: Tensor,
    weight_flat: Tensor,
    incumbent: Tensor,
    candidate: Tensor,
    coords: Tensor,
    interp: str,
    output_shape: tuple[int, int, int],
    resample_fn=resample_affine_fast,
    p2m_fn=params_to_matrix,
    incumbent_rms: float | None = None,
    support_corners: Tensor | None = None,
) -> Tensor:
    """Return the candidate only when it improves on a stage's incoming transform.

    ``incumbent_rms``: the incumbent's weighted RMS when the caller already has
    it -- gauss_newton_rigid's ``init_rms_out`` -- saving one full resample per
    stage per volume (a quarter of CPU -twopass time went to these checks).
    """

    def weight_for(matrix):
        return _weight_where_supported(
            weight_flat, matrix, source, coords, interp, output_shape, resample_fn, support_corners
        )

    with torch.no_grad():
        if incumbent_rms is None:
            m = p2m_fn(incumbent)
            incumbent_warped = resample_fn(source, m, coords, interp, output_shape)
            incumbent_rms = _weighted_rms(base_flat, incumbent_warped.reshape(-1), weight_for(m))
        m = p2m_fn(candidate)
        candidate_warped = resample_fn(source, m, coords, interp, output_shape)
        candidate_rms = _weighted_rms(base_flat, candidate_warped.reshape(-1), weight_for(m))
    return incumbent.clone() if incumbent_rms < candidate_rms else candidate


def _gram_normal_eq(WJ: Tensor, device: torch.device) -> Tensor:
    """Form the (6, 6) registration normal-equation matrix J'WJ.

    AFNI accumulates these in double (mri_lsqfit.c: "internal calculations are
    done with doubles"); in float32 the Gram + 6×6 solve lose ~50% of the GN
    step once J'WJ is ill-conditioned (low tSNR, collinear drift), float64 drops
    that to ~0.2%. On accelerators this one shared reduction runs on CPU in
    float64; the prepared 6x6 inverse returns to the device in float32. That
    avoids both consumer-CUDA float64 throughput and MPS's lack of float64.
    """
    WJ64 = WJ.double() if device.type == "cpu" else WJ.detach().cpu().double()
    return plinalg.stable_mm(WJ64, WJ64.t())


def _weighted_jacobian(weight: Tensor, derivs: Tensor, base: Tensor) -> Tensor:
    """``weight * derivs`` with the base image projected out, so a volume's overall
    brightness is fitted, not read as motion.

    3dvolreg fits ``[base, d1..d6]`` for the same reason. A volume dimmer than the base (T1
    recovery after the first volumes) otherwise leaks into the motion wherever the weighted
    base is not orthogonal to the derivatives, as at the cut ends of a slab: 0.12 mm for a 7%
    drop, 0.03 mm with this. The normal equations weight twice, so the projection does too.
    """
    WJ = weight.reshape(1, -1) * derivs  # (6, N)
    wb = (weight.reshape(-1) * base.reshape(-1))[None]  # (1, N)
    # Sums over the whole volume: in float32 their last bits followed the thread count.
    if WJ.device.type == "cpu":
        wb64 = wb.to(torch.float64)
        energy = plinalg.stable_mm(wb64, wb64.t())
        along = plinalg.stable_mm(WJ.to(torch.float64), wb64.t())
    else:
        energy, along = wb @ wb.t(), WJ @ wb.t()
    if not bool(energy > 0):
        return WJ
    return WJ - (along / energy).to(WJ.dtype) * wb


def _prepare_normal_solve(
    JtWJ: Tensor, device: torch.device, dtype: torch.dtype
) -> tuple[Tensor, Tensor | None]:
    """Prepare the fixed 6x6 GN solve with a stable hybrid-precision path."""
    eps = 1e-6 * JtWJ.diagonal().mean()
    reg = JtWJ + eps * torch.eye(6, device=JtWJ.device, dtype=JtWJ.dtype)
    if device.type == "cpu":
        lu, pivots = plinalg.lu_factor(reg)
        return lu, pivots
    inv = plinalg.solve(reg, torch.eye(6, dtype=torch.float64))
    return inv.to(device=device, dtype=dtype), None


def _normal_solve(prepared: tuple[Tensor, Tensor | None], rhs: Tensor) -> Tensor:
    """Apply a solve prepared by :func:`_prepare_normal_solve`."""
    factor, pivots = prepared
    if pivots is None:
        return factor @ rhs.to(factor.dtype)
    rhs_work = rhs.to(factor.dtype)
    if rhs_work.ndim == 1:
        return plinalg.lu_solve(factor, pivots, rhs_work.unsqueeze(1)).squeeze(1)
    return plinalg.lu_solve(factor, pivots, rhs_work)


def gauss_newton_rigid(
    base_flat: Tensor,
    source: Tensor,
    weight_flat: Tensor,
    WJ: Tensor,
    JtWJ: Tensor,
    init_params: Tensor,
    config: MocoConfig,
    coords: Tensor | None = None,
    p2m_fn=params_to_matrix,
    resample_fn=resample_affine_fast,
    init_rms_out: list[float] | None = None,
    support_corners: Tensor | None = None,
) -> tuple[Tensor, int]:
    """Per-volume Gauss-Newton WLS rigid body registration.

    Args:
        base_flat: (N,) flattened base volume.
        source: (nz, ny, nx) source volume on device.
        weight_flat: (N,) flattened weight image.
        WJ: (6, N) weighted Jacobian.
        JtWJ: (6, 6) normal equation matrix (constant).
        init_params: (12,) initial parameter guess.
        config: MocoConfig.
        coords: (4, N) pre-built homogeneous coordinate grid (optional).
            If provided, avoids rebuilding meshgrid every iteration.
        p2m_fn: Function to convert params to matrix (default: params_to_matrix).
        resample_fn: Function to resample source (default: resample_affine_fast).
        init_rms_out: if given, receives the weighted RMS at ``init_params`` --
            free from the first iteration's residual, and exactly what
            ``_weighted_rms`` would compute after a resample of its own.
        support_corners: the weight box (:func:`_weight_box_corners`). When the
            current transform maps part of it outside the source, voxels whose
            sample is not fully inside take no weight (see
            :func:`_support_restricted`); otherwise nothing changes.

    Returns:
        (params, n_iters): optimized (12,) parameters and iteration count.
    """
    device = source.device
    dtype = source.dtype
    params = init_params.clone()
    output_shape = source.shape

    # Build coords once if not provided
    if coords is None:
        coords = _build_homo_coords(output_shape, device, dtype)

    normal_solve = _prepare_normal_solve(JtWJ, device, dtype)
    # Only the shear resampler has a Fourier kernel; a gather gets the polynomial.
    interp = config.interp if resample_fn is _shear_resample_fn else _gather_mode(config.interp)

    for it in range(config.max_iter):
        matrix = p2m_fn(params)
        warped = resample_fn(source, matrix, coords, interp, output_shape)
        warped_flat = warped.reshape(-1)
        weight_it, solve_it = weight_flat, normal_solve
        if support_corners is not None and bool(
            _leaves_source(matrix, support_corners, output_shape)[0]
        ):
            ones = torch.ones_like(source)
            sup = _supported(resample_fn(ones, matrix, coords, "linear", output_shape))
            weight_it, JtWJ_it = _support_restricted(weight_flat, WJ, JtWJ, sup.reshape(-1))
            if JtWJ_it is not None:
                solve_it = _prepare_normal_solve(JtWJ_it, device, dtype)

        # Weighted residual (zero where the sample left the source, so WJ @ residual
        # sums over the supported voxels only)
        diff = base_flat - warped_flat
        residual = weight_it * diff
        if it == 0 and init_rms_out is not None:
            w_sum = weight_it.sum().clamp(min=1e-10)
            init_rms_out.append(float(((residual * diff).sum() / w_sum).sqrt().item()))

        # Right-hand side: J^T W r
        JtWr = plinalg.stable_mm(WJ, residual[:, None])[:, 0]  # (6,)

        dp = _normal_solve(solve_it, JtWr)
        if weight_it is not weight_flat:
            dp = _trust_step(dp)

        # Update only rigid params (first 6)
        params[:6] += dp.to(params.dtype)

        # Convergence check
        trans_converged = (dp[:3].abs() < config.dxy_thresh).all()
        rot_converged = (dp[3:].abs() < config.dph_thresh).all()
        if it >= 1 and trans_converged and rot_converged:
            return params, it + 1

    return params, config.max_iter


def gauss_newton_rigid_masked(
    base_flat_masked: Tensor,
    source: Tensor,
    weight_flat_masked: Tensor,
    WJ_masked: Tensor,
    JtWJ: Tensor,
    init_params: Tensor,
    config: MocoConfig,
    coords_masked: Tensor,
    p2m_fn=params_to_matrix,
) -> tuple[Tensor, int]:
    """GN solver with convergence check, operating only on masked voxels."""
    device = source.device
    params = init_params.clone()

    normal_solve = _prepare_normal_solve(JtWJ, device, source.dtype)

    for it in range(config.max_iter):
        matrix = p2m_fn(params)
        src_coords = matrix @ coords_masked  # (4, M)
        warped = _separable_resample_3d(
            source, src_coords[0], src_coords[1], src_coords[2], _gather_mode(config.interp)
        )  # (M,)
        residual = weight_flat_masked * (base_flat_masked - warped)

        JtWr = WJ_masked @ residual
        dp = _normal_solve(normal_solve, JtWr)

        params[:6] += dp.to(params.dtype)

        trans_converged = (dp[:3].abs() < config.dxy_thresh).all()
        rot_converged = (dp[3:].abs() < config.dph_thresh).all()
        if it >= 1 and trans_converged and rot_converged:
            return params, it + 1

    return params, config.max_iter


def gauss_newton_rigid_fixed(
    base_flat: Tensor,
    source: Tensor,
    weight_flat: Tensor,
    WJ: Tensor,
    JtWJ: Tensor,
    init_params: Tensor,
    coords: Tensor,
    max_iter: int,
    interp: str,
    resample_fn=resample_affine_fast,
    p2m_fn=params_to_matrix,
) -> Tensor:
    device = source.device
    params = init_params.clone()
    output_shape = tuple(source.shape)

    normal_solve = _prepare_normal_solve(JtWJ, device, source.dtype)

    for _ in range(max_iter):
        matrix = p2m_fn(params)
        warped = resample_fn(source, matrix, coords, interp, output_shape)
        residual = weight_flat * (base_flat - warped.reshape(-1))

        JtWr = WJ @ residual
        dp = _normal_solve(normal_solve, JtWr)

        params[:6] += dp.to(params.dtype)

    return params


def gauss_newton_rigid_fixed_masked(
    base_flat_masked: Tensor,
    source: Tensor,
    weight_flat_masked: Tensor,
    WJ_masked: Tensor,
    JtWJ: Tensor,
    init_params: Tensor,
    coords_masked: Tensor,
    max_iter: int,
    interp: str,
    p2m_fn=params_to_matrix,
) -> Tensor:
    """GN solver operating only on masked (non-zero weight) voxels.

    coords_masked is (4, M) where M < N. Resamples only M voxels per iteration.
    """
    device = source.device
    params = init_params.clone()

    normal_solve = _prepare_normal_solve(JtWJ, device, source.dtype)

    for _ in range(max_iter):
        matrix = p2m_fn(params)
        src_coords = matrix @ coords_masked  # (4, M)
        warped = _separable_resample_3d(
            source, src_coords[0], src_coords[1], src_coords[2], interp
        )  # (M,)
        residual = weight_flat_masked * (base_flat_masked - warped)

        JtWr = WJ_masked @ residual  # (6,)
        dp = _normal_solve(normal_solve, JtWr)

        params[:6] += dp.to(params.dtype)

    return params


def batched_gn_estimate(
    sources: Tensor,
    base_flat: Tensor,
    weight_flat_1d: Tensor,
    WJ: Tensor,
    JtWJ: Tensor,
    shape: tuple[int, int, int],
    max_iter: int,
    interp: str,
    dxy_thresh: float,
    dph_thresh: float,
    fixed_iter: bool,
    init_params: Tensor | None = None,
    p2m_batched_fn=params_to_matrix_batched,
    support_corners: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Gauss-Newton WLS for a whole batch of volumes at once (batched shears).

    Identical normal-equation math to ``gauss_newton_rigid`` — only the resample
    is the batched shear (Triton on CUDA, Numba on the CPU), applied to the
    still-active volumes each iteration. Volumes
    start from identity (or ``init_params`` for a coarse-to-fine refine pass) and
    converge independently: once a volume's step is below threshold its update is
    frozen, and the loop ends when all have converged.

    Args:
        sources: (B, nz, ny, nx) source volumes.
        base_flat: (N,) flattened base. weight_flat_1d: (N,) weights.
        WJ: (6, N) weighted Jacobian. JtWJ: (6, 6) full normal matrix.
        init_params: optional (B,12) starting params (default: identity).
        support_corners: as in :func:`gauss_newton_rigid`; volumes whose
            transform leaves the source are solved with their own normal matrix.
    Returns:
        (params (B,12), n_iters (B,), invalid (B,)) — ``invalid`` flags volumes
        whose shear decomposition was ever degenerate (caller re-runs those).
    """
    assert batched_shear_available(sources.device, interp), "no batched shear here"
    B = sources.shape[0]
    device, dtype = sources.device, sources.dtype
    N = base_flat.numel()

    normal_solve = _prepare_normal_solve(JtWJ, device, dtype)

    if init_params is None:
        params = identity_params(device=device, dtype=dtype)[None].repeat(B, 1)
    else:
        params = init_params.clone()
    incumbent_mse = incumbent_valid = None
    active = torch.ones(B, dtype=torch.bool, device=device)
    n_iters = torch.full((B,), max_iter, dtype=torch.int32, device=device)
    invalid = torch.zeros(B, dtype=torch.bool, device=device)

    def support_weights(mats: Tensor) -> tuple[Tensor, dict[int, Tensor]]:
        """(B, N) weights with unsupported voxels removed, and each affected
        volume's own normal matrix (index -> 6x6)."""
        w = weight_flat_1d[None].expand(mats.shape[0], N)
        own: dict[int, Tensor] = {}
        if support_corners is None:
            return w, own
        leave = _leaves_source(mats, support_corners, shape)
        if not bool(leave.any()):
            return w, own
        rows = leave.nonzero(as_tuple=True)[0]
        ones = torch.ones((rows.numel(), *shape), device=device, dtype=dtype)
        sup, _ = shear_resample_batched(ones, mats[rows], shape, "linear")
        w = w.clone()
        for r, sv in zip(rows.tolist(), _supported(sup.reshape(rows.numel(), N)), strict=True):
            w_r, JtWJ_r = _support_restricted(weight_flat_1d, WJ, JtWJ, sv)
            if JtWJ_r is not None:
                w[r] = w_r
                own[r] = JtWJ_r
        return w, own

    def score(diff: Tensor, weights: Tensor) -> Tensor:
        return (weights * diff.square()).sum(1) / weights.sum(1).clamp_min(1e-10)

    all_rows = torch.arange(B, device=device)
    # CPU: warp and reduce each volume on one thread (no (B, N) residual).
    fused_rhs = device.type == "cpu"
    for it in range(max_iter):
        # Converged volumes are frozen, so resample only the active ones: late
        # iterations carry a handful of stragglers, not the whole batch.
        rows = all_rows if bool(active.all()) else active.nonzero(as_tuple=True)[0]
        mats = p2m_batched_fn(params[rows])  # (A,4,4)
        w_a, own = support_weights(mats)
        score_initial = it == 0 and init_params is not None
        if fused_rhs:
            # Keep the existing float32 matmul for restricted rows. Save only
            # those warps unless the fine pass also needs its initial score.
            ri = torch.tensor(list(own), dtype=torch.long) if own else None
            keep = all_rows if score_initial else ri
            save = None if keep is None else (keep, sources.new_empty((keep.numel(), N)))
            JtWr, valid_a = shear_gn_rhs_cpu(
                sources, rows, mats, shape, interp, base_flat, weight_flat_1d, WJ, save=save
            )
            JtWr = JtWr.to(dtype)
            if ri is not None:
                assert save is not None
                warped_o = save[1][ri] if score_initial else save[1]
                res_o = w_a[ri] * (base_flat[None] - warped_o)
                JtWr[ri] = res_o @ WJ.t()
                del res_o, warped_o
            if score_initial:
                assert save is not None
                incumbent_mse = score(base_flat[None] - save[1], w_a)
            del save
        else:
            warped, valid_a = shear_resample_batched(sources[rows], mats, shape, interp)
            diff = base_flat[None] - warped.reshape(rows.numel(), N)
            JtWr = (w_a * diff) @ WJ.t()
            if score_initial:
                incumbent_mse = score(diff, w_a)
            del warped, diff
        if score_initial:
            incumbent_valid = valid_a
        valid = torch.ones(B, dtype=torch.bool, device=device)
        valid[rows] = valid_a
        invalid = invalid | ~valid
        dp_a = _normal_solve(normal_solve, JtWr.t()).t().to(dtype)  # (A,6)
        for r, JtWJ_r in own.items():
            dp_a[r] = _trust_step(
                _normal_solve(_prepare_normal_solve(JtWJ_r, device, dtype), JtWr[r]).to(dtype)
            )
        dp = torch.zeros(B, 6, device=device, dtype=dtype)
        dp[rows] = dp_a

        # only update active, validly-decomposed volumes
        upd = (active & valid).unsqueeze(1).to(dtype)
        params = params.clone()
        params[:, :6] = params[:, :6] + dp * upd

        if not fixed_iter:
            conv = (dp[:, :3].abs() < dxy_thresh).all(1) & (dp[:, 3:].abs() < dph_thresh).all(1)
            conv = conv & (it >= 1)
            newly = active & conv
            n_iters = torch.where(newly, torch.full_like(n_iters, it + 1), n_iters)
            active = active & ~conv
            if not bool(active.any()):
                break

    if init_params is not None:
        # The first fine iteration already evaluated the coarse solution.
        candidate_mats = p2m_batched_fn(params)
        candidate_warped, candidate_valid = shear_resample_batched(
            sources, candidate_mats, shape, interp
        )
        if max_iter <= 0:
            return params, n_iters, ~candidate_valid
        assert incumbent_mse is not None and incumbent_valid is not None
        w_can, _ = support_weights(candidate_mats)
        candidate_mse = score(base_flat[None] - candidate_warped.reshape(B, N), w_can)
        keep_incumbent = incumbent_valid & (~candidate_valid | (incumbent_mse < candidate_mse))
        params = torch.where(keep_incumbent[:, None], init_params, params)
        invalid = invalid | ~incumbent_valid | ~candidate_valid
    return params, n_iters, invalid


# ---------------------------------------------------------------------------
# LPA solver (Powell-based)
# ---------------------------------------------------------------------------


def gn_lpa_rigid(
    base: Tensor,
    source: Tensor,
    weight: Tensor,
    init_params: Tensor,
    config: MocoConfig,
    p2m_fn=params_to_matrix,
) -> tuple[Tensor, int]:
    """Per-volume LPA-based rigid registration using Powell optimizer.

    Args:
        base: (nz, ny, nx) base volume.
        source: (nz, ny, nx) source volume.
        weight: (nz, ny, nx) weight image.
        init_params: (12,) initial parameters.
        config: MocoConfig.

    Returns:
        (params, n_evals): optimized (12,) parameters and eval count.
    """
    from scipy.optimize import minimize

    device = base.device
    dtype = base.dtype
    output_shape = base.shape

    # We optimize only the 6 rigid params, keeping scale=1 and shear=0
    x0 = init_params[:6].detach().cpu().numpy().copy()

    eval_count = [0]

    def cost_fn(x6):
        eval_count[0] += 1
        p = identity_params(device=device, dtype=dtype)
        p[:6] = torch.tensor(x6, device=device, dtype=dtype)
        matrix = p2m_fn(p)
        warped = apply_affine_interp(source, matrix, _gather_mode(config.interp), output_shape)
        # lpa_correlation returns higher = better, so negate for minimization
        cost = -lpa_correlation(
            base, warped, weight, sigma=config.lpa_sigma, kernel_type=config.lpa_kernel
        )
        return float(cost.item())

    result = minimize(
        cost_fn,
        x0,
        method="Powell",
        options={
            "maxfev": config.powell_maxfev,
            "xtol": 1e-4,
            "ftol": 1e-6,
        },
    )

    params = identity_params(device=device, dtype=dtype)
    params[:6] = torch.tensor(result.x, device=device, dtype=dtype)
    return params, eval_count[0]


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def compute_max_displacement(
    matrix_vox: Tensor,
    shape: tuple[int, int, int],
    voxel_sizes: np.ndarray,
) -> float | np.ndarray:
    """Compute maximum voxel displacement from a rigid transform (or a stack of them).

    Evaluates displacement at the 8 corners of the volume.

    Args:
        matrix_vox: (4, 4) voxel-space transformation matrix.
        shape: (nz, ny, nx) volume shape.
        voxel_sizes: (3,) voxel dimensions in mm [dx, dy, dz].

    Returns:
        Maximum displacement in mm.
    """
    nz, ny, nx = shape
    device = matrix_vox.device
    dtype = matrix_vox.dtype

    # 8 corner coordinates (x, y, z, 1)
    corners = torch.tensor(
        [
            [0, 0, 0, 1],
            [nx - 1, 0, 0, 1],
            [0, ny - 1, 0, 1],
            [nx - 1, ny - 1, 0, 1],
            [0, 0, nz - 1, 1],
            [nx - 1, 0, nz - 1, 1],
            [0, ny - 1, nz - 1, 1],
            [nx - 1, ny - 1, nz - 1, 1],
        ],
        device=device,
        dtype=dtype,
    ).T  # (4, 8)

    # Transformed corners; a (B, 4, 4) stack gives one value per matrix
    transformed = matrix_vox @ corners  # (..., 4, 8)

    # Displacement in voxel units
    disp_vox = transformed[..., :3, :] - corners[:3]  # (..., 3, 8)

    # Convert to mm
    vs = torch.tensor(voxel_sizes, device=device, dtype=dtype).reshape(3, 1)
    disp_mm = disp_vox * vs

    # Euclidean distance per corner
    dist = (disp_mm**2).sum(dim=-2).sqrt()  # (..., 8)
    if dist.dim() == 1:
        return float(dist.max().item())
    return dist.amax(dim=-1).cpu().double().numpy()


def _get_voxel_sizes(affine: np.ndarray) -> np.ndarray:
    """Extract voxel sizes from NIfTI affine matrix."""
    return np.sqrt((affine[:3, :3] ** 2).sum(axis=0))


#: AFNI 3dvolreg's motion-parameter columns, in its order, with their units.
AFNI_MOTION_LABELS: tuple[str, ...] = ("roll", "pitch", "yaw", "dS", "dL", "dP")
AFNI_MOTION_UNITS: tuple[str, ...] = ("deg", "deg", "deg", "mm", "mm", "mm")


def afni_motion_params(
    M_dicom: Tensor, affine: np.ndarray, vol_shape: tuple[int, int, int]
) -> np.ndarray:
    """(6,) correction params in 3dvolreg's convention for one DICOM matrix.

    Rotations are pivot-free; translations are not. ``matrix_to_params`` reads
    them about the DICOM origin -- the scanner isocentre, ~57 mm from this
    sub-pilot02 slab's centre -- so every degree of pitch leaked ~1 mm into dS
    and dP, inflating translation regressors and FD on rotating runs.
    3dvolreg's dS/dL/dP are the inverse matrix's translation about the
    CARDINAL grid centre (reproduced from its own aff12 + 1D files to 1e-4 mm).
    Returned negated, in solver order, so ``to_afni_motion`` stays the one
    place that flips signs and reorders columns.
    """
    return afni_motion_params_batched(M_dicom[None], affine, vol_shape)[0]


def afni_motion_params_batched(
    M_dicom: Tensor | np.ndarray, affine: np.ndarray, vol_shape: tuple[int, int, int]
) -> np.ndarray:
    """(B, 6) :func:`afni_motion_params` for a (B, 4, 4) stack, in one float64 pass.

    Per-volume calls cost ~1 ms each in tiny torch ops (SVD, det, inverse, the
    cardinal affine recomputed three times), ~0.15 s for a 152-volume run --
    a quarter of a warm CUDA run. Rotations come from the polar factor exactly
    as ``matrix_to_params`` takes them (R = U Vh, reflection-corrected, angles
    in its Rz Rx Ry order).
    """
    M = np.asarray(
        M_dicom.detach().cpu().double().numpy() if isinstance(M_dicom, Tensor) else M_dicom,
        dtype=np.float64,
    )
    c = _cardinal_centre_dicom(affine, vol_shape)
    A = M[:, :3, :3]
    Ai = np.linalg.inv(A)
    t_c = -np.einsum("bij,bj->bi", Ai, M[:, :3, 3]) + Ai @ c - c
    U, _, Vh = np.linalg.svd(A)
    flip = np.linalg.det(U @ Vh) < 0
    U[flip, :, -1] *= -1
    R = U @ Vh
    r2d = 180.0 / math.pi
    rx = np.arcsin(np.clip(R[:, 2, 1], -1.0, 1.0))
    ok = np.abs(np.cos(rx)) > 1e-6
    rz = np.where(ok, np.arctan2(-R[:, 0, 1], R[:, 1, 1]), np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    ry = np.where(ok, np.arctan2(-R[:, 2, 0], R[:, 2, 2]), 0.0)
    return np.concatenate([-t_c, np.stack([rz, rx, ry], axis=1) * r2d], axis=1)


def _cardinal_centre_dicom(affine: np.ndarray, vol_shape: tuple[int, int, int]) -> np.ndarray:
    """The grid centre in DICOM mm, read through the CARDINAL affine as 3dvolreg does."""
    from .nwarpforge import compute_cardinal_affine

    nz, ny, nx = vol_shape
    card = compute_cardinal_affine(np.asarray(affine, dtype=np.float64))
    centre_ras = card @ np.array([(nx - 1) / 2.0, (ny - 1) / 2.0, (nz - 1) / 2.0, 1.0])
    return np.array([-centre_ras[0], -centre_ras[1], centre_ras[2]])  # RAS -> DICOM


def afni_motion_to_dicom_matrix(
    motion: np.ndarray, affine: np.ndarray, vol_shape: tuple[int, int, int]
) -> np.ndarray:
    """(4, 4) DICOM correction matrix from one reported row ``roll pitch yaw dS dL dP``.

    The exact inverse of ``to_afni_motion(afni_motion_params(...))``, so a .1D
    written by ffs_moco -- or by 3dvolreg, same convention -- rebuilds the
    transform it came from. Reading the translations about the DICOM origin
    instead puts a rotation-sized lever into every rebuilt matrix.
    """
    roll, pitch, yaw, dS, dL, dP = (float(v) for v in motion[:6])
    p = identity_params(dtype=torch.float64)
    p[3:6] = torch.tensor([-roll, -pitch, -yaw], dtype=torch.float64)
    A = params_to_matrix(p)[:3, :3].numpy()
    Ai = np.linalg.inv(A)
    c = _cardinal_centre_dicom(affine, vol_shape)
    t_inv = np.array([dL, dP, dS]) - Ai @ c + c
    M = np.eye(4)
    M[:3, :3] = A
    M[:3, 3] = -A @ t_inv
    return M


def to_afni_motion(params_array: np.ndarray) -> np.ndarray:
    """``(nt, 6)`` DICOM correction params to AFNI's reported motion.

    Two conventions differ here and both matter. The solver's parameters are
    ``[dx, dy, dz, rz, rx, ry]`` and describe the *correction*; what 3dvolreg
    reports -- and what anybody means by "the motion parameters" -- is the
    subject's motion, which is their negation, in the order
    ``roll pitch yaw dS dL dP``.

    One function so the .1D file and any plot of it cannot drift apart. A
    viewer that drew these in solver order, or without the sign flip, would
    disagree with the file written beside it from the same run.
    """
    p = np.asarray(params_array, dtype=float)
    dx, dy, dz = p[:, 0], p[:, 1], p[:, 2]
    rz, rx, ry = p[:, 3], p[:, 4], p[:, 5]
    return np.stack([-rz, -rx, -ry, -dz, -dx, -dy], axis=1)


def save_moco_1D(
    params_array: np.ndarray,
    path: str,
) -> None:
    """Save 6-column motion parameter file (.1D).

    AFNI 3dvolreg format: roll pitch yaw dS dL dP (degrees, mm).
    Params report the subject's motion (inverse of the correction transform), so
    every column is the negation of the DICOM correction-matrix component:
    - roll  = -rz_DICOM  (rotation about I-S axis)
    - pitch = -rx_DICOM  (rotation about R-L axis)
    - yaw   = -ry_DICOM  (rotation about A-P axis)
    - dS    = -dz_DICOM  (displacement in Superior direction)
    - dL    = -dx_DICOM  (displacement in Left direction)
    - dP    = -dy_DICOM  (displacement in Posterior direction)

    Args:
        params_array: (nt, 6) array of [dx, dy, dz, rz, rx, ry] in DICOM space.
        path: output file path.
    """
    motion = to_afni_motion(params_array)
    with open(path, "w") as f:
        for row in motion:
            f.write("  " + "  ".join(f"{v:8.4f}" for v in row) + "\n")


def save_moco_dfile(
    params_array: np.ndarray,
    rms_before: np.ndarray,
    rms_after: np.ndarray,
    path: str,
) -> None:
    """Save 9-column diagnostic file.

    Format: vol# roll pitch yaw dS dL dP rms_before rms_after

    Args:
        params_array: (nt, 6) DICOM motion parameters.
        rms_before: (nt,) RMS before alignment.
        rms_after: (nt,) RMS after alignment.
        path: output file path.
    """
    motion = to_afni_motion(params_array)
    with open(path, "w") as f:
        for t, row in enumerate(motion):
            f.write(
                f"  {t:4d}  "
                + "  ".join(f"{v:8.4f}" for v in row)
                + f"  {rms_before[t]:11.4g}  {rms_after[t]:11.4g}\n"
            )


def save_maxdisp_1D(
    max_displacement: np.ndarray,
    path: str,
) -> None:
    """Save max displacement per volume as a 1-column .1D file."""
    with open(path, "w") as f:
        for t in range(max_displacement.shape[0]):
            f.write(f"  {max_displacement[t]:.6f}\n")


# ---------------------------------------------------------------------------
# Blur helper
# ---------------------------------------------------------------------------


def _resolve_fourier(config: MocoConfig, device: torch.device) -> MocoConfig:
    """Fall back to heptic where a Fourier kernel cannot run, and say so.

    Only the shear solvers move rows by FFT: plain WLS with shear resampling,
    batched on CUDA (no -chain_init) or per volume elsewhere. -cost lpa/quad,
    -chain_init on CUDA and -no_shear go through the general gather, which has
    no Fourier kernel; the output resample needs shear resampling likewise.
    """
    est_ok = (
        config.cost == "wls"
        and config.use_shear
        and (device.type != "cuda" or (not config.chain_init and shear_resample_triton is not None))
    )
    changes = {}
    if split_fourier_mode(config.interp)[0] and not est_ok:
        changes["interp"] = FOURIER_POLY
    if split_fourier_mode(config.final_interp)[0] and not config.use_shear:
        changes["final_interp"] = FOURIER_POLY
    if not changes:
        return config
    if config.verb >= 1:
        what = ", ".join(f"{k} {getattr(config, k)} -> {v}" for k, v in changes.items())
        print(f"  Fourier kernel needs the shear path here; using {what}")
    return replace(config, **changes)


def _slice_lowpass_sigma(config: MocoConfig) -> float:
    """Slice-axis estimation low-pass, sigma in slices.

    A 2D slice is a discrete excitation through a slice profile, not a DFT
    sample, so the slice axis has no exact interpolant and its kernel smooths
    by an amount that depends on the fractional shift. A Gaussian of one slice
    on both images (estimation only; the output is untouched) removes that
    bias from the motion PARAMETERS: on complex-magnitude ground truth heptic
    went from 0.024 to 0.008 mm mean error (0.004 with -blur 1.5). On real
    runs, though, the corrected data kept ~3% more motion-locked variance than
    with the full-resolution fit, so it is opt-in -- except under ``fourier``,
    whose in-plane exactness leaves the slice-axis bias as a 2-4% pitch/roll
    gain error without it.
    """
    if config.slice_lowpass is not None:
        return config.slice_lowpass
    return 1.0 if config.interp == "fourier" else 0.0


def _estimation_smoothed(config: MocoConfig) -> bool:
    """Whether the estimator holds a smoothed copy the memory model must count
    (Fourier's measured figure already includes its own slice low-pass)."""
    lp = _slice_lowpass_sigma(config) > 0 and not config.interp.startswith("fourier")
    return config.blur_fwhm > 0 or lp


def _estimation_view(vol: Tensor, config: MocoConfig) -> Tensor:
    """The (optionally batched) volume the estimator sees: -blur, then the slice low-pass."""
    if config.blur_fwhm > 0:
        vol = _blur_volume(vol, config.blur_fwhm)
    sigma = _slice_lowpass_sigma(config)
    if sigma > 0:
        if vol.ndim == 4:
            vol = _separable_smooth_3d(vol[:, None], (sigma, 0.0, 0.0))[:, 0]
        else:
            vol = _separable_smooth_3d(vol, (sigma, 0.0, 0.0))
    return vol


def _blur_volume(vol: Tensor, fwhm: float) -> Tensor:
    """Apply Gaussian blur to a volume (fwhm in voxels)."""
    if fwhm <= 0:
        return vol
    sigma = fwhm / 2.355
    if vol.ndim == 4:
        # CPU clamped convolution treats each volume independently. Keep the
        # accelerator workspace bounded to one volume for the isotropic blur.
        if vol.device.type == "cpu":
            return _separable_smooth_3d(vol[:, None], sigma)[:, 0]
        return torch.stack([_separable_smooth_3d(v, sigma) for v in vol])
    return _separable_smooth_3d(vol, sigma)


def _run_batched_estimation(
    timeseries,
    base_flat,
    weight_flat_1d,
    WJ,
    JtWJ,
    vol_shape,
    config,
    device,
    dtype,
    all_params,
    matrices_vox,
    rms_before,
    n_iters,
    base_copy_idx,
    disable_pbar,
    coarse=None,
    p2m_fn=params_to_matrix,
    p2m_batched_fn=params_to_matrix_batched,
    support_corners=(None, None),
):
    """Estimate all volumes' rigid params with the whole-batch shear GN solver.

    Fills all_params / matrices_vox / rms_before / n_iters in place. Volumes are
    processed in memory-sized chunks; the base volume (``base_copy_idx``, or -1
    when an external base is used) is left at identity; any volume with a
    degenerate decomposition is re-fit per-volume with the general resampler.

    ``coarse`` (when -twopass): a tuple (bf_coarse, wf1_coarse, WJ_c, JtWJ_c) of
    the coarse-blur normal equations. Each chunk is first solved on
    coarse-blurred sources (large capture range) and that result seeds the
    full-resolution fine pass.
    """
    nt = timeseries.shape[0]
    nz, ny, nx = vol_shape
    coarse_fwhm = max(4.0, config.blur_fwhm) if coarse is not None else 0.0

    identity = identity_params(device=device, dtype=dtype)
    indices = [t for t in range(nt) if t != base_copy_idx]
    if base_copy_idx >= 0:
        all_params[base_copy_idx] = identity.cpu().numpy()
        matrices_vox[base_copy_idx] = params_to_matrix(identity).cpu()
        rms_before[base_copy_idx] = 0.0
        n_iters[base_copy_idx] = 0

    chunk = compute_moco_resample_batch_size(
        nz,
        ny,
        nx,
        nt,
        device,
        interp=config.interp,
        twopass=coarse is not None,
        smoothed=_estimation_smoothed(config),
        # Small batches end on one or two unconverged volumes, a thread each, and save little.
        whole_run=True,
    )
    chunk = max(1, chunk)

    pbar = tqdm(
        range(0, len(indices), chunk),
        desc="  Registering",
        disable=disable_pbar,
        unit="batch",
        ncols=80,
    )
    for cstart in pbar:
        idx = indices[cstart : cstart + chunk]
        srcs_raw = _gather_volumes(timeseries, idx, device, dtype)
        B = srcs_raw.shape[0]

        # Fine-pass sources (optionally pre-blurred for estimation).
        srcs = _estimation_view(srcs_raw, config)

        src_flat = srcs.reshape(B, -1)
        rms_before[idx] = ((base_flat[None] - src_flat) ** 2).mean(dim=1).sqrt().cpu().numpy()

        # Two-pass: coarse-blur solve seeds the fine solve.
        init_params = None
        if coarse is not None:
            bf_c, wf1_c, WJ_c, JtWJ_c = coarse
            srcs_coarse = _blur_volume(srcs_raw, coarse_fwhm)
            ccfg = _coarse_config(config)
            init_params, _, _ = batched_gn_estimate(
                srcs_coarse,
                bf_c,
                wf1_c,
                WJ_c,
                JtWJ_c,
                vol_shape,
                ccfg.max_iter,
                ccfg.interp,
                ccfg.dxy_thresh,
                ccfg.dph_thresh,
                ccfg.fixed_iter,
                p2m_batched_fn=p2m_batched_fn,
                support_corners=support_corners[1],
            )

        params, nit, invalid = batched_gn_estimate(
            srcs,
            base_flat,
            weight_flat_1d,
            WJ,
            JtWJ,
            vol_shape,
            config.max_iter,
            config.interp,
            config.dxy_thresh,
            config.dph_thresh,
            config.fixed_iter,
            init_params=init_params,
            p2m_batched_fn=p2m_batched_fn,
            support_corners=support_corners[0],
        )

        # Re-fit any degenerate-decomposition volumes with the trusted solver.
        if bool(invalid.any()):
            homo = _build_homo_coords(vol_shape, device, dtype)
            for j in invalid.nonzero(as_tuple=True)[0].tolist():
                p, ni = gauss_newton_rigid(
                    base_flat,
                    srcs[j],
                    weight_flat_1d,
                    WJ,
                    JtWJ,
                    init_params[j] if init_params is not None else identity.clone(),
                    config,
                    coords=homo,
                    resample_fn=_shear_resample_fn,
                    p2m_fn=p2m_fn,
                    support_corners=support_corners[0],
                )
                params[j] = p
                nit[j] = ni

        mats = p2m_batched_fn(params)  # (B,4,4)
        idx_t = torch.as_tensor(idx)
        all_params[idx] = params.detach().cpu().numpy()
        matrices_vox[idx_t] = mats.cpu()
        n_iters[idx] = nit.cpu().numpy()


# ---------------------------------------------------------------------------
# Pass 2: resample with precomputed matrices
# ---------------------------------------------------------------------------


def _index_runs(indices: list[int]) -> list[tuple[int, int, int]]:
    """Contiguous runs of ``indices`` as (position in list, start, stop)."""
    runs, i = [], 0
    while i < len(indices):
        j = i + 1
        while j < len(indices) and indices[j] == indices[j - 1] + 1:
            j += 1
        runs.append((i, indices[i], indices[j - 1] + 1))
        i = j
    return runs


def _gather_volumes(
    timeseries: Tensor, indices: list[int], device: torch.device, dtype: torch.dtype
) -> Tensor:
    """``timeseries[indices]`` on ``device`` through slice views, one per run.

    Moco's batches are every volume but the base: one or two runs. A slice is a
    view, so the CPU gets no copy and CUDA uploads straight from the source; an
    index gather made a fresh 85 MB host copy first (page faults included).
    """
    parts = [timeseries[a:b].to(device=device, dtype=dtype) for _, a, b in _index_runs(indices)]
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def resample_timeseries(
    timeseries: Tensor,
    matrices_vox: Tensor,
    config: MocoConfig,
    device: torch.device,
    base_copy_idx: int = -1,
    base_est: Tensor | None = None,
    homo_coords: Tensor | None = None,
    disable_pbar: bool = True,
) -> tuple[Tensor, np.ndarray]:
    """Apply precomputed per-volume voxel matrices to a 4D timeseries.

    This is Pass 2 of motion correction, split out so a single set of estimated
    matrices can be applied to additional echoes (multi-echo registration): the
    motion is estimated once from one echo, then every echo is resampled with
    the same transforms and interpolation.

    Args:
        timeseries: (nt, nz, ny, nx) source series (CPU or GPU).
        matrices_vox: (nt, 4, 4) voxel-space transforms, one per volume.
        config: MocoConfig (uses final_interp, use_shear, debug_memory, verb).
        device: torch device for compute.
        base_copy_idx: volume copied verbatim (the base); -1 to resample all.
        base_est: (nz, ny, nx) base for the post-alignment RMS; None leaves it 0.
        homo_coords: prebuilt (4, N) grid; rebuilt if None.
        disable_pbar: hide the tqdm progress bar.

    Returns:
        (aligned (nt, nz, ny, nx) on CPU, rms_after (nt,)).
    """
    dtype = torch.float32
    nt = timeseries.shape[0]
    nz, ny, nx = timeseries.shape[1:]
    vol_shape = (nz, ny, nx)
    if homo_coords is None:
        homo_coords = _build_homo_coords(vol_shape, device, dtype)

    # Every volume is written below. Huge pages: a fresh 4 KB-paged buffer faults on
    # first touch, which made the device-to-host copy from CUDA 3x slower.
    aligned = (
        hugepage_empty(tuple(timeseries.shape), timeseries.dtype)
        if timeseries.device.type == "cpu"
        else torch.empty_like(timeseries)
    )
    rms_after = np.zeros(nt, dtype=np.float64)

    batch_size = compute_moco_resample_batch_size(
        nz, ny, nx, nt, device, interp=config.final_interp
    )
    poly_final = split_fourier_mode(config.final_interp)[1]  # for the gather fallbacks
    # The shears have none of these kernels. For o-Moms that is no loss: four passes would
    # each have to filter first, and read directly omoms3 costs what four wsinc5 shears do.
    use_shear = config.use_shear and config.final_interp not in TAPS
    if config.verb >= 1:
        print(f"  Resampling batch size: {batch_size} volumes")

    _resample_dbg = make_vram_debugger(
        device,
        moco_resample_bytes(nz, ny, nx, batch_size, config.final_interp),
        operation="moco_resample",
        chunk_size=batch_size,
        enabled=config.debug_memory,
    )
    _resample_dbg.__enter__()

    resample_pbar = tqdm(
        range(0, nt, batch_size),
        desc="  Resampling",
        disable=disable_pbar,
        unit="batch",
        ncols=80,
    )

    for batch_start in resample_pbar:
        batch_end = min(batch_start + batch_size, nt)

        # Separate base-copy volumes from volumes that need resampling
        resample_indices = [t for t in range(batch_start, batch_end) if t != base_copy_idx]
        for t in range(batch_start, batch_end):
            if t == base_copy_idx:
                aligned[t] = timeseries[t]
                rms_after[t] = 0.0

        if not resample_indices:
            continue

        sources_batch = _gather_volumes(timeseries, resample_indices, device, dtype)
        matrices_batch = matrices_vox[resample_indices].to(device=device, dtype=dtype)

        # The shear decomposition (AFNI THD_rota_vol) factors volume-preserving
        # maps; one that scales (the -me_3depi partition stretch folded in) must
        # take the general resampler, or the near-identity shortcut silently keeps
        # its shifts and drops the scale. det tests that whatever the voxel sizes
        # (a rigid motion in anisotropic voxel indices is D^-1 R D: not orthogonal,
        # det still 1).
        det = plinalg.det(matrices_batch[:, :3, :3].cpu().double())
        rigid = (det - 1).abs() < 1e-6
        use_batched_shear = use_shear and batched_shear_available(device, config.final_interp)
        if use_shear and not bool(rigid.all()):
            aligned_batch = apply_affine_interp_batched(
                sources_batch, matrices_batch, poly_final, vol_shape, zero_outside=True
            )
        elif use_batched_shear:
            # Batched shears (AFNI THD_rota_vol): fused Triton on CUDA, one volume
            # per thread on the CPU. Volumes with a degenerate decomposition
            # (valid=False, essentially never) get the general resampler instead.
            aligned_batch, valid = shear_resample_batched(
                sources_batch, matrices_batch, vol_shape, config.final_interp
            )
            if not bool(valid.all()):
                bad = (~valid).nonzero(as_tuple=True)[0].tolist()
                for j in bad:
                    # An exact single-axis rotation: the three-shear plan, then the
                    # general resampler (which has no Fourier kernel).
                    w = shear_resample(
                        sources_batch[j], matrices_batch[j], vol_shape, config.final_interp
                    )
                    if w is None:
                        w = resample_affine_fast(
                            sources_batch[j],
                            matrices_batch[j],
                            homo_coords,
                            poly_final,
                            vol_shape,
                            zero_outside=True,
                        )
                    aligned_batch[j] = w
        elif use_shear:
            # MPS / Fourier shear path: per-volume shears.
            outs = []
            for j in range(len(resample_indices)):
                w = shear_resample(
                    sources_batch[j], matrices_batch[j], vol_shape, config.final_interp
                )
                if w is None:
                    w = resample_affine_fast(
                        sources_batch[j],
                        matrices_batch[j],
                        homo_coords,
                        poly_final,
                        vol_shape,
                        zero_outside=True,
                    )
                outs.append(w)
            aligned_batch = torch.stack(outs)
        else:
            aligned_batch = apply_affine_interp_batched(
                sources_batch, matrices_batch, poly_final, vol_shape, zero_outside=True
            )

        for pos, a, b in _index_runs(resample_indices):
            aligned[a:b].copy_(aligned_batch[pos : pos + b - a])
        if base_est is not None:
            diff = aligned_batch - base_est[None]
            rms_after[resample_indices] = (
                diff.square().mean(dim=(1, 2, 3)).sqrt().cpu().double().numpy()
            )

    _resample_dbg.__exit__(None, None, None)

    if not disable_pbar:
        resample_pbar.close()

    return aligned, rms_after


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def moco_from_matrices(
    timeseries: Tensor,
    config: MocoConfig,
    matrices_dicom: np.ndarray,
    header_info: dict,
    base_vol: Tensor | None = None,
) -> MocoResult:
    """The :class:`MocoResult` of motion somebody else estimated (:mod:`fastfuncstuff.external`).

    ``matrices_dicom``: (nt, 4, 4) base -> source, DICOM mm. The series is resampled here,
    with this config's kernel, so everything downstream reads as if :func:`moco` had run;
    only ``n_iters`` is unknown and stays 0.
    """
    assert config.device is not None
    device = torch.device(config.device)
    nt = timeseries.shape[0]
    vol_shape = (timeseries.shape[1], timeseries.shape[2], timeseries.shape[3])
    config = _resolve_fourier(config, device)
    affine = header_info["affine"]
    M = torch.as_tensor(np.asarray(matrices_dicom, dtype=np.float64))
    matrices_vox = dicom_matrix_to_voxel(M, affine, affine).to(torch.float32)

    base = timeseries[config.base_index] if base_vol is None else base_vol
    base_est = _estimation_view(base.to(device=device, dtype=torch.float32), config)
    rms_before = np.zeros(nt, dtype=np.float64)
    for t in range(nt):
        vol = timeseries[t].to(device=device, dtype=torch.float32)
        rms_before[t] = _unweighted_rms(base_est, _estimation_view(vol, config))

    aligned, rms_after = timeseries.new_empty(0), np.zeros(nt, dtype=np.float64)
    if not config.skip_resample:
        aligned, rms_after = resample_timeseries(
            timeseries,
            matrices_vox,
            config,
            device,
            base_copy_idx=config.base_index if base_vol is None else -1,
            base_est=base_est,
            disable_pbar=config.verb == 0,
        )
    return MocoResult(
        aligned=aligned,
        params=afni_motion_params_batched(M, affine, vol_shape),
        matrices_vox=matrices_vox,
        matrices_dicom=M.numpy(),
        max_displacement=compute_max_displacement(
            matrices_vox, vol_shape, _get_voxel_sizes(affine)
        ),
        rms_before=rms_before,
        rms_after=rms_after,
        n_iters=np.zeros(nt, dtype=np.int32),
    )


def moco(
    timeseries: Tensor,
    config: MocoConfig,
    header_info: dict | None = None,
    base_vol: Tensor | None = None,
) -> MocoResult:
    """Run motion correction on a 4D timeseries.

    Args:
        timeseries: (nt, nz, ny, nx) 4D timeseries (CPU or GPU).
        config: MocoConfig.
        header_info: NIfTI header dict (for coordinate conversions).
        base_vol: optional external base volume. If None, uses
                  timeseries[config.base_index].

    Returns:
        MocoResult with aligned timeseries and motion parameters.
    """
    # Device setup
    if config.device:
        device = torch.device(config.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = MPS_DEVICE
    else:
        device = torch.device("cpu")

    dtype = torch.float32
    nt = timeseries.shape[0]
    nz, ny, nx = timeseries.shape[1:]
    vol_shape = (nz, ny, nx)
    config = _resolve_fourier(config, device)

    if config.verb >= 1:
        print(f"ffs_moco: {nt} volumes, {vol_shape}, device={device}, cost={config.cost}")

    # Get base volume
    if base_vol is not None:
        base = base_vol.to(device=device, dtype=dtype)
    else:
        base = timeseries[config.base_index].to(device=device, dtype=dtype)

    # Compute weight image (or use an injected one for the preweight estimate).
    if config.weight_override is not None:
        weight = config.weight_override.to(device=device, dtype=dtype)
    elif config.weight_automask:
        from .mask import automask as compute_automask

        mask = compute_automask(base, device=device)
        weight = compute_weight_image(base) * mask.float()
    elif config.automask:
        from .mask import automask as compute_automask

        mask = compute_automask(base, device=device)
        weight = mask.float()
    else:
        weight = compute_weight_image(base)

    weight = weight.to(device=device, dtype=dtype)

    # Pre-blur if requested
    base_est = _estimation_view(base, config)

    # Estimation-side shear. AFNI never interpolates in 3D to register: mri_3dalign.c
    # drives THD_rota3D, four stride-1 1D shears, so heptic costs 4x8=32 taps/voxel
    # against 8^3=512 for a scattered gather. We had the decomposition already but
    # only spent it on the final resample; the GN loop and the derivative images
    # were still paying the gather.
    #
    # CUDA is deliberately excluded: it has the fused Triton shear for the batched
    # path and a compiled gather otherwise, both already fast and benchmark-locked.
    # This is the CPU/MPS gap.
    use_shear_est = config.use_shear and device.type != "cuda"

    # Centre-pivot GN parametrization, rigid in mm (see centered_rigid_p2m). The
    # quadrature solver takes the same p2m plus the voxel sizes for its Jacobian.
    _aff = header_info["affine"] if header_info else None
    _vs = None if _aff is None else tuple(float(v) for v in _get_voxel_sizes(_aff))
    p2m_piv, p2m_piv_b = centered_rigid_p2m(vol_shape, _vs)
    # 3dvolreg's -delta 0.7 for both steps; its -twopass coarse pass doubles it.
    deriv_kw = {"p2m_batched_fn": p2m_piv_b, "trans_delta": 0.7, "rot_delfac": 0.7}
    deriv_kw_coarse = {**deriv_kw, "trans_delta": 1.4, "rot_delfac": 1.4}

    # Derivative images are shared by the WLS pass and the reweight pre-pass; they
    # depend only on the (blurred) base, not the weight, so compute them at most
    # once. An override (from the recursive global/preweight call) skips the
    # recompute entirely — same base_est, so the derivatives are identical.
    derivs = config.derivs_override

    # ── -reweight pre-pass: learn a soft residual-reliability map before
    #    building the final normal equations. ──
    reweight_out: tuple | None = None  # (weight_orig, refined, labels, applied)
    params_preweight = None
    if config.reweight and config.weight_override is None:
        from dataclasses import replace

        from .moco_reweight import compute_residual_reweight

        t0 = time.time()
        derivs = compute_derivative_images(
            base_est, device, verb=config.verb, use_shear=use_shear_est, **deriv_kw
        )
        if config.verb >= 1:
            print(f"  Derivative images: {time.time() - t0:.2f}s")
        weight0 = weight

        # Global consensus motion = the whole-image fit under the ORIGINAL weight.
        # Reuse the full (fast, batched) estimation path by re-entering moco() with
        # the weight pinned, derivatives handed over, and reweight off (estimate-
        # only — no resampling). This is both the consensus the reweight prediction
        # needs AND the "preweight" motion the user compares against the final params.
        t_global = time.time()
        pre_cfg = replace(
            config,
            reweight=False,
            weight_override=weight0,
            derivs_override=derivs,  # reuse — same base_est, avoids a 2nd wsinc5 build
            skip_resample=True,
            verb=0,
        )
        pre_res = moco(timeseries, pre_cfg, header_info=header_info, base_vol=base_vol)
        global_matrices = pre_res.matrices_vox  # (nt, 4, 4) voxel-space
        params_preweight = pre_res.params
        if config.verb >= 1:
            print(f"  Reweight global fit: {time.time() - t_global:.2f}s")

        affine = header_info["affine"] if header_info else np.eye(4)
        voxdims = tuple(float(v) for v in _get_voxel_sizes(affine))
        rw = compute_residual_reweight(
            base_est,
            timeseries,
            weight0,
            global_matrices,
            config=config,
            voxdims=voxdims,
            tolerance=config.reweight_tolerance,
            min_motion=config.reweight_min_motion,
            device=device,
            verb=config.verb,
        )
        weight = rw.weight
        reweight_out = (weight0, rw.weight, rw.patch_labels, rw.applied)
        if config.verb >= 1:
            print(f"  Reweight pre-pass: {time.time() - t0:.2f}s")

    # Setup for WLS
    if config.cost == "wls":
        t0 = time.time()
        if derivs is None:
            derivs = compute_derivative_images(
                base_est, device, verb=config.verb, use_shear=use_shear_est, **deriv_kw
            )
            if config.verb >= 1:
                print(f"  Derivative images: {time.time() - t0:.2f}s")

        # Pre-compute normal equations
        base_flat = base_est.reshape(-1)  # (N,)

        WJ = _weighted_jacobian(weight, derivs, base_flat)  # (6, N)
        # AFNI accumulates the registration normal equations in double
        # (mri_lsqfit.c: "internal calculations are done with doubles"). In
        # float32 the Gram matrix + 6×6 solve lose ~50% of the GN step once JtWJ
        # is ill-conditioned (low tSNR, collinear drift); float64 here drops that
        # to ~0.2%. WJ and the per-iteration RHS stay float32 (negligible loss).
        JtWJ = _gram_normal_eq(WJ, device)  # (6, 6)

        weight_flat_1d = weight.reshape(-1)
        corners = _weight_box_corners(weight) if config.valid_overlap else None
    elif config.cost == "quad":
        from .quadrature import (
            apply_quadrature_filters_fft,
            design_quadrature_filters,
            precompute_filter_ffts,
        )

        t0 = time.time()
        filters = design_quadrature_filters(
            size=config.quad_filter_size,
            center_freq=config.quad_center_freq,
            bandwidth=config.quad_bandwidth,
            device=device,
            dtype=dtype,
        )
        filter_spectra = precompute_filter_ffts(filters, vol_shape)
        q_base = apply_quadrature_filters_fft(base_est, filter_spectra)
        if config.verb >= 1:
            print(f"  Quadrature filters: {time.time() - t0:.2f}s")

        base_flat = None
        WJ = None
        JtWJ = None
        weight_flat_1d = None
    else:
        base_flat = None
        WJ = None
        JtWJ = None
        weight_flat_1d = None
        filter_spectra = None
        q_base = None
    if config.cost != "wls":
        corners = None

    # Pre-build homogeneous coordinate grid once (reused across all volumes/iterations)
    homo_coords = _build_homo_coords(vol_shape, device, dtype)
    N = homo_coords.shape[1]

    # Whole-batch GN via the batched shear (Triton on CUDA, Numba on the CPU):
    # every volume independent (chain_init off), plain WLS. Falls back to the
    # per-volume loop for lpa/quad/warm-start/MPS/CPU-Fourier cases.
    batched_eligible = (
        config.cost == "wls"
        and config.use_shear
        and not config.chain_init
        and batched_shear_available(device, config.interp)
    )

    # Compute mask for efficient resampling (skip zero-weight voxels).
    # Pointless under the shear: it resamples whole rows, so restricting to the
    # ~69% of voxels with non-zero weight saves nothing and would cost the
    # decomposition. The full-volume shear beats the masked gather outright
    # (66ms vs 179ms eager, 104x104x66 heptic), so keep the volume intact.
    use_masked = False
    if config.cost == "wls" and not batched_eligible and not use_shear_est:
        mask_idx = (weight.reshape(-1) > 0).nonzero(as_tuple=True)[0]
        M = mask_idx.numel()
        if M < N:
            use_masked = True
            coords_masked = homo_coords[:, mask_idx]  # (4, M)
            base_flat_masked = base_flat[mask_idx]  # (M,)
            weight_flat_masked = weight_flat_1d[mask_idx]  # (M,)
            WJ_masked = WJ[:, mask_idx]  # (6, M)
            JtWJ = _gram_normal_eq(WJ_masked, device)  # (6, 6)
            if config.verb >= 1:
                print(f"  Active voxels: {M:,}/{N:,} ({100 * M / N:.1f}%)")

    # Create compiled versions of hot-path functions for CUDA (reduces kernel launch overhead)
    if config.compile and device.type == "cuda" and not batched_eligible:
        torch.set_float32_matmul_precision("high")
        # Enable persistent compile cache so subsequent runs with the same
        # input shape skip recompilation (~/.cache/torch/inductor/).
        import os

        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        if config.verb >= 1:
            print("  torch.compile: compiling (first volume will be slow, cached for next run) ...")
        if config.fixed_iter:
            # In fast mode, compile the entire GN loop (not individual functions)
            # This allows the compiler to trace through everything and fuse
            # Masked path uses default mode — "reduce-overhead" (CUDA graphs) is too
            # slow to capture with the nested Z/Y loops (8×8=64 unrolled bodies).
            # Default mode still fuses kernels, just without the graph capture overhead.
            if use_masked:
                _gn_fixed = torch.compile(gauss_newton_rigid_fixed_masked, dynamic=True)
            else:
                _gn_fixed = torch.compile(gauss_newton_rigid_fixed, dynamic=True)
            _p2m = p2m_piv  # Uncompiled - called from within compiled _gn_fixed
            _resample = resample_affine_fast  # Uncompiled - called from within compiled _gn_fixed
        else:
            # In slow mode, compile individual functions (convergence check breaks graph)
            _p2m = torch.compile(p2m_piv, dynamic=True)
            _resample = torch.compile(resample_affine_fast, dynamic=True)
            _gn_fixed = gauss_newton_rigid_fixed
        use_cudagraphs = False  # default mode doesn't use CUDA graphs
    else:
        _p2m = p2m_piv
        _resample = _shear_resample_fn if use_shear_est else resample_affine_fast
        if use_masked:
            _gn_fixed = gauss_newton_rigid_fixed_masked
        else:
            _gn_fixed = gauss_newton_rigid_fixed
        use_cudagraphs = False

    # Only forwarded when the shear is in play: on CUDA _gn_fixed may be compiled,
    # and an explicitly-passed callable becomes a dynamo guard where the default
    # is baked into the code object. Empty kwargs keeps that path as it was.
    _gn_fixed_kw = {"resample_fn": _resample} if use_shear_est else {}
    _gn_fixed_kw["p2m_fn"] = p2m_piv

    # Pre-compute coarse-pass normal equations for twopass (done once, not per-volume)
    if config.twopass and config.cost == "wls":
        coarse_fwhm = max(4.0, config.blur_fwhm)
        base_coarse = _blur_volume(base, coarse_fwhm)
        weight_coarse = _blur_volume(weight, coarse_fwhm / 2)
        derivs_coarse = compute_derivative_images(
            base_coarse, device, verb=config.verb, use_shear=use_shear_est, **deriv_kw_coarse
        )
        bf_coarse = base_coarse.reshape(-1)
        WJ_c = _weighted_jacobian(weight_coarse, derivs_coarse, bf_coarse)
        JtWJ_c = _gram_normal_eq(WJ_c, device)  # (6, 6)
        wf1_coarse = weight_coarse.reshape(-1)
        corners_c = _weight_box_corners(weight_coarse) if config.valid_overlap else None
    else:
        base_coarse = weight_coarse = None
        bf_coarse = wf1_coarse = WJ_c = JtWJ_c = None
        corners_c = None

    # Allocate output arrays
    # The aligned series is produced by Pass 2 (resample_timeseries); start
    # empty so the estimate-only path costs nothing.
    aligned = timeseries.new_empty(0)
    all_params = np.zeros((nt, 12), dtype=np.float64)
    matrices_vox = torch.zeros(nt, 4, 4, dtype=dtype)
    rms_before = np.zeros(nt, dtype=np.float64)
    rms_after = np.zeros(nt, dtype=np.float64)
    n_iters = np.zeros(nt, dtype=np.int32)

    # Identity for base volume and init
    identity = identity_params(device=device, dtype=dtype)

    # Process each volume
    prev_params = identity.clone()
    t_start = time.time()

    # Create progress bar
    disable_pbar = config.verb == 0

    # Entered before the batched pass, not before the per-volume loop: in batched
    # mode that loop is range(0), and a debugger wrapped around it measured an
    # empty block and reported "0.00x" for the whole registration.
    if batched_eligible:
        # Batched estimation sizes its chunks with the resample model
        # (_run_batched_estimation), so that is the prediction to hold it to.
        _tp = config.twopass and config.cost == "wls"
        _sm = _estimation_smoothed(config)
        _reg_chunk = max(
            1,
            compute_moco_resample_batch_size(
                nz,
                ny,
                nx,
                nt,
                device,
                config.interp,
                twopass=_tp,
                smoothed=_sm,
                whole_run=True,
            ),
        )
        _reg_bytes = moco_resample_bytes(
            nz, ny, nx, _reg_chunk, config.interp, twopass=_tp, smoothed=_sm
        )
    else:
        _reg_chunk = 1
        _reg_bytes = nz * ny * nx * 4 * 10  # base + source + Jacobian intermediates (rough)
    _reg_dbg = make_vram_debugger(
        device,
        _reg_bytes,
        operation="moco_registration",
        chunk_size=_reg_chunk,
        enabled=config.debug_memory,
    )
    _reg_dbg.__enter__()

    # ── Pass 1 (batched): estimate all volumes at once via fused shears ────
    if batched_eligible:
        _coarse = (
            (bf_coarse, wf1_coarse, WJ_c, JtWJ_c)
            if (config.twopass and config.cost == "wls")
            else None
        )
        _run_batched_estimation(
            timeseries,
            base_flat,
            weight_flat_1d,
            WJ,
            JtWJ,
            vol_shape,
            config,
            device,
            dtype,
            all_params,
            matrices_vox,
            rms_before,
            n_iters,
            config.base_index if base_vol is None else -1,
            disable_pbar,
            coarse=_coarse,
            p2m_fn=p2m_piv,
            p2m_batched_fn=p2m_piv_b,
            support_corners=(corners, corners_c),
        )

    # ── Pass 1 (per-volume): estimate parameters ─────────────────────────
    pbar = tqdm(
        range(0) if batched_eligible else range(nt),
        desc="  Registering",
        disable=disable_pbar or batched_eligible,
        unit="vol",
        ncols=80,
    )
    for t in pbar:
        # Mark step begin for CUDA graphs (prevents output tensor reuse issues)
        if use_cudagraphs:
            torch.compiler.cudagraph_mark_step_begin()

        if t == config.base_index and base_vol is None:
            # Base volume — identity transform, just copy
            mat = params_to_matrix(identity)
            matrices_vox[t] = mat.cpu()
            all_params[t] = identity.cpu().numpy()
            rms_before[t] = 0.0
            n_iters[t] = 0
            continue

        # Load source volume to GPU
        source = timeseries[t].to(device=device, dtype=dtype)
        source_est = _estimation_view(source, config)

        # Initial parameters
        if config.chain_init and t > 0:
            init_params = prev_params.clone()
        else:
            init_params = identity.clone()

        # RMS before alignment (unweighted, matching AFNI 3dvolreg)
        rms_before[t] = _unweighted_rms(base_est, source_est)

        # Twopass: coarse blur first, then fine
        if config.twopass and config.cost == "wls":
            source_coarse = _blur_volume(source, coarse_fwhm)
            coarse_incumbent = init_params.clone()
            coarse_rms: list[float] = []
            ccfg = _coarse_config(config)
            if config.fixed_iter:
                init_params = _gn_fixed(
                    bf_coarse,
                    source_coarse,
                    wf1_coarse,
                    WJ_c,
                    JtWJ_c,
                    init_params,
                    homo_coords,
                    ccfg.max_iter,
                    ccfg.interp,
                    **_gn_fixed_kw,
                )
            else:
                init_params, _ = gauss_newton_rigid(
                    bf_coarse,
                    source_coarse,
                    wf1_coarse,
                    WJ_c,
                    JtWJ_c,
                    init_params,
                    ccfg,
                    coords=homo_coords,
                    p2m_fn=_p2m,
                    resample_fn=_resample,
                    init_rms_out=coarse_rms,
                    support_corners=corners_c,
                )
            init_params = _prefer_wls_incumbent(
                bf_coarse,
                source_coarse,
                wf1_coarse,
                coarse_incumbent,
                init_params,
                homo_coords,
                ccfg.interp,
                vol_shape,
                resample_fn=_resample,
                p2m_fn=_p2m,
                incumbent_rms=coarse_rms[0] if coarse_rms else None,
                support_corners=corners_c,
            )

        # Main alignment
        fine_incumbent = init_params.clone()
        fine_rms: list[float] = []
        if config.cost == "wls":
            if config.fixed_iter:
                if use_masked:
                    params = _gn_fixed(
                        base_flat_masked,
                        source_est,
                        weight_flat_masked,
                        WJ_masked,
                        JtWJ,
                        init_params,
                        coords_masked,
                        config.max_iter,
                        config.interp,
                        p2m_fn=p2m_piv,
                    )
                else:
                    params = _gn_fixed(
                        base_flat,
                        source_est,
                        weight_flat_1d,
                        WJ,
                        JtWJ,
                        init_params,
                        homo_coords,
                        config.max_iter,
                        config.interp,
                        **_gn_fixed_kw,
                    )
                n_iter = config.max_iter
            else:
                if use_masked:
                    params, n_iter = gauss_newton_rigid_masked(
                        base_flat_masked,
                        source_est,
                        weight_flat_masked,
                        WJ_masked,
                        JtWJ,
                        init_params,
                        config,
                        coords_masked=coords_masked,
                        p2m_fn=_p2m,
                    )
                else:
                    params, n_iter = gauss_newton_rigid(
                        base_flat,
                        source_est,
                        weight_flat_1d,
                        WJ,
                        JtWJ,
                        init_params,
                        config,
                        coords=homo_coords,
                        p2m_fn=_p2m,
                        resample_fn=_resample,
                        init_rms_out=fine_rms,
                        support_corners=corners,
                    )
        elif config.cost == "lpa":
            params, n_iter = gn_lpa_rigid(
                base_est,
                source_est,
                weight,
                init_params,
                config,
                p2m_fn=_p2m,
            )
        elif config.cost == "quad":
            from .quadrature import quadrature_gn_rigid, quadrature_gn_rigid_fixed

            weight_flat = weight.reshape(1, -1) if weight is not None else None
            if config.fixed_iter:
                params = quadrature_gn_rigid_fixed(
                    source_est,
                    q_base,
                    filter_spectra,
                    init_params,
                    homo_coords,
                    vol_shape,
                    config.max_iter,
                    config.interp,
                    weight_flat,
                    p2m_fn=p2m_piv,
                    voxel_sizes=_vs,
                )
                n_iter = config.max_iter
            else:
                params, n_iter = quadrature_gn_rigid(
                    base_est,
                    source_est,
                    q_base,
                    filter_spectra,
                    init_params,
                    homo_coords,
                    vol_shape,
                    max_iter=config.max_iter,
                    interp=config.interp,
                    weight=weight,
                    dxy_thresh=config.dxy_thresh,
                    dph_thresh=config.dph_thresh,
                    p2m_fn=p2m_piv,
                    voxel_sizes=_vs,
                )

        if config.twopass and config.cost == "wls":
            params = _prefer_wls_incumbent(
                base_flat,
                source_est,
                weight_flat_1d,
                fine_incumbent,
                params,
                homo_coords,
                config.interp,
                vol_shape,
                resample_fn=_resample,
                p2m_fn=_p2m,
                incumbent_rms=fine_rms[0] if fine_rms else None,
                support_corners=corners,
            )

        # Fallback: if result is worse than identity, retry from identity (skip in fixed_iter mode)
        if not config.fixed_iter:
            mat_result = _p2m(params)
            warped_check = _resample(source_est, mat_result, homo_coords, config.interp, vol_shape)
            w_check = (
                weight
                if corners is None
                else _weight_where_supported(
                    weight.reshape(-1), mat_result, source_est, homo_coords, config.interp,
                    vol_shape, _resample, corners,
                ).reshape(weight.shape)
            )  # fmt: skip
            rms_result = _weighted_rms(base_est, warped_check, w_check)

            rms_identity = _weighted_rms(base_est, source_est, weight)
            if rms_result > rms_identity * 1.05 and not torch.equal(init_params[:6], identity[:6]):
                if config.verb >= 2:
                    print(
                        f"  Vol {t}: fallback to identity init "
                        f"(rms {rms_result:.4f} > {rms_identity:.4f})"
                    )
                if config.cost == "wls":
                    if use_masked:
                        params, n_iter = gauss_newton_rigid_masked(
                            base_flat_masked,
                            source_est,
                            weight_flat_masked,
                            WJ_masked,
                            JtWJ,
                            identity.clone(),
                            config,
                            coords_masked=coords_masked,
                            p2m_fn=_p2m,
                        )
                    else:
                        params, n_iter = gauss_newton_rigid(
                            base_flat,
                            source_est,
                            weight_flat_1d,
                            WJ,
                            JtWJ,
                            identity.clone(),
                            config,
                            coords=homo_coords,
                            p2m_fn=_p2m,
                            resample_fn=_resample,
                            support_corners=corners,
                        )
                elif config.cost == "lpa":
                    params, n_iter = gn_lpa_rigid(
                        base_est,
                        source_est,
                        weight,
                        identity.clone(),
                        config,
                        p2m_fn=_p2m,
                    )
                elif config.cost == "quad":
                    from .quadrature import quadrature_gn_rigid

                    params, n_iter = quadrature_gn_rigid(
                        base_est,
                        source_est,
                        q_base,
                        filter_spectra,
                        identity.clone(),
                        homo_coords,
                        vol_shape,
                        max_iter=config.max_iter,
                        interp=config.interp,
                        weight=weight,
                        dxy_thresh=config.dxy_thresh,
                        dph_thresh=config.dph_thresh,
                        p2m_fn=p2m_piv,
                        voxel_sizes=_vs,
                    )

        # Store parameters (no resampling yet)
        prev_params = params.clone()
        mat = _p2m(params)
        matrices_vox[t] = mat.cpu()
        all_params[t] = params.detach().cpu().numpy()
        n_iters[t] = n_iter

        if not disable_pbar:
            pbar.set_postfix(it=n_iter, rms0=f"{rms_before[t]:.1f}", refresh=False)

        if config.verb >= 2:
            pbar.write(f"  Vol {t:4d}: {n_iter:2d} iter, rms_before={rms_before[t]:.4f}")

    if not disable_pbar:
        pbar.close()

    _reg_dbg.__exit__(None, None, None)

    if config.verb >= 1:
        elapsed = time.time() - t_start
        per_vol = elapsed / max(nt - 1, 1)
        print(f"  Estimation: {elapsed:.2f}s ({per_vol:.3f}s/vol)")

    # ── Pass 2: batch resample with final interpolation ────────────────
    t_resample = time.time()

    if config.skip_resample:
        if config.verb >= 1:
            print("  Resampling: skipped (estimate-only; no aligned output requested)")
    else:
        # Base volume is copied verbatim; external base means no copy index.
        base_copy_idx = config.base_index if base_vol is None else -1
        aligned, rms_after = resample_timeseries(
            timeseries,
            matrices_vox,
            config,
            device,
            base_copy_idx=base_copy_idx,
            base_est=base_est,
            homo_coords=homo_coords,
            disable_pbar=disable_pbar,
        )

        if config.verb >= 1:
            elapsed_resample = time.time() - t_resample
            per_vol_resample = elapsed_resample / max(nt - 1, 1)
            print(f"  Resampling: {elapsed_resample:.2f}s ({per_vol_resample:.3f}s/vol)")

    # Convert to DICOM-space matrices and extract params
    affine = header_info["affine"] if header_info else np.eye(4)
    voxel_sizes = _get_voxel_sizes(affine)

    matrices_dicom_np = np.zeros((nt, 4, 4), dtype=np.float64)
    params_dicom = np.zeros((nt, 6), dtype=np.float64)
    max_disp = np.zeros(nt, dtype=np.float64)

    M_dicom_all = voxel_matrix_to_dicom(matrices_vox, affine, affine)  # (nt, 4, 4)
    matrices_dicom_np[:] = M_dicom_all.numpy()
    params_dicom[:] = afni_motion_params_batched(M_dicom_all, affine, vol_shape)
    max_disp[:] = compute_max_displacement(matrices_vox, vol_shape, voxel_sizes)

    if reweight_out is not None:
        weight_orig, weight_refined, patch_labels, applied = reweight_out
    else:
        weight_orig = weight_refined = patch_labels = None
        applied = False

    return MocoResult(
        aligned=aligned,
        params=params_dicom,
        matrices_vox=matrices_vox,
        matrices_dicom=matrices_dicom_np,
        max_displacement=max_disp,
        rms_before=rms_before,
        rms_after=rms_after,
        n_iters=n_iters,
        weight_orig=weight_orig,
        weight_refined=weight_refined,
        patch_labels=patch_labels,
        params_preweight=params_preweight,
        reweight_applied=applied,
    )


# ---------------------------------------------------------------------------
# Slice-timing-aware estimation (space-time realignment, application-loop 1a)
# ---------------------------------------------------------------------------


def _homo_grid(nz: int, ny: int, nx: int, device: torch.device):
    """Index meshgrid (kk,jj,ii) and homogeneous (4,N) coords on ``device``."""
    kk, jj, ii = torch.meshgrid(
        torch.arange(nz, dtype=torch.float32, device=device),
        torch.arange(ny, dtype=torch.float32, device=device),
        torch.arange(nx, dtype=torch.float32, device=device),
        indexing="ij",
    )
    homo = torch.stack(
        [
            ii.reshape(-1),
            jj.reshape(-1),
            kk.reshape(-1),
            torch.ones(nz * ny * nx, dtype=torch.float32, device=device),
        ],
        dim=0,
    )
    return kk, jj, ii, homo


def _motion_correct_series(
    timeseries: Tensor,
    matrices_vox: Tensor,
    interp: str,
    device: torch.device,
    dtype: torch.dtype,
    disable_pbar: bool,
) -> Tensor:
    """Spatially motion-correct every frame by its own pose. Returns CPU (nt,…)."""
    nt, nz, ny, nx = timeseries.shape
    kk, jj, ii, homo = _homo_grid(nz, ny, nx, device)
    aligned = torch.empty((nt, nz, ny, nx), dtype=dtype, device="cpu")
    for f in tqdm(range(nt), desc="  Motion correct", disable=disable_pbar, unit="vol", ncols=80):
        s = matrices_vox[f].to(device=device, dtype=torch.float32) @ homo
        xd = s[0].reshape(nz, ny, nx) - ii
        yd = s[1].reshape(nz, ny, nx) - jj
        zd = s[2].reshape(nz, ny, nx) - kk
        frame = timeseries[f].to(device=device, dtype=dtype)
        aligned[f] = warp_image(frame, xd, yd, zd, mode=split_fourier_mode(interp)[1]).cpu()
    return aligned


def _time_correct_aligned(
    aligned: Tensor,
    matrices_vox: Tensor,
    slice_times_t: Tensor,
    tr: float,
    tzero: float,
    tinterp: str,
    device: torch.device,
    dtype: torch.dtype,
    disable_pbar: bool,
) -> Tensor:
    """Temporally realign an already motion-corrected series to ``tzero``.

    ``aligned`` is in base space, so blending its frames at a fixed voxel combines
    the *same tissue* across time (no motion mixing). The offset is taken at the
    scanner slice the tissue occupied in frame ``j``:
    ``T_j(x) = j + (tzero - Δ((pose_j·x)_z)) / TR``.
    """
    from .spacetime import _KERNEL_HALFWIDTH, interp_slice_times, temporal_kernel_weights

    nt, nz, ny, nx = aligned.shape
    _, _, _, homo = _homo_grid(nz, ny, nx, device)
    half = _KERNEL_HALFWIDTH[tinterp]
    out = torch.empty((nt, nz, ny, nx), dtype=dtype, device="cpu")
    for j in tqdm(range(nt), desc="  Time correct", disable=disable_pbar, unit="vol", ncols=80):
        Mj = matrices_vox[j].to(device=device, dtype=torch.float32)
        szj = (Mj @ homo)[2].reshape(nz, ny, nx)
        delta = interp_slice_times(szj, slice_times_t)
        tcoord = j + (tzero - delta) / tr  # (nz, ny, nx)
        f_lo = int(math.floor(float(tcoord.min()))) - (half - 1)
        f_hi = int(math.floor(float(tcoord.max()))) + half
        acc = torch.zeros((nz, ny, nx), dtype=dtype, device=device)
        wsum = torch.zeros_like(acc)
        for f in range(f_lo, f_hi + 1):
            w = temporal_kernel_weights(tcoord - f, tinterp)
            if not bool(torch.any(w != 0.0)):
                continue
            fc = min(max(f, 0), nt - 1)
            acc += w * aligned[fc].to(device=device, dtype=dtype)
            wsum += w
        out[j] = (acc / wsum.clamp_min(1e-8)).cpu()
    return out


def _motion_time_correct(
    timeseries: Tensor,
    matrices_vox: Tensor,
    slice_times_t: Tensor,
    tr: float,
    tzero: float,
    tinterp: str,
    interp: str,
    device: torch.device,
    dtype: torch.dtype,
    disable_pbar: bool,
) -> Tensor:
    """Motion-correct then slice-timing-correct (the joint final output)."""
    aligned = _motion_correct_series(timeseries, matrices_vox, interp, device, dtype, disable_pbar)
    return _time_correct_aligned(
        aligned, matrices_vox, slice_times_t, tr, tzero, tinterp, device, dtype, disable_pbar
    )


def moco_spacetime(
    timeseries: Tensor,
    config: MocoConfig,
    header_info: dict | None = None,
    base_vol: Tensor | None = None,
) -> MocoResult:
    """Slice-timing-aware motion correction (space-time realignment, loop 1a).

    Alternates joint slice-timing + motion correction (via the ``ffs_nwarp``
    space-time applicator) with re-estimation (the standard batched ``moco``
    estimator, unchanged): motion is estimated on data whose slice-timing-vs-BOLD
    confound has been removed by the previous pass's timing correction, which
    reduces stimulus-correlated motion. See [[Space-time realignment]].

    Each outer iteration: (1) motion-correct every frame by the accumulated pose;
    (2) register against the *mean* of those motion-corrected frames — an online
    template (Roche), robust to the single-frame reference corruption that a
    time-blended base frame would suffer under motion; (3) temporally realign the
    motion-corrected series to ``tzero`` and re-estimate the residual against the
    template, composing it in. ``st_iters=1`` is one pass; the default 2 adds a
    refinement. The final output applies motion + slice timing in one resample.
    """
    if config.slice_times is None:
        raise ValueError("moco_spacetime requires config.slice_times")
    if config.st_tr is None or config.st_tr <= 0:
        raise ValueError("moco_spacetime requires a positive config.st_tr (TR)")
    if timeseries.ndim != 4:
        raise ValueError(f"expected 4-D timeseries, got {timeseries.ndim}-D")

    nt, nz, ny, nx = timeseries.shape
    if len(config.slice_times) != nz:
        raise ValueError(
            f"slice timing has {len(config.slice_times)} entries but series has {nz} slices"
        )

    if config.device:
        device = torch.device(config.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = MPS_DEVICE
    else:
        device = torch.device("cpu")
    dtype = torch.float32

    tr = float(config.st_tr)
    tzero = (
        config.st_tzero
        if config.st_tzero is not None
        else sum(config.slice_times) / len(config.slice_times)
    )
    slice_times_t = torch.tensor(config.slice_times, dtype=dtype, device=device)
    disable_pbar = config.verb == 0
    n_iters = max(1, config.st_iters)

    if config.verb >= 1:
        print(
            f"ffs_moco: slice-timing-aware (space-time), {n_iters} outer iter(s), "
            f"TR={tr:.4f}s, tzero={tzero:.4f}s, tinterp={config.st_tinterp}"
        )

    # Accumulated raw->reference voxel pull matrices; identity to start.
    poses = torch.eye(4, dtype=dtype).unsqueeze(0).repeat(nt, 1, 1)  # (nt, 4, 4) on CPU

    # Estimate-only config: reuse the full (batched) estimator, no Pass-2 resample
    # and no nested slice-timing (avoid recursion).
    from dataclasses import replace

    # The old eager CPU shear compounded interpolation residuals in this
    # alternating loop, whereas the fused Numba CPU shear matches the Triton
    # math to ~4e-7. Keep MPS on gather (no fused shear kernel there).
    est_cfg = replace(
        config,
        slice_times=None,
        skip_resample=True,
        verb=max(0, config.verb - 1),
        use_shear=config.use_shear
        and (device.type == "cuda" or batched_shear_available(device, config.interp)),
    )

    result: MocoResult | None = None
    for it in range(n_iters):
        if config.verb >= 1:
            print(f"  [space-time] outer iter {it + 1}/{n_iters}")
        # (1) motion-correct every frame by the current pose (base space).
        aligned = _motion_correct_series(
            timeseries, poses, config.interp, device, dtype, disable_pbar
        )
        # (2) temporally realign the motion-corrected series to tzero. The
        # reference (corrected[base_index]) is now clean: its neighbours were
        # motion-corrected *before* the temporal blend, so it is no longer
        # corrupted by blending moving frames (the two-stage order is what makes
        # the base-frame reference — and the accumulation — stable).
        corrected = _time_correct_aligned(
            aligned, poses, slice_times_t, tr, tzero, config.st_tinterp, device, dtype, disable_pbar
        )
        # (3) re-estimate the residual against the base (corrected[base_index]
        # when base_vol is None), then compose it in.
        result = moco(corrected, est_cfg, header_info=header_info, base_vol=base_vol)
        dposes = result.matrices_vox  # (nt, 4, 4) residual, aligns corrected -> base
        # Compose: total_pull[j] = poses[j] @ dposes[j] (pull convention).
        poses = torch.bmm(poses, dposes.to(dtype))

    # Final aligned output: joint correction from raw with the final pose, using
    # the final (high-quality) interpolation kernel.
    aligned = timeseries.new_empty(0)
    if not config.skip_resample:
        aligned = _motion_time_correct(
            timeseries,
            poses,
            slice_times_t,
            tr,
            tzero,
            config.st_tinterp,
            config.final_interp,
            device,
            dtype,
            disable_pbar,
        )

    # Derive DICOM matrices, params, and max displacement from the final poses.
    affine = header_info["affine"] if header_info else np.eye(4)
    voxel_sizes = _get_voxel_sizes(affine)
    vol_shape = (nz, ny, nx)
    matrices_dicom_np = np.zeros((nt, 4, 4), dtype=np.float64)
    params_dicom = np.zeros((nt, 6), dtype=np.float64)
    max_disp = np.zeros(nt, dtype=np.float64)
    M_dicom_all = voxel_matrix_to_dicom(poses, affine, affine)  # (nt, 4, 4)
    matrices_dicom_np[:] = M_dicom_all.numpy()
    params_dicom[:] = afni_motion_params_batched(M_dicom_all, affine, vol_shape)
    max_disp[:] = compute_max_displacement(poses, vol_shape, voxel_sizes)

    assert result is not None
    return MocoResult(
        aligned=aligned,
        params=params_dicom,
        matrices_vox=poses,
        matrices_dicom=matrices_dicom_np,
        max_displacement=max_disp,
        rms_before=result.rms_before,
        rms_after=result.rms_after,
        n_iters=result.n_iters,
    )
