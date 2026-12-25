"""NORDIC-style denoising for complex or magnitude-only fMRI data.

Faithful PyTorch port of NIFTI_NORDIC.m (SteenMoeller/NORDIC_Raw).
The data-flow matches MATLAB line-by-line:

1. Load magnitude (+phase), form complex II, normalize by ABSOLUTE_SCALE
2. Phase stabilization pass 1: optionally remove meanphase (only when
   phase_slice_average=True, matching MATLAB phase_slice_average_for_
   kspace_centering=1); compute DD_phase via low-pass k-space windowing;
   apply temporal_phase==2 correction; multiply by exp(-j*angle(DD_phase))
3. G-factor estimation: extract first N volumes, run MP-PCA LLR,
   compute sqrt(noise_map) as g-factor proxy
4. Undo DD_phase, divide by gfactor, extract noise volume (SINGLE
   volume) BEFORE DD_phase application, apply temporal_phase==3
   correction (if mode==3), apply DD_phase
5. Measure noise from the extracted single noise volume
6. Compute NORDIC threshold (with sqrt(2) for complex data)
7. Main LLR patch-SVD denoising
8. Undo: multiply by gfactor, reapply DD_phase, reapply meanphase,
   rescale by ABSOLUTE_SCALE
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.signal.windows import tukey
from tqdm.auto import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.cli_utils import spinner
from fastfuncstuff.io.afni import load_nifti, save_nifti
from fastfuncstuff.memory import (
    estimate_chunk_size,
    estimate_nordic_llr_memory,
    get_available_memory,
    nordic_fits_on_gpu,
    nordic_llr_gpu_budget,
    nordic_llr_host_batch,
    nordic_rebuild_patches,
    offload_to_host,
    plan_nordic_llr_memory,
    retry_smaller,
)
from fastfuncstuff.utils import linalg_device, std_any, zero_non_finite_

# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass
class NordicConfig:
    """Configuration for NORDIC-style denoising."""

    temporal_phase: int = 1
    phase_filter_width: float = 10.0
    noise_volume_last: int = 0
    # MATLAB takes sigma from the first trailing noise volume alone, and that one
    # read a consistent 0.1-0.3% high on HiHiFaces 7T (all four tasks). Pooling
    # every noise volume removes that bias and averages N times the samples;
    # True restores the single-volume estimate for parity.
    noise_sigma_first_vol: bool = False
    factor_error: float = 1.0
    nordic: bool = True
    mp_mode: int = 0
    magnitude_only: bool = False
    kernel_size_pca: tuple[int, int, int] | None = None
    kernel_size_gfactor: tuple[int, int, int] = (14, 14, 1)
    gfactor_nvols: int = 90
    patch_overlap: int = 2
    gfactor_patch_overlap: int = 6  # MATLAB: 2; see -gfactor-patch-overlap help
    use_magn_for_gfactor: bool = False
    phase_slice_average: bool = False
    save_gfactor_map: bool = False
    # Cap denoising to preserve residual degrees of freedom. Force each patch to
    # keep at least this many components (remove at most K-floor), so the numcomps
    # map — and hence the DoF a NORDIC-aware GLM loses — is bounded and the
    # statistics stay valid without a post-hoc dof adjustment. int (>=1) = absolute
    # min components kept; float in (0,1) = fraction of timepoints kept. None = off.
    retain_dof: float | None = None
    save_residual_map: bool = False
    # Add the per-voxel temporal mean of the raw input magnitude back onto the
    # saved magnitude residual, so the residual reads as a data-scaled 4-D series
    # (mean + removed noise) rather than a zero-baseline noise field. Off by
    # default; only useful when the residual is carried through the same
    # resampling/interpolation as the data (see ffs_z_pcpatch), where a realistic
    # baseline makes interpolation/masking behave like the real series.
    add_mean: bool = False
    save_num_comps: bool = False
    # Write the signed magnitude-domain loss series {prefix}_taskloss: what the
    # denoising took OUT of the magnitude, |input| - |denoised|, frame by frame.
    # This — not the modulus of the removed complex field — is the series a task
    # diagnostic (or an ICA of what was discarded) has to run on; see
    # _magnitude_loss. Forces the residual to be computed.
    save_task_loss: bool = False
    # Per-patch design-overlap test (-events). The convolved (nt, K) task design; the
    # library trims it to the frames it denoises and projects out the drift itself, so
    # callers hand over the raw design rather than a basis. task_polort is the drift
    # degree used for that projection.
    task_design: np.ndarray | None = None
    task_polort: int = 1
    task_fdr_q: float = 0.05
    task_null_draws: int = 96
    make_complex_nii: bool = False
    full_dynamic_range: bool = False
    write_gzipped_niftis: bool = True
    # Explicit output NIfTI extension (".nii", ".nii.gz", ".nii.zst"), taken from
    # the CLI -prefix. Overrides write_gzipped_niftis; without it a caller asking
    # for -prefix out.nii.zst silently got out.nii.gz.
    nifti_ext: str | None = None
    svd_batch_size: int = 512
    decomp_method: str = "auto"
    verbose: bool = True

    # Multi-echo signal-rescue (only active on the multi-echo path; see
    # run_nordic_multiecho). A component NORDIC would remove from one echo is
    # protected if it has a correlated partner in another echo — thermal noise
    # is the only thing independent across echoes, so cross-echo correlation
    # marks signal. These have no effect on the single-echo path.
    rescue: bool = True
    rescue_band: float = 0.25  # top fraction of each echo's kill set tested
    rescue_alpha: float = 0.05  # false-rescue rate = (1 - alpha) null quantile
    # Multi-echo g-factor: default shares echo 1's map (TE-invariant geometry,
    # cleanest where signal is strongest). When thermal sigma is not actually
    # TE-invariant (per-echo bandwidth/partial-Fourier/scaling differences), set
    # this to estimate each echo's own g-factor (and hence its own thermal sigma)
    # via a per-echo MP pass — equivalent to NORDIC-normalizing each echo
    # independently, with the joint rescue still applied. Costs E g-factor passes.
    per_echo_gfactor: bool = False
    # Multi-echo QC: voxel-wise cross-echo residual correlation map (flags where
    # shared signal was removed) + an FDR (1-q) map and AFNI-header FDR curve.
    # Cheap (reuses the residuals); on by default for the multi-echo path.
    resid_qc: bool = True

    # Single-echo factor-sweep diagnostic (denoise/nordic_sweep.py). Opt-in: sweep
    # the threshold factor, reconstruct the residual at each (SVD computed once),
    # and summarize the residual-magnitude voxel-to-voxel correlation vs the
    # timepoint null. Off by default; zero cost unless requested.
    factor_sweep: bool = False
    factor_sweep_values: tuple[float, ...] | None = None  # None -> _default_factors()
    # Masks: in_brain (automask), top_pairs (highest input-correlation voxels —
    # the danger zone where over-removal would corrupt real shared structure),
    # whole. top_pairs takes the top factor_sweep_top_frac of in-brain voxels.
    factor_sweep_masks: tuple[str, ...] = ("in_brain", "top_pairs", "whole")
    factor_sweep_max_voxels: int | None = 40000  # per-mask cap (None = all voxels)
    factor_sweep_top_frac: float = 0.30  # top_pairs: fraction of in-brain voxels kept
    factor_sweep_dist_bins: int = 24
    factor_sweep_r_bins: int = 201
    # Extra diagnostic images (all reuse the SVD cache; no reconstruction):
    #  save_imgs       -> automask + top_pairs voxel masks (3D)
    #  save_factor_img -> 4D patch-averaged #components-removed, sub-bricks = factor
    #                     (0.1..5.0 step 0.1); shows how the floor moves with factor
    #  save_eigen_img  -> 4D patch-averaged singular-value spectrum, sub-bricks = rank
    factor_sweep_save_imgs: bool = False
    factor_sweep_save_factor_img: bool = False
    factor_sweep_save_eigen_img: bool = False


@dataclass
class NordicOutputs:
    """Output paths from a NORDIC run."""

    magnitude_file: Path
    phase_file: Path | None
    gfactor_file: Path | None
    residual_file: Path | None
    num_comps_file: Path | None
    recfactor_file: Path | None
    metadata_file: Path
    task_loss_file: Path | None = None
    task_patch_file: Path | None = None


@dataclass
class _PhaseArtifacts:
    """Stored phase fields for inverse reapplication."""

    mean_phase: torch.Tensor | None  # (nx, ny, nz) complex mean over time
    dd_phase: torch.Tensor | None  # (nx, ny, nz, nt) low-pass phase


@dataclass
class _LLRStats:
    """Diagnostic maps from LLR denoising."""

    weight: torch.Tensor
    noise_map: torch.Tensor
    threshold_map: torch.Tensor
    energy_removed: torch.Tensor
    snr_weight: torch.Tensor
    # Per-voxel count of components rescued from removal by the cross-echo
    # guard. Zero everywhere on the single-echo path. Diagnostic only.
    rescued_map: torch.Tensor | None = None
    # Per-voxel recommended threshold-scale ratio in (0, 1]: the smallest factor
    # multiplier that would have kept (without rescue) the deepest cross-echo-
    # aligned component covering this voxel. 1.0 = no decrease suggested. Multi-
    # echo + nordic threshold only; None otherwise. Decrease-only by construction.
    recfactor_map: torch.Tensor | None = None
    # -retain_dof bookkeeping: number of patches whose keep-count was raised to the
    # DoF floor (denoising capped to preserve degrees of freedom), and the floor.
    n_dof_capped: int = 0
    dof_floor: int = 0
    # Per-patch design-overlap test (-events). excess = observed minus the random-
    # subspace null mean, so 0 is chance; the FDR map holds 1 - q. Both patch-averaged.
    task_overlap_map: torch.Tensor | None = None
    task_fdr_map: torch.Tensor | None = None
    task_summary: dict | None = None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _default_kernel_size_pca(
    n_timepoints: int,
    n_slices: int | None = None,
) -> tuple[int, int, int]:
    """MATLAB: round((size(KSP2,4)*11)^(1/3)), replicated 3x.

    If n_slices < k, MATLAB falls back to:
        k2d = round((nt*11/nz)^(1/2)); kernel = [k2d, k2d, nz]
    """
    k = int(round((max(1, n_timepoints) * 11.0) ** (1.0 / 3.0)))
    k = max(3, k)
    if n_slices is not None and n_slices < k:
        k2d = int(round((max(1, n_timepoints) * 11.0 / n_slices) ** 0.5))
        k2d = max(3, k2d)
        return (k2d, k2d, n_slices)
    return (k, k, k)


def _build_patch_starts(dim: int, window: int, step: int) -> list[int]:
    if dim <= window:
        return [0]
    starts = list(range(0, dim - window + 1, max(1, step)))
    if starts[-1] != dim - window:
        starts.append(dim - window)
    return starts


def _phase_to_radians(phase_raw: np.ndarray) -> np.ndarray:
    """Match MATLAB: (I_P./range_norm - range_center)*2*pi."""
    phase_max = float(np.max(phase_raw))
    phase_min = float(np.min(phase_raw))
    range_norm = phase_max - phase_min
    if range_norm <= 0:
        return np.zeros_like(phase_raw, dtype=np.float32)
    range_center = (phase_max + phase_min) / range_norm * 0.5
    out = phase_raw.astype(np.float32)
    out /= range_norm  # in place: the one-line form holds two spare copies of the series
    out -= range_center
    out *= 2.0 * np.pi
    return out


# ---------------------------------------------------------------------------
# Phase stabilization  (matches MATLAB lines ~200-320)
# ---------------------------------------------------------------------------


def _compute_meanphase(
    data: torch.Tensor,
    noise_volume_last: int,
) -> torch.Tensor:
    """MATLAB: meanphase=mean(KSP2(:,:,:,[1:end-noise_volume_last]),4)."""
    nt = data.shape[-1]
    if noise_volume_last > 0 and nt > noise_volume_last:
        src = data[..., : nt - noise_volume_last]
    else:
        src = data
    return torch.mean(src, dim=3)  # (nx, ny, nz) complex


def _meanphase_unit(meanphase: torch.Tensor) -> torch.Tensor:
    """Precompute exp(-j·angle(meanphase)) = conj(meanphase)/|meanphase|.

    Returns (nx, ny, nz) complex64 unit-phasor.  Conjugate to restore.
    Uses abs+divide instead of atan2+sin+cos.
    """
    mag = torch.abs(meanphase)
    safe = torch.where(mag < 1e-12, torch.ones_like(mag), mag)
    return meanphase.conj() / safe


def _remove_meanphase(data: torch.Tensor, mp_unit: torch.Tensor) -> torch.Tensor:
    """Vectorized: KSP2(:,:,z,:) *= mp_unit(:,:,z).  mp_unit is pre-computed."""
    data *= mp_unit.unsqueeze(-1)
    return data


def _restore_meanphase(data: torch.Tensor, mp_unit: torch.Tensor) -> torch.Tensor:
    """Conjugate of mp_unit restores the original phase."""
    data *= mp_unit.conj().unsqueeze(-1)
    return data


def _compute_dd_phase(
    data: torch.Tensor,
    phase_filter_width: float,
    verbose: bool,
    z_batch: int = 8,
) -> torch.Tensor:
    """Low-pass temporal phase via DC-centered k-space Tukey windowing.

    Processes slabs of ``z_batch`` z-slices at a time for good GPU saturation
    without the peak memory of operating on the full 4-D array.
    Each slab: (nx, ny, z_batch * nt) → single batched fft2.
    """
    nx, ny, nz, nt = data.shape
    # A second full complex series next to ``data`` was the OOM on a shared card;
    # when it does not fit, build it on the host -- callers move it there anyway.
    slab_bytes = nx * ny * min(z_batch, nz) * nt * data.element_size()
    out_device = (
        data.device
        if nordic_fits_on_gpu(data.device, data.numel() * data.element_size() + 3 * slab_bytes)
        else torch.device("cpu")
    )
    win_x = torch.tensor(
        tukey(nx, alpha=1.0, sym=True),
        dtype=torch.float32,
        device=data.device,
    ) ** float(phase_filter_width)
    win_y = torch.tensor(
        tukey(ny, alpha=1.0, sym=True),
        dtype=torch.float32,
        device=data.device,
    ) ** float(phase_filter_width)
    # win2d shape: (nx, ny, 1) — broadcasts over batch dim
    win2d = (win_x[:, None] * win_y[None, :]).unsqueeze(-1)

    dd = torch.empty_like(data, device=out_device)
    for z0 in range(0, nz, z_batch):
        z1 = min(z0 + z_batch, nz)
        n_slices = z1 - z0
        # View as (nx, ny, n_slices * nt) — no copy
        sl = data[:, :, z0:z1, :].reshape(nx, ny, n_slices * nt)
        # Inverse transform in, forward out, as MATLAB: the window is centred half a bin
        # off DC, so the forward direction would put it one bin over (r 0.92 on ds006947).
        k = torch.fft.ifftshift(torch.fft.ifft2(sl, dim=(0, 1)), dim=(0, 1))
        k *= win2d
        dd[:, :, z0:z1, :] = (
            torch.fft.fft2(torch.fft.fftshift(k, dim=(0, 1)), dim=(0, 1))
            .reshape(nx, ny, n_slices, nt)
            .to(out_device)
        )
        del k
    return dd


def _apply_temporal_phase_correction(
    data: torch.Tensor,
    dd_phase: torch.Tensor,
    mode: int,
) -> torch.Tensor:
    """Apply temporal_phase==2 or ==3 spike correction to dd_phase.

    Processes per z-slice to limit peak GPU memory (~4 slice-sized temps
    instead of 4 full 4-D arrays).

    Mode 2 (MATLAB lines ~300): mask = abs(phase_diff)>1, replace dd with data.
    Mode 3 (MATLAB lines ~490): same but additionally requires abs(data)>sqrt(2).

    *dd_phase* may reside on CPU; corrected slices are written back to it.
    """
    if mode < 2:
        return dd_phase
    dev = data.device
    nz = data.shape[2]
    sqrt2 = math.sqrt(2.0)
    for z in range(nz):
        dd_z = dd_phase[:, :, z, :].to(dev, non_blocking=True)
        data_z = data[:, :, z, :]  # view on GPU
        safe_dd = torch.where(torch.abs(dd_z) < 1e-12, torch.ones_like(dd_z), dd_z)
        phase_diff = torch.angle(data_z / safe_dd)
        mask = torch.abs(phase_diff) > 1.0
        if mode == 3:
            mask = mask & (torch.abs(data_z) > sqrt2)
        result_z = torch.where(mask, data_z, dd_z)
        # Write back — handles both GPU and CPU dd_phase
        dd_phase[:, :, z, :] = result_z.to(dd_phase.device)
        del dd_z, safe_dd, phase_diff, mask, result_z
    return dd_phase


def _unit_phasor_neg(z: torch.Tensor) -> torch.Tensor:
    """Compute exp(-j·angle(z)) = conj(z)/|z| without trig (atan2+sin+cos).

    Falls back to zero where |z| < 1e-12 to avoid divide-by-zero.
    """
    mag = torch.abs(z)
    safe = torch.where(mag < 1e-12, torch.ones_like(mag), mag)
    return z.conj() / safe


def _normalize_dd_phase_inplace(dd_phase: torch.Tensor, dev: torch.device) -> None:
    """Normalize *dd_phase* in-place to unit phasors ``conj(z)/|z|``, one z-slice at a time."""
    nz = dd_phase.shape[2]
    src_dev = dd_phase.device
    for z in range(nz):
        dd_z = dd_phase[:, :, z, :].to(dev, non_blocking=True)
        u_z = _unit_phasor_neg(dd_z)
        dd_phase[:, :, z, :] = u_z.to(src_dev)
        del dd_z, u_z


def _dd_phase_multiply_inplace(
    data: torch.Tensor,
    dd_phase: torch.Tensor,
    *,
    conjugate: bool = False,
    is_unit: bool = False,
) -> None:
    """Apply or undo dd_phase in-place, one z-slice at a time.

    Uses ``conj(z)/|z|`` instead of ``exp(-j·angle(z))`` to avoid
    atan2+sin+cos — just abs+divide+conj which is ~3× faster per element.
    When *is_unit* is True, *dd_phase* already holds pre-normalized unit
    phasors ``conj(z)/|z|`` so no abs/where/div is repeated.

    Pass ``conjugate=True`` to undo/restore (multiply by ``exp(+j·angle)``
    instead of ``exp(-j·angle)``).

    If *dd_phase* lives on CPU it is transferred slice-by-slice via
    ``non_blocking`` copies so the GPU never holds the entire array.
    """
    dev = data.device
    nz = data.shape[2]
    for z in range(nz):
        dd_z = dd_phase[:, :, z, :].to(dev, non_blocking=True)
        u_z = dd_z if is_unit else _unit_phasor_neg(dd_z)
        if conjugate:
            data[:, :, z, :] *= u_z.conj()
        else:
            data[:, :, z, :] *= u_z
        del dd_z, u_z


# ---------------------------------------------------------------------------
# LLR patch processing
# ---------------------------------------------------------------------------


def _mp_hard_index_batch(
    s_batch: torch.Tensor,
    m: int,
    n: int,
    n_zero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized MP-PCA threshold for a batch of singular value vectors.

    Parameters
    ----------
    s_batch : (B, R) real singular values
    m, n    : patch matrix dimensions
    n_zero  : (B,) rows of each patch that are all zero (outside the image); they hold no
              noise, so they do not count towards ``m``

    Returns
    -------
    cuts : (B,) int64 tensor — number of components to KEEP per patch
    noise_est : (B,) float — MATLAB-compatible sigmasq_2(t) per patch
    """
    B, R = s_batch.shape
    if R <= 1:
        return (
            torch.ones(B, dtype=torch.long, device=s_batch.device),
            torch.zeros(B, dtype=s_batch.dtype, device=s_batch.device),
        )

    R_eff = min(m, n)
    s_use = s_batch[:, :R_eff]  # (B, R_eff)
    idx = torch.arange(R_eff, device=s_batch.device, dtype=s_batch.dtype)
    rows = torch.full((B, 1), float(m), device=s_batch.device, dtype=s_batch.dtype)
    if n_zero is not None:
        rows -= n_zero.to(rows)[:, None]
        rows[rows < 2] = float(m)  # an all-zero patch: its singular values are zero anyway
    rank = rows.clamp(max=float(n))  # (B, 1) singular values that can be nonzero

    vals = s_use**2 / rank
    vals = torch.where(idx < rank, vals, torch.zeros_like(vals))
    # cumulative mean from the tail of each patch's own rank
    csum = torch.flip(torch.cumsum(torch.flip(vals, [1]), dim=1), [1])
    cmean = csum / (rank - idx).clamp(min=1.0)
    scaling = torch.clamp((rows.clamp(min=float(n)) - idx) / rank, min=1e-8)
    sigmasq_1 = cmean / scaling

    gamma = torch.clamp((rows - idx) / float(n), min=1e-8)
    smallest = vals.gather(1, (rank - 1).to(torch.int64))
    sigmasq_2 = (vals - smallest) / torch.clamp(4.0 * torch.sqrt(gamma), min=1e-8)

    # First index where sigmasq_2 < sigmasq_1
    below = sigmasq_2 < sigmasq_1  # (B, R_eff)
    # argmax on bool gives first True; if no True, gives 0 (we use 'any' to handle)
    has_hit = below.any(dim=1)
    first_hit = below.to(torch.int64).argmax(dim=1)  # (B,)
    # If no hit, keep all (cut = R_eff)
    cuts = torch.where(has_hit, first_hit, torch.tensor(R_eff, device=s_batch.device))
    cuts = torch.clamp(cuts, min=1, max=R_eff)

    # MATLAB: NOISE += sigmasq_2(t) — gather sigmasq_2 at the cut index
    cut_clamped = torch.clamp(cuts, max=R_eff - 1)
    noise_est = sigmasq_2.gather(1, cut_clamped.unsqueeze(1)).squeeze(1)  # (B,)
    return cuts, noise_est


def _gfactor_from_noise(noise_map: torch.Tensor) -> torch.Tensor:
    """g-factor from the averaged noise variance, repaired the way MATLAB does it.

    The map is in units of the dimmest nonzero voxel of the first volume, so a value
    below 1 is ordinary, and often the whole map is. MATLAB overwrites values below 1
    with the median only when some voxel has no noise at all (empty patches). Doing it
    always flattened the map wherever noise is lower than that dimmest voxel.
    """
    gfactor = torch.sqrt(noise_map.clamp(min=0))
    failed = ~(torch.isfinite(gfactor) & (gfactor > 0))
    if bool(failed.all()):
        return torch.ones_like(gfactor)
    if bool(failed.any()):
        median = torch.median(gfactor[~failed])
        gfactor = torch.where(failed | (gfactor < 1.0), median, gfactor)
    return gfactor


def _optimal_shrinkage_weights(
    s: torch.Tensor,
    sigma: float,
    m: int,
    n: int,
) -> torch.Tensor:
    """Gavish-Donoho optimal singular value shrinkage weights (Frobenius loss).

    For an m×n patch matrix with i.i.d. noise entries of variance σ², the
    optimal denoised singular value is::

        η(y) = √(max(0, (y² - σ²(m+n))² - 4σ⁴mn)) / y

    for y > σ(√m + √n) (the Marchenko-Pastur bulk edge), and 0 otherwise.

    Returns weights w_i = η(y_i)/y_i in [0, 1] so the shrunk singular
    values are simply ``s * w``.

    Parameters
    ----------
    s : (B, K) real singular values (descending)
    sigma : noise std per matrix entry
    m, n : patch matrix dimensions (rows, cols)

    Returns
    -------
    weights : (B, K) float tensor in [0, 1]
    """
    s2 = s**2
    sigma2 = sigma**2
    sigma4 = sigma2**2

    # Marchenko-Pastur bulk edge for singular values
    bulk_edge = sigma * (math.sqrt(m) + math.sqrt(n))

    # (y² - σ²(m+n))² - 4σ⁴mn
    inner = (s2 - sigma2 * (m + n)) ** 2 - 4.0 * sigma4 * m * n
    inner = torch.clamp(inner, min=0.0)

    # w = η(y)/y = √inner / y²
    s2_safe = torch.clamp(s2, min=1e-30)
    weights = torch.sqrt(inner) / s2_safe

    # Zero out everything at or below bulk edge
    weights = torch.where(s > bulk_edge, weights, torch.zeros_like(weights))
    weights = torch.clamp(weights, min=0.0, max=1.0)
    return weights


# ---------------------------------------------------------------------------
# Per-patch design-overlap test: did this patch discard a task-aligned direction?
# ---------------------------------------------------------------------------


def task_null_frames(
    design: np.ndarray | torch.Tensor,
    n_t: int,
    polort: int,
    n_null: int,
    device: torch.device,
    seed: int = 0,
) -> tuple[torch.Tensor, int]:
    """``(n_t, K*(1+n_null))`` frames: the real design first, then its null companions.

    Column block 0 spans the drift-projected task design; each later block is an
    orthonormal K-frame drawn uniformly **from the same drift-orthogonal subspace**.
    Returns the stacked frames and K.

    The null companions are the whole point and the first version of this got it wrong.
    Comparing the design's overlap with a patch's discarded directions against a Haar
    subspace of plain R^T reads significant on data with no task in it at all, because
    the two sides are not comparable: the components a patch KEEPS are the top ones,
    which are mean- and drift-dominated, while the design has had drift projected out
    of it by construction. That alone pushes the design into the discarded subspace,
    for every patch, leak or no leak. Drawing the null directions from the drift
    complement removes the asymmetry -- they are then subject to exactly the same push.

    The draw is Haar on the Stiefel manifold of the complement (Gaussian, project out
    the drift, QR), and the same set of frames is reused for every patch. That makes
    patch statistics positively dependent rather than independent, which BH-FDR
    tolerates; drawing per patch would cost the same again and buy nothing, since the
    frames are not what varies between patches.
    """
    device = linalg_device(device)  # float64 throughout; Metal has none
    from fastfuncstuff.glm.core import construct_polynomial_matrix
    from fastfuncstuff.stats.task_coupling import _orthonormal_basis

    x = torch.as_tensor(np.asarray(design), dtype=torch.float64, device=device)
    if x.ndim == 1:
        x = x[:, None]
    x = x[:n_t]
    if x.shape[0] != n_t:
        raise ValueError(f"task design has {x.shape[0]} rows, need at least {n_t}")
    nuis = construct_polynomial_matrix(n_t, polort, device=device, dtype=torch.float64)
    q_n = _orthonormal_basis(nuis)

    def _drift_free(cols: torch.Tensor) -> torch.Tensor:
        return cols - q_n @ (q_n.T @ cols)

    q_x = _orthonormal_basis(_drift_free(x), scale=float(torch.linalg.matrix_norm(x, 2)))
    k_design = int(q_x.shape[1])
    if k_design == 0:
        raise ValueError(
            f"every task column is collinear with the polort-{polort} drift basis; "
            "lower the drift degree or the design is not separable at this block length"
        )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    blocks = [q_x]
    for _ in range(n_null):
        g = torch.randn(n_t, k_design, generator=gen, dtype=torch.float64).to(device)
        blocks.append(plinalg.qr(_drift_free(g))[0])
    return torch.cat(blocks, dim=1).to(torch.float32), k_design


def _overlap_zscores(obs_all: torch.Tensor) -> torch.Tensor:
    """Per-patch z of the real design's discarded-overlap against its null companions.

    ``obs_all`` is ``(n_patches, 1 + n_null)`` — column 0 the design, the rest the
    drift-orthogonal null frames.

    A z, not the empirical rank-p, and the reason is arithmetic: an empirical p from R
    draws cannot go below ``1/(R+1)``, while BH over tens of thousands of patches needs
    p down near ``q/n``. So the null draws estimate a mean and a spread and the tail is
    taken as Gaussian — the same compromise AFNI's ``fizt`` maps make, and honest to
    state: the bulk of this statistic is well behaved but its extreme tail is an
    approximation, so read a patch count as an effect size with a calibrated floor
    rather than as an exact false-discovery guarantee.
    """
    null = obs_all[:, 1:]
    mu = null.mean(dim=1)
    sd = null.std(dim=1).clamp(min=1e-8)
    return (obs_all[:, 0] - mu) / sd


def _bh_qvalues(p: torch.Tensor) -> torch.Tensor:
    """Benjamini-Hochberg q-values, same ordering convention as AFNI's FDR curves."""
    n = p.numel()
    order = torch.argsort(p)
    ranks = torch.arange(1, n + 1, device=p.device, dtype=p.dtype)
    q_sorted = (p[order] * n / ranks).flip(0).cummin(0)[0].flip(0)
    q = torch.empty_like(p)
    q[order] = q_sorted.clamp(max=1.0)
    return q


LEAD_TOL = 1e-5  # how far from an exact component the split-off one may be, relative


def _take_out_lead(mats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Remove each patch's largest component, in place, before the patch is squared.

    That is the tissue's steady brightness: a singular value ~300 times the noise threshold
    on a 7T run, so ~1e5 times in the Gram matrix, whose float32 rounding (1e-7 of the
    largest entry) then moved the singular values at the threshold by several times their
    spacing. NORDIC kept 275 components where double precision keeps 284, and which ones
    changed from run to run (ds006947, 2026-12-23). With it out, float32 is enough.

    ``mats`` (B, M, N). Returns ``(q, y, ok)``: its time course (B, N, 1), ``mats @ q``
    (B, M, 1) and which patches had one to take out; the others are left whole, with zeros.
    ``mats += y @ q^H`` puts it back. Dropping its coupling to the rest costs the square of
    LEAD_TOL, relative to its own energy."""
    b, _, n = mats.shape
    q = torch.full((b, n, 1), n**-0.5, dtype=mats.dtype, device=mats.device)
    ok = torch.zeros(b, dtype=torch.bool, device=mats.device)
    y = mats @ q
    for step in range(32):
        back = (y.mH @ mats).mH  # mats.mH @ y would first write out a conjugate of mats
        energy = (y.abs() ** 2).sum((1, 2))
        if step % 4 == 3:
            left = (back - q * energy[:, None, None]).abs().square().sum((1, 2)).sqrt()
            ok = (energy > 0) & (left <= LEAD_TOL * energy)
            if bool(ok.all()):
                break
        q = back / torch.linalg.vector_norm(back, dim=(1, 2), keepdim=True).clamp_min(1e-30)
        y = mats @ q
    keep = ok[:, None, None]
    q, y = q * keep, y * keep
    mats.baddbmm_(y, q.mH, alpha=-1)
    return q, y, ok


def _to_unit_trace(gram: torch.Tensor) -> torch.Tensor:
    """Scale each matrix of ``gram`` (B, N, N) in place to a trace between 0.5 and 1, and
    return the factors (B, 1) that undo it on the eigenvalues.

    A patch that was one component and nothing else is left with rounding, ~1e-14, and
    cuSOLVER's float32 solver underflows on that and fails the whole batch (ds006206's
    masked background, 2026-12-23). Powers of two, so no other result changes a digit."""
    trace = torch.diagonal(gram, dim1=-2, dim2=-1).real.sum(-1)
    exponent = torch.frexp(trace).exponent
    one = torch.ones_like(trace)
    gram *= torch.ldexp(one, -exponent)[:, None, None]
    return torch.ldexp(one, exponent)[:, None]


def _put_lead_first(
    s: torch.Tensor, v: torch.Tensor | None, q: torch.Tensor, y: torch.Tensor, ok: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Join the component :func:`_take_out_lead` removed to the rest's singular values ``s``
    (B, k) and vectors ``v`` (B, N, k), both descending. One column more comes back; it is
    zero for a patch that had nothing taken out."""
    lead = torch.linalg.vector_norm(y, dim=(1, 2))[:, None].to(s.dtype)
    pad = torch.zeros_like(lead)
    s = torch.where(ok[:, None], torch.cat([lead, s], 1), torch.cat([s, pad], 1))
    if v is not None:
        full = torch.empty(*v.shape[:2], v.shape[2] + 1, dtype=v.dtype, device=v.device)
        full[:, :, :1], full[:, :, 1:] = q, v
        for i in torch.nonzero(~ok).flatten().tolist():
            full[i, :, :-1], full[i, :, -1] = v[i], 0
        v = full
    if bool((s.diff(dim=1) > 0).any()):  # it was not the largest after all
        s, order = s.sort(dim=1, descending=True)
        if v is not None:
            v = v.gather(2, order[:, None, :].expand_as(v))
    return s, v


_TILE_ROWS = 4  # patches whose Grams are summed and solved together: ~1 MB at 90 volumes


def _slice_singular_values(
    sl: torch.Tensor, wx: int, wy: int, sx: int, sy: int, nx_p: int, ny_p: int
) -> torch.Tensor:
    """Singular values (nx_p * ny_p, nt), descending, of every (wx, wy) patch of one slice
    ``sl`` (nx, ny, nt), patches ``sx``, ``sy`` apart; CPU only.

    Each lane walks one column of patches: the Gram of every ``sx``-row strip once, then the
    sum over the strips a patch covers, solved while it is still in the core's own cache.
    Holding a slice's Grams at once is ~700 MB for a 210 x 210 slice of 90 volumes, and
    passing over them a dozen times took longer than the eigenvalues (2026-12-23)."""
    nt = sl.shape[-1]
    kx = wx // sx
    n_strips = nx_p + kx - 1
    out = torch.zeros((ny_p, nx_p, nt), dtype=torch.float32)

    def column(j: int) -> None:
        strips = sl[: n_strips * sx, j * sy : j * sy + wy].reshape(n_strips, sx * wy, nt)
        held = strips.new_empty((_TILE_ROWS + kx - 1, nt, nt))
        fresh = strips[: kx - 1]
        torch.matmul(fresh.mH, fresh, out=held[: kx - 1])
        for i0 in range(0, nx_p, _TILE_ROWS):
            n = min(_TILE_ROWS, nx_p - i0)
            fresh = strips[i0 + kx - 1 : i0 + kx - 1 + n]
            torch.matmul(fresh.mH, fresh, out=held[kx - 1 : kx - 1 + n])
            gram = held[:n].clone()
            for k in range(1, kx):
                gram += held[k : k + n]
            held[: kx - 1] = held[n : n + kx - 1].clone()
            some = torch.diagonal(gram, dim1=-2, dim2=-1).real.sum(-1) > 0
            if not bool(some.any()):
                continue
            ev = plinalg.eigvalsh(gram if bool(some.all()) else gram[some])
            out[j, i0 : i0 + n][some] = ev.flip(1).clamp(min=0).sqrt().float()

    plinalg.map_lanes(column, list(range(ny_p)))
    return out.transpose(0, 1).reshape(nx_p * ny_p, nt)


def _llr_denoise(
    data: torch.Tensor,
    kernel_size: tuple[int, int, int],
    patch_overlap: int,
    threshold_mode: str,
    threshold_value: float,
    verbose: bool,
    return_recon: bool = True,
    svd_batch_size: int = 512,
    decomp_method: str = "auto",
    device: torch.device | None = None,
    noise_sigma: float = 0.0,
    retain_dof: float | None = None,
    task_frames: torch.Tensor | None = None,
    task_k_design: int = 0,
    task_fdr_q: float = 0.05,
) -> tuple[torch.Tensor, _LLRStats]:
    """Patch-based local low-rank denoising with batched decomposition.

    Supports two decomposition backends:
    - **svd**: ``torch.linalg.svd`` (or ``svdvals``).
    - **eigh**: Gram-matrix eigendecomposition ``X^H X`` → ``eigh``.
      For tall-skinny patches (M >> N), the Gram matrix (N×N) is much
      smaller than the patch matrix (M×N), and cuSOLVER's batched syevd
      is faster than batched gesvd.  Reconstruction via subspace
      projection ``X @ V_k @ V_k^H`` avoids ever computing U.
    - **auto** (default): picks *eigh* when M/N ≥ 2, else *svd*.

    Parameters
    ----------
    device : torch.device, optional
        Compute device for decomposition and accumulators.  When different
        from ``data.device`` (e.g. data on CPU, device='cuda'), patches are
        extracted on the data device then transferred.  This lets large
        volumes live on CPU while computation stays on GPU.
        Default: ``data.device``.
    """
    if device is None:
        device = data.device
    data_dev = data.device  # where the raw data lives
    cross_device = device != data_dev

    nx, ny, nz, nt = data.shape
    wx = min(kernel_size[0], nx)
    wy = min(kernel_size[1], ny)
    wz = min(kernel_size[2], nz)
    n_patch_voxels = wx * wy * wz

    sx = max(1, wx // max(1, patch_overlap))
    sy = max(1, wy // max(1, patch_overlap))
    sz = max(1, wz // max(1, patch_overlap))

    xs = _build_patch_starts(nx, wx, sx)
    ys = _build_patch_starts(ny, wy, sy)
    zs = _build_patch_starts(nz, wz, sz)

    # Pre-compute all patch corner coordinates
    corners = []
    for x0 in xs:
        for y0 in ys:
            for z0 in zs:
                corners.append((x0, y0, z0))
    total = len(corners)

    recon_acc = (
        torch.zeros(nx, ny, nz, nt, dtype=data.dtype, device=device) if return_recon else None
    )
    # MP counts samples: voxels that are zero throughout (off the image) are not any
    empty = None
    if threshold_mode == "mp":
        empty = (data == 0).all(-1).to(device=device, dtype=torch.float32)
        empty = empty if bool(empty.any()) else None
    weight = torch.zeros((nx, ny, nz), dtype=torch.float32, device=device)
    noise_map = torch.zeros_like(weight)
    threshold_map = torch.zeros_like(weight)
    energy_removed = torch.zeros_like(weight)
    snr_weight = torch.zeros_like(weight)

    pbar = tqdm(total=total, desc="LLR patches", unit="patch") if verbose else None

    K = min(n_patch_voxels, nt)
    M, N = n_patch_voxels, nt
    rebuild_at_once = nordic_rebuild_patches(M, N, data.element_size())

    # -retain_dof: minimum components each patch must keep (remove at most K-floor).
    # int (>=1) = absolute; float in (0,1) = fraction of timepoints. Bounds the
    # per-voxel components-removed map so downstream stats keep >= floor DoF.
    dof_floor = 0
    if retain_dof is not None:
        dof_floor = int(round(retain_dof)) if retain_dof >= 1.0 else int(math.ceil(retain_dof * nt))
        dof_floor = max(1, min(dof_floor, K))
    idx_arange_K = torch.arange(K, device=device)
    n_dof_capped = 0

    # Per-patch design-overlap test. Held per PATCH, not per voxel: every voxel in a
    # patch is reconstructed through the same V, so their residual time courses are
    # rank-coupled by construction and a voxelwise test would count each patch M times.
    # Needs V to be a COMPLETE basis of the time axis, so the overlap with the
    # discarded directions can be read off the (few) kept ones as the complement --
    # summing over the hundreds of discarded columns directly costs an order of
    # magnitude more. NORDIC sizes its kernel so a patch holds ~11 voxels per
    # timepoint, so M >= N is the designed case; the fallback is to skip, not to
    # silently test something else.
    do_task = task_frames is not None and return_recon and M >= N
    n_frames = 0 if not do_task else int(task_frames.shape[1] // max(1, task_k_design))
    task_obs = torch.zeros(total, n_frames, dtype=torch.float32, device=device) if do_task else None
    task_dim = torch.zeros(total, dtype=torch.long, device=device) if do_task else None
    task_amp = torch.zeros(total, dtype=torch.float32, device=device) if do_task else None
    if task_frames is not None and not do_task and verbose:
        print(
            f"  Patch design-overlap test skipped: patch holds {M} voxels for {N} "
            "timepoints, so the patch basis does not span the time axis."
        )

    # Choose decomposition method
    if decomp_method == "auto":
        use_eigh = M >= 2 * N
    elif decomp_method == "eigh":
        use_eigh = True
    else:
        use_eigh = False

    # Partial eigensolve: only the pairs above the cut below which every weight is
    # zero (policy_linalg.eigh_above). Not for MP, whose cut is read off the whole
    # spectrum, nor -retain_dof, which can keep components under the threshold.
    use_subset = use_eigh and return_recon and dof_floor == 0 and threshold_mode != "mp"
    if threshold_mode == "optimal":
        subset_cut = (noise_sigma * (math.sqrt(M) + math.sqrt(N))) ** 2
    else:
        subset_cut = threshold_value**2
    # A little under, so a value on the edge is returned and the weights decide it.
    subset_cut *= 1.0 - 1e-4

    if verbose:
        method_name = "eigh (Gram)" if use_eigh else "svd"
        print(f"  Decomp method: {method_name}  (patch {M}×{N}, ratio {M / N:.1f})")

    # --- Fast path: 2-D tile-factored Gram + grid scatter for g-factor pass ---
    # When wz == 1, return_recon is False, use_eigh is True, and the patch grid is
    # an exact multiple of (sx, sy) tiles (e.g. 14x14x1 with overlap=7 -> sx=sy=2 on
    # even nx, ny), factor each patch's (N x N) Gram into disjoint (sx x sy) tile
    # Grams summed over (kx_tiles x ky_tiles) with strictly additive in-place passes
    # (zero subtraction -> no float32 cancellation, 49x fewer GEMM FLOPs, zero
    # 5M-element index_add_ scatter).
    kx_tiles = wx // sx if (wx % sx == 0) else 0
    ky_tiles = wy // sy if (wy % sy == 0) else 0
    regular_2d_tiles = (
        not return_recon
        and use_eigh
        and not do_task
        and wz == 1
        and kx_tiles >= 2
        and ky_tiles >= 2
        and len(xs) > 0
        and len(ys) > 0
        and xs == [i * sx for i in range(len(xs))]
        and ys == [j * sy for j in range(len(ys))]
        and zs == list(range(nz))
    )
    if regular_2d_tiles:
        nx_p, ny_p = len(xs), len(ys)
        n_bx = nx_p + kx_tiles - 1
        n_by = ny_p + ky_tiles - 1
        nx_used, ny_used = n_bx * sx, n_by * sy
        # One slice at a time on the CPU (_slice_singular_values), up to 4 on a GPU, where two
        # sets of tile Grams coexist beside whatever volumes the caller holds.
        z_chunk = 1
        if device.type != "cpu":
            slice_bytes = 2 * n_bx * n_by * nt * nt * data.element_size()
            z_chunk = max(1, min(4, get_available_memory(device) // slice_bytes))
        idx_range_K = torch.arange(K, device=device).unsqueeze(0)
        for z0 in range(0, nz, z_chunk):
            z1 = min(nz, z0 + z_chunk)
            dz_c = z1 - z0
            v_sl = data[:nx_used, :ny_used, z0:z1, :]
            if cross_device:
                v_sl = v_sl.to(device)
            B_sl = dz_c * nx_p * ny_p
            if device.type == "cpu":
                s0 = _slice_singular_values(v_sl[:, :, 0], wx, wy, sx, sy, nx_p, ny_p)
            else:
                vt = (
                    v_sl.reshape(n_bx, sx, n_by, sy, dz_c, nt)
                    .permute(4, 0, 2, 1, 3, 5)
                    .reshape(dz_c, n_bx, n_by, sx * sy, nt)
                )
                T = vt.mH @ vt  # (dz_c, n_bx, n_by, nt, nt)
                del vt, v_sl
                S = T[:, :, :ny_p].clone()
                for k_off in range(1, ky_tiles):
                    S.add_(T[:, :, k_off : k_off + ny_p])
                del T
                G = S[:, :nx_p].clone()
                for k_off in range(1, kx_tiles):
                    G.add_(S[:, k_off : k_off + nx_p])
                del S
                G_flat = G.reshape(B_sl, nt, nt)
                del G
                # Compute eigenvalues in svd_batch_size chunks, skipping zero-energy patches.
                s0_chunks = []
                for b0 in range(0, B_sl, svd_batch_size):
                    b1 = min(B_sl, b0 + svd_batch_size)
                    gb = G_flat[b0:b1]
                    tr = torch.diagonal(gb, dim1=-2, dim2=-1).real.sum(-1)
                    nz_mask = tr > 0
                    if bool(nz_mask.all()):
                        ev = plinalg.eigvalsh(gb)
                        s0_b = torch.sqrt(torch.clamp(ev.flip(1), min=0))
                    elif bool(nz_mask.any()):
                        s0_b = torch.zeros((b1 - b0, K), dtype=torch.float32, device=device)
                        ev = plinalg.eigvalsh(gb[nz_mask])
                        s0_b[nz_mask] = torch.sqrt(torch.clamp(ev.flip(1), min=0))
                    else:
                        s0_b = torch.zeros((b1 - b0, K), dtype=torch.float32, device=device)
                    s0_chunks.append(s0_b)
                del G_flat
                s0 = torch.cat(s0_chunks, dim=0)
                del s0_chunks

            if threshold_mode == "optimal":
                weights = _optimal_shrinkage_weights(s0, noise_sigma, M, N)
                idx_removed_vec = (weights == 0).sum(dim=1).float()
                local_noise_vec = torch.full(
                    (B_sl,), noise_sigma**2, device=device, dtype=torch.float32
                )
            elif threshold_mode == "mp":
                n_zero = None
                if empty is not None:
                    e_sl = empty[:nx_used, :ny_used, z0:z1]
                    n_zero = e_sl.unfold(0, wx, sx).unfold(1, wy, sy).sum((-1, -2))
                    n_zero = n_zero.permute(2, 0, 1).reshape(-1)
                cuts, mp_noise = _mp_hard_index_batch(s0, m=n_patch_voxels, n=nt, n_zero=n_zero)
                weights = (idx_range_K < cuts.unsqueeze(1)).float()
                idx_removed_vec = (K - cuts).float()
                local_noise_vec = mp_noise
            else:
                weights = (s0 >= threshold_value).float()
                idx_removed_vec = (weights == 0).sum(dim=1).float()
                local_noise_vec = torch.full(
                    (B_sl,), threshold_value**2 / max(1, nt), device=device, dtype=torch.float32
                )
            n_kept = (weights > 0).sum(dim=1)
            if dof_floor > 0:
                below = n_kept < dof_floor
                n_dof_capped += int(below.sum().item())
                if bool(below.any()):
                    force = (idx_arange_K[None, :] < dof_floor) & below[:, None]
                    weights = torch.maximum(weights, force.to(weights.dtype))
                    n_kept = (weights > 0).sum(dim=1)
                    idx_removed_vec = (K - n_kept).float()
            s0_removed = s0 * (1.0 - weights)
            e_rem_vec = torch.sqrt((s0_removed**2).sum(dim=1))
            boundary_idx = torch.clamp(n_kept - 1, min=0).unsqueeze(1)
            s0_boundary = torch.clamp(s0.gather(1, boundary_idx).squeeze(1), min=1e-8)
            snr_w_vec = s0[:, 0] / s0_boundary
            del s0, s0_removed, weights

            # Grid-structured transpose scatter: (dz_c, nx_p, ny_p, 5) -> (nx_used, ny_used, dz_c)
            vals5 = torch.stack(
                (
                    torch.ones(B_sl, dtype=torch.float32, device=device),
                    idx_removed_vec.float(),
                    local_noise_vec,
                    e_rem_vec,
                    snr_w_vec,
                ),
                dim=-1,
            ).reshape(dz_c, nx_p, ny_p, 5)
            tile_y = torch.zeros((dz_c, nx_p, n_by, 5), dtype=torch.float32, device=device)
            for k_off in range(ky_tiles):
                tile_y[:, :, k_off : k_off + ny_p, :].add_(vals5)
            tile_xy = torch.zeros((dz_c, n_bx, n_by, 5), dtype=torch.float32, device=device)
            for k_off in range(kx_tiles):
                tile_xy[:, k_off : k_off + nx_p, :, :].add_(tile_y)
            del vals5, tile_y
            vox5 = (
                tile_xy.repeat_interleave(sx, dim=1)
                .repeat_interleave(sy, dim=2)
                .permute(1, 2, 0, 3)
            )
            weight[:nx_used, :ny_used, z0:z1] = vox5[..., 0]
            threshold_map[:nx_used, :ny_used, z0:z1] = vox5[..., 1]
            noise_map[:nx_used, :ny_used, z0:z1] = vox5[..., 2]
            energy_removed[:nx_used, :ny_used, z0:z1] = vox5[..., 3]
            snr_weight[:nx_used, :ny_used, z0:z1] = vox5[..., 4]
            del tile_xy, vox5
            if pbar is not None:
                pbar.update(B_sl)
        if pbar is not None:
            pbar.close()
        inv_w = torch.where(
            weight > 0, 1.0 / torch.clamp(weight, min=1.0), torch.zeros_like(weight)
        )
        noise_map *= inv_w
        threshold_map *= inv_w
        energy_removed *= inv_w
        snr_weight *= inv_w
        return (
            torch.empty(0, device=device),
            _LLRStats(
                weight=weight,
                noise_map=noise_map,
                threshold_map=threshold_map,
                energy_removed=energy_removed,
                snr_weight=snr_weight,
                n_dof_capped=n_dof_capped,
                dof_floor=dof_floor,
            ),
        )

    # --- Vectorized patch I/O setup ---
    # 3D voxel offsets within a patch (M,) — for extraction via advanced indexing
    # This avoids data.contiguous() which would copy the entire volume.
    _ox = torch.arange(wx)
    _oy = torch.arange(wy)
    _oz = torch.arange(wz)
    gx, gy, gz = torch.meshgrid(_ox, _oy, _oz, indexing="ij")
    dx = gx.ravel()  # (M,)
    dy = gy.ravel()
    dz = gz.ravel()

    # 1D flat offsets (for scatter into contiguous accumulators)
    local_offsets_flat = dx * (ny * nz) + dy * nz + dz  # (M,) CPU

    # Decompose corners into per-axis arrays (total,) — CPU
    corner_xs = torch.tensor([c[0] for c in corners], dtype=torch.long)
    corner_ys = torch.tensor([c[1] for c in corners], dtype=torch.long)
    corner_zs = torch.tensor([c[2] for c in corners], dtype=torch.long)
    corners_flat = corner_xs * (ny * nz) + corner_ys * nz + corner_zs

    # Flatten accumulators for scatter (all allocated contiguous, so reshape = view)
    if return_recon:
        assert recon_acc is not None
        recon_flat = recon_acc.reshape(-1, nt)
    weight_flat = weight.reshape(-1)
    noise_flat = noise_map.reshape(-1)
    threshold_flat = threshold_map.reshape(-1)
    energy_flat = energy_removed.reshape(-1)
    snr_flat = snr_weight.reshape(-1)
    ones_BM = torch.ones(svd_batch_size * M, device=device)

    def _extract(batch_start: int, B: int) -> torch.Tensor:
        """Patches (B, M, nt) on `device`, by 3-D advanced indexing (no contiguous copy)."""
        bx = corner_xs[batch_start : batch_start + B]  # (B,) CPU
        by = corner_ys[batch_start : batch_start + B]
        bz = corner_zs[batch_start : batch_start + B]
        # Build (B, M) index arrays per axis — on data's device for extraction
        xi = (bx[:, None] + dx[None, :]).to(data_dev)  # (B, M)
        yi = (by[:, None] + dy[None, :]).to(data_dev)
        zi = (bz[:, None] + dz[None, :]).to(data_dev)
        mats = data[xi, yi, zi, :]  # (B, M, nt) — on data_dev
        return mats.to(device) if cross_device else mats

    def _extract_indices(idx_global: torch.Tensor) -> torch.Tensor:
        """Extract a subset of patches (B_sub, M, nt) on `device` by global patch indices (CPU)."""
        bx = corner_xs[idx_global]
        by = corner_ys[idx_global]
        bz = corner_zs[idx_global]
        xi = (bx[:, None] + dx[None, :]).to(data_dev)
        yi = (by[:, None] + dy[None, :]).to(data_dev)
        zi = (bz[:, None] + dz[None, :]).to(data_dev)
        mats = data[xi, yi, zi, :]
        return mats.to(device) if cross_device else mats

    def _start(batch_start: int, B: int):
        """Extract and decompose one batch. Returns ``(queued, [payload])``: a finished
        batch, or a queued partial eigensolve for :func:`_finish`. The payload sits in
        a one-item list so the generator below can hand it on without its frame
        keeping the patches alive."""
        mats = _extract(batch_start, B)
        if do_task:
            # Captured before the decomposition consumes `mats`: air patches would
            # otherwise dominate the FDR denominator with perfect null behaviour.
            task_amp[batch_start : batch_start + B] = mats.abs().mean(dim=(1, 2))

        # Flat indices for scatter (accumulators are contiguous, on `device`)
        b_corners_flat = corners_flat[batch_start : batch_start + B]
        flat_b = (b_corners_flat[:, None] + local_offsets_flat[None, :]).reshape(-1).to(device)

        V = u = s = vh = None
        if use_eigh:
            # Gram-matrix eigendecomposition: eigh(X^H X) gives
            # eigenvalues = σ² (ascending) and eigenvectors = right
            # singular vectors V.  Cheaper than full SVD when M >> N
            # because the Gram is only (N×N) vs the (M×N) patch matrix.
            q1, y1, has1 = _take_out_lead(mats)
            G = mats.mH @ mats  # (B, N, N) — cuBLAS batched matmul
            if use_subset and plinalg.eigh_above_native(G):
                # Only the pairs that can be kept: every weight is zero at or under
                # `subset_cut`, so nothing else reaches the reconstruction. The few
                # diagnostics that read discarded values use trace(G) instead --
                # float64 on the host: Metal has none, and the discarded energy is
                # the trace minus the kept eigenvalues, a difference of large numbers.
                g_trace = (
                    torch.diagonal(G, dim1=-2, dim2=-1).real.to("cpu").to(torch.float64).sum(-1)
                )
                lead_energy = (y1.abs() ** 2).sum((1, 2)).to("cpu").to(torch.float64)
                g_trace += lead_energy
                # Exact Frobenius + Gershgorin upper bound: any patch with trace(G) < subset_cut
                # or max_i sum_j |G_ij| < subset_cut has every eigenvalue strictly below
                # subset_cut, so 0 components are kept and LAPACK can skip it completely.
                active_cpu = g_trace >= subset_cut
                if bool(active_cpu.any()):
                    act_idx_dev = torch.nonzero(active_cpu, as_tuple=False).squeeze(-1).to(G.device)
                    gersh = G[act_idx_dev].abs().sum(-1).amax(-1).to("cpu")
                    keep_sub = gersh + lead_energy[active_cpu] >= subset_cut
                    if not bool(keep_sub.all()):
                        active_cpu[torch.nonzero(active_cpu, as_tuple=False).squeeze(-1)] = keep_sub
                n_act = int(active_cpu.sum().item())
                if n_act == 0:
                    del G, mats
                    empty_s0 = torch.zeros((B, 1), dtype=torch.float32, device=device)
                    empty_V = torch.zeros((B, N, 1), dtype=data.dtype, device=device)
                    empty_nr = torch.zeros((B,), dtype=torch.long)
                    out = (
                        batch_start,
                        B,
                        flat_b,
                        None,
                        empty_s0,
                        empty_V,
                        None,
                        None,
                        None,
                        True,
                        g_trace,
                        empty_nr,
                    )
                    return False, [out]
                if n_act == B:
                    job = plinalg.EighAbove(G, subset_cut)
                    active_idx_cpu = None
                else:
                    active_idx_cpu = torch.nonzero(active_cpu, as_tuple=False).squeeze(-1)
                    job = plinalg.EighAbove(G[active_idx_cpu.to(G.device)], subset_cut)
                del G, mats
                lead = (q1, y1, has1)
                if active_idx_cpu is not None:
                    act = active_idx_cpu.to(q1.device)
                    lead = (q1[act], y1[act], has1[act])
                return True, [(batch_start, B, flat_b, g_trace, job, active_idx_cpu, lead)]
            scale = _to_unit_trace(G)
            if return_recon:
                eigvals, V = plinalg.eigh(G)  # ascending
                del G
                # Keep mats alive for projection-based reconstruction, whole again
                mats.baddbmm_(y1, q1.mH)
            else:
                eigvals = plinalg.eigvalsh(G)  # ascending, no eigvecs
                del G
                mats = None
            # Flip to descending order (SVD convention)
            s0 = torch.sqrt(torch.clamp(eigvals.flip(1) * scale, min=0))  # (B, K)
            del eigvals
            if V is not None:
                V = V.flip(2)  # columns now match descending eigenvalue order
            # The removed one left a zero eigenvalue behind: drop that last column
            s0, V = _put_lead_first(s0, V, q1, y1, has1)
            s0 = s0[:, :-1]
            V = V[:, :, :-1] if V is not None else None
        elif return_recon:
            # Full SVD needed for reconstruction
            u, s, vh = plinalg.svd(mats, full_matrices=False)
            mats = None
            s0 = s.abs()  # (B, K)
        else:
            # G-factor pass: only need singular values → ~2× faster
            s0 = plinalg.svdvals(mats).abs()  # (B, K)
            mats = None
        out = (batch_start, B, flat_b, mats, s0, V, u, s, vh, False, None, None)
        del mats, s0, V, u, s, vh
        return False, [out]

    def _finish(item):
        """A queued batch's result, extracting patches only when reconstruction needs them."""
        batch_start, B, flat_b, g_trace, job, active_idx_cpu, lead = item
        eigvals_kept, V_act, n_ret_act = job.result()
        s0_act = torch.sqrt(torch.clamp(eigvals_kept, min=0))  # (B_act, kmax) descending
        del eigvals_kept
        s0_act, V_act = _put_lead_first(s0_act, V_act, *lead)
        assert V_act is not None
        n_ret_act = n_ret_act + lead[2].to(n_ret_act)
        if s0_act.shape[1] > K:
            s0_act, V_act = s0_act[:, :K], V_act[:, :, :K]
        if active_idx_cpu is None:
            s0 = s0_act
            V = V_act
            n_returned = n_ret_act
            mats = _extract(batch_start, B) if int(n_returned.max().item()) > 0 else None
        else:
            kmax = s0_act.shape[1]
            s0 = torch.zeros((B, kmax), dtype=s0_act.dtype, device=s0_act.device)
            V = torch.zeros((B, N, kmax), dtype=V_act.dtype, device=V_act.device)
            n_returned = torch.zeros((B,), dtype=n_ret_act.dtype, device=n_ret_act.device)
            act_dev = active_idx_cpu.to(s0.device)
            s0[act_dev] = s0_act
            V[act_dev] = V_act
            n_returned[active_idx_cpu.to(n_returned.device)] = n_ret_act
            del s0_act, V_act, n_ret_act
            mats = None
        return (batch_start, B, flat_b, mats, s0, V, None, None, None, True, g_trace, n_returned)

    # Partial eigensolves run on the CPU lanes while this thread goes on to the next
    # batch's Grams on Metal, and a batch is finished only once enough later work is
    # queued to keep every lane busy. Batches still finish in order, so the scatter
    # below sums them in the same order as an unpipelined run.
    lanes = max(1, torch.get_num_threads())

    def _decomposed():
        pending: deque = deque()
        queued = 0
        for batch_start in range(0, total, svd_batch_size):
            B = min(svd_batch_size, total - batch_start)
            is_queued, box = _start(batch_start, B)
            if not is_queued:
                while pending:
                    yield _finish(pending.popleft())
                yield box.pop()
                continue
            pending.append(box.pop())
            queued += B
            while pending and queued - pending[0][1] >= lanes:
                queued -= pending[0][1]
                yield _finish(pending.popleft())
        while pending:
            yield _finish(pending.popleft())

    for (
        batch_start,
        B,
        flat_b,
        mats,
        s0,
        V,
        u,
        s,
        vh,
        subset_batch,
        g_trace,
        n_returned,
    ) in _decomposed():
        # ---- Threshold / weight computation (fully vectorized) ----
        # All modes produce float `weights` (B, K) in [0, 1]:
        #   binary (mp/nordic): 0 or 1
        #   optimal shrinkage:  continuous Gavish-Donoho weights
        if threshold_mode == "optimal":
            weights = _optimal_shrinkage_weights(s0, noise_sigma, M, N)
            idx_removed_vec = (weights == 0).sum(dim=1).float()
            local_noise_vec = torch.full((B,), noise_sigma**2, device=device, dtype=torch.float32)
        elif threshold_mode == "mp":
            n_zero = None
            if empty is not None:
                n_zero = empty.reshape(-1)[flat_b].reshape(B, -1).sum(1)
            cuts, mp_noise = _mp_hard_index_batch(s0, m=n_patch_voxels, n=nt, n_zero=n_zero)
            idx_range = torch.arange(K, device=s0.device).unsqueeze(0)  # (1, K)
            weights = (idx_range < cuts.unsqueeze(1)).float()  # (B, K)
            idx_removed_vec = (K - cuts).float()  # (B,)
            # MATLAB: NOISE += sigmasq_2(t) — the MP-estimated noise variance
            local_noise_vec = mp_noise
        else:
            # NORDIC hard threshold
            weights = (s0 >= threshold_value).float()  # (B, K)
            idx_removed_vec = (weights == 0).sum(dim=1).float()  # (B,)
            local_noise_vec = torch.full(
                (B,), threshold_value**2 / max(1, nt), device=device, dtype=torch.float32
            )

        n_kept = (weights > 0).sum(dim=1)  # (B,) — number of non-zero weight components
        if subset_batch:
            # s0 holds only the returned pairs, so count the rest from K.
            idx_removed_vec = (K - n_kept).float()

        # -retain_dof: force-keep the top `dof_floor` components on any patch that
        # would keep fewer (the kept set is a descending prefix, so extending it
        # stays a prefix — compatible with the truncated reconstruction below).
        if dof_floor > 0:
            below = n_kept < dof_floor  # (B,)
            n_dof_capped += int(below.sum().item())
            if bool(below.any()):
                force = (idx_arange_K[None, :] < dof_floor) & below[:, None]  # (B, K)
                weights = torch.maximum(weights, force.to(weights.dtype))
                n_kept = (weights > 0).sum(dim=1)
                idx_removed_vec = (K - n_kept).float()  # keep the numcomps map in sync

        if do_task:
            # ||V_d^H F||_F^2 for the design and every null frame F: how much of each
            # lies in the directions this patch threw away. Read as the complement of
            # the KEPT prefix -- the frames are orthonormal, so each block contributes
            # exactly k_design across a complete basis, and the kept prefix is a few
            # dozen columns against hundreds discarded.
            kk = max(1, int(n_kept.max().item()))
            v_kept = V[:, :, :kk] if use_eigh else vh[:, :kk, :].mH
            q_dev = task_frames.to(device=device, dtype=v_kept.dtype)
            proj = v_kept.mH @ q_dev  # (B, kk, k_design * n_frames)
            c_kept = (
                proj.abs().pow(2).reshape(B, kk, n_frames, task_k_design).sum(-1)
            )  # (B, kk, n_frames)
            del proj
            # weights, not a hard mask, so continuous shrinkage degrades gracefully;
            # for the binary NORDIC/MP threshold this is exactly the kept projector.
            kept_overlap = (weights[:, :kk, None] * c_kept).sum(1)  # (B, n_frames)
            task_obs[batch_start : batch_start + B] = task_k_design - kept_overlap
            task_dim[batch_start : batch_start + B] = (K - n_kept).long()
            del c_kept, kept_overlap, q_dev, v_kept

        if return_recon:
            max_k_all = int(n_kept.max().item())

            if use_eigh:
                # Bucket active (n_kept > 0) patches by rank so one high-rank patch does not
                # force hundreds of low-rank patches through wide matmuls, and skip zero-rank
                # patches completely. For k > N // 2, mats @ (V_k * w @ V_k^H) uses fewer
                # FLOPs than (mats @ V_k * w) @ V_k^H.
                if max_k_all > 0:
                    flat_b_2d = flat_b.reshape(B, M)
                    n_kept_cpu = n_kept.to("cpu")
                    # Bucket boundaries: (1..16), (17..48), (49..N//2), (N//2+1..N)
                    half_n = max(48, N // 2)
                    bounds = ((1, 16), (17, 48), (49, half_n), (half_n + 1, N))
                    for lo_k, hi_k in bounds:
                        if lo_k > max_k_all:
                            break
                        bmask_cpu = (n_kept_cpu >= lo_k) & (n_kept_cpu <= hi_k)
                        if not bool(bmask_cpu.any()):
                            continue
                        in_bucket = torch.nonzero(bmask_cpu, as_tuple=False).squeeze(-1)
                        # A few patches at a time: whole-batch copies were the memory peak
                        for b_idx_cpu in in_bucket.split(rebuild_at_once):
                            b_idx_dev = b_idx_cpu.to(device)
                            bk = int(n_kept_cpu[b_idx_cpu].max().item())
                            if mats is not None:
                                m_sub = mats[b_idx_dev]
                            else:
                                m_sub = _extract_indices(b_idx_cpu + batch_start)
                            V_k = V[b_idx_dev, :, :bk]
                            w_k = weights[b_idx_dev, :bk].unsqueeze(1)
                            if bk > N // 2:
                                proj = (V_k * w_k) @ V_k.mH
                                rec_sub = m_sub @ proj
                                del proj
                            else:
                                coeff = (m_sub @ V_k) * w_k
                                rec_sub = coeff @ V_k.mH
                                del coeff
                            del m_sub, V_k, w_k
                            recon_flat.index_add_(
                                0, flat_b_2d[b_idx_dev].reshape(-1), rec_sub.reshape(-1, nt)
                            )
                            del rec_sub
                del V, mats
            else:
                max_k = max(1, max_k_all)
                # SVD truncated reconstruction with prefix safety check.
                # Singular values from svd are guaranteed descending, so the
                # keep mask is always a contiguous prefix (0..k-1).  Verify
                # at runtime and fall back to full matmul if violated.
                prefix_sums = (weights[:, :max_k] > 0).sum(dim=1)
                is_prefix = (prefix_sums == n_kept).all()

                if is_prefix:
                    s_trunc = s[:, :max_k] * weights[:, :max_k]  # (B, max_k)
                    recon_batch = (u[:, :, :max_k] * s_trunc.unsqueeze(1)) @ vh[:, :max_k, :]
                    del u, s, s_trunc, vh
                else:
                    # Non-prefix (should never happen). Full reconstruction.
                    s_masked = s * weights  # (B, K)
                    recon_batch = (u * s_masked.unsqueeze(1)) @ vh
                    del u, s, s_masked, vh
                recon_flat.index_add_(0, flat_b, recon_batch.reshape(-1, nt))
                del recon_batch

        # ---- Vectorized diagnostics (no per-patch .item() syncs) ----
        # Energy removed: Frobenius norm of removed signal per patch.
        # For binary weights: sqrt(sum(s_discarded²))
        # For continuous shrinkage: sqrt(sum((s*(1-w))²))
        s0_removed = s0 * (1.0 - weights)  # amount removed per component
        e_rem_vec = torch.sqrt((s0_removed**2).sum(dim=1))  # (B,)

        # SNR weight: s0[:,0] / s0 at boundary of kept region
        boundary_idx = torch.clamp(n_kept - 1, min=0).unsqueeze(1)  # (B, 1)
        s0_boundary = s0.gather(1, boundary_idx).squeeze(1)  # (B,)
        s0_boundary = torch.clamp(s0_boundary, min=1e-8)
        snr_w_vec = s0[:, 0] / s0_boundary  # (B,)
        if subset_batch:
            # Everything not returned was removed whole: its energy is what the
            # trace holds beyond the returned eigenvalues.
            returned = (s0.cpu().double() ** 2).sum(dim=1)
            rest = torch.clamp(g_trace - returned, min=0.0)
            e_rem_vec = torch.sqrt(e_rem_vec.cpu().double() ** 2 + rest).float().to(device)
            # A patch with nothing returned divides its top value by itself.
            empty = (n_returned == 0).to(device)
            snr_w_vec = torch.where(empty, (g_trace > 0).float().to(device), snr_w_vec)
            del g_trace, n_returned

        del s0, s0_removed, weights

        # ---- Scatter diagnostic results back (vectorized index_add_) ----
        weight_flat.index_add_(0, flat_b, ones_BM[: B * M])

        # Per-patch scalar diagnostics → expand to per-voxel → scatter
        for vals, target in zip(
            [idx_removed_vec.float(), local_noise_vec, e_rem_vec, snr_w_vec],
            [threshold_flat, noise_flat, energy_flat, snr_flat],
            strict=False,
        ):
            target.index_add_(0, flat_b, vals.repeat_interleave(M))
        del idx_removed_vec, local_noise_vec, e_rem_vec, snr_w_vec, flat_b

        if pbar is not None:
            pbar.update(B)

    if pbar is not None:
        pbar.close()

    task_overlap_map = None
    task_fdr_map = None
    task_summary = None
    if do_task:
        assert task_obs is not None and task_dim is not None and task_amp is not None
        from fastfuncstuff.stats.fdr import fdr_qvalues

        zscores = _overlap_zscores(task_obs)
        excess = task_obs[:, 0] - task_obs[:, 1:].mean(dim=1)
        # FDR over the patches that hold tissue. Air patches behave perfectly under the
        # null and would only inflate the denominator -- BH is a ratio, so padding it
        # with thousands of guaranteed non-discoveries buries the real findings.
        in_brain = task_amp > 0.1 * float(task_amp.max())
        qvals = torch.ones_like(zscores)
        if bool(in_brain.any()):
            # ONE-sided, on the upper tail. A negative z is the design sitting in what
            # the patch KEPT more than a random direction would -- the reassuring
            # outcome, and a two-sided test reports it as a finding: on a run where
            # NORDIC correctly preserved the response the median z is -17 and two-sided
            # FDR flags 75% of patches.
            z_cpu = zscores.detach().cpu().double()
            mask_cpu = in_brain.detach().cpu()
            p_upper = torch.special.ndtr(-z_cpu).clamp(min=1e-300)
            q_cpu = fdr_qvalues(z_cpu, pvalues=p_upper, mask=mask_cpu)
            q_cpu = torch.where(torch.isfinite(q_cpu), q_cpu, torch.ones_like(q_cpu))
            qvals = q_cpu.to(qvals.device)
        n_sig = int(((qvals <= task_fdr_q) & in_brain).sum())
        task_summary = {
            "n_patches": int(total),
            "n_patches_in_brain": int(in_brain.sum()),
            "n_patches_significant": n_sig,
            "fdr_q": float(task_fdr_q),
            "n_design_columns": int(task_k_design),
            "n_null_frames": int(n_frames - 1),
            "mean_removed_dim": float(task_dim.float().mean()),
            "n_components": int(K),
            "excess_overlap_median_in_brain": (
                float(excess[in_brain].median()) if bool(in_brain.any()) else 0.0
            ),
            "z_median_in_brain": (
                float(zscores[in_brain].median()) if bool(in_brain.any()) else 0.0
            ),
        }
        # Painted patch-averaged, like every other per-patch map here: a voxel's value
        # is the mean over the patches covering it.
        task_overlap_map = torch.zeros_like(weight)
        task_fdr_map = torch.zeros_like(weight)
        ov_flat = task_overlap_map.reshape(-1)
        fdr_flat = task_fdr_map.reshape(-1)
        one_minus_q = (1.0 - qvals).to(torch.float32)
        for batch_start in range(0, total, svd_batch_size):
            B = min(svd_batch_size, total - batch_start)
            b_corners = corners_flat[batch_start : batch_start + B]
            flat_b = (b_corners[:, None] + local_offsets_flat[None, :]).reshape(-1).to(device)
            sl = slice(batch_start, batch_start + B)
            ov_flat.index_add_(0, flat_b, excess[sl].repeat_interleave(M))
            fdr_flat.index_add_(0, flat_b, one_minus_q[sl].repeat_interleave(M))
            del flat_b
        del zscores, qvals, one_minus_q

    w = torch.clamp(weight, min=1.0)
    if return_recon:
        # Reclaim the batch loop's cached blocks before the weight-normalisation,
        # then divide in place. recon_acc is a private accumulator (never aliases
        # the input), so mutating it is safe and avoids a second full 4-D volume
        # — the difference between fitting and OOM on a memory-tight GPU.
        if device.type == "cuda":
            torch.cuda.empty_cache()
        recon_acc /= w[..., None]
        recon_out = recon_acc
    else:
        recon_out = torch.empty((0,), dtype=data.dtype, device=device)

    if dof_floor > 0 and verbose:
        print(
            f"  retain_dof: kept >= {dof_floor} of {nt} comps; floor was binding on "
            f"{n_dof_capped}/{total} patches"
        )

    stats = _LLRStats(
        weight=w,
        noise_map=noise_map / w,
        threshold_map=threshold_map / w,
        energy_removed=energy_removed / w,
        snr_weight=snr_weight / w,
        n_dof_capped=n_dof_capped,
        dof_floor=dof_floor,
        task_overlap_map=None if task_overlap_map is None else task_overlap_map / w,
        task_fdr_map=None if task_fdr_map is None else task_fdr_map / w,
        task_summary=task_summary,
    )
    return recon_out, stats


# ---------------------------------------------------------------------------
# Multi-echo cross-echo signal rescue
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4096)
def _rescue_null_threshold(
    n_time: int,
    k_cand: int,
    d_target: int,
    n_other: int,
    alpha: float,
    n_trials: int = 4000,
) -> float:
    """Per-patch family-wise rescue threshold under H0 (all thermal noise).

    Returns the ``(1 - alpha)`` quantile of the *max* projection norm

        max over candidate i, other echo e'   || P_{S_{e'}} v_i ||

    where each candidate ``v_i`` is a Haar-random complex unit temporal vector
    in ``C^n_time`` (the SVD right vectors of a pure-noise patch are Haar) and
    each target ``S_{e'}`` is a Haar-random ``d_target``-dim complex subspace
    (independent across the ``n_other`` other echoes). Controls the probability
    of *any* false rescue in a patch at ``alpha``.

    Content-independent — depends only on the dimensions — so it is cached and
    reused across every patch of the run. Computed on CPU (one-off, tiny) and
    seeded for reproducibility. The quantile reduction is in float64.
    """
    if k_cand <= 0 or d_target <= 0 or n_other <= 0:
        return 1.0  # nothing to compare → never rescue
    k = min(k_cand, n_time)
    d = min(d_target, n_time)
    gen = torch.Generator(device="cpu").manual_seed(0)
    stats = []
    done = 0
    chunk = 512
    while done < n_trials:
        b = min(chunk, n_trials - done)
        # Haar-orthonormal candidate columns: QR of complex Gaussian.
        cg = torch.randn(b, n_time, k, dtype=torch.complex64, generator=gen)
        cq, _ = plinalg.qr(cg)  # (b, n_time, k)
        best = torch.zeros(b, k)
        for _ in range(n_other):
            qg = torch.randn(b, n_time, d, dtype=torch.complex64, generator=gen)
            qq, _ = plinalg.qr(qg)  # (b, n_time, d)
            proj = qq.mH @ cq  # (b, d, k)
            pn = (proj.abs() ** 2).sum(dim=1).sqrt()  # (b, k) per-candidate proj norm
            best = torch.maximum(best, pn)
        stats.append(best.amax(dim=1))  # (b,) max over candidates
        done += b
    stat = torch.cat(stats).double()
    return float(torch.quantile(stat, 1.0 - alpha).item())


def _magnitude_phase_to_host(
    denoised: torch.Tensor,
    want_phase: bool,
    chunk_z: int = 8,
) -> tuple[np.ndarray, np.ndarray | None]:
    """``|denoised|`` (and its angle) as float32 host arrays, zeroing non-finite voxels.

    Chunked over z: the whole-volume ``isfinite`` mask and ``abs``/``angle`` results
    each needed a full 4-D allocation next to ``denoised``, and on a shared card the
    first of them was the OOM after the LLR pass had already finished.
    """
    nz = denoised.shape[2]
    magn = np.empty(tuple(denoised.shape), dtype=np.float32)
    phase = np.empty(tuple(denoised.shape), dtype=np.float32) if want_phase else None
    for z0 in range(0, nz, chunk_z):
        z1 = min(nz, z0 + chunk_z)
        blk = denoised[:, :, z0:z1]
        blk[~torch.isfinite(blk)] = 0
        magn[:, :, z0:z1] = torch.abs(blk).cpu().numpy()
        if phase is not None:
            phase[:, :, z0:z1] = torch.angle(blk).cpu().numpy()
        del blk
    return magn, phase


def _magnitude_loss(
    denoised: torch.Tensor,
    residual: torch.Tensor,
    magn_denoised: np.ndarray,
    chunk_z: int = 8,
) -> np.ndarray:
    """What the denoising took out of the MAGNITUDE series: ``|input| - |denoised|``.

    Not ``|residual|``. Every GLM downstream of NORDIC runs on the magnitude, so the
    quantity that decides whether a task effect survived is the magnitude difference,
    and it keeps its sign — a frame where the removed component pushed the voxel down
    reads negative. The modulus of the removed complex field is half-rectified and
    sits on the Rician mean of the thermal noise it mostly consists of, which turns a
    task-locked oscillation into a hump at twice the frequency and no sign at all.

    Chunked over z, and the residual is staged per slab: the memory guard may have
    left it on the CPU while ``denoised`` is on the GPU, and a whole extra 4-D complex
    volume is exactly what that guard was avoiding.
    """
    nz = denoised.shape[2]
    out = np.empty(tuple(denoised.shape), dtype=np.float32)
    for z0 in range(0, nz, chunk_z):
        z1 = min(nz, z0 + chunk_z)
        blk = denoised[:, :, z0:z1] + residual[:, :, z0:z1].to(denoised.device)
        out[:, :, z0:z1] = torch.abs(blk).cpu().numpy().astype(np.float32)
        del blk
    out -= magn_denoised
    return out


def _residual_xcorr_qc(
    residuals: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Voxel-wise cross-echo residual correlation QC for the multi-echo path.

    The residual of each echo is the reconstruction of the *removed* components.
    Thermal noise is independent across echoes, so under correct denoising the
    residuals are uncorrelated voxel-by-voxel. A voxel where two echoes' removed
    signals **correlate** is a voxel where shared (non-thermal) signal was taken
    out — over-removal. Because a removed component's spatial loading can be sharp
    (a vein, an edge), this shows up as focal single-voxel peaks, not whole
    patches, which is why the per-voxel view matters.

    Correlation is on the **magnitude** of each residual time course, not the
    complex residual. The shared signal NORDIC over-removes lives in the
    magnitude ("same time course, different per-echo weight"); the complex
    Hermitian correlation also fires on shared *phase* (B0/off-resonance evolves
    coherently across echoes and survives dd-phase), which inflates the
    correlation brain-wide even for independent thermal magnitude noise. Magnitude
    targets the over-removal we care about and drops the phase confound.

    Computed in the g-factor-normalized algorithm space (cleanest null).
    Returns ``(max_r, tstat, dof)``:

    - ``max_r`` (nx, ny, nz): max over echo pairs of ``|Pearson r|`` of the
      magnitude residuals — for eyeballing peaks.
    - ``tstat`` (nx, ny, nz): ``r`` mapped to a Student-t, ``t = r·√(dof/(1-r²))``
      with ``dof = T - 2``, so it can be tagged ``fitt`` and FDR-thresholded.
    - ``dof``: ``T - 2``.

    Voxels with ~zero residual energy in any echo (outside the brain / fully
    kept) get r = 0.
    """
    E = len(residuals)
    nx, ny, nz, nt = residuals[0].shape
    dev = residuals[0].device
    # (E, V, T) magnitude residuals, demeaned over time and unit-normalized.
    flat = []
    for r in residuals:
        a = r.reshape(-1, nt).abs()  # magnitude → real
        a = a - a.mean(dim=1, keepdim=True)
        norm = a.pow(2).sum(dim=1, keepdim=True).sqrt()
        a = a / norm.clamp(min=1e-12)
        flat.append((a, norm.squeeze(1)))
    max_r = torch.zeros(nx * ny * nz, device=dev)
    for e in range(E):
        ae, ne = flat[e]
        for ep in range(e + 1, E):
            aep, nep = flat[ep]
            # |Pearson r| of the magnitude residuals (scale-invariant).
            r = (ae * aep).sum(dim=1).abs()
            valid = (ne > 1e-12) & (nep > 1e-12)
            r = torch.where(valid, r, torch.zeros_like(r))
            max_r = torch.maximum(max_r, r)
    max_r = max_r.clamp(0.0, 0.999999).reshape(nx, ny, nz)
    dof = max(1, nt - 2)
    tstat = max_r * torch.sqrt(dof / (1.0 - max_r.pow(2)).clamp(min=1e-12))
    return max_r, tstat, dof


def _save_residual_qc(
    max_r: torch.Tensor,
    tstat: torch.Tensor,
    dof: int,
    output_prefix: str,
    reference_img: str,
    cfg: NordicConfig,
    brain_mask: torch.Tensor | None = None,
) -> dict:
    """Write the cross-echo residual QC as one 4-sub-brick file and return a summary.

    Single dataset-level 4D map ``_resid_xcorr`` with sub-bricks:
      0 ``xcorr_pearson_r``  max-over-pairs Pearson r (eyeball the focal peaks),
      1 ``xcorr_tstat``      r→t (tagged ``Ttest(dof)`` so AFNI thresholds it),
      2 ``xcorr_1minus_q``   ``1 - q`` (BH-FDR), high = significant.
    The t-stat sub-brick carries an injected AFNI FDRCURVE, so AFNI's GUI /
    ``fdrval`` read q from it directly; the ``1-q`` brick covers other viewers.

    ``brain_mask`` (if given) restricts the FDR multiple-comparison set and the
    summary to in-brain voxels — out-of-head residual structure is artifact in
    noise and would otherwise dominate the q-map and the reported fraction.
    """
    from fastfuncstuff.stats.fdr import (
        add_fdrcurves_to_nifti,
        compute_fdr_curve,
        fdr_qvalues,
    )

    out_dir = Path(output_prefix).parent
    name = Path(output_prefix).name
    ext = cfg.nifti_ext or (".nii.gz" if cfg.write_gzipped_niftis else ".nii")
    # FDR runs through scipy on CPU; the QC maps are tiny volumes, so move them
    # off-device once here (avoids MPS/CUDA round-trip surprises downstream).
    max_r = max_r.cpu()
    tstat = tstat.cpu()
    # FDR set: in-brain when available (the correct comparison set), else nonzero.
    mask = tstat > 0
    if brain_mask is not None:
        mask = mask & brain_mask.cpu()
    q = fdr_qvalues(tstat, stat_code="fitt", dof=float(dof), mask=mask)
    one_minus_q = torch.where(torch.isfinite(q), 1.0 - q, torch.zeros_like(q))

    # Stack into (X, Y, Z, 3); label + stat-tag the t sub-brick (AFNI code 3 =
    # Ttest, one param = dof) so AFNI can threshold and FDR it.
    vol = np.stack(
        [
            max_r.numpy().astype(np.float32),
            tstat.numpy().astype(np.float32),
            one_minus_q.numpy().astype(np.float32),
        ],
        axis=-1,
    )
    xcorr_path = out_dir / f"{name}_resid_xcorr{ext}"
    save_nifti(
        vol,
        output_path=xcorr_path,
        reference_img=reference_img,
        brick_labels=["xcorr_pearson_r", "xcorr_tstat", "xcorr_1minus_q"],
        brick_stataux={1: (3, (float(dof),))},
    )

    # AFNI-native q on the t sub-brick (index 1). save_nifti created the AFNI
    # extension via the labels/stataux, so injection works even for plain-NIfTI
    # inputs; the 1-q brick is the fallback, so failure is non-fatal.
    fdr_in_header = False
    try:
        curve = compute_fdr_curve(tstat, "fitt", float(dof), mask=mask)
        add_fdrcurves_to_nifti(xcorr_path, {1: curve})
        fdr_in_header = True
    except Exception as exc:  # noqa: BLE001 — QC is best-effort
        if cfg.verbose:
            print(f"  Residual QC: FDR curve not injected into header ({exc}); 1-q brick written.")

    qf = q.flatten()
    qf = qf[torch.isfinite(qf)]
    n_valid = int(qf.numel())
    frac_q05 = float((qf < 0.05).float().mean().item()) if n_valid else 0.0
    # max_r reported over the same set as the FDR (in-brain when masked).
    rsel = max_r[mask] if brain_mask is not None else max_r
    max_r_report = float(rsel.max().item()) if rsel.numel() else 0.0
    return {
        "max_r": max_r_report,
        "max_r_whole_volume": float(max_r.max().item()),
        "dof": int(dof),
        "n_valid_voxels": n_valid,
        "frac_q_lt_0.05": frac_q05,
        "in_brain": brain_mask is not None,
        "fdr_in_header": fdr_in_header,
        "map": str(xcorr_path),
        "sub_bricks": ["xcorr_pearson_r", "xcorr_tstat", "xcorr_1minus_q"],
    }


def _llr_denoise_multiecho(
    data_echoes: list[torch.Tensor],
    kernel_size: tuple[int, int, int],
    patch_overlap: int,
    threshold_mode: str,
    threshold_values: list[float],
    *,
    rescue: bool,
    rescue_band: float,
    rescue_alpha: float,
    verbose: bool,
    svd_batch_size: int = 512,
    device: torch.device | None = None,
    retain_dof: float | None = None,
) -> list[tuple[torch.Tensor, _LLRStats]]:
    """Per-echo NORDIC LLR with a cross-echo signal-rescue guard.

    Each echo is denoised exactly as the single-echo path (same threshold, same
    reconstruction), but before a below-threshold component is removed it is
    tested against the *other* echoes. A component in echo e's **marginal kill
    band** (the top ``rescue_band`` fraction of its kill set, by singular value)
    that aligns — above the null threshold — with another echo's signal subspace
    (that echo's keep set ∪ its marginal band) is **promoted back to keep**.
    Thermal noise is independent across echoes, so cross-echo alignment marks
    signal. The guard only ever moves components kill→keep; with ``rescue=False``
    (or no alignment found) the result is identical to E independent runs.

    Returns one ``(recon, stats)`` per echo, in input order. Patches share
    corners across echoes (same grid), so the candidate→target test is a small
    batched matmul on the temporal singular vectors.
    """
    E = len(data_echoes)
    if device is None:
        device = data_echoes[0].device
    data_dev = data_echoes[0].device
    cross_device = device != data_dev

    nx, ny, nz, nt = data_echoes[0].shape
    wx = min(kernel_size[0], nx)
    wy = min(kernel_size[1], ny)
    wz = min(kernel_size[2], nz)
    M = wx * wy * wz
    N = nt
    K = min(M, N)

    # -retain_dof: per-echo minimum kept components (see single-echo path).
    dof_floor = 0
    if retain_dof is not None:
        dof_floor = int(round(retain_dof)) if retain_dof >= 1.0 else int(math.ceil(retain_dof * nt))
        dof_floor = max(1, min(dof_floor, K))
    n_dof_capped = [0 for _ in range(E)]

    sx = max(1, wx // max(1, patch_overlap))
    sy = max(1, wy // max(1, patch_overlap))
    sz = max(1, wz // max(1, patch_overlap))
    xs = _build_patch_starts(nx, wx, sx)
    ys = _build_patch_starts(ny, wy, sy)
    zs = _build_patch_starts(nz, wz, sz)
    corners = [(x0, y0, z0) for x0 in xs for y0 in ys for z0 in zs]
    total = len(corners)

    # Accumulators (one recon per echo; geometry weight shared).
    recon_acc = [
        torch.zeros(nx, ny, nz, nt, dtype=data_echoes[e].dtype, device=device) for e in range(E)
    ]
    weight = torch.zeros((nx, ny, nz), dtype=torch.float32, device=device)
    removed_map = [torch.zeros_like(weight) for _ in range(E)]
    rescued_map = [torch.zeros_like(weight) for _ in range(E)]
    # Recommended-factor map: per voxel, the patch-mean threshold-scale ratio
    # (lowest cross-echo-aligned sigma / lambda). <1 suggests lowering the factor,
    # >1 raising it, 1 no change. Accumulated as a sum here, divided by the patch
    # weight at the end. Only meaningful for the nordic threshold + rescue.
    want_recfactor = threshold_mode == "nordic" and rescue and E >= 2
    recfactor_map = [torch.zeros_like(weight) for _ in range(E)] if want_recfactor else None

    # Per-patch voxel offsets (same machinery as _llr_denoise).
    _ox, _oy, _oz = torch.arange(wx), torch.arange(wy), torch.arange(wz)
    gx, gy, gz = torch.meshgrid(_ox, _oy, _oz, indexing="ij")
    dx, dy, dz = gx.ravel(), gy.ravel(), gz.ravel()
    local_offsets_flat = dx * (ny * nz) + dy * nz + dz  # (M,)
    corner_xs = torch.tensor([c[0] for c in corners], dtype=torch.long)
    corner_ys = torch.tensor([c[1] for c in corners], dtype=torch.long)
    corner_zs = torch.tensor([c[2] for c in corners], dtype=torch.long)
    corners_flat = corner_xs * (ny * nz) + corner_ys * nz + corner_zs

    recon_flat = [r.reshape(-1, nt) for r in recon_acc]
    weight_flat = weight.reshape(-1)
    removed_flat = [m.reshape(-1) for m in removed_map]
    rescued_flat = [m.reshape(-1) for m in rescued_map]
    recfactor_flat = [m.reshape(-1) for m in recfactor_map] if recfactor_map is not None else None
    ones_BM = torch.ones(svd_batch_size * M, device=device)

    idx_arange = torch.arange(K, device=device)

    pbar = tqdm(total=total, desc="ME-LLR patches", unit="patch") if verbose else None

    for batch_start in range(0, total, svd_batch_size):
        B = min(svd_batch_size, total - batch_start)
        bx = corner_xs[batch_start : batch_start + B]
        by = corner_ys[batch_start : batch_start + B]
        bz = corner_zs[batch_start : batch_start + B]
        xi = (bx[:, None] + dx[None, :]).to(data_dev)  # (B, M)
        yi = (by[:, None] + dy[None, :]).to(data_dev)
        zi = (bz[:, None] + dz[None, :]).to(data_dev)
        b_corners_flat = corners_flat[batch_start : batch_start + B]
        flat_b = (b_corners_flat[:, None] + local_offsets_flat[None, :]).reshape(-1).to(device)

        # ---- Pass 1: per-echo SVD → temporal vectors + base keep count ----
        vh_list: list[torch.Tensor] = []  # (B, K, N) rows = right singular vectors
        n_keep_list: list[torch.Tensor] = []  # (B,) base keep count (prefix)
        s0_list: list[torch.Tensor] = []  # (B, K) singular values (recfactor only)
        for e in range(E):
            mats = data_echoes[e][xi, yi, zi, :]
            if cross_device:
                mats = mats.to(device)
            # Right singular vectors (rows of vh) carry the temporal structure;
            # U is not needed — reconstruction uses the projection X V V^H.
            _, s, vh = plinalg.svd(mats, full_matrices=False)
            del mats
            s0 = s.abs()
            if threshold_mode == "mp":
                cuts, _ = _mp_hard_index_batch(s0, m=M, n=N)
                n_keep = cuts.to(device)
            else:
                n_keep = (s0 >= threshold_values[e]).sum(dim=1).to(device)
            n_keep = n_keep.clamp(min=0, max=K)
            if dof_floor > 0:
                below = n_keep < dof_floor
                n_dof_capped[e] += int(below.sum().item())
                n_keep = torch.clamp(n_keep, min=dof_floor)
            vh_list.append(vh)
            n_keep_list.append(n_keep)
            s0_list.append(s0.to(device) if want_recfactor else None)
            del s

        # ---- Base keep / marginal-band masks (B, K) ----
        keep_masks = [idx_arange[None, :] < nk[:, None] for nk in n_keep_list]
        n_kill = [K - nk for nk in n_keep_list]
        band_counts = [torch.ceil(rescue_band * nkl.float()).long() for nkl in n_kill]
        band_masks = [
            (idx_arange[None, :] >= n_keep_list[e][:, None])
            & (idx_arange[None, :] < (n_keep_list[e] + band_counts[e])[:, None])
            for e in range(E)
        ]
        target_masks = [keep_masks[e] | band_masks[e] for e in range(E)]
        aug_masks = [keep_masks[e].clone() for e in range(E)]
        rescued_counts = [torch.zeros(B, device=device) for _ in range(E)]
        patch_ratios = [torch.ones(B, device=device) for _ in range(E)]

        # ---- Pass 2: cross-echo rescue ----
        if rescue and E >= 2:
            for e in range(E):
                cand_e = band_masks[e]  # (B, K)
                if not bool(cand_e.any()):
                    continue
                proj_best = torch.zeros(B, K, device=device)  # per-candidate max proj norm
                d_target_rep = 0
                for ep in range(E):
                    if ep == e:
                        continue
                    corr = vh_list[e] @ vh_list[ep].mH  # (B, K, K) complex inner products
                    tgt = target_masks[ep].float()  # (B, K) cols to keep
                    p2 = (corr.abs() ** 2) * tgt[:, None, :]
                    pn = p2.sum(dim=2).sqrt()  # (B, K) proj norm of each comp onto e' target
                    proj_best = torch.maximum(proj_best, pn)
                    d_target_rep = max(d_target_rep, int(target_masks[ep].sum(dim=1).max().item()))
                    del corr, p2, pn
                # Conservative per-batch null dims (batch-max candidate / target sizes).
                k_cand_rep = int(band_counts[e].max().item())
                thr = _rescue_null_threshold(
                    n_time=N,
                    k_cand=k_cand_rep,
                    d_target=d_target_rep,
                    n_other=E - 1,
                    alpha=rescue_alpha,
                )
                resc = cand_e & (proj_best > thr)  # (B, K)
                aug_masks[e] = aug_masks[e] | resc
                rescued_counts[e] = resc.sum(dim=1).float()
                if want_recfactor:
                    # Bidirectional suggested-threshold ratio per patch, BOUNDED to a
                    # +/-band window around the current cut so it can't run away:
                    # ideal cut = sigma of the lowest cross-echo-aligned component in
                    # [n_keep - band, n_keep + band). An aligned band comp (below
                    # lambda) -> ratio<1 (suggest lower); only the lowest *kept* comps
                    # non-aligned (noise-like) -> ratio>1 (suggest raise), capped at
                    # the window edge; 1.0 = no change. The window cap matters: without
                    # it a near-rank-1 patch jumps ideal to the top sigma (huge ratio).
                    lam = float(threshold_values[e])
                    lo = (n_keep_list[e] - band_counts[e]).clamp(min=0)  # (B,)
                    hi = (n_keep_list[e] + band_counts[e]).clamp(max=K)  # (B,)
                    window = (idx_arange[None, :] >= lo[:, None]) & (
                        idx_arange[None, :] < hi[:, None]
                    )
                    aligned = window & (proj_best > thr)
                    big = torch.full_like(s0_list[e], float("inf"))
                    min_aligned = torch.where(aligned, s0_list[e], big).amin(dim=1)  # (B,)
                    ideal = torch.where(
                        torch.isfinite(min_aligned),
                        min_aligned,
                        torch.full_like(min_aligned, lam),
                    )
                    patch_ratios[e] = ideal / max(lam, 1e-12)

        # ---- Pass 3: reconstruct each echo with its augmented mask ----
        weight_flat.index_add_(0, flat_b, ones_BM[: B * M])
        for e in range(E):
            mats = data_echoes[e][xi, yi, zi, :]
            if cross_device:
                mats = mats.to(device)
            # X_denoised = X V_k V_k^H, with V_k = kept right singular vectors.
            # Zero non-kept rows of vh, then P = vh_k^H vh_k is the projector.
            vh_k = vh_list[e] * aug_masks[e][:, :, None]  # (B, K, N)
            proj = vh_k.mH @ vh_k  # (B, N, N)
            del vh_k
            recon = mats @ proj  # (B, M, N)
            del mats, proj
            recon_flat[e].index_add_(0, flat_b, recon.reshape(-1, nt))
            del recon
            n_removed = (K - aug_masks[e].sum(dim=1)).float()  # (B,)
            removed_flat[e].index_add_(0, flat_b, n_removed.repeat_interleave(M))
            rescued_flat[e].index_add_(0, flat_b, rescued_counts[e].repeat_interleave(M))
            if recfactor_flat is not None:
                # Weighted mean over covering patches (bidirectional: decreases and
                # increases both contribute; 1.0 = no suggestion).
                recfactor_flat[e].index_add_(0, flat_b, patch_ratios[e].repeat_interleave(M))

        del vh_list, s0_list
        if pbar is not None:
            pbar.update(B)

    if pbar is not None:
        pbar.close()

    if device.type == "cuda":
        torch.cuda.empty_cache()
    w = torch.clamp(weight, min=1.0)
    uncovered = weight == 0
    results: list[tuple[torch.Tensor, _LLRStats]] = []
    zeros_w = torch.zeros_like(w)
    for e in range(E):
        # In-place: recon_acc[e] is a private per-echo accumulator, so this
        # avoids a second full 4-D volume per echo during normalisation.
        recon_acc[e] /= w[..., None]
        recon_out = recon_acc[e]
        rec_map = None
        if recfactor_map is not None:
            rec_map = recfactor_map[e] / w
            rec_map[uncovered] = 1.0  # no patch covered → no suggestion
        stats = _LLRStats(
            weight=w,
            noise_map=zeros_w,
            threshold_map=removed_map[e] / w,
            energy_removed=zeros_w,
            snr_weight=zeros_w,
            rescued_map=rescued_map[e] / w,
            recfactor_map=rec_map,
            n_dof_capped=n_dof_capped[e],
            dof_floor=dof_floor,
        )
        if dof_floor > 0 and verbose:
            print(
                f"  retain_dof (echo {e}): kept >= {dof_floor} of {nt} comps; floor was "
                f"binding on {n_dof_capped[e]}/{total} patches"
            )
        results.append((recon_out, stats))
    return results


# ---------------------------------------------------------------------------
# NORDIC threshold estimation  (MATLAB lines ~580-600)
# ---------------------------------------------------------------------------


def _estimate_nordic_lambda(
    kernel_size: tuple[int, int, int],
    n_timepoints: int,
    measured_noise: float,
    factor_error: float,
    is_complex: bool,
    device: torch.device,
) -> float:
    """MATLAB: NVR_threshold/10 * [sqrt(2)*] measured_noise * factor_error.

    Uses a single batched SVD (10 random matrices at once) instead of 10
    sequential calls.
    """
    n_patch = int(np.prod(kernel_size))
    # Batched: (10, n_patch, n_timepoints)
    # Seeded on the CPU: unseeded, lambda moved ~0.05% run to run (1417.4 vs 1418.1),
    # so no two runs of the same input agreed. The CPU stream is the same on every device.
    gen = torch.Generator().manual_seed(0)
    rnd = torch.randn((10, n_patch, n_timepoints), dtype=torch.float32, generator=gen)
    rnd = rnd.to(device)
    if n_patch >= 2 * n_timepoints:
        # Exact top singular value from the smaller (N x N) symmetric Gram matrix.
        gram = rnd.mT @ rnd
        smax = torch.sqrt(torch.clamp(plinalg.eigvalsh(gram)[:, -1], min=0))
        base = float(smax.mean().item())
    else:
        svals = plinalg.svdvals(rnd)  # (10, min(n_patch, n_timepoints))
        base = float(svals[:, 0].mean().item())
    if is_complex:
        return base * math.sqrt(2.0) * measured_noise * factor_error
    else:
        return base * measured_noise * factor_error


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


@dataclass
class _PreppedEcho:
    """Output of NORDIC preprocessing (steps 1-6) for a single echo.

    Shared by the single-echo (run_nordic) and multi-echo
    (run_nordic_multiecho) paths so prep/finalize have one source of truth.
    """

    ksp2: torch.Tensor | None  # prepped complex data, length nt_keep
    gfactor: torch.Tensor
    mp_unit: torch.Tensor | None
    dd_phase: torch.Tensor | None
    threshold_mode: str
    threshold_value: float
    measured_noise: float
    absolute_scale: float
    kernel_pca: tuple[int, int, int]
    is_complex: bool
    phase_in_used: bool
    n_noise_vols: int
    orig_shape: tuple[int, int, int, int]  # nx, ny, nz, nt (pre-trim)
    nt_keep: int
    # Per-voxel temporal mean of the raw input magnitude over the kept volumes,
    # in original data units. Populated only when cfg.add_mean; added onto the
    # magnitude residual at save time. None otherwise.
    raw_temporal_mean: np.ndarray | None = None


def _real_volume(
    magnitude: np.ndarray,
    scale: float,
    dev: torch.device,
    *,
    chunk: int = 16,
) -> torch.Tensor:
    """``magnitude / scale`` as float32 on ``dev``, in time chunks (for magnitude-only runs)."""
    out = torch.empty(magnitude.shape, dtype=torch.float32, device=dev)
    mag = torch.from_numpy(magnitude)
    for start in range(0, magnitude.shape[-1], chunk):
        sl = slice(start, start + chunk)
        out[..., sl] = mag[..., sl].to(dev) / scale
    return out


def _complex_volume(
    magnitude: np.ndarray,
    phase: np.ndarray | None,
    scale: float,
    dev: torch.device,
    *,
    chunk: int = 16,
) -> torch.Tensor:
    """``magnitude * exp(i*phase) / scale`` as complex64 on ``dev``, in time chunks.

    Forming this in numpy was single-threaded arithmetic over gigabytes -- 15.7 s
    on a 1.4 GB echo, 29% of the whole ``ffs_nordic`` run -- followed by a second
    full copy up to the device.  Formed on the device a chunk at a time it takes
    0.4 s, and never holds more than one chunk of float32 next to the output.
    Differs from the numpy form by float32 rounding (1.8e-7 relative).
    """
    out = torch.empty(magnitude.shape, dtype=torch.complex64, device=dev)
    mag = torch.from_numpy(magnitude)
    ph = torch.from_numpy(phase) if phase is not None else None
    for start in range(0, magnitude.shape[-1], chunk):
        sl = slice(start, start + chunk)
        m = mag[..., sl].to(dev) / scale
        if ph is None:
            out[..., sl] = torch.complex(m, torch.zeros_like(m))
        else:
            out[..., sl] = torch.polar(m, ph[..., sl].to(dev))
    return out


def _prepare_echo(
    magnitude_file: str,
    phase_file: str | None,
    cfg: NordicConfig,
    dev: torch.device,
    *,
    gfactor_override: torch.Tensor | None = None,
    echo_label: str = "",
    phase_on_device: bool = False,
) -> _PreppedEcho:
    """NORDIC preprocessing for one echo: load -> phase -> g-factor -> threshold.

    ``gfactor_override`` lets later echoes reuse echo 1's g-factor map (estimated
    where signal is strongest) instead of re-running the MP g-factor pass —
    g-factor is coil/acceleration geometry and TE-invariant, so this is both a
    speedup and the default for the multi-echo path. Thermal sigma is always
    measured per echo (own noise volume, else 1.0): it is not shared, because
    each echo's threshold is its own keep/kill decision and the cross-echo rescue
    compares unit-norm temporal vectors (scale-invariant).

    ``phase_on_device`` lets the low-pass phase come back on the card if it stayed there;
    the caller then moves it off when its own pass needs the room.
    """
    # ------------------------------------------------------------------
    # 1. Load data, form complex, apply ABSOLUTE_SCALE
    # ------------------------------------------------------------------
    # Each of these is a gigabyte-scale read plus a zstd decompress on a real run, and
    # it happens before any progress bar exists -- so the tool looked wedged for several
    # seconds at startup. `copy=False` on both: get_fdata already returns float32 here,
    # and .astype() copies by default, so this was a spare gigabyte apiece.
    with spinner(f"Reading {Path(magnitude_file).name}"):
        # caching="unchanged": the image object would keep a copy of its own.
        mag_np = load_nifti(magnitude_file).get_fdata(dtype=np.float32, caching="unchanged")
        if mag_np.min() < 0:
            mag_np = np.abs(mag_np)

    phase_np: np.ndarray | None = None
    phase_in_used = phase_file is not None and not cfg.magnitude_only
    if phase_in_used:
        with spinner(f"Reading {Path(phase_file).name}"):
            phase_np = _phase_to_radians(
                load_nifti(phase_file).get_fdata(dtype=np.float32, caching="unchanged")
            )

    is_complex = not cfg.magnitude_only and phase_np is not None

    # MATLAB: ABSOLUTE_SCALE = min(TEMPVOL(TEMPVOL~=0)); II=II./ABSOLUTE_SCALE
    # |mag * exp(i*phase)| is the magnitude, so the scale comes straight from it.
    tempvol = mag_np[..., 0]
    nonzero = tempvol[tempvol != 0]
    if nonzero.size > 0:
        absolute_scale = float(np.min(nonzero))
    else:
        absolute_scale = 1.0
    absolute_scale = max(absolute_scale, 1e-30)

    # Real float32 when magnitude-only (identical SVD/Gram spectrum, 2x less RAM,
    # 3-4x faster Gram GEMM and eigendecomposition); complex64 when phase is used.
    if is_complex:
        II = _complex_volume(mag_np, phase_np, absolute_scale, dev)
    else:
        II = _real_volume(mag_np, absolute_scale, dev)
    del phase_np, tempvol
    nx, ny, nz, nt = II.shape

    # Trailing noise-only volumes calibrate the threshold but must not enter
    # the patch/SVD math — their statistics differ from the signal volumes and
    # would corrupt the low-rank estimate. Size the kernel, the threshold, and
    # the saved output to the signal-only length; the noise volumes are dropped
    # once measured_noise has been computed (step 5b).
    n_noise_vols = (
        cfg.noise_volume_last if (cfg.noise_volume_last > 0 and nt > cfg.noise_volume_last) else 0
    )
    nt_keep = nt - n_noise_vols

    # -add_mean: capture the raw magnitude's temporal mean over the kept volumes
    # (original data units, before ABSOLUTE_SCALE) to add onto the magnitude
    # residual at save time. Cheap 3-D map; only when requested.
    raw_temporal_mean = (
        mag_np[..., :nt_keep].mean(axis=-1).astype(np.float32) if cfg.add_mean else None
    )
    del mag_np

    # Kernel sizes
    if cfg.kernel_size_pca is None:
        # Noise volumes count, as in MATLAB, though they are trimmed before the denoising:
        # 221 + 3 volumes is a 14-voxel patch there and was 13 here (r .973 on that run).
        kernel_pca = _default_kernel_size_pca(nt, n_slices=nz)
    else:
        kernel_pca = cfg.kernel_size_pca

    if cfg.verbose:
        print(f"\nNORDIC denoising{echo_label}")
        print(f"  Input shape: {tuple(II.shape)}")
        print(f"  Device: {dev}")
        print(f"  Kernel PCA: {kernel_pca}")
        print(f"  Temporal phase mode: {cfg.temporal_phase}")
        print(f"  ABSOLUTE_SCALE: {absolute_scale:.6g}")

    # Memory diagnostic (informational only)
    _ = estimate_chunk_size(
        n_voxels=nx * ny * nz,
        n_timepoints=nt,
        n_regressors=int(np.prod(kernel_pca)),
        device=dev,
        operation="denoise",
        verbose=cfg.verbose,
    )

    # ------------------------------------------------------------------
    # 2. Phase stabilization pass 1  (for g-factor estimation)
    #    MATLAB: KSP2=II; remove meanphase; compute DD_phase; apply
    #    temporal_phase==2; apply DD_phase
    #
    #    Memory optimization: instead of II.clone(), we operate in-place
    #    and undo dd_phase after g-factor to restore to meanphase-only
    #    state for step 4 (which needs meanphase-corrected data without
    #    dd_phase).  Saves one full 4D complex copy (~2-5 GB).
    # ------------------------------------------------------------------
    effective_tp = cfg.temporal_phase if (phase_in_used and not cfg.magnitude_only) else 0

    # MATLAB: meanphase *= phase_slice_average_for_kspace_centering (default 0)
    # When this is False (default), meanphase correction is a no-op — matching
    # MATLAB's default behaviour where meanphase is zeroed.
    mp_unit: torch.Tensor | None = None
    if cfg.phase_slice_average:
        meanphase = _compute_meanphase(II, cfg.noise_volume_last)
        mp_unit = _meanphase_unit(meanphase)
        del meanphase
        _remove_meanphase(II, mp_unit)

    dd_phase: torch.Tensor | None = None
    dd_is_unit = False
    if effective_tp > 0:
        dd_phase = _compute_dd_phase(II, cfg.phase_filter_width, cfg.verbose)
        if effective_tp == 2:
            dd_phase = _apply_temporal_phase_correction(II, dd_phase, mode=2)
        if effective_tp != 3:
            # Pre-normalize once to unit phasors so all 4 apply/undo passes skip abs/where/div.
            _normalize_dd_phase_inplace(dd_phase, dev)
            dd_is_unit = True
        # Apply dd_phase in-place for g-factor pass (per z-slice)
        _dd_phase_multiply_inplace(II, dd_phase, is_unit=dd_is_unit)

        # The g-factor pass needs room of its own. Without it the phase waits on the host and
        # comes back a z-slice at a time; each trip is ~1 s for a 3 GiB series.
        g_need = estimate_nordic_llr_memory(
            (nx, ny, nz, min(max(1, cfg.gfactor_nvols), nt_keep)),
            cfg.kernel_size_gfactor,
            cfg.svd_batch_size,
            II.element_size(),
            return_recon=False,
        )
        if not nordic_fits_on_gpu(dev, g_need["batch_working"] + g_need["diag_maps"]):
            dd_phase = dd_phase.cpu()

    # ------------------------------------------------------------------
    # 3. G-factor estimation  (MP-PCA pass on first N volumes)
    # ------------------------------------------------------------------
    gfactor = torch.ones((nx, ny, nz), dtype=torch.float32, device=dev)

    if gfactor_override is not None:
        # Multi-echo: reuse echo 1's g-factor map (estimated where signal is
        # strongest). g-factor is TE-invariant, so this is both correct and a
        # large speedup (skips the per-echo MP pass).
        gfactor = gfactor_override.to(dev)
    elif cfg.save_gfactor_map or cfg.nordic or cfg.mp_mode == 1:
        g_nvol = min(max(1, cfg.gfactor_nvols), nt_keep)
        g_data = II[..., :g_nvol]
        # In place: step 4 zeroes these samples of II anyway, and two spare copies of 90
        # volumes ran a 6 GB card out before the denoising, which can offload, began.
        zero_non_finite_(g_data)
        if cfg.use_magn_for_gfactor:
            g_data = torch.abs(g_data)

        _, g_stats = _llr_denoise(
            g_data,
            kernel_size=cfg.kernel_size_gfactor,
            patch_overlap=max(1, cfg.gfactor_patch_overlap),
            threshold_mode="mp",
            threshold_value=0.0,
            verbose=cfg.verbose,
            return_recon=False,
            svd_batch_size=cfg.svd_batch_size,
            decomp_method=cfg.decomp_method,
            device=dev,
        )
        del g_data

        # MATLAB: gfactor = sqrt(NOISE./KSP_weight)  (already averaged in stats)
        gfactor = _gfactor_from_noise(g_stats.noise_map)

    if cfg.mp_mode == 2:
        gfactor = torch.ones_like(gfactor)

    if cfg.verbose:
        print(f"  G-factor range: [{float(gfactor.min()):.4f}, {float(gfactor.max()):.4f}]")

    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. Undo dd_phase from g-factor pass (restore to meanphase-only),
    #    divide by gfactor, extract noise vol, apply tp==3, apply dd_phase
    #    This avoids a full 4D clone by undoing+redoing dd_phase in-place.
    # ------------------------------------------------------------------
    if dd_phase is not None:
        _dd_phase_multiply_inplace(II, dd_phase, conjugate=True, is_unit=dd_is_unit)
    # II is now back to meanphase-corrected state

    # Divide by gfactor in-place
    II /= gfactor[..., None]

    # Extract noise volume BEFORE DD_phase (MATLAB line ~470)
    noise_vol: torch.Tensor | None = None
    if cfg.noise_volume_last > 0 and nt > cfg.noise_volume_last:
        first = nt - cfg.noise_volume_last
        last = first + 1 if cfg.noise_sigma_first_vol else nt
        noise_vol = II[..., first:last].clone()

    # temporal_phase==3 correction (applied AFTER gfactor division, BEFORE dd_phase)
    if effective_tp == 3 and dd_phase is not None:
        dd_phase = _apply_temporal_phase_correction(II, dd_phase, mode=3)
        _normalize_dd_phase_inplace(dd_phase, dev)
        dd_is_unit = True

    # Apply DD_phase in-place (per z-slice)
    if dd_phase is not None:
        _dd_phase_multiply_inplace(II, dd_phase, is_unit=dd_is_unit)

    # Clean nan/inf in-place, chunked: a whole-volume isfinite needs a full-width
    # copy of II for the abs it is built on, on top of its boolean.
    zero_non_finite_(II)

    # II is now ready for main LLR denoising (rename for clarity)
    KSP2 = II

    # ------------------------------------------------------------------
    # 5. Measure noise from extracted noise volume
    # ------------------------------------------------------------------
    # MATLAB: measured_noise = std(KSP2_NOISE(KSP2_NOISE~=0))
    if noise_vol is not None:
        nv = noise_vol.reshape(-1)
        nv = nv[nv != 0]
        if nv.numel() == 0:
            measured_noise = 1.0
        else:
            measured_noise = float(std_any(nv).item())
        del noise_vol
    else:
        measured_noise = 1.0

    # MATLAB: if ~use_magn_for_gfactor & ~magnitude_only
    #             measured_noise = measured_noise / sqrt(2)
    if not cfg.use_magn_for_gfactor and not cfg.magnitude_only:
        measured_noise /= math.sqrt(2.0)
    measured_noise = max(measured_noise, 1e-8)

    if cfg.verbose:
        print(f"  Measured noise sigma: {measured_noise:.6g}")

    # ------------------------------------------------------------------
    # 5b. Drop the trailing noise volumes now that the threshold is
    #     calibrated, so they never enter the patch/SVD. dd_phase is
    #     trimmed in lockstep so the inverse phase reapplication in step 8
    #     lines up with the denoised length.
    # ------------------------------------------------------------------
    if n_noise_vols > 0:
        KSP2 = KSP2[..., :nt_keep]
        if dd_phase is not None:
            dd_phase = dd_phase[..., :nt_keep]
        if cfg.verbose:
            print(f"  Trimmed {n_noise_vols} noise volume(s) before denoising: {nt} -> {nt_keep}")

    # ------------------------------------------------------------------
    # 6. Compute NORDIC threshold
    # ------------------------------------------------------------------
    if cfg.mp_mode > 0:
        threshold_mode = "mp"
        threshold_value = 0.0
    else:
        threshold_mode = "nordic"
        threshold_value = _estimate_nordic_lambda(
            kernel_size=kernel_pca,
            n_timepoints=nt_keep,
            measured_noise=measured_noise,
            factor_error=cfg.factor_error,
            is_complex=is_complex,
            device=dev,
        )
        if cfg.verbose:
            print(f"  NORDIC lambda: {threshold_value:.6g}")

    if dd_phase is not None and not phase_on_device:
        dd_phase = offload_to_host(dd_phase)

    return _PreppedEcho(
        ksp2=KSP2,
        gfactor=gfactor,
        mp_unit=mp_unit,
        dd_phase=dd_phase,
        threshold_mode=threshold_mode,
        threshold_value=threshold_value,
        measured_noise=measured_noise,
        absolute_scale=absolute_scale,
        kernel_pca=kernel_pca,
        is_complex=is_complex,
        phase_in_used=phase_in_used,
        n_noise_vols=n_noise_vols,
        orig_shape=(nx, ny, nz, nt),
        nt_keep=nt_keep,
        raw_temporal_mean=raw_temporal_mean,
    )


def _finalize_echo(
    prepped: _PreppedEcho,
    denoised: torch.Tensor,
    llr_stats: _LLRStats,
    residual: torch.Tensor | None,
    mean_removed: float,
    output_prefix: str,
    cfg: NordicConfig,
    dev: torch.device,
    magnitude_file: str,
    phase_file: str | None,
    *,
    extra_meta: dict | None = None,
) -> NordicOutputs:
    """Undo NORDIC transforms (step 8) and write outputs (step 9) for one echo.

    ``extra_meta`` is merged into the metadata JSON (multi-echo uses it to record
    echo index and rescue counts).
    """
    gfactor = prepped.gfactor
    dd_phase = prepped.dd_phase
    mp_unit = prepped.mp_unit
    absolute_scale = prepped.absolute_scale
    phase_in_used = prepped.phase_in_used
    nx, ny, nz, nt = prepped.orig_shape
    nt_keep = prepped.nt_keep
    n_noise_vols = prepped.n_noise_vols
    kernel_pca = prepped.kernel_pca
    threshold_mode = prepped.threshold_mode
    threshold_value = prepped.threshold_value
    measured_noise = prepped.measured_noise

    # ------------------------------------------------------------------
    # 8. Undo transformations: gfactor, meanphase, DD_phase, scale
    # ------------------------------------------------------------------
    # All operations are in-place to avoid allocating a second 4-D copy.
    # MATLAB: IMG2 *= gfactor; IMG2 *= exp(i*angle(DD_phase)); IMG2 *= exp(i*angle(meanphase))
    denoised *= gfactor[..., None]
    if residual is not None:
        residual *= gfactor.to(residual.device)[..., None]

    if dd_phase is not None:
        _dd_phase_multiply_inplace(denoised, dd_phase, conjugate=True, is_unit=True)
        if residual is not None:
            _dd_phase_multiply_inplace(
                residual, dd_phase.to(residual.device), conjugate=True, is_unit=True
            )
        del dd_phase
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if mp_unit is not None:
        _restore_meanphase(denoised, mp_unit)
        if residual is not None:
            _restore_meanphase(residual, mp_unit.to(residual.device))
    del mp_unit

    # MATLAB: IMG2 *= ABSOLUTE_SCALE
    denoised *= absolute_scale
    if residual is not None:
        residual *= absolute_scale

    # ------------------------------------------------------------------
    # 9. Write outputs
    # ------------------------------------------------------------------
    out_prefix = Path(output_prefix)
    out_dir = out_prefix.parent if out_prefix.parent != Path("") else Path(".")
    out_dir.mkdir(parents=True, exist_ok=True)

    ext = cfg.nifti_ext or (".nii.gz" if cfg.write_gzipped_niftis else ".nii")

    if cfg.make_complex_nii:
        magn_path = out_dir / f"{out_prefix.name}_magn{ext}"
        phase_path = out_dir / f"{out_prefix.name}.part-phase{ext}"
    else:
        magn_path = out_dir / f"{out_prefix.name}{ext}"
        phase_path = out_dir / f"{out_prefix.name}.part-phase{ext}" if phase_in_used else None

    magn_np_out, phase_out_np = _magnitude_phase_to_host(denoised, phase_path is not None)
    task_loss_np: np.ndarray | None = None
    if cfg.save_task_loss and residual is not None:
        task_loss_np = _magnitude_loss(denoised, residual, magn_np_out)
    del denoised
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    save_nifti(magn_np_out, output_path=magn_path, reference_img=magnitude_file)
    del magn_np_out

    if phase_path is not None and phase_out_np is not None:
        save_nifti(
            phase_out_np,
            output_path=phase_path,
            reference_img=phase_file if phase_file is not None else magnitude_file,
        )
        del phase_out_np

    gfactor_file: Path | None = None
    if cfg.save_gfactor_map:
        gfactor_file = out_dir / f"{out_prefix.name}_gfactor{ext}"
        save_nifti(
            gfactor.detach().cpu().numpy().astype(np.float32),
            output_path=gfactor_file,
            reference_img=magnitude_file,
        )

    task_loss_file: Path | None = None
    if task_loss_np is not None:
        task_loss_file = out_dir / f"{out_prefix.name}_taskloss{ext}"
        save_nifti(
            task_loss_np,
            output_path=task_loss_file,
            reference_img=magnitude_file,
        )
        del task_loss_np

    residual_file: Path | None = None
    if residual is not None and cfg.save_residual_map:
        residual_file = out_dir / f"{out_prefix.name}_residual{ext}"
        residual_np = torch.abs(residual).cpu().numpy().astype(np.float32)
        residual = None  # free the complex volume before the float32 copy is written
        if cfg.add_mean and prepped.raw_temporal_mean is not None:
            # Baseline restored so the residual survives downstream resampling
            # like a real magnitude series (mean + removed noise). Broadcast the
            # 3-D temporal mean over time.
            residual_np += prepped.raw_temporal_mean[..., None]
        save_nifti(
            residual_np,
            output_path=residual_file,
            reference_img=magnitude_file,
        )
        del residual_np
    del residual

    task_patch_file: Path | None = None
    if llr_stats.task_overlap_map is not None and llr_stats.task_fdr_map is not None:
        task_patch_file = out_dir / f"{out_prefix.name}_taskpatch{ext}"
        save_nifti(
            np.stack(
                [
                    llr_stats.task_overlap_map.detach().cpu().numpy().astype(np.float32),
                    llr_stats.task_fdr_map.detach().cpu().numpy().astype(np.float32),
                ],
                axis=-1,
            ),
            output_path=task_patch_file,
            reference_img=magnitude_file,
            brick_labels=["design_overlap_excess", "taskleak_1minus_q"],
        )

    rescued_file: Path | None = None
    if llr_stats.rescued_map is not None and cfg.rescue:
        rescued_file = out_dir / f"{out_prefix.name}_rescued{ext}"
        save_nifti(
            llr_stats.rescued_map.detach().cpu().numpy().astype(np.float32),
            output_path=rescued_file,
            reference_img=magnitude_file,
        )

    # Per-voxel count of components removed (patch-averaged, so fractional):
    # shows where energy is being taken from. This is the same threshold_map
    # that feeds mean_threshold_removed.
    num_comps_file: Path | None = None
    if cfg.save_num_comps:
        num_comps_file = out_dir / f"{out_prefix.name}_numcomps{ext}"
        save_nifti(
            llr_stats.threshold_map.detach().cpu().numpy().astype(np.float32),
            output_path=num_comps_file,
            reference_img=magnitude_file,
        )

    # Per-voxel suggested factor_error: the threshold-scale ratio (the lowest
    # cross-echo-aligned component's sigma / lambda) scaled by the factor used.
    # < factor_error where signal sits below threshold (decrease); > where the
    # lowest kept components are noise-like (increase); = factor_error for no change.
    recfactor_file: Path | None = None
    if llr_stats.recfactor_map is not None and cfg.rescue:
        recfactor_file = out_dir / f"{out_prefix.name}_recfactor{ext}"
        save_nifti(
            (cfg.factor_error * llr_stats.recfactor_map).detach().cpu().numpy().astype(np.float32),
            output_path=recfactor_file,
            reference_img=magnitude_file,
        )

    meta = {
        "magnitude_file": str(magnitude_file),
        "phase_file": str(phase_file) if phase_file is not None else None,
        "output_prefix": str(output_prefix),
        "shape": [int(nx), int(ny), int(nz), int(nt)],
        "output_shape": [int(nx), int(ny), int(nz), int(nt_keep)],
        "noise_volumes_trimmed": int(n_noise_vols),
        "device": str(dev),
        "absolute_scale": absolute_scale,
        "config": {
            "temporal_phase": cfg.temporal_phase,
            "phase_filter_width": cfg.phase_filter_width,
            "noise_volume_last": cfg.noise_volume_last,
            "noise_sigma_first_vol": cfg.noise_sigma_first_vol,
            "factor_error": cfg.factor_error,
            "nordic": cfg.nordic,
            "mp_mode": cfg.mp_mode,
            "magnitude_only": cfg.magnitude_only,
            "kernel_size_pca": list(kernel_pca),
            "kernel_size_gfactor": list(cfg.kernel_size_gfactor),
            "patch_overlap": cfg.patch_overlap,
            "gfactor_patch_overlap": cfg.gfactor_patch_overlap,
            "phase_slice_average": cfg.phase_slice_average,
            "add_mean": cfg.add_mean,
            "retain_dof": cfg.retain_dof,
        },
        "threshold": {
            "mode": threshold_mode,
            "value": float(threshold_value),
            "measured_noise": float(measured_noise),
        },
        "diagnostics": {
            "mean_threshold_removed": mean_removed,
            "mean_energy_removed": float(torch.mean(llr_stats.energy_removed).item()),
            "mean_snr_weight": float(torch.mean(llr_stats.snr_weight).item()),
            "near_noop": bool(mean_removed < 0.1),
            "retain_dof_floor": int(llr_stats.dof_floor),
            "retain_dof_patches_capped": int(llr_stats.n_dof_capped),
        },
        "outputs": {
            "magnitude": str(magn_path),
            "phase": str(phase_path) if phase_path is not None else None,
            "gfactor": str(gfactor_file) if gfactor_file is not None else None,
            "residual": str(residual_file) if residual_file is not None else None,
            "task_loss": str(task_loss_file) if task_loss_file is not None else None,
            "task_patch": str(task_patch_file) if task_patch_file is not None else None,
            "rescued": str(rescued_file) if rescued_file is not None else None,
            "num_comps": str(num_comps_file) if num_comps_file is not None else None,
            "recfactor": str(recfactor_file) if recfactor_file is not None else None,
        },
    }
    if llr_stats.task_summary is not None:
        meta["task_patch_test"] = llr_stats.task_summary
    if extra_meta is not None:
        meta.update(extra_meta)

    meta_file = out_dir / f"{out_prefix.name}_metadata.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return NordicOutputs(
        magnitude_file=magn_path,
        phase_file=phase_path,
        gfactor_file=gfactor_file,
        residual_file=residual_file,
        num_comps_file=num_comps_file,
        recfactor_file=recfactor_file,
        metadata_file=meta_file,
        task_loss_file=task_loss_file,
        task_patch_file=task_patch_file,
    )


def _llr_main_pass(
    prepped: _PreppedEcho,
    cfg: NordicConfig,
    dev: torch.device,
) -> tuple[torch.Tensor, _LLRStats, torch.Tensor | None, float]:
    """Step 7: memory guard + main single-echo LLR. Returns
    (denoised, stats, residual, mean_removed). Consumes prepped.ksp2."""
    KSP2 = prepped.ksp2
    assert KSP2 is not None
    # Drop the dataclass's reference now: while it lives, the offload below copies
    # the input to the host but frees nothing on the device.
    prepped.ksp2 = None
    kernel_pca = prepped.kernel_pca

    # Memory check: if data + accumulators + working set exceeds available GPU
    # memory, offload data to CPU and stream patches per batch. Offloading the
    # input alone is not enough when the per-batch working set is what overflows,
    # so also shrink svd_batch_size to fit the remaining budget.
    svd_batch_size = cfg.svd_batch_size
    if dev.type == "cuda":
        avail = nordic_llr_gpu_budget(dev)

        shape, element_bytes = tuple(KSP2.shape), KSP2.element_size()

        def _plan(budget: int) -> dict:
            return plan_nordic_llr_memory(
                shape=shape,
                kernel_size=kernel_pca,
                svd_batch_size=cfg.svd_batch_size,
                dtype_bytes=element_bytes,
                avail_bytes=budget,
                return_recon=True,
            )

        dd = prepped.dd_phase
        if dd is not None and dd.is_cuda:
            # Stay on the card only beside a pass that keeps its input there too.
            if _plan(avail - dd.untyped_storage().nbytes())["offload_data"]:
                prepped.dd_phase = offload_to_host(dd)
        del dd
        plan = _plan(avail)
        mem_est = plan["est"]
        if plan["offload_data"]:
            svd_batch_size = int(plan["svd_batch_size"])
            if cfg.verbose:
                print(
                    f"  Memory guard: LLR needs ~{mem_est['total'] / 1024**3:.2f} GiB "
                    f"but only {avail / 1024**3:.2f} GiB available."
                )
                print(
                    f"  Offloading input ({mem_est['data'] / 1024**3:.2f} GiB) to CPU; "
                    f"reducing svd_batch_size {cfg.svd_batch_size} -> {svd_batch_size}."
                )
                if not plan["fits"]:
                    print(
                        "  WARNING: resident accumulators alone exceed the memory "
                        "budget; running at minimum batch — may still OOM."
                    )
            KSP2 = offload_to_host(KSP2)
            torch.cuda.empty_cache()
    else:
        svd_batch_size, fits = nordic_llr_host_batch(
            KSP2.shape, kernel_pca, cfg.svd_batch_size, KSP2.element_size(),
            get_available_memory(dev),
        )  # fmt: skip
        if cfg.verbose and svd_batch_size < cfg.svd_batch_size:
            print(f"  Memory guard: svd_batch_size {cfg.svd_batch_size} -> {svd_batch_size}"
                  + ("" if fits else " (WARNING: even one patch overruns the RAM budget)"))  # fmt: skip

    task_frames, task_k_design = None, 0
    if cfg.task_design is not None:
        task_frames, task_k_design = task_null_frames(
            cfg.task_design,
            int(KSP2.shape[3]),
            cfg.task_polort,
            cfg.task_null_draws,
            dev,
        )

    held = [KSP2]  # one reference, so that offloading it below frees it
    del KSP2

    def _offload() -> None:
        held[0] = offload_to_host(held[0])
        if prepped.dd_phase is not None:
            prepped.dd_phase = offload_to_host(prepped.dd_phase)

    denoised, llr_stats = retry_smaller(
        lambda batch: _llr_denoise(
            held[0],
            kernel_size=kernel_pca,
            patch_overlap=max(1, cfg.patch_overlap),
            threshold_mode=prepped.threshold_mode,
            threshold_value=prepped.threshold_value,
            verbose=cfg.verbose,
            svd_batch_size=batch,
            decomp_method=cfg.decomp_method,
            device=dev,
            retain_dof=cfg.retain_dof,
            task_frames=task_frames,
            task_k_design=task_k_design,
            task_fdr_q=cfg.task_fdr_q,
        ),
        svd_batch_size,
        dev,
        before_retry=_offload,
    )
    KSP2 = held.pop()

    residual: torch.Tensor | None = None
    if cfg.save_residual_map or cfg.save_task_loss:
        # Compute on the input's device. When KSP2 was offloaded to CPU, this
        # keeps the residual (another full 4-D volume) off the GPU rather than
        # staging KSP2 back on alongside denoised — _finalize_echo handles a
        # residual that lives on a different device than denoised.
        residual = KSP2 - denoised.to(KSP2.device)
    del KSP2
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    mean_removed = float(torch.mean(llr_stats.threshold_map).item())
    if cfg.verbose:
        print(f"  Mean components removed per patch: {mean_removed:.3f}")
        if mean_removed < 0.1:
            print(
                "  WARNING: Near no-op denoising detected "
                f"(mean singular values removed per patch={mean_removed:.4f})."
            )
    return denoised, llr_stats, residual, mean_removed


def run_nordic(
    magnitude_file: str,
    phase_file: str | None,
    output_prefix: str,
    config: NordicConfig | None = None,
    device: torch.device | None = None,
) -> NordicOutputs:
    """Run NORDIC-style denoising matching NIFTI_NORDIC.m data flow."""
    cfg = config or NordicConfig()
    # Typical complex patch shapes select SVD, which PyTorch sends from MPS back
    # to CPU. Avoid paying both the fallback and transfer costs for library calls;
    # callers can still request an explicit MPS device for tall Gram-eigh patches.
    dev = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    prepped = _prepare_echo(magnitude_file, phase_file, cfg, dev, phase_on_device=True)
    denoised, llr_stats, residual, mean_removed = _llr_main_pass(prepped, cfg, dev)
    return _finalize_echo(
        prepped,
        denoised,
        llr_stats,
        residual,
        mean_removed,
        output_prefix,
        cfg,
        dev,
        magnitude_file,
        phase_file,
    )


def run_nordic_multiecho(
    magnitude_files: list[str],
    phase_files: list[str | None] | None,
    output_prefix: str,
    config: NordicConfig | None = None,
    device: torch.device | None = None,
) -> list[NordicOutputs]:
    """Multi-echo NORDIC: denoise each echo independently, guarded by a
    cross-echo signal-rescue step (see ``_llr_denoise_multiecho``).

    By default the g-factor map is estimated once on echo 1 and shared (it is
    TE-invariant coil/acceleration geometry, cleanest where signal is strongest);
    ``cfg.per_echo_gfactor`` instead estimates each echo's own g-factor for the
    case where thermal sigma is not TE-invariant. Thermal sigma is measured per
    echo either way (own noise volume, else 1.0) — sharing it is unnecessary
    because the cross-echo rescue compares scale-invariant unit temporal vectors.
    Outputs one denoised file per echo (``{prefix}_echo-NN``), each with its own
    metadata + rescue-count map. Returns one ``NordicOutputs`` per echo, in input
    order.
    """
    cfg = config or NordicConfig()
    dev = (
        device
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    E = len(magnitude_files)
    if E < 2:
        raise ValueError("run_nordic_multiecho requires >= 2 echoes")
    if phase_files is None:
        phase_files = [None] * E
    if len(phase_files) != E:
        raise ValueError(f"got {E} magnitude files but {len(phase_files)} phase files")

    # 1. Prep echo 1 fully. Its g-factor map is the default shared map; sigma is
    #    always per echo (echo 1's own here).
    p0 = _prepare_echo(magnitude_files[0], phase_files[0], cfg, dev, echo_label=" (echo 1)")
    prepped = [p0]
    shared_gfactor = None if cfg.per_echo_gfactor else p0.gfactor

    # 2. Prep echoes 2..E. Default: reuse echo 1's g-factor map (TE-invariant,
    #    fast). With per_echo_gfactor: estimate each echo's own g-factor (and so
    #    its own thermal sigma) for non-TE-invariant thermal noise. Sigma is
    #    measured per echo regardless (own noise volume, else 1.0).
    for e in range(1, E):
        prepped.append(
            _prepare_echo(
                magnitude_files[e],
                phase_files[e],
                cfg,
                dev,
                gfactor_override=shared_gfactor,
                echo_label=f" (echo {e + 1})",
            )
        )

    # 3. Memory guard: the joint pass holds E echoes' data + E recon
    #    accumulators. Offload echo data to CPU and stream patches if the
    #    estimated GPU footprint exceeds what's available (accumulators stay on
    #    GPU; the LLR's cross-device path transfers patches per batch).
    data_echoes: list[torch.Tensor] = [p.ksp2 for p in prepped]  # type: ignore[misc]
    svd_batch_size = cfg.svd_batch_size
    if dev.type == "cuda":
        avail = nordic_llr_gpu_budget(dev)
        plan = plan_nordic_llr_memory(
            shape=data_echoes[0].shape,
            kernel_size=prepped[0].kernel_pca,
            svd_batch_size=cfg.svd_batch_size,
            dtype_bytes=data_echoes[0].element_size(),
            avail_bytes=avail,
            return_recon=True,
            n_echoes=E,
        )
        mem_est = plan["est"]
        if plan["offload_data"]:
            svd_batch_size = int(plan["svd_batch_size"])
            if cfg.verbose:
                print(
                    f"  Memory guard: {E}-echo LLR estimate ~"
                    f"{mem_est['total'] / 1024**3:.2f} GiB > {avail / 1024**3:.2f} GiB; "
                    f"offloading echo data to CPU, svd_batch_size "
                    f"{cfg.svd_batch_size} -> {svd_batch_size}."
                )
                if not plan["fits"]:
                    print(
                        "  WARNING: resident accumulators alone exceed the memory "
                        "budget; running at minimum batch — may still OOM."
                    )
            data_echoes = [offload_to_host(d) for d in data_echoes]
            for p in prepped:
                p.ksp2 = None
            torch.cuda.empty_cache()
    else:
        svd_batch_size, fits = nordic_llr_host_batch(
            data_echoes[0].shape, prepped[0].kernel_pca, cfg.svd_batch_size,
            data_echoes[0].element_size(), get_available_memory(dev), n_echoes=E,
        )  # fmt: skip
        if cfg.verbose and svd_batch_size < cfg.svd_batch_size:
            print(f"  Memory guard: svd_batch_size {cfg.svd_batch_size} -> {svd_batch_size}"
                  + ("" if fits else " (WARNING: even one patch overruns the RAM budget)"))  # fmt: skip

    # 4. Joint multi-echo LLR with cross-echo rescue.
    def _offload_echoes() -> None:
        for e, p in enumerate(prepped):
            p.ksp2 = None
            data_echoes[e] = offload_to_host(data_echoes[e])

    results = retry_smaller(
        lambda batch: _llr_denoise_multiecho(
            data_echoes,
            kernel_size=prepped[0].kernel_pca,
            patch_overlap=max(1, cfg.patch_overlap),
            threshold_mode=prepped[0].threshold_mode,
            threshold_values=[p.threshold_value for p in prepped],
            rescue=cfg.rescue,
            rescue_band=cfg.rescue_band,
            rescue_alpha=cfg.rescue_alpha,
            verbose=cfg.verbose,
            svd_batch_size=batch,
            device=dev,
            retain_dof=cfg.retain_dof,
        ),
        svd_batch_size,
        dev,
        before_retry=_offload_echoes,
    )
    # Per-echo residual = original − denoised, computed before the echo data is
    # freed. Each residual goes through the same inverse transforms as the
    # denoised output in _finalize_echo, so the saved map is in native units and
    # directly comparable across echoes (a voxel correlated with its later-echo
    # counterpart in the residual flags over-removed shared signal).
    residuals: list[torch.Tensor | None] = [None] * E
    if cfg.save_residual_map or cfg.resid_qc or cfg.save_task_loss:
        for e in range(E):
            denoised_e = results[e][0]
            # Compute on the echo's own device: when the echoes were offloaded to
            # CPU this keeps E residual volumes off the GPU (the cross-echo QC and
            # _finalize_echo both follow the residual's device).
            residuals[e] = data_echoes[e] - denoised_e.to(data_echoes[e].device)
    data_echoes.clear()
    for p in prepped:
        p.ksp2 = None
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Brain mask (dilated automask on echo 1) so QC and the factor suggestion are
    # reported over the head, not out-of-head voxels where residual structure is
    # artifact-in-noise (a real effect, but not signal we removed and misleading
    # if it dominates the summary). Best-effort: fall back to whole-volume.
    brain_mask: torch.Tensor | None = None
    if cfg.resid_qc and E >= 2:
        try:
            from fastfuncstuff.processing.mask import automask

            mag0 = load_nifti(magnitude_files[0]).get_fdata(dtype=np.float32)
            mag0 = np.abs(mag0)
            mag0 = mag0.mean(-1) if mag0.ndim == 4 else mag0  # (nx, ny, nz)
            bm = automask(torch.from_numpy(mag0).float(), dilate_extra=2, verbose=False)
            brain_mask = bm.to(torch.bool).cpu()
            if not bool(brain_mask.any()):
                brain_mask = None
        except Exception as exc:  # noqa: BLE001 — QC is best-effort
            if cfg.verbose:
                print(f"  Residual QC: automask failed ({exc}); reporting whole-volume.")
            brain_mask = None

    # Voxel-wise cross-echo residual correlation QC (algorithm space). Done
    # before _finalize_echo applies per-echo inverse transforms to the residuals.
    qc_summary: dict | None = None
    if cfg.resid_qc and E >= 2:
        max_r, tstat, dof = _residual_xcorr_qc([r for r in residuals if r is not None])
        qc_summary = _save_residual_qc(
            max_r, tstat, dof, output_prefix, magnitude_files[0], cfg, brain_mask=brain_mask
        )
        if cfg.verbose and qc_summary is not None:
            where = "in-brain" if brain_mask is not None else "whole-volume"
            print(
                f"  Residual QC ({where}): {qc_summary['frac_q_lt_0.05'] * 100:.2f}% of voxels "
                f"show cross-echo residual correlation at q<0.05 (max r {qc_summary['max_r']:.3f})"
            )

    # Suggested factor_error from the per-voxel ratio maps, summarized in-brain.
    # Bidirectional but a suggestion only (never auto-applied). A global factor
    # can't be raised to satisfy the most-noise patch, so we report the two sides
    # separately: a representative decrease among the over-removed voxels and a
    # representative increase among the noise-like-kept voxels, with the fraction
    # of voxels on each side. The per-voxel _recfactor map carries the spatial
    # detail. A small deadband around 1.0 ignores no-change patches.
    rec_factor: dict | None = None
    rf_vals = [s.recfactor_map for _, s in results if s.recfactor_map is not None]
    if rf_vals:
        if brain_mask is not None:
            bm = brain_mask.to(rf_vals[0].device)
            vals = torch.cat([m[bm].flatten() for m in rf_vals])
        else:
            vals = torch.cat([m.flatten() for m in rf_vals])
        vals = vals[torch.isfinite(vals)].float()
        if vals.numel() > 0:
            fe = cfg.factor_error
            dec = vals[vals < 0.98]
            inc = vals[vals > 1.02]
            rec_factor = {
                "current": float(fe),
                "in_brain": brain_mask is not None,
                "frac_suggest_decrease": float((vals < 0.98).float().mean().item()),
                "frac_suggest_increase": float((vals > 1.02).float().mean().item()),
                "decrease_to": (
                    float(fe * torch.quantile(dec, 0.25).item()) if dec.numel() else None
                ),
                "increase_to": (
                    float(fe * torch.quantile(inc, 0.75).item()) if inc.numel() else None
                ),
            }
            if cfg.verbose:
                d, i = rec_factor["decrease_to"], rec_factor["increase_to"]
                msg = f"  Suggested factor_error (current {fe:.3f}):"
                if d is not None:
                    msg += (
                        f" lower to ~{d:.3f} over "
                        f"{rec_factor['frac_suggest_decrease'] * 100:.0f}% (over-removed)"
                    )
                if i is not None:
                    msg += (
                        f"{';' if d else ''} raise to ~{i:.3f} over "
                        f"{rec_factor['frac_suggest_increase'] * 100:.0f}% (noise-like kept)"
                    )
                if d is None and i is None:
                    msg += " no change suggested"
                print(msg)

    # 5. Finalize each echo (undo transforms + write outputs).
    outputs: list[NordicOutputs] = []
    for e in range(E):
        denoised, stats = results[e]
        mean_removed = float(torch.mean(stats.threshold_map).item())
        mean_rescued = (
            float(torch.mean(stats.rescued_map).item()) if stats.rescued_map is not None else 0.0
        )
        if cfg.verbose:
            print(
                f"  Echo {e + 1}: mean removed/patch {mean_removed:.3f}, "
                f"mean rescued/patch {mean_rescued:.4f}"
            )
        extra_meta = {
            "multiecho": {
                "echo_index": e + 1,
                "n_echoes": E,
                "rescue_enabled": bool(cfg.rescue),
                "rescue_band": cfg.rescue_band,
                "rescue_alpha": cfg.rescue_alpha,
                "mean_rescued_per_patch": mean_rescued,
                "gfactor_mode": "per-echo" if cfg.per_echo_gfactor else "shared-echo1",
                "measured_noise": float(prepped[e].measured_noise),
                "recommended_factor_error": rec_factor,
            }
        }
        if qc_summary is not None:
            extra_meta["residual_qc"] = qc_summary
        outputs.append(
            _finalize_echo(
                prepped[e],
                denoised,
                stats,
                residuals[e] if cfg.save_residual_map else None,
                mean_removed,
                f"{output_prefix}_echo-{e + 1:02d}",
                cfg,
                dev,
                magnitude_files[e],
                phase_files[e],
                extra_meta=extra_meta,
            )
        )
    return outputs
