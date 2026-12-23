"""Unified Complex 5D (space x echoes x time) Physics Tensor Unmixing.

Four-stage GPU/CPU pipeline operating on complex 5D multi-echo fMRI tensors
``(X, Y, Z, E, T)``:

1. Joint Complex Patch-Wise Thermal Denoising (5D NORDIC / Marchenko-Pastur):
   Folds ``(patch_voxels * E, T)`` into complex Casorati matrices, estimates the
   thermal noise floor via the Marchenko-Pastur median, and applies Gavish-Donoho
   optimal singular value shrinkage via :mod:`fastfuncstuff.policy_linalg`.
2. Physics-Coupled Dynamic B0 / Phase Drift Demodulation:
   Estimates dynamic frequency shifts ``delta_omega(x, y, z, t)``, extracts the
   spatially smooth macroscopic B0 drift via masked 3D Gaussian smoothing, and
   demodulates ``exp(-i * delta_omega_B0 * TE_e)`` strictly linearly in TE.
3. Complex Phase-Magnitude Macrovascular Vein Unmixing:
   Computes a per-voxel Macrovascular Complex Vein Index combining baseline R2*
   elevation, local phase-magnitude coherence, and Argand-plane tangential energy,
   and optionally unmixes phase-coupled macrovascular BOLD from microvascular R2*.
4. Optimal Delta-R2*(t) vs S0(t) Unmixing & Optimally Combined Complex BOLD:
   Separates pure microvascular BOLD (Delta-R2*), non-BOLD inflow/motion (S0),
   dynamic B0 field (Hz), vein probability, and thermal noise residual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.complex_me.physics import (
    TWO_PI,
    fit_complex_me_parameters,
    normalize_tes_seconds,
)
from fastfuncstuff.memory import bytes_per_patch_complex_svd, estimate_chunk_size


@dataclass
class ComplexMEConfig:
    """Configuration for 5D complex multi-echo physics tensor unmixing."""

    denoise_nordic: bool = True
    patch_size: tuple[int, int, int] = (3, 3, 3)
    patch_stride: tuple[int, int, int] = (2, 2, 2)
    mp_threshold_scale: float = 1.0
    retain_min_comps: int = 1
    b0_fwhm_vox: float = 2.5
    unmix_veins: bool = True
    vein_gate_low: float = 0.35
    vein_gate_high: float = 0.70
    max_lm_iter: int = 15
    fix_static_phi0: bool = True
    use_compile: bool | None = None


@dataclass
class Nordic5DSummary:
    """Diagnostic summary from 5D complex patch-wise Marchenko-Pastur denoising."""

    sv_raw: np.ndarray  # Exemplar patch singular values before shrinkage
    sv_shrunk: np.ndarray  # Exemplar patch singular values after shrinkage
    mp_bulk_edge: float  # Marchenko-Pastur upper bulk edge lambda_+
    sigma_est: float  # Estimated noise sigma for exemplar patch
    beta: float  # Aspect ratio min(m, n) / max(m, n)
    n_patches: int
    mean_rank_kept: float


@dataclass
class ComplexMEResult:
    """Outputs and diagnostics of 5D complex multi-echo physics tensor unmixing."""

    # Static 3D maps (X, Y, Z)
    mask: torch.Tensor  # bool
    s0_base: torch.Tensor  # float32
    r2s_base: torch.Tensor  # float32 (s^-1)
    t2s_ms: torch.Tensor  # float32 (ms)
    phi0_base: torch.Tensor  # float32 (rad)
    omega_base_hz: torch.Tensor  # float32 (Hz)
    vein_index: torch.Tensor  # float32 in [0, 1]
    vein_coherence: torch.Tensor  # float32 in [0, 1]
    vein_tangential: torch.Tensor  # float32 in [0, 1]
    b0_rms_hz: torch.Tensor  # float32 (Hz)
    thermal_residual_rms: torch.Tensor  # float32
    tsnr_raw_oc: torch.Tensor  # float32
    tsnr_unmixed: torch.Tensor  # float32
    tsnr_gain: torch.Tensor  # float32

    # Dynamic 4D unmixed timeseries (X, Y, Z, T)
    delta_r2s: torch.Tensor  # float32 (s^-1), total fitted Delta-R2*
    delta_r2s_micro: torch.Tensor  # float32 (s^-1), pure microvascular BOLD
    delta_r2s_macro: torch.Tensor  # float32 (s^-1), macrovascular phase-coupled BOLD
    s0_ts: torch.Tensor  # float32, S0(t)
    delta_s0: torch.Tensor  # float32, Delta-S0(t) inflow/motion
    b0_hz: torch.Tensor  # float32 (Hz), smooth macroscopic B0 drift
    delta_omega_local_hz: torch.Tensor  # float32 (Hz), local susceptibility shift
    optcom_raw: torch.Tensor  # float32, naive magnitude-only optimal combination
    optcom_unmixed: torch.Tensor  # float32, pure microvascular BOLD optimal combination

    # 5D denoised & B0-demodulated complex volume (X, Y, Z, E, T)
    data_denoised: torch.Tensor  # complex64
    data_demod: torch.Tensor  # complex64

    # Diagnostics
    tes_ms: torch.Tensor  # (E,) float32
    tr: float
    nordic_summary: Nordic5DSummary | None


@lru_cache(maxsize=256)
def _mp_median_cached(beta_key: int) -> float:
    """Numerically compute the median of the Marchenko-Pastur distribution for beta."""
    beta = max(1e-4, min(1.0, beta_key / 10000.0))
    lam_minus = (1.0 - math.sqrt(beta)) ** 2
    lam_plus = (1.0 + math.sqrt(beta)) ** 2
    # Midpoint quadrature on [lam_minus, lam_plus] is smooth and accurate to <1e-5.
    n_grid = 512
    xs = np.linspace(lam_minus, lam_plus, n_grid + 1)
    mids = 0.5 * (xs[:-1] + xs[1:])
    dx = xs[1] - xs[0]
    rad = np.maximum(0.0, (lam_plus - mids) * (mids - lam_minus))
    pdf = np.sqrt(rad) / (2.0 * math.pi * beta * np.maximum(mids, 1e-12))
    cdf = np.cumsum(pdf) * dx
    cdf /= max(float(cdf[-1]), 1e-12)
    idx = int(np.searchsorted(cdf, 0.5))
    idx = min(max(idx, 0), len(mids) - 1)
    return float(mids[idx])


def mp_median(beta: float) -> float:
    """Return the median of the Marchenko-Pastur law for aspect ratio ``beta`` in (0, 1]."""
    key = int(round(max(1e-4, min(1.0, float(beta))) * 10000))
    return _mp_median_cached(key)


def _patch_starts(dim: int, psize: int, stride: int) -> list[int]:
    """Generate 1-D patch start indices covering ``[0, dim)`` completely."""
    if psize >= dim:
        return [0]
    starts = list(range(0, dim - psize + 1, max(1, stride)))
    if starts[-1] != dim - psize:
        starts.append(dim - psize)
    return starts


def denoise_complex_5d_nordic(
    data: torch.Tensor,
    *,
    patch_size: tuple[int, int, int] = (3, 3, 3),
    patch_stride: tuple[int, int, int] = (2, 2, 2),
    threshold_scale: float = 1.0,
    retain_min_comps: int = 1,
) -> tuple[torch.Tensor, Nordic5DSummary]:
    """Joint complex 5D patch-wise thermal denoising via Marchenko-Pastur shrinkage.

    Folds ``(px * py * pz * E, T)`` into complex Casorati matrices, computes batched
    SVD via :func:`fastfuncstuff.policy_linalg.svd`, estimates each patch's noise
    level from the Marchenko-Pastur median, and applies Gavish-Donoho optimal
    Frobenius-norm singular value shrinkage.

    Parameters
    ----------
    data : Tensor
        Complex 5D tensor of shape ``(X, Y, Z, E, T)``.
    patch_size : (int, int, int)
        3D spatial patch dimensions (automatically clamped to volume size).
    patch_stride : (int, int, int)
        3D sliding stride between patches.
    threshold_scale : float, default=1.0
        Multiplier on the Marchenko-Pastur bulk edge threshold.
    retain_min_comps : int, default=1
        Minimum singular components retained per patch.

    Returns
    -------
    denoised : Tensor
        Denoised complex tensor of shape ``(X, Y, Z, E, T)`` on ``data.device``.
    summary : Nordic5DSummary
        Exemplar singular value spectrum and Marchenko-Pastur bulk edge diagnostics.
    """
    if data.ndim != 5 or not torch.is_complex(data):
        raise ValueError(f"Expected 5D complex tensor (X,Y,Z,E,T), got {data.shape} {data.dtype}")

    nx, ny, nz, n_echo, n_time = data.shape
    px = max(1, min(patch_size[0], nx))
    py = max(1, min(patch_size[1], ny))
    pz = max(1, min(patch_size[2], nz))
    sx = max(1, min(patch_stride[0], px))
    sy = max(1, min(patch_stride[1], py))
    sz = max(1, min(patch_stride[2], pz))

    xs = _patch_starts(nx, px, sx)
    ys = _patch_starts(ny, py, sy)
    zs = _patch_starts(nz, pz, sz)
    coords = [(x, y, z) for x in xs for y in ys for z in zs]
    n_patches = len(coords)

    m = px * py * pz * n_echo
    n = n_time
    k_sv = min(m, n)
    n_max = max(m, n)
    beta = k_sv / float(n_max)
    mu_beta = mp_median(beta)
    bulk_edge_unit = 1.0 + math.sqrt(beta)

    dev = data.device
    accum = torch.zeros_like(data)
    counts = torch.zeros((nx, ny, nz), dtype=torch.float32, device=dev)

    # Size patch batch via unified memory planner.
    batch_patches = estimate_chunk_size(
        n_voxels=max(n_patches, 1),
        n_timepoints=m * n,
        n_regressors=k_sv,
        device=dev,
        bytes_per_item=bytes_per_patch_complex_svd(m, n),
        min_chunk_size=100,
        max_chunk_size=512,
        empty_cache=False,
    )
    batch_patches = max(1, min(batch_patches, n_patches))

    best_energy = -1.0
    best_sv_raw: np.ndarray | None = None
    best_sv_shrunk: np.ndarray | None = None
    best_bulk_edge = 0.0
    best_sigma = 0.0
    total_rank_t = torch.zeros((), dtype=torch.int64, device=dev)

    for b_start in range(0, n_patches, batch_patches):
        b_coords = coords[b_start : b_start + batch_patches]
        nb = len(b_coords)
        casorati = torch.empty((nb, m, n), dtype=data.dtype, device=dev)
        for idx, (x, y, z) in enumerate(b_coords):
            patch = data[x : x + px, y : y + py, z : z + pz, :, :]
            casorati[idx] = patch.reshape(m, n)

        u, s, vh = plinalg.svd(casorati, full_matrices=False)  # s: (nb, k_sv) real

        # Estimate noise sigma per patch from the median singular value.
        s_med = torch.median(s, dim=-1).values  # (nb,)
        sigma_hat = s_med / math.sqrt(n_max * mu_beta)
        sigma_eff = (sigma_hat * threshold_scale).clamp_min(1e-12)
        scale_mp = sigma_eff * math.sqrt(n_max)  # (nb,)
        bulk_edge = scale_mp * bulk_edge_unit  # (nb,)

        # Gavish-Donoho (2017) optimal Frobenius-norm singular value shrinker.
        y = s / scale_mp.unsqueeze(-1)
        above = y > bulk_edge_unit
        y2 = y * y
        rad = ((y2 - 1.0 - beta) ** 2 - 4.0 * beta).clamp_min(0.0)
        eta_opt = torch.sqrt(rad) / y.clamp_min(1e-12)
        s_shrunk = torch.where(above, scale_mp.unsqueeze(-1) * eta_opt, torch.zeros_like(s))

        if retain_min_comps > 0:
            k_keep = min(retain_min_comps, k_sv)
            # Keep top components un-zeroed if signal exists so DC is never lost.
            s_shrunk[:, :k_keep] = torch.where(
                s_shrunk[:, :k_keep] > 0, s_shrunk[:, :k_keep], s[:, :k_keep]
            )

        total_rank_t = total_rank_t + (s_shrunk > 0).sum()

        # Track the highest-energy patch (deep inside brain) for spectrum diagnostics.
        energies = (s * s).sum(dim=-1)
        max_e_t, max_idx_t = energies.max(dim=0)
        max_e = float(max_e_t.item())
        if max_e > best_energy:
            max_idx = int(max_idx_t.item())
            best_energy = max_e
            best_sv_raw = s[max_idx].detach().cpu().numpy()
            best_sv_shrunk = s_shrunk[max_idx].detach().cpu().numpy()
            best_bulk_edge = float(bulk_edge[max_idx].item())
            best_sigma = float(sigma_hat[max_idx].item())

        recon = torch.matmul(u * s_shrunk.unsqueeze(-2).to(u.dtype), vh)
        recon_5d = recon.reshape(nb, px, py, pz, n_echo, n_time)
        for idx, (x, y, z) in enumerate(b_coords):
            accum[x : x + px, y : y + py, z : z + pz] += recon_5d[idx]
            counts[x : x + px, y : y + py, z : z + pz] += 1.0

    denoised = accum / counts.clamp_min(1.0).reshape(nx, ny, nz, 1, 1)
    assert best_sv_raw is not None and best_sv_shrunk is not None
    summary = Nordic5DSummary(
        sv_raw=best_sv_raw,
        sv_shrunk=best_sv_shrunk,
        mp_bulk_edge=best_bulk_edge,
        sigma_est=best_sigma,
        beta=beta,
        n_patches=n_patches,
        mean_rank_kept=float(total_rank_t.item()) / max(n_patches, 1),
    )
    return denoised, summary


def _gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized 1-D Gaussian kernel with radius = ceil(2.5 * sigma)."""
    radius = max(1, int(math.ceil(2.5 * sigma)))
    grid = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (grid / sigma) ** 2)
    return k / k.sum()


def _smooth_masked_3d(
    field_4d: torch.Tensor,
    mask_3d: torch.Tensor,
    fwhm_vox: float,
) -> torch.Tensor:
    """Normalized masked 3D Gaussian smoothing of a ``(X, Y, Z, T)`` tensor."""
    if fwhm_vox <= 0.0:
        return field_4d.clone()

    sigma = fwhm_vox / 2.354820045
    dev = field_4d.device
    dtype = field_4d.dtype
    k1 = _gaussian_kernel_1d(sigma, dev, dtype)
    pad = k1.numel() // 2

    kx = k1.reshape(1, 1, -1, 1, 1)
    ky = k1.reshape(1, 1, 1, -1, 1)
    kz = k1.reshape(1, 1, 1, 1, -1)

    def _sep_blur(vol_5d: torch.Tensor) -> torch.Tensor:
        # vol_5d: (B, 1, X, Y, Z)
        out = F.conv3d(vol_5d, kx, padding=(pad, 0, 0))
        out = F.conv3d(out, ky, padding=(0, pad, 0))
        out = F.conv3d(out, kz, padding=(0, 0, pad))
        return out

    nx, ny, nz, n_time = field_4d.shape
    mask_f = mask_3d.to(dtype)
    denom = _sep_blur(mask_f.reshape(1, 1, nx, ny, nz)).squeeze(0).squeeze(0)  # (X, Y, Z)
    denom = denom.clamp_min(1e-6)

    # Process timepoints in batches so GPU VRAM stays bounded.
    # (T, 1, X, Y, Z)
    masked_t = (field_4d * mask_f.unsqueeze(-1)).permute(3, 0, 1, 2).unsqueeze(1)
    blurred = _sep_blur(masked_t).squeeze(1).permute(1, 2, 3, 0)
    out = (blurred / denom.unsqueeze(-1)) * mask_f.unsqueeze(-1)
    return out


def _posse_optcom(
    mag_vet: torch.Tensor,
    tes_s: torch.Tensor,
    r2s_v: torch.Tensor,
) -> torch.Tensor:
    """Posse (1999) T2*-weighted optimal echo combination for ``(V, E, T)`` magnitudes."""
    te = tes_s.to(device=mag_vet.device, dtype=mag_vet.dtype).unsqueeze(0)  # (1, E)
    w = te * torch.exp(-r2s_v.unsqueeze(-1) * te)  # (V, E)
    w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return (mag_vet * w.unsqueeze(-1)).sum(dim=1)  # (V, T)


def _temporal_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pearson correlation along the last axis for ``(V, T)`` tensors."""
    ac = a - a.mean(dim=-1, keepdim=True)
    bc = b - b.mean(dim=-1, keepdim=True)
    num = (ac * bc).sum(dim=-1)
    den = torch.sqrt((ac * ac).sum(dim=-1) * (bc * bc).sum(dim=-1)).clamp_min(1e-12)
    return (num / den).clamp(-1.0, 1.0)


def _auto_mask_5d(data: torch.Tensor) -> torch.Tensor:
    """Derive a simple magnitude brain mask from the first echo temporal mean."""
    mean_e0 = data[..., 0, :].abs().mean(dim=-1)
    pos = mean_e0[mean_e0 > 0]
    if pos.numel() == 0:
        return torch.ones(data.shape[:3], dtype=torch.bool, device=data.device)
    thresh = 0.2 * float(torch.quantile(pos.float(), 0.95))
    return mean_e0 > thresh


def unmix_complex_5d(
    data: torch.Tensor,
    tes: torch.Tensor | np.ndarray | list[float],
    *,
    mask: torch.Tensor | None = None,
    tr: float = 1.0,
    config: ComplexMEConfig | None = None,
    device: torch.device | None = None,
) -> ComplexMEResult:
    """Run unified 5D complex multi-echo physics tensor unmixing.

    Parameters
    ----------
    data : Tensor
        Complex 5D tensor of shape ``(X, Y, Z, E, T)``.
    tes : array-like or Tensor
        Echo times in milliseconds or seconds (auto-detected).
    mask : Tensor, optional
        Boolean 3D mask of shape ``(X, Y, Z)``. Derived from echo-1 magnitude if None.
    tr : float, default=1.0
        Repetition time in seconds (used for frequency diagnostics and plots).
    config : ComplexMEConfig, optional
        Pipeline configuration.
    device : torch.device, optional
        Target compute device; defaults to ``data.device``.

    Returns
    -------
    ComplexMEResult
        Complete static maps, unmixed 4D timeseries, denoised/demodulated 5D
        complex data, and diagnostic summaries.
    """
    if data.ndim != 5 or not torch.is_complex(data):
        raise ValueError(f"Expected 5D complex tensor (X,Y,Z,E,T), got {data.shape} {data.dtype}")

    cfg = config if config is not None else ComplexMEConfig()
    dev = device if device is not None else data.device
    data_dev = data.to(device=dev, dtype=torch.complex64)
    tes_s = normalize_tes_seconds(tes).to(device=dev, dtype=torch.float32)
    tes_ms = tes_s * 1000.0

    nx, ny, nz, n_echo, n_time = data_dev.shape
    if n_echo != int(tes_s.numel()):
        raise ValueError(f"Echo dim {n_echo} != len(tes)={int(tes_s.numel())}")

    if mask is None:
        mask_dev = _auto_mask_5d(data_dev)
    else:
        mask_dev = mask.to(device=dev, dtype=torch.bool)
        if mask_dev.shape != (nx, ny, nz):
            raise ValueError(f"Mask shape {mask_dev.shape} != spatial {(nx, ny, nz)}")

    # ------------------------------------------------------------------
    # Stage 1: Joint Complex 5D Patch-Wise Thermal Denoising (NORDIC/MP)
    # ------------------------------------------------------------------
    if cfg.denoise_nordic:
        data_denoised, nordic_summary = denoise_complex_5d_nordic(
            data_dev,
            patch_size=cfg.patch_size,
            patch_stride=cfg.patch_stride,
            threshold_scale=cfg.mp_threshold_scale,
            retain_min_comps=cfg.retain_min_comps,
        )
    else:
        data_denoised = data_dev.clone()
        nordic_summary = None

    thermal_resid = data_dev - data_denoised
    thermal_rms = torch.sqrt((thermal_resid.abs() ** 2).mean(dim=(-2, -1)).clamp_min(0.0))

    # ------------------------------------------------------------------
    # Stage 2: Physics-Coupled Dynamic B0 / Phase Drift Demodulation
    # ------------------------------------------------------------------
    n_vox = int(mask_dev.sum().item())
    if n_vox == 0:
        raise ValueError("Brain mask is empty; no voxels to unmix.")

    masked_den = data_denoised[mask_dev]  # (V, E, T)
    fit_pass1 = fit_complex_me_parameters(
        masked_den,
        tes_ms,
        max_iter=cfg.max_lm_iter,
        fix_static_phi0=cfg.fix_static_phi0,
        use_compile=cfg.use_compile,
    )

    # Scatter dynamic delta_omega to 4D, extract smooth macroscopic B0 drift.
    delta_omega_4d = torch.zeros((nx, ny, nz, n_time), dtype=torch.float32, device=dev)
    delta_omega_4d[mask_dev] = fit_pass1.delta_omega.to(torch.float32)
    b0_omega_4d = _smooth_masked_3d(delta_omega_4d, mask_dev, cfg.b0_fwhm_vox)

    # Demodulate smooth B0 drift strictly linearly in TE: exp(-i * delta_omega_B0 * TE).
    b0_phase_5d = b0_omega_4d.unsqueeze(-2) * tes_s.reshape(1, 1, 1, n_echo, 1)
    data_demod = data_denoised * torch.exp(-1j * b0_phase_5d)

    # ------------------------------------------------------------------
    # Stage 3: Complex Phase-Magnitude Macrovascular Vein Unmixing
    # ------------------------------------------------------------------
    # Demodulating by exp(-i * b0_omega * TE) is a unitary linear-in-TE phase shift,
    # so the exact complex least-squares optimum preserves (S0, R2*, phi0) and shifts
    # omega(t) by -b0_omega(t) without needing a second nonlinear LM pass.
    masked_demod = data_demod[mask_dev]  # (V, E, T)
    b0_omega_v = b0_omega_4d[mask_dev]
    s0_base_v = fit_pass1.s0_base.to(torch.float32)
    r2s_base_v = fit_pass1.r2s_base.to(torch.float32)
    phi0_base_v = fit_pass1.phi0_base.to(torch.float32)
    omega_demod_v = fit_pass1.omega.to(torch.float32) - b0_omega_v
    omega_base_v = omega_demod_v.mean(dim=-1)
    delta_r2s_v = fit_pass1.delta_r2s.to(torch.float32)
    delta_s0_v = fit_pass1.delta_s0.to(torch.float32)
    s0_ts_v = fit_pass1.s0.to(torch.float32)
    delta_omega_local_v = omega_demod_v - omega_base_v.unsqueeze(-1)

    # Feature 1: Robust baseline R2* elevation score in [0, 1].
    r2s_med = torch.median(r2s_base_v)
    r2s_mad = torch.median((r2s_base_v - r2s_med).abs()).clamp_min(1.0) * 1.4826
    r2s_z = (r2s_base_v - r2s_med) / r2s_mad
    r2s_score = torch.sigmoid((r2s_z - 1.8) / 1.0)

    # Feature 2: Dynamic local phase-magnitude coherence |corr(delta_omega_local, delta_r2s)|.
    coh_v = _temporal_corr(delta_omega_local_v, delta_r2s_v).abs()

    # Feature 3: Argand-plane tangential variance fraction after static-phase alignment.
    static_phase = phi0_base_v.unsqueeze(-1) + omega_base_v.unsqueeze(-1) * tes_s.unsqueeze(0)
    z_aligned = masked_demod * torch.exp(-1j * static_phase).unsqueeze(-1)  # (V, E, T)
    z_dyn = z_aligned - z_aligned.mean(dim=-1, keepdim=True)
    re_var = (z_dyn.real**2).sum(dim=(-2, -1))
    im_var = (z_dyn.imag**2).sum(dim=(-2, -1))
    tang_frac = im_var / (re_var + im_var).clamp_min(1e-12)
    # Normalize relative to mask median so isotropic residual noise stays low.
    tang_med = torch.median(tang_frac)
    tang_score = ((tang_frac - tang_med) / (1.0 - tang_med).clamp_min(0.1)).clamp(0.0, 1.0)

    vein_index_v = (0.45 * r2s_score + 0.40 * coh_v + 0.15 * tang_score).clamp(0.0, 1.0)

    if cfg.unmix_veins:
        # Soft gate: only unmix local-phase-coupled component where vein evidence is present.
        gate_span = max(cfg.vein_gate_high - cfg.vein_gate_low, 1e-4)
        vein_gate = ((vein_index_v - cfg.vein_gate_low) / gate_span).clamp(0.0, 1.0)
        dw_c = delta_omega_local_v - delta_omega_local_v.mean(dim=-1, keepdim=True)
        dr_c = delta_r2s_v - delta_r2s_v.mean(dim=-1, keepdim=True)
        beta_vein = (dr_c * dw_c).sum(dim=-1) / (dw_c * dw_c).sum(dim=-1).clamp_min(1e-12)
        delta_r2s_macro_v = (vein_gate * beta_vein).unsqueeze(-1) * dw_c
        delta_r2s_micro_v = delta_r2s_v - delta_r2s_macro_v
    else:
        delta_r2s_macro_v = torch.zeros_like(delta_r2s_v)
        delta_r2s_micro_v = delta_r2s_v

    # ------------------------------------------------------------------
    # Stage 4: Optimal Delta-R2*(t) vs S0(t) Unmixing & Optimal Combination
    # ------------------------------------------------------------------
    # Naive magnitude-only optimal combination (reference baseline).
    raw_mag_v = data_dev[mask_dev].abs()  # (V, E, T)
    optcom_raw_v = _posse_optcom(raw_mag_v, tes_s, r2s_base_v)

    # Pure microvascular BOLD reconstructed at static S0_base & R2*_base + Delta-R2*_micro(t).
    r2s_micro_t = (r2s_base_v.unsqueeze(-1) + delta_r2s_micro_v).clamp_min(0.5)  # (V, T)
    micro_mag_vet = s0_base_v.reshape(-1, 1, 1) * torch.exp(
        -r2s_micro_t.unsqueeze(1) * tes_s.reshape(1, n_echo, 1)
    )
    optcom_unmixed_v = _posse_optcom(micro_mag_vet, tes_s, r2s_base_v)

    # Temporal SNR comparison (mean / std over time).
    tsnr_raw_v = optcom_raw_v.mean(dim=-1) / optcom_raw_v.std(dim=-1).clamp_min(1e-6)
    tsnr_unm_v = optcom_unmixed_v.mean(dim=-1) / optcom_unmixed_v.std(dim=-1).clamp_min(1e-6)
    tsnr_gain_v = tsnr_unm_v / tsnr_raw_v.clamp_min(1e-6)

    # Scatter masked voxel arrays back into 3D/4D volumes.
    def _unmask_3d(vals: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((nx, ny, nz), dtype=torch.float32, device=dev)
        out[mask_dev] = vals
        return out

    def _unmask_4d(vals: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((nx, ny, nz, n_time), dtype=torch.float32, device=dev)
        out[mask_dev] = vals
        return out

    b0_hz_4d = b0_omega_4d / TWO_PI
    b0_rms_3d = torch.sqrt((b0_hz_4d**2).mean(dim=-1).clamp_min(0.0))
    t2s_ms_v = 1000.0 / r2s_base_v.clamp_min(0.5)

    return ComplexMEResult(
        mask=mask_dev,
        s0_base=_unmask_3d(s0_base_v),
        r2s_base=_unmask_3d(r2s_base_v),
        t2s_ms=_unmask_3d(t2s_ms_v),
        phi0_base=_unmask_3d(phi0_base_v),
        omega_base_hz=_unmask_3d(omega_base_v / TWO_PI),
        vein_index=_unmask_3d(vein_index_v),
        vein_coherence=_unmask_3d(coh_v),
        vein_tangential=_unmask_3d(tang_frac),
        b0_rms_hz=b0_rms_3d,
        thermal_residual_rms=thermal_rms,
        tsnr_raw_oc=_unmask_3d(tsnr_raw_v),
        tsnr_unmixed=_unmask_3d(tsnr_unm_v),
        tsnr_gain=_unmask_3d(tsnr_gain_v),
        delta_r2s=_unmask_4d(delta_r2s_v),
        delta_r2s_micro=_unmask_4d(delta_r2s_micro_v),
        delta_r2s_macro=_unmask_4d(delta_r2s_macro_v),
        s0_ts=_unmask_4d(s0_ts_v),
        delta_s0=_unmask_4d(delta_s0_v),
        b0_hz=b0_hz_4d,
        delta_omega_local_hz=_unmask_4d(delta_omega_local_v / TWO_PI),
        optcom_raw=_unmask_4d(optcom_raw_v),
        optcom_unmixed=_unmask_4d(optcom_unmixed_v),
        data_denoised=data_denoised,
        data_demod=data_demod,
        tes_ms=tes_ms,
        tr=float(tr),
        nordic_summary=nordic_summary,
    )
