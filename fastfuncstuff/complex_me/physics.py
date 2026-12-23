"""Complex multi-echo forward physics model, nonlinear solver, and synthetic generator.

Models the exact complex gradient-echo signal across echo times TE_e and time t:

    S(t, TE_e) = S0(t) * exp(-TE_e * R2*(t)) * exp(i * (phi0 + omega(t) * TE_e))

where:
- S0(t)    : proton density / inflow / motion amplitude (> 0)
- R2*(t)   : transverse relaxation rate in s^-1 (T2* = 1 / R2*)
- phi0     : static transmit/receive phase offset in radians
- omega(t) : angular frequency offset in rad/s (f(t) = omega(t) / (2 * pi) in Hz)

The Gauss-Newton normal matrix H = Re(J^H J) for this complex model is *exact*
block-diagonal between the magnitude parameters (S0, R2*) and the phase parameters
(phi0, omega), because dS/d(S0, R2*) are real multiples of S while dS/d(phi0, omega)
are pure imaginary multiples of S. Solving two closed-form 2x2 Levenberg-Marquardt
systems per iteration avoids LAPACK overhead, runs identically on GPU and CPU, and
recovers parameters without phase-unwrapping failures even when omega * TE wraps
past +-pi.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from fastfuncstuff._compile import safe_compile
from fastfuncstuff.memory import bytes_per_voxel_decay_fit, estimate_chunk_size
from fastfuncstuff.utils import linalg_device

TWO_PI = 2.0 * math.pi
_COMPILE_MIN_CUDA = 4096
_COMPILE_MIN_CPU = 16384


def normalize_tes_seconds(tes: torch.Tensor | np.ndarray | list[float]) -> torch.Tensor:
    """Convert echo times (ms or s) to a 1-D ascending float64 tensor in seconds."""
    if isinstance(tes, torch.Tensor):
        # Move off accelerator before promoting to float64 (MPS safety rule).
        t = tes.detach().to("cpu").to(torch.float64).reshape(-1)
    else:
        t = torch.as_tensor(tes, dtype=torch.float64).reshape(-1)
    if t.numel() < 2:
        raise ValueError(f"At least 2 echoes are required, got {t.numel()}")
    if torch.any(t <= 0):
        raise ValueError("Echo times must be strictly positive")
    if float(t.max()) > 1.0:
        t = t / 1000.0
    if torch.any(torch.diff(t) <= 0):
        raise ValueError("Echo times must be strictly ascending")
    return t


def complex_me_forward(
    s0: torch.Tensor,
    r2s: torch.Tensor,
    phi0: torch.Tensor,
    omega: torch.Tensor,
    tes_s: torch.Tensor,
) -> torch.Tensor:
    """Evaluate S(TE) = S0 * exp(-TE * R2*) * exp(i * (phi0 + omega * TE)).

    Parameters
    ----------
    s0, r2s, phi0, omega : Tensor
        Parameters of broadcastable shape ``(...,)`` (no echo axis).
    tes_s : Tensor
        Echo times in seconds, shape ``(E,)``.

    Returns
    -------
    Tensor
        Complex signal of shape ``(..., E)``.
    """
    te = tes_s.to(device=s0.device, dtype=s0.dtype)
    mag = s0.unsqueeze(-1) * torch.exp(-r2s.unsqueeze(-1) * te)
    phase = phi0.unsqueeze(-1) + omega.unsqueeze(-1) * te
    return torch.polar(mag, phase)


@dataclass
class ComplexMEFit:
    """Joint static + dynamic complex multi-echo parameter estimates."""

    s0_base: torch.Tensor  # (...,)
    r2s_base: torch.Tensor  # (...,) s^-1
    phi0_base: torch.Tensor  # (...,) rad in (-pi, pi]
    omega_base: torch.Tensor  # (...,) rad/s
    s0: torch.Tensor  # (..., T)
    r2s: torch.Tensor  # (..., T) s^-1
    omega: torch.Tensor  # (..., T) rad/s
    delta_s0: torch.Tensor  # (..., T)
    delta_r2s: torch.Tensor  # (..., T) s^-1
    delta_omega: torch.Tensor  # (..., T) rad/s
    residual_rms: torch.Tensor  # (...,)


def _wrap_angle(phi: torch.Tensor) -> torch.Tensor:
    """Wrap angles into (-pi, pi]."""
    return torch.atan2(torch.sin(phi), torch.cos(phi))


def _solve_2x2_spd(
    h00: torch.Tensor,
    h01: torch.Tensor,
    h11: torch.Tensor,
    g0: torch.Tensor,
    g1: torch.Tensor,
    lam: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve damped 2x2 symmetric system (H + lam * diag(H) + eps*I) * d = -g."""
    eps = 1e-12
    d00 = h00 * (1.0 + lam) + eps
    d11 = h11 * (1.0 + lam) + eps
    det = d00 * d11 - h01 * h01
    det = torch.where(det.abs() < 1e-24, torch.full_like(det, 1e-24), det)
    step0 = -(d11 * g0 - h01 * g1) / det
    step1 = -(-h01 * g0 + d00 * g1) / det
    return step0, step1


def _init_complex_me_chunk(
    z: torch.Tensor,
    tes_s: torch.Tensor,
    r2s_bounds: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form complex echo-ratio + weighted log-linear initialization.

    Parameters
    ----------
    z : Tensor
        Complex data of shape ``(N, E)`` in complex128.
    tes_s : Tensor
        Echo times in seconds, shape ``(E,)`` in float64.
    r2s_bounds : (float, float)
        Lower and upper bounds for R2* in s^-1.

    Returns
    -------
    s0, r2s, phi0, omega : Tensor of shape ``(N,)`` in float64.
    """
    eps = 1e-12
    # Complex conjugate echo-pair ratios avoid phase-unwrapping failures as long
    # as |omega * dTE| < pi, even when omega * TE_max wraps well past +-pi.
    dte = torch.diff(tes_s)  # (E-1,)
    cross = z[:, 1:] * z[:, :-1].conj()  # (N, E-1)
    weights_c = cross.abs()
    omega_pairs = torch.angle(cross) / dte.unsqueeze(0)
    w_sum = weights_c.sum(dim=-1).clamp_min(eps)
    omega = (weights_c * omega_pairs).sum(dim=-1) / w_sum

    # Demodulate linear phase across echoes to recover static phi0 without ambiguity.
    angle = omega.unsqueeze(-1) * tes_s.unsqueeze(0)
    demod = z * torch.complex(torch.cos(angle), -torch.sin(angle))
    phi0 = torch.angle(demod.sum(dim=-1))

    # Magnitude-squared weighted log-linear regression for (S0, R2*).
    mag = z.abs().clamp_min(eps)
    log_mag = torch.log(mag)
    w = mag * mag
    w_tot = w.sum(dim=-1, keepdim=True).clamp_min(eps)
    t_bar = (w * tes_s.unsqueeze(0)).sum(dim=-1, keepdim=True) / w_tot
    y_bar = (w * log_mag).sum(dim=-1, keepdim=True) / w_tot
    dt = tes_s.unsqueeze(0) - t_bar
    dy = log_mag - y_bar
    denom = (w * dt * dt).sum(dim=-1).clamp_min(eps)
    r2s = -(w * dt * dy).sum(dim=-1) / denom
    r2s = r2s.clamp(min=r2s_bounds[0], max=r2s_bounds[1])
    s0 = torch.exp((y_bar.squeeze(-1) + r2s * t_bar.squeeze(-1)).clamp(min=-20.0, max=20.0))
    return s0, r2s, phi0, omega


def _lm_cost(
    z_re: torch.Tensor,
    z_im: torch.Tensor,
    te: torch.Tensor,
    s0: torch.Tensor,
    r2s: torch.Tensor,
    phi0: torch.Tensor,
    omega: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate complex ME phasor-rotated residual and cost using real arithmetic."""
    decay = torch.exp(-r2s.unsqueeze(-1) * te)
    amp = s0.unsqueeze(-1) * decay
    psi = phi0.unsqueeze(-1) + omega.unsqueeze(-1) * te
    cos_psi = torch.cos(psi)
    sin_psi = torch.sin(psi)
    # Rotate residual into the local phasor frame: p = amp - z * exp(-i * psi).
    z_rot_re = z_re * cos_psi + z_im * sin_psi
    z_rot_im = z_im * cos_psi - z_re * sin_psi
    p_re = amp - z_rot_re
    p_im = -z_rot_im
    rss = 0.5 * (p_re * p_re + p_im * p_im).sum(dim=-1)
    return rss, decay, amp, p_re, p_im


def _lm_step_free(
    z_re: torch.Tensor,
    z_im: torch.Tensor,
    te: torch.Tensor,
    te_max: torch.Tensor,
    s0: torch.Tensor,
    r2s: torch.Tensor,
    phi0: torch.Tensor,
    omega: torch.Tensor,
    rss: torch.Tensor,
    decay: torch.Tensor,
    amp: torch.Tensor,
    p_re: torch.Tensor,
    p_im: torch.Tensor,
    lam: torch.Tensor,
    r2s_min: float,
    r2s_max: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Single block-diagonal LM iteration updating (s0, r2s, phi0, omega)."""
    s0_min = 1e-8
    dec2 = decay * decay
    amp2 = amp * amp
    te_amp = te * amp

    # Magnitude block H_mag (2x2) and gradient g_mag.
    h_ss = dec2.sum(dim=-1)
    h_sr = -(te_amp * decay).sum(dim=-1)
    h_rr = (te_amp * te_amp).sum(dim=-1)
    g_s = (decay * p_re).sum(dim=-1)
    g_r = -(te_amp * p_re).sum(dim=-1)
    ds0, dr2s = _solve_2x2_spd(h_ss, h_sr, h_rr, g_s, g_r, lam)

    # Phase block H_phase (2x2) and gradient g_phase (h_ww == h_rr).
    h_pp = amp2.sum(dim=-1)
    h_pw = (te_amp * amp).sum(dim=-1)
    g_p = (amp * p_im).sum(dim=-1)
    g_w = (te_amp * p_im).sum(dim=-1)
    dphi0, domega = _solve_2x2_spd(h_pp, h_pw, h_rr, g_p, g_w, lam)

    cand_s0 = (s0 + ds0).clamp_min(s0_min)
    cand_r2s = (r2s + dr2s).clamp(min=r2s_min, max=r2s_max)
    cand_phi0 = _wrap_angle(phi0 + dphi0)
    cand_omega = omega + domega

    cand_rss, cand_decay, cand_amp, cand_pre, cand_pim = _lm_cost(
        z_re, z_im, te, cand_s0, cand_r2s, cand_phi0, cand_omega
    )
    improved = cand_rss < rss

    s0 = torch.where(improved, cand_s0, s0)
    r2s = torch.where(improved, cand_r2s, r2s)
    phi0 = torch.where(improved, cand_phi0, phi0)
    omega = torch.where(improved, cand_omega, omega)
    rss = torch.where(improved, cand_rss, rss)

    imp_e = improved.unsqueeze(-1)
    decay = torch.where(imp_e, cand_decay, decay)
    amp = torch.where(imp_e, cand_amp, amp)
    p_re = torch.where(imp_e, cand_pre, p_re)
    p_im = torch.where(imp_e, cand_pim, p_im)

    lam = torch.where(improved, (lam * 0.3).clamp_min(1e-10), (lam * 5.0).clamp_max(1e6))

    step_s0 = (ds0.abs() / s0.clamp_min(1.0)).max()
    step_r2s = dr2s.abs().max()
    step_omega = domega.abs().max() * te_max
    step_phi0 = dphi0.abs().max()
    max_step = torch.maximum(torch.maximum(step_s0, step_r2s), torch.maximum(step_omega, step_phi0))
    return s0, r2s, phi0, omega, rss, decay, amp, p_re, p_im, lam, max_step


def _lm_step_fixed(
    z_re: torch.Tensor,
    z_im: torch.Tensor,
    te: torch.Tensor,
    te_max: torch.Tensor,
    s0: torch.Tensor,
    r2s: torch.Tensor,
    phi0: torch.Tensor,
    omega: torch.Tensor,
    rss: torch.Tensor,
    decay: torch.Tensor,
    amp: torch.Tensor,
    p_re: torch.Tensor,
    p_im: torch.Tensor,
    lam: torch.Tensor,
    r2s_min: float,
    r2s_max: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Single block-diagonal LM iteration with static phi0 held fixed."""
    s0_min = 1e-8
    dec2 = decay * decay
    te_amp = te * amp

    # Magnitude block H_mag (2x2) and gradient g_mag.
    h_ss = dec2.sum(dim=-1)
    h_sr = -(te_amp * decay).sum(dim=-1)
    h_rr = (te_amp * te_amp).sum(dim=-1)
    g_s = (decay * p_re).sum(dim=-1)
    g_r = -(te_amp * p_re).sum(dim=-1)
    ds0, dr2s = _solve_2x2_spd(h_ss, h_sr, h_rr, g_s, g_r, lam)

    # Phase block (1x1 for omega only; h_ww == h_rr).
    g_w = (te_amp * p_im).sum(dim=-1)
    domega = -g_w / (h_rr * (1.0 + lam) + 1e-12)

    cand_s0 = (s0 + ds0).clamp_min(s0_min)
    cand_r2s = (r2s + dr2s).clamp(min=r2s_min, max=r2s_max)
    cand_omega = omega + domega

    cand_rss, cand_decay, cand_amp, cand_pre, cand_pim = _lm_cost(
        z_re, z_im, te, cand_s0, cand_r2s, phi0, cand_omega
    )
    improved = cand_rss < rss

    s0 = torch.where(improved, cand_s0, s0)
    r2s = torch.where(improved, cand_r2s, r2s)
    omega = torch.where(improved, cand_omega, omega)
    rss = torch.where(improved, cand_rss, rss)

    imp_e = improved.unsqueeze(-1)
    decay = torch.where(imp_e, cand_decay, decay)
    amp = torch.where(imp_e, cand_amp, amp)
    p_re = torch.where(imp_e, cand_pre, p_re)
    p_im = torch.where(imp_e, cand_pim, p_im)

    lam = torch.where(improved, (lam * 0.3).clamp_min(1e-10), (lam * 5.0).clamp_max(1e6))

    step_s0 = (ds0.abs() / s0.clamp_min(1.0)).max()
    step_r2s = dr2s.abs().max()
    step_omega = domega.abs().max() * te_max
    max_step = torch.maximum(torch.maximum(step_s0, step_r2s), step_omega)
    return s0, r2s, phi0, omega, rss, decay, amp, p_re, p_im, lam, max_step


_lm_step_free_compiled = safe_compile(_lm_step_free, dynamic=True)
_lm_step_fixed_compiled = safe_compile(_lm_step_fixed, dynamic=True)


def _should_compile_lm(z: torch.Tensor, use_compile: bool | None) -> bool:
    """Gate torch.compile on device type and batch size so tiny workloads stay eager."""
    if z.device.type not in ("cuda", "cpu"):
        return False
    if use_compile is not None:
        return bool(use_compile)
    n_items = int(z.shape[0])
    if z.device.type == "cuda":
        return n_items >= _COMPILE_MIN_CUDA
    return n_items >= _COMPILE_MIN_CPU


def _lm_refine_chunk(
    z: torch.Tensor,
    tes_s: torch.Tensor,
    s0: torch.Tensor,
    r2s: torch.Tensor,
    phi0: torch.Tensor,
    omega: torch.Tensor,
    *,
    max_iter: int,
    tol: float,
    r2s_bounds: tuple[float, float],
    fixed_phi0: bool = False,
    use_compile: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched block-diagonal complex Levenberg-Marquardt refinement.

    Parameters
    ----------
    z : Tensor
        Complex observations of shape ``(N, E)`` in complex128 or complex64.
    tes_s : Tensor
        Echo times in seconds, shape ``(E,)`` matching ``s0.dtype``.
    s0, r2s, phi0, omega : Tensor
        Initial parameters of shape ``(N,)``.
    fixed_phi0 : bool
        If True, hold ``phi0`` fixed and update only ``(s0, r2s, omega)``.
    use_compile : bool, optional
        Force or disable ``torch.compile`` for the LM step kernel. When None,
        auto-enables for ``N >= 4096`` on CUDA or ``N >= 16384`` on CPU.

    Returns
    -------
    s0, r2s, phi0, omega, rss : Tensor of shape ``(N,)`` matching ``s0.dtype``.
    """
    te = tes_s.unsqueeze(0)  # (1, E)
    te_max = tes_s.max()
    z_re = z.real.contiguous()
    z_im = z.imag.contiguous()
    lam = torch.full_like(s0, 1e-3)
    r2s_min = float(r2s_bounds[0])
    r2s_max = float(r2s_bounds[1])

    rss, decay, amp, p_re, p_im = _lm_cost(z_re, z_im, te, s0, r2s, phi0, omega)

    compiled = _should_compile_lm(z, use_compile)
    if fixed_phi0:
        step_fn = _lm_step_fixed_compiled if compiled else _lm_step_fixed
    else:
        step_fn = _lm_step_free_compiled if compiled else _lm_step_free

    # Check convergence every 5 iterations to avoid per-iteration GPU->CPU syncs.
    check_every = 5
    for it in range(max_iter):
        s0, r2s, phi0, omega, rss, decay, amp, p_re, p_im, lam, max_step = step_fn(
            z_re,
            z_im,
            te,
            te_max,
            s0,
            r2s,
            phi0,
            omega,
            rss,
            decay,
            amp,
            p_re,
            p_im,
            lam,
            r2s_min,
            r2s_max,
        )
        if tol > 0.0 and (it + 1) % check_every == 0 and (it + 1) < max_iter:
            if float(max_step.item()) < tol:
                break

    return s0, r2s, phi0, omega, rss


def fit_complex_me_parameters(
    data: torch.Tensor,
    tes: torch.Tensor | np.ndarray | list[float],
    *,
    max_iter: int = 15,
    tol: float = 1e-7,
    fix_static_phi0: bool = True,
    r2s_bounds: tuple[float, float] = (0.5, 250.0),
    chunk_size: int | None = None,
    dtype: torch.dtype | None = None,
    use_compile: bool | None = None,
) -> ComplexMEFit:
    """Jointly estimate static baseline and dynamic complex multi-echo parameters.

    Parameters
    ----------
    data : Tensor
        Complex multi-echo tensor of shape ``(..., E, T)`` or ``(..., E)``.
    tes : array-like or Tensor
        Echo times in milliseconds or seconds (auto-detected).
    max_iter : int, default=15
        Maximum Levenberg-Marquardt iterations per chunk.
    tol : float, default=1e-7
        Convergence tolerance on parameter step size.
    fix_static_phi0 : bool, default=True
        Lock static coil phase ``phi0`` across time in a second pass to reduce
        the variance of dynamic ``delta_omega(t)``.
    r2s_bounds : (float, float), default=(0.5, 250.0)
        Physical bounds on R2* in s^-1.
    chunk_size : int, optional
        Number of voxels per chunk; auto-sized via ``estimate_chunk_size`` when None.
    dtype : torch.dtype, optional
        Working real precision for LM refinement (``torch.float64`` or ``torch.float32``).
        Defaults to ``torch.float64`` for reference accuracy.
    use_compile : bool, optional
        Enable or disable ``torch.compile`` for the LM step kernel. When None,
        auto-enables on large CUDA/CPU chunks.

    Returns
    -------
    ComplexMEFit
        Static baselines and dynamic timecourses on the input tensor's device.
    """
    if not torch.is_complex(data):
        raise ValueError(f"Expected a complex tensor, got dtype={data.dtype}")

    compute_dtype = torch.float64 if dtype is None else dtype
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError(f"dtype must be torch.float32 or torch.float64, got {compute_dtype}")
    use_double = compute_dtype == torch.float64

    tes_s_cpu = normalize_tes_seconds(tes)
    n_echoes = int(tes_s_cpu.numel())
    single_tp = (
        data.ndim >= 2
        and data.shape[-1] == n_echoes
        and (data.ndim == 2 or data.shape[-2] != n_echoes)
    )
    if single_tp:
        data_et = data.unsqueeze(-1)
    else:
        data_et = data

    if data_et.shape[-2] != n_echoes:
        raise ValueError(f"Echo axis size {data_et.shape[-2]} does not match len(tes)={n_echoes}")

    lead_shape = data_et.shape[:-2]
    n_time = data_et.shape[-1]
    n_vox = math.prod(lead_shape) if lead_shape else 1
    home_device = data.device
    work_device = linalg_device(home_device) if use_double else home_device
    out_dtype = torch.float64 if data.dtype == torch.complex128 else torch.float32

    flat = data_et.reshape(n_vox, n_echoes, n_time)
    if chunk_size is None:
        chunk_size = estimate_chunk_size(
            n_voxels=max(n_vox, 1),
            n_timepoints=n_echoes * n_time,
            n_regressors=4,
            device=work_device,
            use_double=use_double,
            empty_cache=False,
            bytes_per_item=bytes_per_voxel_decay_fit(n_time, n_echoes),
        )
    chunk_size = max(1, min(int(chunk_size), max(n_vox, 1)))

    s0_out = torch.empty((n_vox, n_time), dtype=out_dtype, device=home_device)
    r2s_out = torch.empty((n_vox, n_time), dtype=out_dtype, device=home_device)
    omega_out = torch.empty((n_vox, n_time), dtype=out_dtype, device=home_device)
    phi0_base_out = torch.empty((n_vox,), dtype=out_dtype, device=home_device)
    rms_out = torch.empty((n_vox,), dtype=out_dtype, device=home_device)

    if use_double:
        tes_work = tes_s_cpu.to(work_device)
    else:
        tes_work = tes_s_cpu.to(device=work_device, dtype=torch.float32)

    for start in range(0, n_vox, chunk_size):
        end = min(start + chunk_size, n_vox)
        nv = end - start
        if use_double:
            # Move to work_device before promoting to complex128 (MPS safety rule).
            z_chunk = flat[start:end].to(work_device).to(torch.complex128)
        else:
            z_chunk = flat[start:end].to(device=work_device, dtype=torch.complex64)
        # Reshape to (nv * T, E) for vectorized per-(voxel, timepoint) solve.
        z_nt = z_chunk.permute(0, 2, 1).reshape(nv * n_time, n_echoes)

        s0_i, r2s_i, phi0_i, omega_i = _init_complex_me_chunk(z_nt, tes_work, r2s_bounds)
        s0_i, r2s_i, phi0_i, omega_i, rss_i = _lm_refine_chunk(
            z_nt,
            tes_work,
            s0_i,
            r2s_i,
            phi0_i,
            omega_i,
            max_iter=max_iter,
            tol=tol,
            r2s_bounds=r2s_bounds,
            fixed_phi0=False,
            use_compile=use_compile,
        )

        s0_vt = s0_i.reshape(nv, n_time)
        phi0_vt = phi0_i.reshape(nv, n_time)
        # Amplitude-weighted circular mean of phi0 across time.
        phasor_mean = torch.polar(s0_vt, phi0_vt).sum(dim=-1)
        phi0_static = torch.angle(phasor_mean)  # (nv,)

        if fix_static_phi0 and n_time > 1:
            phi0_rep = phi0_static.unsqueeze(-1).expand(nv, n_time).reshape(nv * n_time)
            s0_i, r2s_i, _, omega_i, rss_i = _lm_refine_chunk(
                z_nt,
                tes_work,
                s0_i,
                r2s_i,
                phi0_rep,
                omega_i,
                max_iter=max(5, max_iter // 2),
                tol=tol,
                r2s_bounds=r2s_bounds,
                fixed_phi0=True,
                use_compile=use_compile,
            )

        s0_vt = s0_i.reshape(nv, n_time)
        r2s_vt = r2s_i.reshape(nv, n_time)
        omega_vt = omega_i.reshape(nv, n_time)
        # rss_i is 0.5 * sum_e |r_e|^2, so RMS over complex echoes is sqrt(2*rss/E).
        rms_v = torch.sqrt((2.0 * rss_i.reshape(nv, n_time).mean(dim=-1) / n_echoes).clamp_min(0.0))

        s0_out[start:end] = s0_vt.to(out_dtype).to(home_device)
        r2s_out[start:end] = r2s_vt.to(out_dtype).to(home_device)
        omega_out[start:end] = omega_vt.to(out_dtype).to(home_device)
        phi0_base_out[start:end] = phi0_static.to(out_dtype).to(home_device)
        rms_out[start:end] = rms_v.to(out_dtype).to(home_device)

    s0_base = s0_out.mean(dim=-1)
    r2s_base = r2s_out.mean(dim=-1)
    omega_base = omega_out.mean(dim=-1)
    delta_s0 = s0_out - s0_base.unsqueeze(-1)
    delta_r2s = r2s_out - r2s_base.unsqueeze(-1)
    delta_omega = omega_out - omega_base.unsqueeze(-1)

    shape_base = lead_shape if lead_shape else ()
    shape_ts = (*lead_shape, n_time) if lead_shape else (n_time,)
    return ComplexMEFit(
        s0_base=s0_base.reshape(shape_base),
        r2s_base=r2s_base.reshape(shape_base),
        phi0_base=phi0_base_out.reshape(shape_base),
        omega_base=omega_base.reshape(shape_base),
        s0=s0_out.reshape(shape_ts),
        r2s=r2s_out.reshape(shape_ts),
        omega=omega_out.reshape(shape_ts),
        delta_s0=delta_s0.reshape(shape_ts),
        delta_r2s=delta_r2s.reshape(shape_ts),
        delta_omega=delta_omega.reshape(shape_ts),
        residual_rms=rms_out.reshape(shape_base),
    )


@dataclass
class SyntheticComplexME:
    """Synthetic 5D complex multi-echo dataset with full physical ground truth."""

    data: torch.Tensor  # (X, Y, Z, E, T) complex64
    tes_ms: torch.Tensor  # (E,) float32
    tr: float
    mask: torch.Tensor  # (X, Y, Z) bool
    gm_mask: torch.Tensor  # (X, Y, Z) bool
    vein_mask: torch.Tensor  # (X, Y, Z) bool
    s0_base: torch.Tensor  # (X, Y, Z) float32
    r2s_base: torch.Tensor  # (X, Y, Z) float32
    phi0_base: torch.Tensor  # (X, Y, Z) float32
    omega_base: torch.Tensor  # (X, Y, Z) float32
    delta_r2s_micro: torch.Tensor  # (X, Y, Z, T) float32
    delta_r2s_macro: torch.Tensor  # (X, Y, Z, T) float32
    delta_s0: torch.Tensor  # (X, Y, Z, T) float32
    delta_omega_b0: torch.Tensor  # (X, Y, Z, T) float32 (rad/s)
    delta_omega_vein: torch.Tensor  # (X, Y, Z, T) float32 (rad/s)
    resp_freq_hz: float
    noise_sigma: float


def simulate_complex_me_volume(
    shape: tuple[int, int, int] = (16, 16, 8),
    tes_ms: tuple[float, ...] = (14.0, 32.0, 50.0),
    n_time: int = 80,
    tr: float = 1.0,
    *,
    noise_sigma: float = 18.0,
    resp_freq_hz: float = 0.22,
    resp_b0_amp_hz: float = 1.6,
    inflow_amp_frac: float = 0.08,
    micro_r2s_amp: float = 1.2,
    vein_r2s_amp: float = 2.6,
    vein_omega_coupling: float = 6.5,
    seed: int = 42,
    device: torch.device | None = None,
) -> SyntheticComplexME:
    """Generate a realistic 5D complex multi-echo phantom with ground-truth sources.

    Includes:
    - Ellipsoidal brain mask with microvascular GM, WM background, and discrete
      macrovascular draining veins (high baseline R2*, coupled Delta-R2* & Delta-omega).
    - Non-BOLD S0 inflow/motion fluctuations orthogonal to the microvascular task.
    - Spatially smooth respiratory B0 field drift oscillating at ``resp_freq_hz``.
    - Static coil phase ``phi0`` and static B0 field ``omega_base`` (wrapping past +-pi).
    - Independent complex Gaussian thermal noise CN(0, noise_sigma^2).
    """
    dev = device if device is not None else torch.device("cpu")
    nx, ny, nz = shape
    tes_t = torch.tensor(tes_ms, dtype=torch.float32, device=dev)
    tes_s = tes_t / 1000.0

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    # Normalized coordinates in [-1, 1].
    gx = torch.linspace(-1.0, 1.0, nx, device=dev)
    gy = torch.linspace(-1.0, 1.0, ny, device=dev)
    gz = torch.linspace(-1.0, 1.0, nz, device=dev)
    xx, yy, zz = torch.meshgrid(gx, gy, gz, indexing="ij")
    rad2 = (xx / 0.85) ** 2 + (yy / 0.85) ** 2 + (zz / 0.90) ** 2
    mask = rad2 <= 1.0

    # Microvascular GM cortex shell (outer half of brain ellipsoid).
    gm_mask = mask & (rad2 >= 0.25)

    # Discrete macrovascular draining veins: two compact vessel-like columns/strips.
    vein_a = ((xx - 0.35).abs() <= 0.14) & ((yy - 0.20).abs() <= 0.14) & (zz.abs() <= 0.65)
    vein_b = ((xx + 0.35).abs() <= 0.14) & ((yy + 0.25).abs() <= 0.14) & (zz.abs() <= 0.65)
    vein_mask = mask & (vein_a | vein_b)
    # Ensure at least a few vein voxels even on very small grids.
    if int(vein_mask.sum()) == 0:
        cx, cy, cz = nx // 2, ny // 2, nz // 2
        vein_mask[min(cx + 1, nx - 1), cy, cz] = True
    gm_mask = gm_mask & (~vein_mask)

    # Static physical baselines.
    s0_base = torch.zeros(shape, dtype=torch.float32, device=dev)
    s0_base[mask] = 900.0
    s0_base[gm_mask] = 1000.0
    s0_base[vein_mask] = 780.0

    r2s_base = torch.zeros(shape, dtype=torch.float32, device=dev)
    r2s_base[mask] = 20.0  # T2* = 50 ms (WM)
    r2s_base[gm_mask] = 22.5  # T2* = 44.4 ms (GM)
    r2s_base[vein_mask] = 46.0  # T2* = 21.7 ms (draining veins)

    # Smooth static coil phase phi0 and static B0 inhomogeneity (wraps past +-pi at TE_max).
    phi0_base = _wrap_angle(0.9 * xx - 0.7 * yy + 0.4 * zz) * mask.float()
    omega_base = (TWO_PI * (8.0 * xx + 6.0 * yy - 4.0 * zz)) * mask.float()

    # Time axis in seconds.
    t_sec = torch.arange(n_time, dtype=torch.float32, device=dev) * tr

    # Microvascular BOLD task waveform (smooth block/event modulation, negative Delta-R2*).
    bold_wave = -torch.sin(TWO_PI * 0.05 * t_sec) - 0.45 * torch.sin(TWO_PI * 0.085 * t_sec + 0.7)
    bold_wave = bold_wave / bold_wave.std().clamp_min(1e-6) * (0.5 * micro_r2s_amp)
    spatial_gm = (0.7 + 0.3 * torch.cos(1.5 * xx) * torch.cos(1.5 * yy)) * gm_mask.float()
    delta_r2s_micro = spatial_gm.unsqueeze(-1) * bold_wave.reshape(1, 1, 1, n_time)

    # Macrovascular vein BOLD (distinct physiological waveform + strong local Delta-omega).
    vein_wave = -torch.sin(TWO_PI * 0.05 * t_sec + 0.35) + 0.7 * torch.cos(TWO_PI * 0.11 * t_sec)
    vein_wave = vein_wave / vein_wave.std().clamp_min(1e-6) * (0.5 * vein_r2s_amp)
    delta_r2s_macro = vein_mask.float().unsqueeze(-1) * vein_wave.reshape(1, 1, 1, n_time)
    delta_omega_vein = vein_omega_coupling * delta_r2s_macro

    # Non-BOLD inflow/motion S0(t): slow drift + higher-frequency motion bursts.
    inflow_wave = (
        0.65 * torch.cos(TWO_PI * 0.14 * t_sec + 0.4)
        + 0.45 * torch.sin(TWO_PI * 0.31 * t_sec + 1.1)
        + 0.35 * torch.linspace(-1.0, 1.0, n_time, device=dev)
    )
    inflow_wave = inflow_wave / inflow_wave.std().clamp_min(1e-6)
    edge_weight = (0.6 + 0.6 * rad2.clamp(0.0, 1.0)) * mask.float()
    delta_s0 = (inflow_amp_frac * s0_base * edge_weight).unsqueeze(-1) * inflow_wave.reshape(
        1, 1, 1, n_time
    )

    # Spatially smooth respiratory B0 field drift (in rad/s).
    resp_wave = torch.sin(TWO_PI * resp_freq_hz * t_sec) + 0.25 * torch.linspace(
        -1.0, 1.0, n_time, device=dev
    )
    b0_spatial = (0.75 + 0.25 * xx + 0.20 * zz) * mask.float()
    delta_omega_b0 = (TWO_PI * resp_b0_amp_hz * b0_spatial).unsqueeze(-1) * resp_wave.reshape(
        1, 1, 1, n_time
    )

    # Assemble total time-varying physical parameters and evaluate exact forward model.
    s0_t = (s0_base.unsqueeze(-1) + delta_s0).clamp_min(1.0)
    r2s_t = (r2s_base.unsqueeze(-1) + delta_r2s_micro + delta_r2s_macro).clamp_min(1.0)
    omega_t = omega_base.unsqueeze(-1) + delta_omega_b0 + delta_omega_vein
    phi0_t = phi0_base.unsqueeze(-1).expand_as(s0_t)

    # complex_me_forward produces (..., E); permute (X, Y, Z, T, E) -> (X, Y, Z, E, T).
    clean = complex_me_forward(s0_t, r2s_t, phi0_t, omega_t, tes_s).permute(0, 1, 2, 4, 3)
    clean = clean * mask.reshape(nx, ny, nz, 1, 1).to(clean.dtype)

    if noise_sigma > 0.0:
        sigma_comp = noise_sigma / math.sqrt(2.0)
        n_re = torch.randn(clean.shape, generator=gen, device=dev, dtype=torch.float32) * sigma_comp
        n_im = torch.randn(clean.shape, generator=gen, device=dev, dtype=torch.float32) * sigma_comp
        noisy = clean + torch.complex(n_re, n_im)
    else:
        noisy = clean

    return SyntheticComplexME(
        data=noisy.to(torch.complex64),
        tes_ms=tes_t,
        tr=float(tr),
        mask=mask,
        gm_mask=gm_mask,
        vein_mask=vein_mask,
        s0_base=s0_base,
        r2s_base=r2s_base,
        phi0_base=phi0_base,
        omega_base=omega_base,
        delta_r2s_micro=delta_r2s_micro,
        delta_r2s_macro=delta_r2s_macro,
        delta_s0=delta_s0,
        delta_omega_b0=delta_omega_b0,
        delta_omega_vein=delta_omega_vein,
        resp_freq_hz=float(resp_freq_hz),
        noise_sigma=float(noise_sigma),
    )
