"""
Amortized Simulation-Based Inference (Neural Posterior Estimation) for laminar BOLD.

Inverts the Havlicek & Uludag (2020) laminar BOLD generative model (LBR-DCM)
across thousands of cortical columns in milliseconds via a conditional normalizing
flow (RealNVP with ActNorm and a spatiotemporal summary encoder), built directly
on top of :mod:`fastfuncstuff.laminar.forward` and :mod:`fastfuncstuff.laminar.integrate`.

Instead of running iterative Variational Laplace per ROI (~minutes per ROI), we:

1. Draw parameter sets :math:`\\theta \\sim p(\\theta)` (layer neural drives
   :math:`u_0, \\dots, u_{N-1}` plus vascular draining/transit/Grubb parameters
   ``s_d``, ``tau_d``, ``al_d``, optionally conditioned on an empirical
   ``vein_weight`` prior) and roll out batched LBR-DCM BOLD observations
   :math:`x \\in \\mathbb{R}^{K \\times T}`.
2. Train a conditional normalizing flow :math:`q_\\phi(\\theta \\mid x, w)` by
   maximum likelihood (amortized Neural Posterior Estimation).
3. Perform memory-chunked whole-brain inference over ``(n_columns, K, T)``,
   returning full posterior summaries (mean, SD, 90% credible intervals,
   feedforward-vs-feedback dominance index, posterior predictive reconstruction
   and :math:`R^2`).
4. Validate calibration with Simulation-Based Calibration (SBC) and detect
   misspecified / out-of-distribution columns via posterior predictive checks.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from fastfuncstuff.surface.volume_depth import RibbonSurfaces

import numpy as np
import torch
import torch.nn as nn
from scipy import stats as scipy_stats
from tqdm import tqdm

from fastfuncstuff._compile import safe_compile
from fastfuncstuff.laminar.forward import ForwardCache, build_cache, g_obs, rhs
from fastfuncstuff.laminar.integrate import build_input, delay_bins, integrate, sample_indices
from fastfuncstuff.laminar.params import P0, ModelSpec, zero_params
from fastfuncstuff.memory import bytes_per_column_flow_posterior, estimate_chunk_size

# ---------------------------------------------------------------------------
# Prior & LBR-DCM Batched Simulator Bridge
# ---------------------------------------------------------------------------


def default_parameter_names(n_neuronal: int = 3) -> tuple[str, ...]:
    """Canonical parameter names for the amortized laminar posterior."""
    if n_neuronal == 3:
        neural = ("u_superficial", "u_middle", "u_deep")
    else:
        neural = tuple(f"u_depth_{i}" for i in range(n_neuronal))
    return neural + ("s_d", "tau_d", "al_d")


@dataclass
class LaminarPrior:
    """Factorized Gaussian prior over laminar neural drives and vascular physiology.

    Parameters
    ----------
    n_neuronal : int
        Number of neuronal depths ``N`` (default 3: superficial, middle, deep).
    neural_mean : float
        Prior mean for each neuronal driving gain ``C_k``.
    neural_sd : float
        Prior standard deviation for each neuronal driving gain ``C_k``.
    neural_min : float
        Lower clamp for simulated neural drives (keeps drives non-negative if 0).
    s_d_mean, s_d_sd : float
        Log-deviation prior for the ascending-vein baseline-CBV slope ``s_d``.
    tau_d_mean, tau_d_sd : float
        Log-deviation prior for the ascending-vein viscoelastic time constant ``tau_d_in``.
    al_d_mean, al_d_sd : float
        Log-deviation prior for the ascending-vein Grubb exponent ``al_d``.
    noise_sd_range : tuple[float, float]
        Range of per-simulation observation noise SD (in % BOLD signal change).
    use_vein_weight : bool
        When True, draw an empirical vein weight ``w ~ Uniform(0, 1)`` per
        simulation that shifts the prior mean of ``s_d`` by
        ``vein_weight_s_d_shift * (w - 0.5)``, and condition the flow on ``w``.
    vein_weight_s_d_shift : float
        Shift in ``s_d`` log-deviation across the full ``[0, 1]`` vein-weight range.
    """

    n_neuronal: int = 3
    neural_mean: float = 0.8
    neural_sd: float = 0.55
    neural_min: float = 0.0
    s_d_mean: float = 0.0
    s_d_sd: float = 0.45
    tau_d_mean: float = 0.0
    tau_d_sd: float = 0.35
    al_d_mean: float = 0.0
    al_d_sd: float = 0.25
    noise_sd_range: tuple[float, float] = (0.04, 0.14)
    use_vein_weight: bool = False
    vein_weight_s_d_shift: float = 0.8

    @property
    def param_names(self) -> tuple[str, ...]:
        return default_parameter_names(self.n_neuronal)

    @property
    def dim(self) -> int:
        return self.n_neuronal + 3

    def prior_mean(
        self, *, device: torch.device | None = None, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        vals = [self.neural_mean] * self.n_neuronal + [
            self.s_d_mean,
            self.tau_d_mean,
            self.al_d_mean,
        ]
        return torch.tensor(vals, device=device, dtype=dtype)

    def prior_sd(
        self, *, device: torch.device | None = None, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        vals = [self.neural_sd] * self.n_neuronal + [
            self.s_d_sd,
            self.tau_d_sd,
            self.al_d_sd,
        ]
        return torch.tensor(vals, device=device, dtype=dtype)

    def sample(
        self,
        n: int,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Draw ``n`` parameter vectors ``(n, dim)`` and optional ``vein_weight`` ``(n,)``."""
        dev = device if device is not None else torch.device("cpu")
        mean = self.prior_mean(device=dev, dtype=dtype)
        sd = self.prior_sd(device=dev, dtype=dtype)
        eps = torch.randn((n, self.dim), device=dev, dtype=dtype, generator=generator)
        theta = mean + sd * eps

        # Clamp neural drives to physiological non-negative range and vascular
        # log-deviations to prevent ODE blow-up in extreme prior tails.
        theta[:, : self.n_neuronal] = theta[:, : self.n_neuronal].clamp(
            min=self.neural_min, max=3.5
        )
        vein_weight: torch.Tensor | None = None
        if self.use_vein_weight:
            vein_weight = torch.rand((n,), device=dev, dtype=dtype, generator=generator)
            theta[:, self.n_neuronal] = theta[:, self.n_neuronal] + (
                self.vein_weight_s_d_shift * (vein_weight - 0.5)
            )
        theta[:, self.n_neuronal] = theta[:, self.n_neuronal].clamp(-1.5, 1.5)
        theta[:, self.n_neuronal + 1] = theta[:, self.n_neuronal + 1].clamp(-1.2, 1.2)
        theta[:, self.n_neuronal + 2] = theta[:, self.n_neuronal + 2].clamp(-0.9, 0.9)
        return theta, vein_weight

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_neuronal": self.n_neuronal,
            "neural_mean": self.neural_mean,
            "neural_sd": self.neural_sd,
            "neural_min": self.neural_min,
            "s_d_mean": self.s_d_mean,
            "s_d_sd": self.s_d_sd,
            "tau_d_mean": self.tau_d_mean,
            "tau_d_sd": self.tau_d_sd,
            "al_d_mean": self.al_d_mean,
            "al_d_sd": self.al_d_sd,
            "noise_sd_range": list(self.noise_sd_range),
            "use_vein_weight": self.use_vein_weight,
            "vein_weight_s_d_shift": self.vein_weight_s_d_shift,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LaminarPrior:
        d = dict(d)
        d["noise_sd_range"] = tuple(d["noise_sd_range"])
        return cls(**d)


def theta_to_lbr_params(
    theta: torch.Tensor,
    spec: ModelSpec,
) -> dict[str, torch.Tensor]:
    """Map batched SBI parameter vectors ``(..., N + 3)`` to an LBR-DCM ``P`` dict."""
    batch = theta.shape[:-1]
    t = theta.to(device=spec.device).to(spec.dtype)
    P = zero_params(spec, batch=batch)
    N = spec.N
    if theta.shape[-1] != N + 3:
        raise ValueError(f"Expected theta last dim {N + 3} (N + 3), got {theta.shape[-1]}")

    # Driving gains enter on the last input column (standard LBR-DCM convention).
    P["C"][..., :, -1] = t[..., :N]
    P["s_d"] = t[..., N]
    P["tau_d_in"] = t[..., N + 1]
    P["tau_d_de"] = t[..., N + 1]
    P["al_d"] = t[..., N + 2]
    return P


_RK_COMPILE_MIN_BATCH_CUDA = 512
_RK_COMPILE_MIN_BATCH_CPU = 2048


def _rk2_step(
    x: torch.Tensor,
    u_i: torch.Tensor,
    u_next: torch.Tensor,
    cache: ForwardCache,
    N: int,
    K: int,
    dt: float,
) -> torch.Tensor:
    """One midpoint RK2 step of the LBR-DCM vector field."""
    k1 = rhs(x, u_i, cache, N, K)
    u_mid = 0.5 * (u_i + u_next)
    k2 = rhs(x + 0.5 * dt * k1, u_mid, cache, N, K)
    return x + dt * k2


def _rk4_step(
    x: torch.Tensor,
    u_i: torch.Tensor,
    u_next: torch.Tensor,
    cache: ForwardCache,
    N: int,
    K: int,
    dt: float,
) -> torch.Tensor:
    """One classical RK4 step of the LBR-DCM vector field."""
    k1 = rhs(x, u_i, cache, N, K)
    u_mid = 0.5 * (u_i + u_next)
    k2 = rhs(x + 0.5 * dt * k1, u_mid, cache, N, K)
    k3 = rhs(x + 0.5 * dt * k2, u_mid, cache, N, K)
    k4 = rhs(x + dt * k3, u_next, cache, N, K)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# Compiled lazily on first large-batch call; falls back to eager on failure.
_rk2_step_compiled = safe_compile(_rk2_step, dynamic=False)
_rk4_step_compiled = safe_compile(_rk4_step, dynamic=False)


def _should_compile_rk(batch_size: int, device: torch.device, compile: bool | None) -> bool:
    if compile is not None:
        return bool(compile)
    if device.type == "cuda":
        return batch_size >= _RK_COMPILE_MIN_BATCH_CUDA
    if device.type == "cpu":
        return batch_size >= _RK_COMPILE_MIN_BATCH_CPU
    return False


def _integrate_fast_rk(
    u: torch.Tensor,
    P: dict[str, torch.Tensor],
    spec: ModelSpec,
    n_scans: int,
    *,
    order: Literal["rk2", "rk4"] = "rk2",
    kernel: torch.Tensor | None = None,
    delay_seconds: float | None = None,
    return_states: bool = False,
    compile: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fast batched Runge-Kutta rollout of :func:`fastfuncstuff.laminar.forward.rhs`.

    Uses the exact same LBR-DCM vector field and observation equation as
    :func:`fastfuncstuff.laminar.integrate.integrate` without forward-mode JVP
    overhead, enabling thousands of batched rollouts per second on CPU or GPU.
    """
    n_micro = u.shape[-2]
    idx = sample_indices(n_micro, n_scans, delay_bins(spec, delay_seconds))
    if int(idx.max()) >= n_micro:
        raise ValueError(
            f"sampling runs past the input: need {int(idx.max()) + 1} microtime bins, "
            f"have {n_micro}."
        )
    scan_at = torch.full((n_micro,), -1, dtype=torch.long)
    scan_at[idx] = torch.arange(n_scans)

    batch = torch.broadcast_shapes(u.shape[:-2], P["sigma"].shape)
    batch_size = math.prod(batch) if batch else 1
    use_compile = _should_compile_rk(batch_size, spec.device, compile)
    if order == "rk2":
        step_fn = _rk2_step_compiled if use_compile else _rk2_step
    else:
        step_fn = _rk4_step_compiled if use_compile else _rk4_step

    x = torch.zeros(*batch, spec.n_states, dtype=spec.dtype, device=spec.device)
    cache = build_cache(spec, P)

    dt = spec.dt
    y = torch.zeros(*batch, n_scans, spec.K, dtype=spec.dtype, device=spec.device)
    states = (
        torch.zeros(*batch, n_scans, spec.n_states, dtype=spec.dtype, device=spec.device)
        if return_states
        else None
    )

    N, K = spec.N, spec.K
    for i in range(n_micro):
        s = int(scan_at[i])
        if s >= 0:
            y[..., s, :] = g_obs(x, P, spec, kernel=kernel, cache=cache)
            if states is not None:
                states[..., s, :] = x
        u_i = u[..., i, :]
        u_next = u[..., min(i + 1, n_micro - 1), :]
        x = step_fn(x, u_i, u_next, cache, N, K, dt)

    if states is not None:
        return y, states
    return y


@torch.no_grad()
def simulate_bold_batch(
    theta: torch.Tensor,
    spec: ModelSpec,
    u: torch.Tensor,
    n_scans: int,
    *,
    noise_sd: float | tuple[float, float] | torch.Tensor = 0.0,
    kernel: torch.Tensor | None = None,
    delay_seconds: float | None = None,
    integrator: Literal["rk2", "rk4", "ito_taylor"] = "rk2",
    generator: torch.Generator | None = None,
    return_clean: bool = False,
    return_neuronal: bool = False,
    compile: bool | None = None,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Simulate batched laminar BOLD observations ``(B, K, n_scans)`` from ``theta``.

    Note the axis convention: :func:`integrate` returns ``(B, n_scans, K)``; this
    bridge transposes to ``(B, K, n_scans)`` (``n_depths x n_timepoints``) to match
    the spatiotemporal summary encoder and ``infer_columns`` convention.
    """
    P = theta_to_lbr_params(theta, spec)
    u_dev = u.to(device=spec.device).to(spec.dtype)
    k_dev = kernel.to(device=spec.device).to(spec.dtype) if kernel is not None else None

    if integrator == "ito_taylor":
        out = integrate(
            u_dev,
            P,
            spec,
            n_scans,
            kernel=k_dev,
            delay_seconds=delay_seconds,
            compile=False if compile is None else compile,
            return_states=return_neuronal,
        )
    elif integrator in ("rk2", "rk4"):
        out = _integrate_fast_rk(
            u_dev,
            P,
            spec,
            n_scans,
            order=integrator,
            kernel=k_dev,
            delay_seconds=delay_seconds,
            return_states=return_neuronal,
            compile=compile,
        )
    else:
        raise ValueError(f"integrator must be 'rk2', 'rk4', or 'ito_taylor', got {integrator!r}")

    if return_neuronal:
        assert isinstance(out, tuple)
        y_tk, states = out
        neuronal = states[..., : spec.N].transpose(-1, -2).contiguous()  # (B, N, n_scans)
    else:
        assert isinstance(out, torch.Tensor)
        y_tk = out
        neuronal = None

    clean = y_tk.transpose(-1, -2).contiguous()  # (B, K, n_scans)
    noisy = clean
    if isinstance(noise_sd, tuple):
        lo, hi = float(noise_sd[0]), float(noise_sd[1])
        if hi > 0.0:
            batch_shape = clean.shape[:-2]
            sd = lo + (hi - lo) * torch.rand(
                batch_shape + (1, 1),
                device=clean.device,
                dtype=clean.dtype,
                generator=generator,
            )
            eps = torch.randn(
                clean.shape, device=clean.device, dtype=clean.dtype, generator=generator
            )
            noisy = clean + sd * eps
    elif isinstance(noise_sd, torch.Tensor):
        sd = noise_sd.to(device=clean.device).to(clean.dtype)
        eps = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        noisy = clean + sd * eps
    elif float(noise_sd) > 0.0:
        eps = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        noisy = clean + float(noise_sd) * eps

    if return_clean and return_neuronal:
        assert neuronal is not None
        return noisy, clean, neuronal
    if return_clean:
        return noisy, clean
    if return_neuronal:
        assert neuronal is not None
        return noisy, neuronal
    return noisy


def build_default_stimulus(
    spec: ModelSpec,
    n_scans: int,
    *,
    onset: float = 0.0,
    duration: float = 2.0,
    delay_seconds: float | None = None,
) -> torch.Tensor:
    """Build a single-event boxcar driving stimulus matching ``spec`` and ``n_scans``."""
    d_bins = delay_bins(spec, delay_seconds)
    n_micro = int(math.ceil(n_scans * spec.TR / spec.dt)) + d_bins + 4
    return build_input(spec, [[onset]], [[duration]], n_micro)


# ---------------------------------------------------------------------------
# Conditional Normalizing Flow (ActNorm + Permutations + Affine Coupling)
# ---------------------------------------------------------------------------


def _to_fp32_if_lowp(x: torch.Tensor) -> torch.Tensor:
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


class ActNorm1d(nn.Module):
    """Invertible per-feature affine normalization (Kingma & Dhariwal 2018)."""

    initialized: torch.Tensor

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.bias = nn.Parameter(torch.zeros(dim))
        self.log_scale = nn.Parameter(torch.zeros(dim))
        self.register_buffer("initialized", torch.tensor(False))
        self._is_initialized: bool = False

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self._is_initialized = bool(self.initialized.item())

    def _maybe_init(self, x: torch.Tensor) -> None:
        if self._is_initialized:
            return
        if bool(self.initialized.item()):
            self._is_initialized = True
            return
        if self.training and x.shape[0] > 1:
            with torch.no_grad():
                mean = x.mean(dim=0)
                std = x.std(dim=0).clamp(min=1e-4)
                self.bias.copy_(-mean)
                self.log_scale.copy_(-torch.log(std))
                self.initialized.fill_(True)
                self._is_initialized = True

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp = _to_fp32_if_lowp(x)
            self._maybe_init(x_fp)
            log_s = self.log_scale.clamp(-5.0, 5.0)
            y = (x_fp + self.bias) * torch.exp(log_s)
            log_det = log_s.sum().expand(x_fp.shape[:-1])
            return y, log_det

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            y_fp = _to_fp32_if_lowp(y)
            log_s = self.log_scale.clamp(-5.0, 5.0)
            x = y_fp * torch.exp(-log_s) - self.bias
            log_det = (-log_s.sum()).expand(y_fp.shape[:-1])
            return x, log_det


class Permutation1d(nn.Module):
    """Fixed invertible feature permutation with zero log-determinant."""

    perm: torch.Tensor
    inv_perm: torch.Tensor

    def __init__(self, perm: torch.Tensor) -> None:
        super().__init__()
        inv = torch.argsort(perm)
        self.register_buffer("perm", perm.long())
        self.register_buffer("inv_perm", inv.long())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x[..., self.perm], torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)

    def inverse(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return y[..., self.inv_perm], torch.zeros(y.shape[:-1], device=y.device, dtype=y.dtype)


class AffineCouplingLayer(nn.Module):
    """Conditional RealNVP affine coupling layer with bounded log-scale."""

    mask: torch.Tensor

    def __init__(
        self,
        dim: int,
        context_dim: int,
        hidden_dim: int,
        mask: torch.Tensor,
        *,
        scale_bound: float = 3.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.scale_bound = float(scale_bound)
        self.register_buffer("mask", mask.float())

        self.net = nn.Sequential(
            nn.Linear(dim + context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * dim),
        )
        # Identity initialization stabilizes early NLL optimization.
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def _scale_and_shift(
        self, x_masked: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([x_masked, context], dim=-1))
        with torch.amp.autocast(device_type=x_masked.device.type, enabled=False):
            target_dtype = (
                torch.float32
                if x_masked.dtype in (torch.float16, torch.bfloat16)
                else x_masked.dtype
            )
            h_fp = h.to(dtype=target_dtype)
            raw_s, t = h_fp.chunk(2, dim=-1)
            s = self.scale_bound * torch.tanh(raw_s / self.scale_bound)
            inv_mask = 1.0 - self.mask.to(dtype=target_dtype)
            return s * inv_mask, t * inv_mask

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_fp = _to_fp32_if_lowp(x)
        mask = self.mask.to(dtype=x_fp.dtype)
        x_a = x_fp * mask
        s, t = self._scale_and_shift(x_a, context)
        with torch.amp.autocast(device_type=x_fp.device.type, enabled=False):
            y = x_a + (1.0 - mask) * (x_fp * torch.exp(s) + t)
            log_det = s.sum(dim=-1)
        return y, log_det

    def inverse(self, y: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y_fp = _to_fp32_if_lowp(y)
        mask = self.mask.to(dtype=y_fp.dtype)
        y_a = y_fp * mask
        s, t = self._scale_and_shift(y_a, context)
        with torch.amp.autocast(device_type=y_fp.device.type, enabled=False):
            x = y_a + (1.0 - mask) * ((y_fp - t) * torch.exp(-s))
            log_det = -s.sum(dim=-1)
        return x, log_det


class SpatiotemporalSummaryEncoder(nn.Module):
    """Encode ``(B, K, T)`` laminar BOLD (+ optional vein weight) into a context vector.

    Combines learned 1D temporal convolutions across depths with explicit
    depth-profile summary statistics (peak, AUC, time-to-peak proxy, temporal SD)
    so the flow immediately sees both spatial drainage ramps and transit delays.
    """

    def __init__(
        self,
        n_depths: int,
        n_timepoints: int,
        context_dim: int = 64,
        hidden_dim: int = 96,
        *,
        use_vein_weight: bool = False,
    ) -> None:
        super().__init__()
        self.n_depths = n_depths
        self.n_timepoints = n_timepoints
        self.context_dim = context_dim
        self.use_vein_weight = use_vein_weight

        # Temporal conv treats cortical depths as channels -> captures cross-depth
        # transit lags and shape differences directly.
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(n_depths, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(4),
        )
        conv_flat_dim = 32 * 4
        # Explicit per-depth summaries: max, mean (AUC), std, and temporal centroid
        stats_dim = 4 * n_depths
        raw_flat_dim = n_depths * n_timepoints
        extra = 1 if use_vein_weight else 0

        self.head = nn.Sequential(
            nn.Linear(conv_flat_dim + stats_dim + raw_flat_dim + extra, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, context_dim),
            nn.LayerNorm(context_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor, vein_weight: torch.Tensor | None = None) -> torch.Tensor:
        """Encode ``x`` of shape ``(B, K, T)`` to ``(B, context_dim)``."""
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape (B, K, T), got {tuple(x.shape)}")
        B, K, T = x.shape
        if K != self.n_depths or T != self.n_timepoints:
            raise ValueError(
                f"Encoder expects (K={self.n_depths}, T={self.n_timepoints}), got ({K}, {T})"
            )

        conv_feat = self.temporal_conv(x).reshape(B, -1)

        peak = x.max(dim=-1).values
        mean = x.mean(dim=-1)
        std = x.std(dim=-1, unbiased=False)
        t_grid = torch.linspace(0.0, 1.0, T, device=x.device, dtype=x.dtype)
        pos_w = x.clamp(min=0.0)
        centroid = (pos_w * t_grid).sum(dim=-1) / pos_w.sum(dim=-1).clamp(min=1e-6)
        stats_feat = torch.cat([peak, mean, std, centroid], dim=-1)
        raw_feat = x.reshape(B, -1)

        parts = [conv_feat, stats_feat, raw_feat]
        if self.use_vein_weight:
            if vein_weight is None:
                vw = torch.full((B, 1), 0.5, device=x.device, dtype=x.dtype)
            else:
                vw = vein_weight.reshape(B, 1).to(device=x.device, dtype=x.dtype)
            parts.append(vw)
        return self.head(torch.cat(parts, dim=-1))


class ConditionalRealNVP(nn.Module):
    """Conditional normalizing flow for amortized laminar posterior estimation."""

    theta_mean: torch.Tensor
    theta_std: torch.Tensor

    def __init__(
        self,
        param_dim: int,
        n_depths: int,
        n_timepoints: int,
        *,
        n_layers: int = 6,
        hidden_dim: int = 96,
        context_dim: int = 64,
        use_vein_weight: bool = False,
        scale_bound: float = 3.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.param_dim = param_dim
        self.n_depths = n_depths
        self.n_timepoints = n_timepoints
        self.n_layers = n_layers
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.use_vein_weight = use_vein_weight
        self.scale_bound = scale_bound

        self.register_buffer("theta_mean", torch.zeros(param_dim))
        self.register_buffer("theta_std", torch.ones(param_dim))

        self.encoder = SpatiotemporalSummaryEncoder(
            n_depths=n_depths,
            n_timepoints=n_timepoints,
            context_dim=context_dim,
            hidden_dim=hidden_dim,
            use_vein_weight=use_vein_weight,
        )

        gen = torch.Generator().manual_seed(seed)
        self.actnorms = nn.ModuleList()
        self.couplings = nn.ModuleList()
        self.perms = nn.ModuleList()

        half = param_dim // 2
        for i in range(n_layers):
            self.actnorms.append(ActNorm1d(param_dim))
            mask = torch.zeros(param_dim)
            if i % 2 == 0:
                mask[:half] = 1.0
            else:
                mask[half:] = 1.0
            self.couplings.append(
                AffineCouplingLayer(
                    param_dim,
                    context_dim,
                    hidden_dim,
                    mask,
                    scale_bound=scale_bound,
                )
            )
            perm = torch.randperm(param_dim, generator=gen)
            self.perms.append(Permutation1d(perm))

    def set_theta_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.theta_mean.copy_(
            mean.detach().to(device=self.theta_mean.device, dtype=self.theta_mean.dtype)
        )
        self.theta_std.copy_(
            std.detach()
            .clamp(min=1e-4)
            .to(device=self.theta_std.device, dtype=self.theta_std.dtype)
        )

    def encode(self, x: torch.Tensor, vein_weight: torch.Tensor | None = None) -> torch.Tensor:
        return self.encoder(x, vein_weight=vein_weight)

    def forward_to_base(
        self, theta: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map ``theta`` -> base ``z ~ N(0, I)`` and return ``(z, log_det_jacobian)``."""
        with torch.amp.autocast(device_type=theta.device.type, enabled=False):
            theta_fp = _to_fp32_if_lowp(theta)
            z = (theta_fp - self.theta_mean) / self.theta_std
            log_det = (-torch.log(self.theta_std).sum()).expand(theta_fp.shape[:-1]).clone()
        for actnorm, coupling, perm in zip(self.actnorms, self.couplings, self.perms, strict=True):
            z, ld1 = actnorm(z)
            z, ld2 = coupling(z, context)
            z, ld3 = perm(z)
            with torch.amp.autocast(device_type=theta.device.type, enabled=False):
                log_det = log_det + ld1 + ld2 + ld3
        return z, log_det

    def inverse_from_base(
        self, z: torch.Tensor, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map base ``z`` -> ``theta`` and return ``(theta, log_det_jacobian)``."""
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            x = _to_fp32_if_lowp(z)
            log_det = torch.zeros(x.shape[:-1], device=x.device, dtype=x.dtype)
        for actnorm, coupling, perm in reversed(
            list(zip(self.actnorms, self.couplings, self.perms, strict=True))
        ):
            assert isinstance(perm, Permutation1d)
            assert isinstance(coupling, AffineCouplingLayer)
            assert isinstance(actnorm, ActNorm1d)
            x, ld3 = perm.inverse(x)
            x, ld2 = coupling.inverse(x, context)
            x, ld1 = actnorm.inverse(x)
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                log_det = log_det + ld1 + ld2 + ld3
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            theta = x * self.theta_std + self.theta_mean
            log_det = log_det + torch.log(self.theta_std).sum()
        return theta, log_det

    def log_prob(
        self,
        theta: torch.Tensor,
        x: torch.Tensor,
        *,
        vein_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact conditional log-density ``log q_phi(theta | x, vein_weight)``."""
        context = self.encode(x, vein_weight=vein_weight)
        z, log_det = self.forward_to_base(theta, context)
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            z_fp = _to_fp32_if_lowp(z)
            ld_fp = _to_fp32_if_lowp(log_det)
            log_base = -0.5 * (z_fp.pow(2).sum(dim=-1) + self.param_dim * math.log(2.0 * math.pi))
            return log_base + ld_fp

    @torch.no_grad()
    def sample(
        self,
        x: torch.Tensor,
        n_samples: int = 256,
        *,
        vein_weight: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw ``n_samples`` posterior samples per column -> ``(B, n_samples, D)``."""
        context = self.encode(x, vein_weight=vein_weight)  # (B, C)
        B = context.shape[0]
        ctx_exp = context[:, None, :].expand(B, n_samples, self.context_dim)
        z = torch.randn(
            (B, n_samples, self.param_dim),
            device=context.device,
            dtype=context.dtype,
            generator=generator,
        )
        samples, _ = self.inverse_from_base(z, ctx_exp)
        return samples


# ---------------------------------------------------------------------------
# Training, Checkpointing, Inference & Diagnostics
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """Hyperparameters for amortized Neural Posterior Estimation training."""

    n_simulations: int = 2048
    val_fraction: float = 0.15
    batch_size: int = 128
    epochs: int = 60
    lr: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    patience: int = 12
    n_layers: int = 6
    hidden_dim: int = 96
    context_dim: int = 64
    integrator: Literal["rk2", "rk4", "ito_taylor"] = "rk2"
    sim_batch_size: int = 256
    seed: int = 42
    show_progress: bool = True
    use_amp: bool | None = None
    compile: bool | None = None


@dataclass
class TrainingHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")


@dataclass
class LaminarSBIEstimator:
    """Trained amortized laminar posterior estimator with its forward specification."""

    flow: ConditionalRealNVP
    spec: ModelSpec
    prior: LaminarPrior
    u: torch.Tensor
    n_scans: int
    kernel: torch.Tensor | None = None
    delay_seconds: float | None = None
    integrator: Literal["rk2", "rk4", "ito_taylor"] = "rk2"
    history: TrainingHistory = field(default_factory=TrainingHistory)

    @property
    def param_names(self) -> tuple[str, ...]:
        return self.prior.param_names

    def to(self, device: torch.device) -> LaminarSBIEstimator:
        self.flow = self.flow.to(device)
        self.spec = copy.copy(self.spec)
        self.spec.device = device
        self.u = self.u.to(device)
        if self.kernel is not None:
            self.kernel = self.kernel.to(device)
        return self


@dataclass
class LaminarInferenceResult:
    """Whole-brain amortized posterior summary over ``n_columns`` cortical columns."""

    param_names: tuple[str, ...]
    posterior_mean: torch.Tensor  # (n_columns, D)
    posterior_sd: torch.Tensor  # (n_columns, D)
    ci_low: torch.Tensor  # (n_columns, D) 5th percentile
    ci_high: torch.Tensor  # (n_columns, D) 95th percentile
    neural_drive_mean: torch.Tensor  # (n_columns, N)
    neural_drive_sd: torch.Tensor  # (n_columns, N)
    neural_drive_ci_low: torch.Tensor  # (n_columns, N)
    neural_drive_ci_high: torch.Tensor  # (n_columns, N)
    ff_fb_index_mean: torch.Tensor  # (n_columns,) in [-1, 1]; >0 feedback, <0 feedforward
    ff_fb_index_sd: torch.Tensor  # (n_columns,)
    ff_fb_prob_feedback: torch.Tensor  # (n_columns,) P(feedback > feedforward)
    y_pred: torch.Tensor | None = None  # (n_columns, K, T)
    r2: torch.Tensor | None = None  # (n_columns,)
    neuronal_timecourse: torch.Tensor | None = None  # (n_columns, N, T)
    samples: torch.Tensor | None = None  # (n_columns, n_samples, D) if return_samples=True


@dataclass
class SBCResult:
    """Simulation-Based Calibration and parameter-recovery diagnostics."""

    param_names: tuple[str, ...]
    ranks: np.ndarray  # (n_sbc, D) integer ranks in [0, n_posterior_samples]
    n_posterior_samples: int
    ks_pvalues: dict[str, float]
    chi2_pvalues: dict[str, float]
    r2: dict[str, float]
    rmse: dict[str, float]
    coverage_90: dict[str, float]
    theta_true: np.ndarray  # (n_sbc, D)
    theta_mean: np.ndarray  # (n_sbc, D)
    theta_sd: np.ndarray  # (n_sbc, D)
    theta_ci_low: np.ndarray  # (n_sbc, D)
    theta_ci_high: np.ndarray  # (n_sbc, D)
    sample_posteriors: np.ndarray  # (min(n_sbc, 16), n_posterior_samples, D)


@dataclass
class PPCResult:
    """Posterior predictive check diagnostics for misspecification / OOD detection."""

    y_pred_mean: torch.Tensor  # (n_columns, K, T)
    y_pred_sd: torch.Tensor  # (n_columns, K, T)
    r2: torch.Tensor  # (n_columns,)
    rmse: torch.Tensor  # (n_columns,)
    z_score_rms: torch.Tensor  # (n_columns,)
    ood_mask: torch.Tensor  # (n_columns,) bool


def compute_ff_fb_index(
    neural_samples: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Feedforward-vs-Feedback dominance index from neural drive samples.

    For ``N = 3`` (superficial=0, middle=1, deep=2):
    feedback drive = ``0.5 * (u_sup + u_deep)``, feedforward drive = ``u_mid``.
    Returns ``(index_mean, index_sd, prob_feedback)`` where ``index`` lies in
    ``[-1, 1]`` (positive = feedback dominant, negative = feedforward dominant).
    """
    N = neural_samples.shape[-1]
    if N < 3:
        zeros = torch.zeros(
            neural_samples.shape[:-2], device=neural_samples.device, dtype=neural_samples.dtype
        )
        return zeros, zeros, torch.full_like(zeros, 0.5)

    fb = 0.5 * (neural_samples[..., 0] + neural_samples[..., -1])
    ff = neural_samples[..., 1:-1].mean(dim=-1)
    denom = fb.abs() + ff.abs() + 1e-6
    idx = (fb - ff) / denom
    prob_fb = (fb > ff).to(neural_samples.dtype).mean(dim=-1)
    return idx.mean(dim=-1), idx.std(dim=-1, unbiased=False), prob_fb


def _simulate_dataset(
    spec: ModelSpec,
    prior: LaminarPrior,
    u: torch.Tensor,
    n_scans: int,
    n_simulations: int,
    *,
    kernel: torch.Tensor | None = None,
    delay_seconds: float | None = None,
    integrator: Literal["rk2", "rk4", "ito_taylor"] = "rk2",
    sim_batch_size: int = 256,
    device: torch.device | None = None,
    seed: int = 42,
    show_progress: bool = True,
    compile: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Generate ``n_simulations`` pairs ``(theta, bold, vein_weight)`` in batches."""
    dev = device if device is not None else spec.device
    sim_spec = copy.copy(spec)
    sim_spec.device = dev
    sim_spec.dtype = torch.float32

    gen = torch.Generator(device=dev).manual_seed(seed)
    theta_all, vw_all = prior.sample(n_simulations, device=dev, dtype=torch.float32, generator=gen)
    bold_chunks: list[torch.Tensor] = []

    n_batches = math.ceil(n_simulations / sim_batch_size)
    pbar = tqdm(
        range(0, n_simulations, sim_batch_size),
        desc="Simulating LBR-DCM",
        leave=True,
        disable=(not show_progress or n_batches <= 1),
    )
    for start in pbar:
        end = min(start + sim_batch_size, n_simulations)
        y_b = simulate_bold_batch(
            theta_all[start:end],
            sim_spec,
            u,
            n_scans,
            noise_sd=prior.noise_sd_range,
            kernel=kernel,
            delay_seconds=delay_seconds,
            integrator=integrator,
            generator=gen,
            compile=compile,
        )
        assert isinstance(y_b, torch.Tensor)
        bold_chunks.append(y_b)

    bold_all = torch.cat(bold_chunks, dim=0)
    return theta_all, bold_all, vw_all


_FLOW_COMPILE_MIN_TRAIN = 2048
_FLOW_COMPILE_MIN_EPOCHS = 10


def _resolve_amp_dtype(device: torch.device, use_amp: bool | None) -> torch.dtype | None:
    """Resolve bf16 autocast dtype: auto on bf16-capable CUDA, opt-in on CPU, off on MPS."""
    if use_amp is False:
        return None
    if device.type == "cuda":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return None
    if use_amp is True and device.type == "cpu":
        return torch.bfloat16
    return None


def _should_compile_flow(
    n_train: int, epochs: int, device: torch.device, compile: bool | None
) -> bool:
    if compile is not None:
        return bool(compile)
    if device.type not in ("cuda", "cpu"):
        return False
    return n_train >= _FLOW_COMPILE_MIN_TRAIN and epochs >= _FLOW_COMPILE_MIN_EPOCHS


def _make_adamw(
    params: Any,
    *,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (RuntimeError, TypeError, ValueError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def train_posterior_estimator(
    spec: ModelSpec,
    prior: LaminarPrior,
    u: torch.Tensor,
    n_scans: int,
    *,
    config: TrainConfig | None = None,
    kernel: torch.Tensor | None = None,
    delay_seconds: float | None = None,
    device: torch.device | None = None,
    precomputed_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
) -> LaminarSBIEstimator:
    """Simulate LBR-DCM training data (or use precomputed) and train a RealNVP flow."""
    cfg = config if config is not None else TrainConfig()
    dev = device if device is not None else spec.device

    sim_spec = copy.copy(spec)
    sim_spec.device = dev
    sim_spec.dtype = torch.float32
    u_dev = u.to(device=dev, dtype=torch.float32)
    k_dev = kernel.to(device=dev, dtype=torch.float32) if kernel is not None else None

    if precomputed_data is not None:
        theta_all, bold_all, vw_all = precomputed_data
        theta_all = theta_all.to(device=dev, dtype=torch.float32)
        bold_all = bold_all.to(device=dev, dtype=torch.float32)
        vw_all = vw_all.to(device=dev, dtype=torch.float32) if vw_all is not None else None
    else:
        theta_all, bold_all, vw_all = _simulate_dataset(
            sim_spec,
            prior,
            u_dev,
            n_scans,
            cfg.n_simulations,
            kernel=k_dev,
            delay_seconds=delay_seconds,
            integrator=cfg.integrator,
            sim_batch_size=cfg.sim_batch_size,
            device=dev,
            seed=cfg.seed,
            show_progress=cfg.show_progress,
            compile=cfg.compile,
        )

    n_total = theta_all.shape[0]
    n_val = max(1, int(round(n_total * cfg.val_fraction)))
    n_train = n_total - n_val
    if n_train < 2:
        raise ValueError(f"Not enough training samples ({n_train}) after val split.")

    perm_gen = torch.Generator(device=dev).manual_seed(cfg.seed + 1)
    perm = torch.randperm(n_total, device=dev, generator=perm_gen)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    theta_tr, bold_tr = theta_all[train_idx], bold_all[train_idx]
    theta_va, bold_va = theta_all[val_idx], bold_all[val_idx]
    vw_tr = vw_all[train_idx] if vw_all is not None else None
    vw_va = vw_all[val_idx] if vw_all is not None else None

    flow = ConditionalRealNVP(
        param_dim=prior.dim,
        n_depths=spec.K,
        n_timepoints=n_scans,
        n_layers=cfg.n_layers,
        hidden_dim=cfg.hidden_dim,
        context_dim=cfg.context_dim,
        use_vein_weight=prior.use_vein_weight,
        seed=cfg.seed,
    ).to(dev)
    flow.set_theta_stats(theta_tr.mean(dim=0), theta_tr.std(dim=0))

    optimizer = _make_adamw(flow.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, device=dev)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.02
    )

    amp_dtype = _resolve_amp_dtype(dev, cfg.use_amp)
    amp_enabled = amp_dtype is not None
    amp_cast_dtype = amp_dtype if amp_dtype is not None else torch.bfloat16
    use_compile = _should_compile_flow(n_train, cfg.epochs, dev, cfg.compile)

    if use_compile:
        # Complete ActNorm data-dependent initialization eagerly so dynamo traces a static graph.
        with torch.no_grad():
            init_n = min(cfg.batch_size, n_train)
            flow.train()
            _ = flow.log_prob(
                theta_tr[:init_n],
                bold_tr[:init_n],
                vein_weight=vw_tr[:init_n] if vw_tr is not None else None,
            )

    def _nll_loss(th_b: torch.Tensor, x_b: torch.Tensor, vw_b: torch.Tensor | None) -> torch.Tensor:
        with torch.amp.autocast(device_type=dev.type, dtype=amp_cast_dtype, enabled=amp_enabled):
            return -flow.log_prob(th_b, x_b, vein_weight=vw_b).mean()

    train_loss_fn = safe_compile(_nll_loss) if use_compile else _nll_loss

    history = TrainingHistory()
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    pbar = tqdm(
        range(cfg.epochs),
        desc="Training Laminar NPE",
        leave=True,
        disable=(not cfg.show_progress or cfg.epochs <= 5),
    )
    for epoch in pbar:
        flow.train()
        order = torch.randperm(n_train, device=dev, generator=perm_gen)
        train_loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
        for start in range(0, n_train, cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            th_b = theta_tr[idx]
            x_b = bold_tr[idx]
            vw_b = vw_tr[idx] if vw_tr is not None else None

            optimizer.zero_grad(set_to_none=True)
            loss = train_loss_fn(th_b, x_b, vw_b)
            loss.backward()
            if cfg.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(flow.parameters(), cfg.grad_clip)
            optimizer.step()
            train_loss_sum = train_loss_sum + loss.detach() * idx.shape[0]
        scheduler.step()
        train_nll = float((train_loss_sum / n_train).item())

        flow.eval()
        with torch.no_grad():
            val_loss_sum = torch.zeros((), device=dev, dtype=torch.float32)
            for start in range(0, n_val, cfg.batch_size):
                end = min(start + cfg.batch_size, n_val)
                vw_b = vw_va[start:end] if vw_va is not None else None
                vloss = _nll_loss(theta_va[start:end], bold_va[start:end], vw_b)
                val_loss_sum = val_loss_sum + vloss.detach() * (end - start)
            val_nll = float((val_loss_sum / n_val).item())

        history.train_loss.append(train_nll)
        history.val_loss.append(val_nll)

        if val_nll < history.best_val_loss - 1e-5:
            history.best_val_loss = val_nll
            history.best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if cfg.show_progress and cfg.epochs > 5:
            pbar.set_postfix(train=f"{train_nll:.3f}", val=f"{val_nll:.3f}")

        if cfg.patience > 0 and no_improve >= cfg.patience:
            break

    if best_state is not None:
        flow.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    flow.eval()

    return LaminarSBIEstimator(
        flow=flow,
        spec=sim_spec,
        prior=prior,
        u=u_dev,
        n_scans=n_scans,
        kernel=k_dev,
        delay_seconds=delay_seconds,
        integrator=cfg.integrator,
        history=history,
    )


def _r2_per_column(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    """Coefficient of determination over ``(K, T)`` for each column in ``(B, K, T)``."""
    ss_res = (y_true - y_pred).pow(2).sum(dim=(-1, -2))
    mean = y_true.mean(dim=(-1, -2), keepdim=True)
    ss_tot = (y_true - mean).pow(2).sum(dim=(-1, -2)).clamp(min=1e-12)
    return 1.0 - ss_res / ss_tot


@torch.no_grad()
def infer_columns(
    estimator: LaminarSBIEstimator,
    bold_columns: torch.Tensor,
    *,
    vein_weight: torch.Tensor | None = None,
    n_samples: int = 256,
    device: torch.device | None = None,
    chunk_size: int | None = None,
    compute_ppc: bool = True,
    return_samples: bool = False,
    seed: int | None = None,
    show_progress: bool = True,
) -> LaminarInferenceResult:
    """Memory-chunked whole-brain amortized inference over ``(n_columns, K, T)``."""
    if bold_columns.ndim != 3:
        raise ValueError(
            f"Expected bold_columns with shape (n_columns, K, T), got {tuple(bold_columns.shape)}"
        )
    n_columns, K, T = bold_columns.shape
    dev = device if device is not None else next(estimator.flow.parameters()).device
    estimator.flow.eval()

    if chunk_size is None:
        chunk_size = estimate_chunk_size(
            n_voxels=n_columns,
            n_timepoints=K * T,
            n_regressors=max(1, n_samples * estimator.prior.dim // 4),
            device=dev,
            min_chunk_size=100,
            bytes_per_item=bytes_per_column_flow_posterior(
                n_samples,
                estimator.flow.hidden_dim,
                estimator.flow.context_dim,
                estimator.prior.dim,
            ),
        )
    chunk_size = max(1, min(int(chunk_size), n_columns))

    D = estimator.prior.dim
    N = estimator.spec.N
    mean_out = torch.empty((n_columns, D), dtype=torch.float32)
    sd_out = torch.empty((n_columns, D), dtype=torch.float32)
    lo_out = torch.empty((n_columns, D), dtype=torch.float32)
    hi_out = torch.empty((n_columns, D), dtype=torch.float32)
    ff_mean_out = torch.empty((n_columns,), dtype=torch.float32)
    ff_sd_out = torch.empty((n_columns,), dtype=torch.float32)
    ff_prob_out = torch.empty((n_columns,), dtype=torch.float32)
    y_pred_out = torch.empty((n_columns, K, T), dtype=torch.float32) if compute_ppc else None
    r2_out = torch.empty((n_columns,), dtype=torch.float32) if compute_ppc else None
    neur_out = torch.empty((n_columns, N, T), dtype=torch.float32) if compute_ppc else None
    samples_out = (
        torch.empty((n_columns, n_samples, D), dtype=torch.float32) if return_samples else None
    )

    sim_spec = copy.copy(estimator.spec)
    sim_spec.device = dev
    sim_spec.dtype = torch.float32
    u_dev = estimator.u.to(device=dev, dtype=torch.float32)
    k_dev = (
        estimator.kernel.to(device=dev, dtype=torch.float32)
        if estimator.kernel is not None
        else None
    )

    # Pre-draw base normal noise on CPU when a seed is given so chunk boundaries
    # never alter the RNG stream (guarantees chunked == unchunked exact parity).
    base_z_all: torch.Tensor | None = None
    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        base_z_all = torch.randn((n_columns, n_samples, D), dtype=torch.float32, generator=gen)

    n_chunks = math.ceil(n_columns / chunk_size)
    pbar = tqdm(
        range(0, n_columns, chunk_size),
        desc="Amortized laminar inference",
        leave=True,
        disable=(not show_progress or n_chunks <= 1),
    )
    for start in pbar:
        end = min(start + chunk_size, n_columns)
        x_c = bold_columns[start:end].to(device=dev, dtype=torch.float32)
        vw_c = (
            vein_weight[start:end].to(device=dev, dtype=torch.float32)
            if vein_weight is not None
            else None
        )

        if base_z_all is not None:
            ctx = estimator.flow.encode(x_c, vein_weight=vw_c)
            z_c = base_z_all[start:end].to(device=dev)
            ctx_exp = ctx[:, None, :].expand(end - start, n_samples, estimator.flow.context_dim)
            samps, _ = estimator.flow.inverse_from_base(z_c, ctx_exp)
        else:
            samps = estimator.flow.sample(x_c, n_samples=n_samples, vein_weight=vw_c)

        mean_c = samps.mean(dim=1)
        sd_c = samps.std(dim=1, unbiased=False)
        q_c = torch.quantile(samps, torch.tensor([0.05, 0.95], device=dev), dim=1)
        lo_c, hi_c = q_c[0], q_c[1]

        ff_m, ff_s, ff_p = compute_ff_fb_index(samps[..., :N])

        mean_out[start:end] = mean_c.cpu()
        sd_out[start:end] = sd_c.cpu()
        lo_out[start:end] = lo_c.cpu()
        hi_out[start:end] = hi_c.cpu()
        ff_mean_out[start:end] = ff_m.cpu()
        ff_sd_out[start:end] = ff_s.cpu()
        ff_prob_out[start:end] = ff_p.cpu()
        if samples_out is not None:
            samples_out[start:end] = samps.cpu()

        if compute_ppc:
            assert y_pred_out is not None and r2_out is not None and neur_out is not None
            pred_c, neur_c = simulate_bold_batch(
                mean_c,
                sim_spec,
                u_dev,
                estimator.n_scans,
                noise_sd=0.0,
                kernel=k_dev,
                delay_seconds=estimator.delay_seconds,
                integrator=estimator.integrator,
                return_neuronal=True,
            )
            assert isinstance(pred_c, torch.Tensor) and isinstance(neur_c, torch.Tensor)
            y_pred_out[start:end] = pred_c.cpu()
            r2_out[start:end] = _r2_per_column(x_c, pred_c).cpu()
            neur_out[start:end] = neur_c.cpu()

    return LaminarInferenceResult(
        param_names=estimator.param_names,
        posterior_mean=mean_out,
        posterior_sd=sd_out,
        ci_low=lo_out,
        ci_high=hi_out,
        neural_drive_mean=mean_out[:, :N],
        neural_drive_sd=sd_out[:, :N],
        neural_drive_ci_low=lo_out[:, :N],
        neural_drive_ci_high=hi_out[:, :N],
        ff_fb_index_mean=ff_mean_out,
        ff_fb_index_sd=ff_sd_out,
        ff_fb_prob_feedback=ff_prob_out,
        y_pred=y_pred_out,
        r2=r2_out,
        neuronal_timecourse=neur_out,
        samples=samples_out,
    )


@torch.no_grad()
def run_sbc(
    estimator: LaminarSBIEstimator,
    *,
    n_sbc: int = 100,
    n_posterior_samples: int = 100,
    n_bins: int = 10,
    device: torch.device | None = None,
    seed: int = 1234,
    show_progress: bool = False,
) -> SBCResult:
    """Simulation-Based Calibration (Talts et al. 2018) rank statistics & recovery."""
    dev = device if device is not None else next(estimator.flow.parameters()).device
    theta_true, bold_sim, vw_sim = _simulate_dataset(
        estimator.spec,
        estimator.prior,
        estimator.u,
        estimator.n_scans,
        n_sbc,
        kernel=estimator.kernel,
        delay_seconds=estimator.delay_seconds,
        integrator=estimator.integrator,
        device=dev,
        seed=seed,
        show_progress=show_progress,
    )

    inf = infer_columns(
        estimator,
        bold_sim,
        vein_weight=vw_sim,
        n_samples=n_posterior_samples,
        device=dev,
        compute_ppc=False,
        return_samples=True,
        seed=seed + 1,
        show_progress=show_progress,
    )
    assert inf.samples is not None

    th_true_np = theta_true.cpu().numpy()
    samps_np = inf.samples.cpu().numpy()  # (n_sbc, L, D)
    th_mean_np = inf.posterior_mean.cpu().numpy()
    th_sd_np = inf.posterior_sd.cpu().numpy()
    th_lo_np = inf.ci_low.cpu().numpy()
    th_hi_np = inf.ci_high.cpu().numpy()

    ranks = (samps_np < th_true_np[:, None, :]).sum(axis=1)  # (n_sbc, D)

    ks_pvalues: dict[str, float] = {}
    chi2_pvalues: dict[str, float] = {}
    r2_map: dict[str, float] = {}
    rmse_map: dict[str, float] = {}
    cov90_map: dict[str, float] = {}

    for d, name in enumerate(estimator.param_names):
        r_norm = (ranks[:, d] + 0.5) / (n_posterior_samples + 1.0)
        ks_pvalues[name] = float(scipy_stats.kstest(r_norm, "uniform").pvalue)

        counts, _ = np.histogram(ranks[:, d], bins=n_bins, range=(0, n_posterior_samples + 1))
        expected = np.full(n_bins, n_sbc / n_bins, dtype=np.float64)
        chi2_pvalues[name] = float(scipy_stats.chisquare(counts, f_exp=expected).pvalue)

        yt = th_true_np[:, d]
        yp = th_mean_np[:, d]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = max(float(np.sum((yt - yt.mean()) ** 2)), 1e-12)
        r2_map[name] = 1.0 - ss_res / ss_tot
        rmse_map[name] = float(np.sqrt(np.mean((yt - yp) ** 2)))
        cov90_map[name] = float(np.mean((yt >= th_lo_np[:, d]) & (yt <= th_hi_np[:, d])))

    return SBCResult(
        param_names=estimator.param_names,
        ranks=ranks,
        n_posterior_samples=n_posterior_samples,
        ks_pvalues=ks_pvalues,
        chi2_pvalues=chi2_pvalues,
        r2=r2_map,
        rmse=rmse_map,
        coverage_90=cov90_map,
        theta_true=th_true_np,
        theta_mean=th_mean_np,
        theta_sd=th_sd_np,
        theta_ci_low=th_lo_np,
        theta_ci_high=th_hi_np,
        sample_posteriors=samps_np[: min(n_sbc, 16)],
    )


@torch.no_grad()
def posterior_predictive_check(
    estimator: LaminarSBIEstimator,
    bold_columns: torch.Tensor,
    *,
    vein_weight: torch.Tensor | None = None,
    n_ppc_draws: int = 16,
    r2_threshold: float = 0.25,
    z_threshold: float = 3.0,
    device: torch.device | None = None,
    seed: int = 7,
) -> PPCResult:
    """Detect out-of-distribution / misspecified columns via posterior predictive draws."""
    dev = device if device is not None else next(estimator.flow.parameters()).device
    inf = infer_columns(
        estimator,
        bold_columns,
        vein_weight=vein_weight,
        n_samples=n_ppc_draws,
        device=dev,
        compute_ppc=False,
        return_samples=True,
        seed=seed,
        show_progress=False,
    )
    assert inf.samples is not None

    n_cols, K, T = bold_columns.shape
    sim_spec = copy.copy(estimator.spec)
    sim_spec.device = dev
    sim_spec.dtype = torch.float32
    u_dev = estimator.u.to(device=dev, dtype=torch.float32)
    k_dev = (
        estimator.kernel.to(device=dev, dtype=torch.float32)
        if estimator.kernel is not None
        else None
    )

    flat_theta = inf.samples.reshape(n_cols * n_ppc_draws, -1).to(dev)
    flat_pred = simulate_bold_batch(
        flat_theta,
        sim_spec,
        u_dev,
        estimator.n_scans,
        noise_sd=0.0,
        kernel=k_dev,
        delay_seconds=estimator.delay_seconds,
        integrator=estimator.integrator,
    )
    assert isinstance(flat_pred, torch.Tensor)
    preds = flat_pred.reshape(n_cols, n_ppc_draws, K, T).cpu()

    y_obs = bold_columns.cpu().to(torch.float32)
    y_mean = preds.mean(dim=1)
    y_sd = preds.std(dim=1, unbiased=False)
    # Include the midpoint observation noise floor so z-scores are well-scaled.
    obs_noise_floor = 0.5 * (estimator.prior.noise_sd_range[0] + estimator.prior.noise_sd_range[1])
    total_sd = torch.sqrt(y_sd.pow(2) + obs_noise_floor**2).clamp(min=1e-4)

    r2 = _r2_per_column(y_obs, y_mean)
    rmse = (y_obs - y_mean).pow(2).mean(dim=(-1, -2)).sqrt()
    z_rms = ((y_obs - y_mean) / total_sd).pow(2).mean(dim=(-1, -2)).sqrt()
    ood_mask = (r2 < r2_threshold) | (z_rms > z_threshold)

    return PPCResult(
        y_pred_mean=y_mean,
        y_pred_sd=y_sd,
        r2=r2,
        rmse=rmse,
        z_score_rms=z_rms,
        ood_mask=ood_mask,
    )


def save_estimator(estimator: LaminarSBIEstimator, path: str | Path) -> str:
    """Persist a trained :class:`LaminarSBIEstimator` to disk using safe primitives."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 1,
        "flow_state_dict": {k: v.detach().cpu() for k, v in estimator.flow.state_dict().items()},
        "flow_config": {
            "param_dim": estimator.flow.param_dim,
            "n_depths": estimator.flow.n_depths,
            "n_timepoints": estimator.flow.n_timepoints,
            "n_layers": estimator.flow.n_layers,
            "hidden_dim": estimator.flow.hidden_dim,
            "context_dim": estimator.flow.context_dim,
            "use_vein_weight": estimator.flow.use_vein_weight,
            "scale_bound": estimator.flow.scale_bound,
        },
        "spec_config": {
            "N": estimator.spec.N,
            "K": estimator.spec.K,
            "n_inputs": estimator.spec.n_inputs,
            "n_mod": estimator.spec.n_mod,
            "TE": estimator.spec.TE,
            "B0": estimator.spec.B0,
            "dt": estimator.spec.dt,
            "TR": estimator.spec.TR,
        },
        "prior_config": estimator.prior.to_dict(),
        "u": estimator.u.detach().cpu(),
        "n_scans": estimator.n_scans,
        "kernel": estimator.kernel.detach().cpu() if estimator.kernel is not None else None,
        "delay_seconds": estimator.delay_seconds,
        "integrator": estimator.integrator,
        "history": {
            "train_loss": list(estimator.history.train_loss),
            "val_loss": list(estimator.history.val_loss),
            "best_epoch": estimator.history.best_epoch,
            "best_val_loss": estimator.history.best_val_loss,
        },
    }
    torch.save(payload, out_path)
    return str(out_path)


def load_estimator(path: str | Path, *, device: torch.device | None = None) -> LaminarSBIEstimator:
    """Load a saved :class:`LaminarSBIEstimator` checkpoint onto ``device``."""
    dev = device if device is not None else torch.device("cpu")
    payload = torch.load(Path(path), map_location=dev, weights_only=True)

    fc = payload["flow_config"]
    flow = ConditionalRealNVP(
        param_dim=fc["param_dim"],
        n_depths=fc["n_depths"],
        n_timepoints=fc["n_timepoints"],
        n_layers=fc["n_layers"],
        hidden_dim=fc["hidden_dim"],
        context_dim=fc["context_dim"],
        use_vein_weight=fc["use_vein_weight"],
        scale_bound=fc["scale_bound"],
    ).to(dev)
    flow.load_state_dict(payload["flow_state_dict"])
    flow.eval()

    sc = payload["spec_config"]
    spec = ModelSpec(
        N=sc["N"],
        K=sc["K"],
        n_inputs=sc["n_inputs"],
        n_mod=sc["n_mod"],
        TE=sc["TE"],
        B0=sc["B0"],
        dt=sc["dt"],
        TR=sc["TR"],
        p0=P0(),
        dtype=torch.float32,
        device=dev,
    )
    prior = LaminarPrior.from_dict(payload["prior_config"])
    h = payload.get("history", {})
    history = TrainingHistory(
        train_loss=list(h.get("train_loss", [])),
        val_loss=list(h.get("val_loss", [])),
        best_epoch=int(h.get("best_epoch", 0)),
        best_val_loss=float(h.get("best_val_loss", float("inf"))),
    )
    kernel = payload.get("kernel")
    return LaminarSBIEstimator(
        flow=flow,
        spec=spec,
        prior=prior,
        u=payload["u"].to(dev),
        n_scans=int(payload["n_scans"]),
        kernel=kernel.to(dev) if kernel is not None else None,
        delay_seconds=payload.get("delay_seconds"),
        integrator=payload.get("integrator", "rk2"),
        history=history,
    )


# ---------------------------------------------------------------------------
# Ribbon-to-Laminar Column Sampling (4D NIfTI + FreeSurfer Surfaces -> SBI)
# ---------------------------------------------------------------------------


@dataclass
class RibbonSampledColumns:
    """Depth-sampled cortical columns extracted from a 4D BOLD volume along a ribbon.

    Depth axis follows the LBR-DCM convention: index ``0`` is **superficial**
    (closest to pial, fraction ``1 - 1 / (2K)``) and index ``K - 1`` is **deep**
    (closest to white, fraction ``1 / (2K)``).
    """

    bold: torch.Tensor  # (n_columns, K, T) float32, percent signal change
    vein_weight: torch.Tensor | None  # (n_columns,) float32 in [0, 1]
    fractions: np.ndarray  # (K,) depth fractions in [0, 1] (white=0, pial=1), superficial-first
    hemis: tuple[str, ...]
    n_vertices: dict[str, int]
    vertex_indices: dict[str, np.ndarray]
    hemi_slices: dict[str, slice]
    faces: dict[str, np.ndarray]

    def unmap_to_hemisphere(
        self,
        hemi: str,
        values: np.ndarray | torch.Tensor,
        *,
        fill: float = 0.0,
    ) -> np.ndarray:
        """Scatter per-column ``values`` ``(n_columns, ...)`` onto all vertices of ``hemi``."""
        arr = (
            values.detach().cpu().numpy()
            if isinstance(values, torch.Tensor)
            else np.asarray(values)
        )
        sl = self.hemi_slices[hemi]
        v_idx = self.vertex_indices[hemi]
        n_v = self.n_vertices[hemi]
        hemi_vals = arr[sl]
        out_shape = (n_v,) + hemi_vals.shape[1:]
        out = np.full(out_shape, fill, dtype=np.float32)
        out[v_idx] = hemi_vals.astype(np.float32, copy=False)
        return out


def _unpack_volume_and_affine(
    vol: tuple[np.ndarray, np.ndarray] | np.ndarray,
    default_affine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(vol, tuple):
        data, aff = vol
        return np.asarray(data, dtype=np.float32), np.asarray(aff, dtype=np.float64)
    return np.asarray(vol, dtype=np.float32), np.asarray(default_affine, dtype=np.float64)


def _normalize_vein_weight(values: np.ndarray, *, invert: bool = False) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    if invert:
        v = -v
    finite = np.isfinite(v)
    if not finite.any():
        return np.full(v.shape, 0.5, dtype=np.float32)
    vmin = float(np.min(v[finite]))
    vmax = float(np.max(v[finite]))
    if vmax - vmin <= 1e-12:
        return np.full(v.shape, 0.5, dtype=np.float32)
    norm = np.clip((v - vmin) / (vmax - vmin), 0.0, 1.0)
    norm = np.where(finite, norm, 0.5)
    return norm.astype(np.float32)


def sample_volume_to_laminar_columns(
    bold_4d: np.ndarray,
    affine: np.ndarray,
    surfaces: RibbonSurfaces | Sequence[RibbonSurfaces],
    *,
    n_depths: int = 6,
    equivolume: bool = True,
    interp: str = "linear",
    roi_mask: np.ndarray | Sequence[np.ndarray | None] | None = None,
    roi_affine: np.ndarray | None = None,
    vein_vol: tuple[np.ndarray, np.ndarray] | np.ndarray | None = None,
    t2s_vol: tuple[np.ndarray, np.ndarray] | np.ndarray | None = None,
    baseline_eps: float = 1e-6,
    show_progress: bool = False,
) -> RibbonSampledColumns:
    """Sample a 4D BOLD volume along white-to-pial depth surfaces into SBI columns.

    Builds ``n_depths`` depth surfaces via :func:`~fastfuncstuff.surface.projection.depth_surfaces`
    at bin centres ``1 - 1/(2K)`` down to ``1/(2K)`` (**superficial-first**, matching
    :mod:`fastfuncstuff.laminar.forward` where depth index 0 is closest to pial and
    index ``K - 1`` is closest to white), restricts to cortex vertices (and optional
    ``roi_mask``), samples the 4D volume across time using
    :class:`~fastfuncstuff.surface.sampling.VolumeSampler`, and converts each
    ``(column, depth)`` timeseries to percent signal change (``100 * (y - mean) / mean``).

    If ``vein_vol`` or ``t2s_vol`` is provided, samples it along the same ribbon and
    normalizes to ``[0, 1]`` as per-column ``vein_weight`` (shorter T2* -> higher weight).
    """
    from fastfuncstuff.surface.projection import depth_surfaces
    from fastfuncstuff.surface.sampling import VolumeSampler
    from fastfuncstuff.surface.volume_depth import RibbonSurfaces as _RibbonSurfaces

    bold_arr = np.asarray(bold_4d, dtype=np.float32)
    if bold_arr.ndim != 4:
        raise ValueError(f"bold_4d must be a 4D volume (X, Y, Z, T), got shape {bold_arr.shape}")
    if n_depths < 1:
        raise ValueError(f"n_depths must be >= 1, got {n_depths}")
    if vein_vol is not None and t2s_vol is not None:
        raise ValueError("Specify at most one of vein_vol and t2s_vol")

    aff = np.asarray(affine, dtype=np.float64)
    surf_list: list[_RibbonSurfaces] = (
        [surfaces] if isinstance(surfaces, _RibbonSurfaces) else list(surfaces)
    )
    if not surf_list:
        raise ValueError("At least one RibbonSurfaces hemisphere is required")

    # Superficial-first bin centres: 1 - 1/(2K) (near pial) .. 1/(2K) (near white)
    fractions = np.linspace(1.0 - 0.5 / n_depths, 0.5 / n_depths, n_depths, dtype=np.float64)

    # Resolve optional ROI mask (3D volume mask or per-hemisphere 1D boolean vertex mask)
    roi_sampler: VolumeSampler | None = None
    roi_vertex_masks: list[np.ndarray | None] | None = None
    if roi_mask is not None:
        if isinstance(roi_mask, np.ndarray) and roi_mask.ndim == 3:
            r_aff = aff if roi_affine is None else np.asarray(roi_affine, dtype=np.float64)
            roi_sampler = VolumeSampler(roi_mask.astype(np.float32), r_aff, mode="nearest")
        elif isinstance(roi_mask, np.ndarray) and roi_mask.ndim == 1:
            if len(surf_list) != 1:
                raise ValueError(
                    "A single 1D vertex roi_mask requires a single hemisphere; pass a sequence "
                    "of per-hemisphere masks for multiple hemispheres"
                )
            roi_vertex_masks = [np.asarray(roi_mask, dtype=bool)]
        else:
            masks_seq = list(roi_mask)
            if len(masks_seq) != len(surf_list):
                raise ValueError(
                    f"roi_mask sequence length ({len(masks_seq)}) must match surfaces ({len(surf_list)})"
                )
            roi_vertex_masks = [None if m is None else np.asarray(m, dtype=bool) for m in masks_seq]

    pts_parts: list[np.ndarray] = []
    hemis: list[str] = []
    n_vertices: dict[str, int] = {}
    vertex_indices: dict[str, np.ndarray] = {}
    hemi_slices: dict[str, slice] = {}
    faces_map: dict[str, np.ndarray] = {}

    col_offset = 0
    for idx_h, surf in enumerate(surf_list):
        n_v = int(surf.white.shape[0])
        keep = np.ones(n_v, dtype=bool)
        if surf.cortex is not None:
            keep &= np.asarray(surf.cortex, dtype=bool)
        if roi_sampler is not None:
            mid = 0.5 * (np.asarray(surf.white, np.float64) + np.asarray(surf.pial, np.float64))
            keep &= roi_sampler(mid) > 0.5
        elif roi_vertex_masks is not None and roi_vertex_masks[idx_h] is not None:
            m = roi_vertex_masks[idx_h]
            assert m is not None
            if m.shape[0] != n_v:
                raise ValueError(
                    f"ROI vertex mask for {surf.name} has length {m.shape[0]}, expected {n_v}"
                )
            keep &= m

        v_idx = np.flatnonzero(keep)
        pts = depth_surfaces(surf.white, surf.pial, surf.faces, fractions, equivolume=equivolume)
        sel_pts = pts[:, v_idx, :]  # (K, n_keep, 3)

        pts_parts.append(sel_pts)
        hemis.append(surf.name)
        n_vertices[surf.name] = n_v
        vertex_indices[surf.name] = v_idx
        hemi_slices[surf.name] = slice(col_offset, col_offset + int(v_idx.size))
        faces_map[surf.name] = np.asarray(surf.faces, dtype=np.int32)
        col_offset += int(v_idx.size)

    if col_offset == 0:
        raise ValueError("No cortical vertices selected after cortex/ROI masking")

    all_pts = np.concatenate(pts_parts, axis=1)  # (K, n_columns, 3)
    n_cols = all_pts.shape[1]
    n_time = bold_arr.shape[3]
    raw = np.empty((n_cols, n_depths, n_time), dtype=np.float32)

    pbar = tqdm(
        range(n_time),
        desc="Sampling 4D BOLD ribbon",
        leave=True,
        disable=(not show_progress or n_time <= 8),
    )
    for t in pbar:
        sampler = VolumeSampler(bold_arr[..., t], aff, mode=interp)
        raw[:, :, t] = sampler(all_pts).T  # (n_cols, K)

    # Convert each (column, depth) timeseries to percent signal change, guarding tiny baselines
    mean = raw.mean(axis=-1, keepdims=True)
    valid = np.abs(mean) > baseline_eps
    denom = np.where(valid, mean, 1.0)
    psc = np.where(valid, 100.0 * (raw - mean) / denom, 0.0).astype(np.float32)

    vein_weight: torch.Tensor | None = None
    if vein_vol is not None or t2s_vol is not None:
        is_t2s = t2s_vol is not None
        v_src = t2s_vol if is_t2s else vein_vol
        assert v_src is not None
        v_data, v_aff = _unpack_volume_and_affine(v_src, aff)
        v_sampler = VolumeSampler(v_data, v_aff, mode=interp)
        v_sampled = v_sampler(all_pts)  # (K, n_cols)
        v_col = np.nanmean(v_sampled, axis=0)
        vein_weight = torch.from_numpy(_normalize_vein_weight(v_col, invert=is_t2s))

    return RibbonSampledColumns(
        bold=torch.from_numpy(psc),
        vein_weight=vein_weight,
        fractions=fractions,
        hemis=tuple(hemis),
        n_vertices=n_vertices,
        vertex_indices=vertex_indices,
        hemi_slices=hemi_slices,
        faces=faces_map,
    )


__all__ = [
    "ActNorm1d",
    "AffineCouplingLayer",
    "ConditionalRealNVP",
    "LaminarInferenceResult",
    "LaminarPrior",
    "LaminarSBIEstimator",
    "PPCResult",
    "Permutation1d",
    "RibbonSampledColumns",
    "SBCResult",
    "SpatiotemporalSummaryEncoder",
    "TrainConfig",
    "TrainingHistory",
    "build_default_stimulus",
    "compute_ff_fb_index",
    "default_parameter_names",
    "infer_columns",
    "load_estimator",
    "posterior_predictive_check",
    "run_sbc",
    "sample_volume_to_laminar_columns",
    "save_estimator",
    "simulate_bold_batch",
    "theta_to_lbr_params",
    "train_posterior_estimator",
]
