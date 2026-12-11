"""Differentiable damped wave equation / neural field PDE inversion on cortical meshes.

Forward PDE on the triangulated manifold ``M``:

    d^2 u / dt^2 + 2 gamma(x) du/dt - c(x)^2 Delta_M u + omega_0(x)^2 u = I(x, t)

where ``-Delta_M = M^{-1} L`` is the cotangent Laplace-Beltrami operator.
Discretized with a second-order symplectic Störmer-Verlet / centered-damping
integrator and inverted via PyTorch autodiff with Dirichlet smoothness
regularization ``f^T L f`` to recover spatially varying local wave speed
``c(x)``, damping ``gamma(x)``, and natural frequency ``omega_0(x)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.memory import estimate_chunk_size
from fastfuncstuff.surface.smooth import torch_csr
from fastfuncstuff.utils import cpu_if_mps
from fastfuncstuff.waves.eigenmodes import CotangentLaplacian, build_cotangent_laplacian

_COMPILE_MIN_VERTS = 4096
_COMPILED_VERLET_UPDATE = None
_COMPILE_ATTEMPTED = False


class _SparseLaplacianOp:
    """Device-native sparse ``L @ u`` operator with full autograd support.

    Uses CSR ``torch.sparse.mm`` on backends where ``sparse_csr_mm`` runs
    natively (CUDA and CPU) and a Metal-native edge-list ``index_add_``
    operator when ``cpu_if_mps(device, "sparse_csr_mm") != device`` so MPS
    stays on-device without host<->device fallbacks.
    """

    def __init__(
        self,
        lap: CotangentLaplacian,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        *,
        force_edge_list: bool = False,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.n_vertices = lap.n_vertices
        self.mass = torch.as_tensor(lap.mass, dtype=torch.float32).to(device).to(dtype)
        self.inv_mass = 1.0 / torch.clamp(self.mass, min=1e-12)
        self.inv_mass_col = self.inv_mass[:, None]

        self.use_csr = (not force_edge_list) and (cpu_if_mps(device, "sparse_csr_mm") == device)
        self._L_csr: torch.Tensor | None = None
        self._diag: torch.Tensor | None = None
        self._row_idx: torch.Tensor | None = None
        self._col_idx: torch.Tensor | None = None
        self._off_val: torch.Tensor | None = None

        if self.use_csr:
            if dtype == torch.float32:
                self._L_csr = torch_csr(lap.stiffness, device)
            else:
                self._L_csr, _, _ = lap.to_torch_sparse(device=device, dtype=dtype)
        else:
            diag_np = lap.stiffness.diagonal()
            self._diag = torch.as_tensor(diag_np, dtype=torch.float32).to(device).to(dtype)[:, None]
            coo = lap.stiffness.tocoo()
            off_mask = coo.row != coo.col
            self._row_idx = torch.as_tensor(coo.row[off_mask], dtype=torch.int64, device=device)
            self._col_idx = torch.as_tensor(coo.col[off_mask], dtype=torch.int64, device=device)
            self._off_val = (
                torch.as_tensor(coo.data[off_mask], dtype=torch.float32)
                .to(device)
                .to(dtype)[:, None]
            )

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        """Apply stiffness matrix ``L @ u`` for ``(V, B)`` dense input ``u``."""
        if self._L_csr is not None:
            return torch.sparse.mm(self._L_csr, u)
        assert self._diag is not None
        assert self._row_idx is not None
        assert self._col_idx is not None
        assert self._off_val is not None
        out = self._diag * u
        out.index_add_(0, self._row_idx, self._off_val * u[self._col_idx])
        return out


@dataclass
class NeuralFieldResult:
    """Recovered per-vertex neural field PDE parameters and rollout diagnostics."""

    wave_speed: np.ndarray  # (V,) float32 c(x) >= 0
    damping: np.ndarray  # (V,) float32 gamma(x) >= 0
    omega0: np.ndarray  # (V,) float32 omega_0(x) >= 0
    predicted: np.ndarray  # (V, T) float32 PDE rollout prediction
    loss_history: np.ndarray  # (n_iters,) float64 optimization loss curve
    r2: float  # global variance explained by rollout
    vertex_r2: np.ndarray  # (V,) float32 per-vertex variance explained


def _inv_softplus(y: float, eps: float = 1e-4) -> float:
    """Inverse of ``softplus(x) = log(1 + exp(x))`` for positive ``y``."""
    y_safe = max(float(y), eps)
    if y_safe > 20.0:
        return y_safe
    return float(np.log(np.expm1(y_safe)))


def _verlet_update(
    u_prev: torch.Tensor,
    u_curr: torch.Tensor,
    lap_u: torch.Tensor,
    c_sq: torch.Tensor,
    gamma: torch.Tensor,
    omega0_sq: torch.Tensor,
    dt: float,
    forcing: torch.Tensor | None = None,
) -> torch.Tensor:
    """Elementwise centered-damping Störmer-Verlet update (fusion target)."""
    rhs = c_sq * lap_u + omega0_sq * u_curr
    if forcing is not None:
        rhs = rhs - forcing
    dt2 = dt * dt
    g_dt = gamma * dt
    return (2.0 * u_curr - (1.0 - g_dt) * u_prev - dt2 * rhs) / (1.0 + g_dt)


def _compiled_verlet_update_safe(
    u_prev: torch.Tensor,
    u_curr: torch.Tensor,
    lap_u: torch.Tensor,
    c_sq: torch.Tensor,
    gamma: torch.Tensor,
    omega0_sq: torch.Tensor,
    dt: float,
    forcing: torch.Tensor | None = None,
) -> torch.Tensor:
    global _COMPILED_VERLET_UPDATE
    fn = _COMPILED_VERLET_UPDATE
    if fn is not None:
        try:
            return fn(u_prev, u_curr, lap_u, c_sq, gamma, omega0_sq, dt, forcing)
        except Exception:
            _COMPILED_VERLET_UPDATE = None
    return _verlet_update(u_prev, u_curr, lap_u, c_sq, gamma, omega0_sq, dt, forcing)


def _get_verlet_update(n_verts: int):
    """Return compiled Verlet elementwise kernel for large meshes, eager for small ones."""
    global _COMPILED_VERLET_UPDATE, _COMPILE_ATTEMPTED
    if n_verts < _COMPILE_MIN_VERTS:
        return _verlet_update
    if not _COMPILE_ATTEMPTED:
        _COMPILE_ATTEMPTED = True
        try:
            _COMPILED_VERLET_UPDATE = torch.compile(_verlet_update)
        except Exception:
            _COMPILED_VERLET_UPDATE = None
    return _compiled_verlet_update_safe if _COMPILED_VERLET_UPDATE is not None else _verlet_update


def _verlet_step(
    u_prev: torch.Tensor,
    u_curr: torch.Tensor,
    lap_op: _SparseLaplacianOp | torch.Tensor,
    inv_mass: torch.Tensor,
    c_sq: torch.Tensor,
    gamma: torch.Tensor,
    omega0_sq: torch.Tensor,
    dt: float,
    forcing: torch.Tensor | None = None,
    *,
    update_fn=_verlet_update,
) -> torch.Tensor:
    """One second-order centered-damping Störmer-Verlet step for ``(V, B)`` states."""
    lu = (
        lap_op(u_curr)
        if isinstance(lap_op, _SparseLaplacianOp)
        else torch.sparse.mm(lap_op, u_curr)
    )
    lap_u = lu * inv_mass
    return update_fn(u_prev, u_curr, lap_u, c_sq, gamma, omega0_sq, dt, forcing)


def simulate_neural_field(
    vertices: np.ndarray,
    faces: np.ndarray,
    u0: np.ndarray | torch.Tensor,
    v0: np.ndarray | torch.Tensor | None,
    dt: float,
    n_steps: int,
    wave_speed: float | np.ndarray | torch.Tensor,
    damping: float | np.ndarray | torch.Tensor = 0.05,
    omega0: float | np.ndarray | torch.Tensor = 0.0,
    *,
    forcing: np.ndarray | torch.Tensor | None = None,
    n_substeps: int = 1,
    laplacian: CotangentLaplacian | None = None,
    device: torch.device | None = None,
) -> np.ndarray:
    """Simulate the damped cortical wave equation on a triangulated surface.

    Parameters
    ----------
    vertices : (V, 3) array
    faces : (F, 3) array
    u0 : (V,) initial field displacement
    v0 : (V,) initial field velocity (defaults to zero if None)
    dt : float
        Output sampling interval (seconds).
    n_steps : int
        Number of output frames ``T`` (including ``t = 0``).
    wave_speed : float or (V,) array
        Local wave speed ``c(x)``.
    damping : float or (V,) array
        Local damping rate ``gamma(x) >= 0``.
    omega0 : float or (V,) array
        Local natural angular frequency ``omega_0(x) >= 0``.
    forcing : (V, T) array, optional
        External drive ``I(x, t)``.
    n_substeps : int, default 1
        Internal integration substeps per ``dt`` for CFL stability.
    laplacian : CotangentLaplacian, optional
    device : torch.device, optional

    Returns
    -------
    u : (V, n_steps) float32 ndarray
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    if n_steps < 2:
        raise ValueError(f"n_steps must be >= 2, got {n_steps}")
    n_sub = max(1, int(n_substeps))

    dev = device if device is not None else torch.device("cpu")
    lap = laplacian if laplacian is not None else build_cotangent_laplacian(vertices, faces)
    n_verts = lap.n_vertices
    lap_op = _SparseLaplacianOp(lap, device=dev, dtype=torch.float32)
    inv_mass_col = lap_op.inv_mass_col
    update_fn = _get_verlet_update(n_verts)

    def _as_col(val: float | np.ndarray | torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(val, dtype=torch.float32, device=dev)
        if t.ndim == 0:
            return t.expand(n_verts, 1).clone()
        return t.reshape(n_verts, 1)

    c_col = _as_col(wave_speed)
    c_sq = c_col * c_col
    gamma_col = _as_col(damping)
    omega0_col = _as_col(omega0)
    omega0_sq = omega0_col * omega0_col

    u_curr = _as_col(u0)
    v_init = torch.zeros_like(u_curr) if v0 is None else _as_col(v0)

    force_t: torch.Tensor | None = None
    if forcing is not None:
        force_t = torch.as_tensor(forcing, dtype=torch.float32, device=dev)
        if force_t.shape != (n_verts, n_steps):
            raise ValueError(
                f"forcing must have shape ({n_verts}, {n_steps}), got {tuple(force_t.shape)}"
            )

    dt_sub = float(dt) / n_sub
    # Second-order Taylor start for the first substep: u^1 = u^0 + dt v^0 + 0.5 dt^2 a^0.
    with torch.no_grad():
        f0 = force_t[:, 0:1] if force_t is not None else None
        lap_u0 = lap_op(u_curr) * inv_mass_col
        a0 = -2.0 * gamma_col * v_init - c_sq * lap_u0 - omega0_sq * u_curr
        if f0 is not None:
            a0 = a0 + f0
        u_prev = u_curr
        u_next = u_curr + dt_sub * v_init + 0.5 * (dt_sub * dt_sub) * a0

        out = torch.empty((n_verts, n_steps), dtype=torch.float32, device=dev)
        out[:, 0] = u_prev[:, 0]

        sub_idx = 1  # u_next is at substep 1
        for step in range(1, n_steps):
            target_sub = step * n_sub
            while sub_idx < target_sub:
                t_frame = min(sub_idx // n_sub, n_steps - 1)
                f_now = force_t[:, t_frame : t_frame + 1] if force_t is not None else None
                u_new = _verlet_step(
                    u_prev,
                    u_next,
                    lap_op,
                    inv_mass_col,
                    c_sq,
                    gamma_col,
                    omega0_sq,
                    dt_sub,
                    forcing=f_now,
                    update_fn=update_fn,
                )
                u_prev, u_next = u_next, u_new
                sub_idx += 1
            out[:, step] = u_next[:, 0]

    return out.detach().cpu().numpy()


def _warm_start_global_params(
    u_obs: torch.Tensor,
    lap_op: _SparseLaplacianOp,
    dt: float,
    fit_omega0: bool,
) -> tuple[float, float, float]:
    """Closed-form global least-squares estimate of ``(c, gamma, omega0)``."""
    with torch.no_grad():
        u_mid = u_obs[:, 1:-1]  # (V, T-2)
        u_tt = (u_obs[:, 2:] - 2.0 * u_mid + u_obs[:, :-2]) / (dt * dt)
        u_t = (u_obs[:, 2:] - u_obs[:, :-2]) / (2.0 * dt)
        lap_u = lap_op(u_mid) * lap_op.inv_mass_col

        # Model: -u_tt = c^2 * (lap_u) + (2*gamma) * u_t + omega0^2 * u_mid
        y = (-u_tt).reshape(-1, 1)
        cols = [lap_u.reshape(-1), u_t.reshape(-1)]
        if fit_omega0:
            cols.append(u_mid.reshape(-1))
        X = torch.stack(cols, dim=1)
        sol = plinalg.lstsq(X, y).solution.reshape(-1).detach().cpu().numpy()

    c_sq = float(max(sol[0], 1e-4))
    gamma = float(max(0.5 * sol[1], 1e-4))
    omega0_sq = float(max(sol[2], 0.0)) if fit_omega0 and len(sol) > 2 else 0.0
    return float(np.sqrt(c_sq)), gamma, float(np.sqrt(omega0_sq))


def fit_neural_field(
    timeseries: np.ndarray | torch.Tensor,
    vertices: np.ndarray,
    faces: np.ndarray,
    dt: float,
    *,
    laplacian: CotangentLaplacian | None = None,
    n_iters: int = 150,
    lr: float = 0.05,
    rollout_steps: int = 8,
    smooth_reg: float = 1e-2,
    fit_omega0: bool = True,
    device: torch.device | None = None,
    verbose: bool = False,
) -> NeuralFieldResult:
    """Invert empirical 4D surface timeseries to recover local ``(c(x), gamma(x), omega0(x))``.

    Optimizes per-vertex wave speed, damping, and natural frequency via PyTorch
    autodiff over multi-step differentiable Störmer-Verlet rollouts with spatial
    Dirichlet energy regularization ``f^T L f / sum(M)``.

    Parameters
    ----------
    timeseries : (V, T) array or tensor
        Observed surface timeseries (``T >= 4``).
    vertices : (V, 3) array
    faces : (F, 3) array
    dt : float
        Sampling interval (TR in seconds).
    laplacian : CotangentLaplacian, optional
    n_iters : int, default 150
        Adam optimization steps.
    lr : float, default 0.05
        Adam learning rate.
    rollout_steps : int, default 8
        Multi-step rollout horizon per training window.
    smooth_reg : float, default 1e-2
        Spatial Dirichlet smoothness weight on ``c``, ``gamma``, ``omega0``.
    fit_omega0 : bool, default True
        Whether to fit the natural frequency term ``omega_0(x)``.
    device : torch.device, optional
    verbose : bool, default False
        Show tqdm progress bar.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    dev = device if device is not None else torch.device("cpu")
    lap = laplacian if laplacian is not None else build_cotangent_laplacian(vertices, faces)

    u_obs = torch.as_tensor(timeseries, dtype=torch.float32, device=dev)
    if u_obs.ndim != 2:
        raise ValueError(f"expected 2D (V, T) timeseries, got shape {tuple(u_obs.shape)}")
    n_verts, n_time = u_obs.shape
    if n_verts != lap.n_vertices:
        raise ValueError(f"timeseries has {n_verts} vertices, mesh has {lap.n_vertices}")
    if n_time < 4:
        raise ValueError(f"timeseries needs at least 4 timepoints, got {n_time}")

    lap_op = _SparseLaplacianOp(lap, device=dev, dtype=torch.float32)
    inv_mass_col = lap_op.inv_mass_col
    total_mass = float(torch.sum(lap_op.mass).item())
    update_fn = _get_verlet_update(n_verts)

    # Normalize amplitude scale for well-conditioned gradients (PDE is linear in u).
    data_scale = float(torch.std(u_obs).item())
    if data_scale < 1e-12:
        data_scale = 1.0
    u_norm = u_obs / data_scale

    # Global closed-form warm start.
    c0, g0, w0 = _warm_start_global_params(u_norm, lap_op, dt, fit_omega0=fit_omega0)

    theta_c = torch.full(
        (n_verts, 1), _inv_softplus(c0), dtype=torch.float32, device=dev, requires_grad=True
    )
    theta_g = torch.full(
        (n_verts, 1), _inv_softplus(g0), dtype=torch.float32, device=dev, requires_grad=True
    )
    params = [theta_c, theta_g]
    if fit_omega0:
        theta_w = torch.full(
            (n_verts, 1),
            _inv_softplus(max(w0, 1e-3)),
            dtype=torch.float32,
            device=dev,
            requires_grad=True,
        )
        params.append(theta_w)
        zero_w_sq = None
    else:
        theta_w = None
        zero_w_sq = torch.zeros((n_verts, 1), dtype=torch.float32, device=dev)

    horizon = int(min(max(1, rollout_steps), n_time - 2))
    n_windows = n_time - 1 - horizon  # valid window start indices: 0 .. n_windows - 1

    # Chunk windows over memory budget so large meshes/long series stay within RAM/VRAM.
    win_chunk = estimate_chunk_size(
        n_voxels=max(1, n_windows),
        n_timepoints=n_verts,
        n_regressors=max(2, horizon),
        device=dev,
        operation="glm",
        min_chunk_size=1,
        empty_cache=False,
    )
    win_chunk = max(1, min(n_windows, win_chunk))

    if dev.type == "cuda":
        try:
            optimizer = torch.optim.Adam(params, lr=lr, fused=True)
        except (RuntimeError, TypeError):
            optimizer = torch.optim.Adam(params, lr=lr)
    else:
        optimizer = torch.optim.Adam(params, lr=lr)
    loss_history_t = torch.empty(n_iters, dtype=torch.float32, device=dev)
    inv_total_mass = 1.0 / max(total_mass, 1e-12)

    def _dirichlet(field_col: torch.Tensor) -> torch.Tensor:
        return torch.sum(field_col * lap_op(field_col)) * inv_total_mass

    pbar = tqdm(
        range(n_iters),
        desc="fit_neural_field",
        leave=True,
        disable=not verbose or n_iters < 10,
    )
    for it in pbar:
        optimizer.zero_grad(set_to_none=True)
        c_col = F.softplus(theta_c) + 1e-4
        c_sq = c_col * c_col
        g_col = F.softplus(theta_g)
        if theta_w is not None:
            w_col = F.softplus(theta_w)
            w_sq = w_col * w_col
        else:
            w_col = None
            assert zero_w_sq is not None
            w_sq = zero_w_sq

        data_loss = torch.zeros((), dtype=torch.float32, device=dev)
        n_batches = 0
        for b0 in range(0, n_windows, win_chunk):
            b1 = min(b0 + win_chunk, n_windows)
            # Contiguous slices stay zero-copy views on device (no fancy-index gathers).
            u_prev = u_norm[:, b0:b1]
            u_curr = u_norm[:, b0 + 1 : b1 + 1]
            blk_loss = torch.zeros((), dtype=torch.float32, device=dev)
            for h in range(horizon):
                u_next = _verlet_step(
                    u_prev,
                    u_curr,
                    lap_op,
                    inv_mass_col,
                    c_sq,
                    g_col,
                    w_sq,
                    dt,
                    update_fn=update_fn,
                )
                target = u_norm[:, b0 + 2 + h : b1 + 2 + h]
                blk_loss = blk_loss + F.mse_loss(u_next, target)
                u_prev, u_curr = u_curr, u_next
            data_loss = data_loss + blk_loss / horizon
            n_batches += 1
        data_loss = data_loss / max(n_batches, 1)

        reg_loss = torch.zeros((), dtype=torch.float32, device=dev)
        if smooth_reg > 0.0:
            reg_loss = _dirichlet(c_col) + _dirichlet(g_col)
            if w_col is not None:
                reg_loss = reg_loss + _dirichlet(w_col)
            reg_loss = smooth_reg * reg_loss

        loss = data_loss + reg_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        optimizer.step()
        # Keep loss history on-device to avoid per-iteration host<->device syncs.
        loss_history_t[it] = loss.detach()

    loss_history = loss_history_t.cpu().numpy().astype(np.float64)

    # Full-trajectory rollout prediction using fitted parameters.
    with torch.no_grad():
        c_final = (F.softplus(theta_c) + 1e-4).detach()
        g_final = F.softplus(theta_g).detach()
        w_final = F.softplus(theta_w).detach() if theta_w is not None else torch.zeros_like(c_final)

        pred = torch.empty_like(u_obs)
        pred[:, 0] = u_obs[:, 0]
        pred[:, 1] = u_obs[:, 1]
        u_prev = u_obs[:, 0:1]
        u_curr = u_obs[:, 1:2]
        c_sq = c_final * c_final
        w_sq = w_final * w_final
        for t in range(2, n_time):
            u_next = _verlet_step(
                u_prev,
                u_curr,
                lap_op,
                inv_mass_col,
                c_sq,
                g_final,
                w_sq,
                dt,
                update_fn=update_fn,
            )
            pred[:, t] = u_next[:, 0]
            u_prev, u_curr = u_curr, u_next

    obs_np = u_obs.detach().cpu().numpy()
    pred_np = pred.detach().cpu().numpy()

    # Variance explained R^2 (excluding the 2 initial condition frames).
    obs_eval = obs_np[:, 2:]
    pred_eval = pred_np[:, 2:]
    ss_res_v = np.sum((obs_eval - pred_eval) ** 2, axis=1)
    ss_tot_v = np.sum((obs_eval - np.mean(obs_eval, axis=1, keepdims=True)) ** 2, axis=1)
    vertex_r2 = np.where(ss_tot_v > 1e-18, 1.0 - ss_res_v / np.maximum(ss_tot_v, 1e-18), 0.0)
    vertex_r2 = np.clip(vertex_r2, -1.0, 1.0).astype(np.float32)

    tot_ss = float(np.sum(ss_tot_v))
    global_r2 = float(1.0 - np.sum(ss_res_v) / tot_ss) if tot_ss > 1e-18 else 0.0

    return NeuralFieldResult(
        wave_speed=c_final[:, 0].cpu().numpy().astype(np.float32),
        damping=g_final[:, 0].cpu().numpy().astype(np.float32),
        omega0=w_final[:, 0].cpu().numpy().astype(np.float32),
        predicted=pred_np.astype(np.float32),
        loss_history=loss_history,
        r2=global_r2,
        vertex_r2=vertex_r2,
    )
