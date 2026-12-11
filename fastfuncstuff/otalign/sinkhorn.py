"""GPU-accelerated log-domain entropic Optimal Transport and FUGW solvers.

Implements:
- ``sinkhorn_log``: numerically stable log-domain Sinkhorn-Knopp for both
  balanced (``rho=None`` / ``rho=inf``) and unbalanced KL-relaxed
  (``rho < inf``) optimal transport, with memory-aware row/column chunking via
  :func:`fastfuncstuff.memory.estimate_chunk_size`.
- ``sinkhorn_log_tiled``: $O(N + M)$-memory tiled online-logsumexp Sinkhorn
  computing feature + low-rank geometry costs on the fly per tile without ever
  materializing an ``(N, M)`` matrix, paired with :class:`TiledPlan`,
  :func:`apply_tiled_plan`, :func:`tiled_plan_marginals`, and
  :func:`materialize_plan`.
- ``fugw_align``: Fused Unbalanced Gromov-Wasserstein (FUGW) block-coordinate
  descent minimizing

      (1 - alpha) <C_feat, P>
      + alpha sum_{i,j,k,l} |D_X(i, k) - D_Y(j, l)|^2 P_{ij} P_{kl}
      + rho (KL(P 1 || a) + KL(P^T 1 || b))
      + eps KL(P || a x b)

  supporting both dense distance matrices ``(D_x, D_y)`` via the $O(n^2)$
  factored GW gradient and low-rank / spectral geometry embeddings
  ``(geom_x, geom_y)`` without materializing $N \\times N$ distance matrices.
- ``fugw_coarse_to_fine``: landmark-accelerated multiscale FUGW for large
  vertex counts, automatically using tiled $O(N + M)$ polish whenever
  ``N_s * N_t > max_dense_elements``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from tqdm.auto import tqdm

from fastfuncstuff.memory import estimate_chunk_size


@dataclass
class SinkhornResult:
    """Output of :func:`sinkhorn_log`."""

    plan: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor
    n_iter: int
    converged: bool
    marginal_err: float


@dataclass
class TiledPlan:
    """Implicit $O(N + M)$ factored representation of an entropic transport plan.

    Represents ``P_{ij} = exp(u_i + log_a_i + v_j + log_b_j - C_{ij} / eps)``
    where the cost tile is evaluated on the fly as

        C_{ij} = feat_scale * ||fx_i - fy_j||^2
                 + (phi_x @ m_xy @ phi_y^T)_{ij}
                 + row_bias_i + col_bias_j.
    """

    u: torch.Tensor
    v: torch.Tensor
    log_a: torch.Tensor
    log_b: torch.Tensor
    eps: float
    n: int
    m: int
    fx: torch.Tensor | None = None
    fy: torch.Tensor | None = None
    feat_scale: float = 1.0
    phi_x: torch.Tensor | None = None
    phi_y: torch.Tensor | None = None
    m_xy: torch.Tensor | None = None
    row_bias: torch.Tensor | None = None
    col_bias: torch.Tensor | None = None
    tile_rows: int | None = None
    tile_cols: int | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.n, self.m)

    def apply(self, x: torch.Tensor, *, transpose: bool = False) -> torch.Tensor:
        """Compute ``P @ x`` (``transpose=False``) or ``P^T @ x`` (``transpose=True``)."""
        return apply_tiled_plan(
            self.u,
            self.v,
            self.log_a,
            self.log_b,
            self.fx,
            self.fy,
            x,
            eps=self.eps,
            feat_scale=self.feat_scale,
            phi_x=self.phi_x,
            phi_y=self.phi_y,
            m_xy=self.m_xy,
            row_bias=self.row_bias,
            col_bias=self.col_bias,
            transpose=transpose,
            tile_rows=self.tile_rows,
            tile_cols=self.tile_cols,
        )

    def marginals(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return exact ``(P 1, P^T 1)`` in $O(N + M)$ memory."""
        return tiled_plan_marginals(
            self.u,
            self.v,
            self.log_a,
            self.log_b,
            self.fx,
            self.fy,
            eps=self.eps,
            feat_scale=self.feat_scale,
            phi_x=self.phi_x,
            phi_y=self.phi_y,
            m_xy=self.m_xy,
            row_bias=self.row_bias,
            col_bias=self.col_bias,
            tile_rows=self.tile_rows,
            tile_cols=self.tile_cols,
        )

    def materialize(self) -> torch.Tensor:
        """Materialize the dense ``(n, m)`` transport plan (small problems only)."""
        return materialize_plan(
            self.u,
            self.v,
            self.log_a,
            self.log_b,
            self.fx,
            self.fy,
            eps=self.eps,
            feat_scale=self.feat_scale,
            phi_x=self.phi_x,
            phi_y=self.phi_y,
            m_xy=self.m_xy,
            row_bias=self.row_bias,
            col_bias=self.col_bias,
            tile_rows=self.tile_rows,
            tile_cols=self.tile_cols,
        )


@dataclass
class TiledSinkhornResult:
    """Output of :func:`sinkhorn_log_tiled`."""

    tiled_plan: TiledPlan
    u: torch.Tensor
    v: torch.Tensor
    log_a: torch.Tensor
    log_b: torch.Tensor
    n_iter: int
    converged: bool
    marginal_err: float


@dataclass
class FUGWResult:
    """Output of :func:`fugw_align` and :func:`fugw_coarse_to_fine`."""

    plan: torch.Tensor | None
    loss_history: list[float]
    n_iter: int
    converged: bool
    alpha: float
    rho: float | None
    eps: float
    tiled_plan: TiledPlan | None = None


def _resolve_weights(
    weights: torch.Tensor | None,
    n: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if weights is None:
        return torch.full((n,), 1.0 / n, dtype=dtype, device=device)
    w = torch.as_tensor(weights, dtype=dtype, device=device).reshape(-1)
    if w.shape[0] != n:
        raise ValueError(f"Expected weight vector of length {n}, got {w.shape[0]}")
    if torch.any(w < 0):
        raise ValueError("Marginal weights must be non-negative")
    total = float(w.sum().item())
    if total <= 0.0:
        raise ValueError("Marginal weights must have positive sum")
    return w / total


def _chunked_logsumexp_rows(
    cost: torch.Tensor,
    v_plus_logb: torch.Tensor,
    eps: float,
    row_chunk: int,
) -> torch.Tensor:
    """Compute ``logsumexp_j(v_j + log b_j - C_{ij} / eps)`` in row chunks."""
    n = cost.shape[0]
    if row_chunk >= n:
        return torch.logsumexp(v_plus_logb.unsqueeze(0) - cost / eps, dim=1)
    out = torch.empty(n, dtype=cost.dtype, device=cost.device)
    inv_eps = 1.0 / eps
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        out[r0:r1] = torch.logsumexp(v_plus_logb.unsqueeze(0) - cost[r0:r1] * inv_eps, dim=1)
    return out


def _chunked_logsumexp_cols(
    cost: torch.Tensor,
    u_plus_loga: torch.Tensor,
    eps: float,
    col_chunk: int,
) -> torch.Tensor:
    """Compute ``logsumexp_i(u_i + log a_i - C_{ij} / eps)`` in column chunks."""
    m = cost.shape[1]
    if col_chunk >= m:
        return torch.logsumexp(u_plus_loga.unsqueeze(1) - cost / eps, dim=0)
    out = torch.empty(m, dtype=cost.dtype, device=cost.device)
    inv_eps = 1.0 / eps
    for c0 in range(0, m, col_chunk):
        c1 = min(c0 + col_chunk, m)
        out[c0:c1] = torch.logsumexp(u_plus_loga.unsqueeze(1) - cost[:, c0:c1] * inv_eps, dim=0)
    return out


def _plan_chunk_size(n: int, m: int, device: torch.device, dtype: torch.dtype) -> int:
    """Choose a safe chunk size along the leading dimension using memory.py."""
    use_double = dtype == torch.float64
    # Treat each row as a "voxel" with m columns of working buffer.
    chunk = estimate_chunk_size(
        n_voxels=max(n, m),
        n_timepoints=max(m, 1),
        n_regressors=4,
        device=device,
        operation="glm",
        min_chunk_size=128,
        use_double=use_double,
        empty_cache=False,
    )
    return max(128, int(chunk))


def sinkhorn_log(
    cost: torch.Tensor,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    *,
    eps: float = 0.05,
    rho: float | None = None,
    max_iter: int = 500,
    tol: float = 1e-6,
    chunk_size: int | None = None,
    device: torch.device | None = None,
    u_init: torch.Tensor | None = None,
    v_init: torch.Tensor | None = None,
    return_result: bool = False,
) -> torch.Tensor | SinkhornResult:
    """Log-domain Sinkhorn-Knopp for balanced and unbalanced entropic OT.

    Solves

        min_{P >= 0} <C, P>
                     + rho * (KL(P 1 || a) + KL(P^T 1 || b))
                     + eps * KL(P || a x b)

    When ``rho is None`` or ``math.isinf(rho)``, solves the balanced problem
    with exact marginal constraints ``P 1 = a`` and ``P^T 1 = b``.

    Parameters
    ----------
    cost : torch.Tensor
        ``(n, m)`` non-negative (or arbitrary finite) transport cost matrix.
    a, b : torch.Tensor, optional
        Source ``(n,)`` and target ``(m,)`` probability histograms. Defaults to
        uniform distributions.
    eps : float, default=0.05
        Entropic regularization strength (> 0).
    rho : float or None, default=None
        KL marginal relaxation weight. ``None`` or ``inf`` gives balanced OT;
        smaller finite values allow greater mass creation/destruction.
    max_iter : int, default=500
        Maximum Sinkhorn iterations.
    tol : float, default=1e-6
        Convergence tolerance on dual potential change (and marginal error for
        balanced OT).
    chunk_size : int, optional
        Row/column chunk size for log-sum-exp reductions. Defaults to an
        estimate from :func:`fastfuncstuff.memory.estimate_chunk_size`.
    device : torch.device, optional
        Target device. Defaults to ``cost.device``.
    u_init, v_init : torch.Tensor, optional
        Warm-start log dual potentials ``(n,)`` and ``(m,)``.
    return_result : bool, default=False
        If True, return :class:`SinkhornResult`; otherwise return the ``(n, m)``
        transport plan tensor directly.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    balanced = rho is None or math.isinf(rho)
    if not balanced and rho is not None and rho <= 0.0:
        raise ValueError(f"rho must be positive or None/inf, got {rho}")

    target_device = device if device is not None else cost.device
    c = torch.as_tensor(cost, device=target_device)
    if c.ndim != 2:
        raise ValueError(f"cost must be 2-D (n, m), got shape {tuple(c.shape)}")
    if not torch.is_floating_point(c):
        c = c.to(torch.float32)

    n, m = c.shape
    dtype = c.dtype
    a_w = _resolve_weights(a, n, device=target_device, dtype=dtype)
    b_w = _resolve_weights(b, m, device=target_device, dtype=dtype)

    tiny = torch.finfo(dtype).tiny
    log_a = torch.log(a_w.clamp_min(tiny))
    log_b = torch.log(b_w.clamp_min(tiny))

    tau = 1.0 if balanced else float(rho / (rho + eps))

    u = (
        torch.zeros(n, dtype=dtype, device=target_device)
        if u_init is None
        else torch.as_tensor(u_init, dtype=dtype, device=target_device).clone()
    )
    v = (
        torch.zeros(m, dtype=dtype, device=target_device)
        if v_init is None
        else torch.as_tensor(v_init, dtype=dtype, device=target_device).clone()
    )

    step_chunk = (
        chunk_size if chunk_size is not None else _plan_chunk_size(n, m, target_device, dtype)
    )

    converged = False
    n_iter = 0
    err = float("inf")

    for it in range(1, max_iter + 1):
        n_iter = it
        u_prev = u
        lse_row = _chunked_logsumexp_rows(c, v + log_b, eps, step_chunk)
        u = -tau * lse_row
        lse_col = _chunked_logsumexp_cols(c, u + log_a, eps, step_chunk)
        v = -tau * lse_col

        if it % 5 == 0 or it == max_iter:
            du = float((u - u_prev).abs().max().item())
            if balanced:
                # Check actual row marginal residual in log-domain before materializing P.
                row_lse = _chunked_logsumexp_rows(c, v + log_b, eps, step_chunk)
                row_marg = torch.exp(u + log_a + row_lse)
                err = float((row_marg - a_w).abs().max().item())
                if max(du, err) < tol:
                    converged = True
                    break
            else:
                err = du
                if du < tol:
                    converged = True
                    break

    # Materialize transport plan P_{ij} = exp(u_i + v_j - C_{ij}/eps + log a_i + log b_j).
    log_p = (u + log_a).unsqueeze(1) + (v + log_b).unsqueeze(0) - c / eps
    plan = torch.exp(log_p)

    if return_result:
        if balanced:
            err = float(
                max(
                    (plan.sum(dim=1) - a_w).abs().max().item(),
                    (plan.sum(dim=0) - b_w).abs().max().item(),
                )
            )
        return SinkhornResult(
            plan=plan,
            u=u,
            v=v,
            n_iter=n_iter,
            converged=converged,
            marginal_err=err,
        )
    return plan


def _to_device_dtype(x: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    # Move before casting to avoid MPS one-call float64 zeroing.
    return torch.as_tensor(x).to(device).to(dtype)


def _plan_tile_sizes(
    n: int,
    m: int,
    device: torch.device,
    dtype: torch.dtype,
    tile_rows: int | None = None,
    tile_cols: int | None = None,
) -> tuple[int, int]:
    """Choose safe ``(tile_rows, tile_cols)`` via :func:`estimate_chunk_size`."""
    use_double = dtype == torch.float64
    max_side = 2048 if device.type == "cpu" else 4096
    c_guess = min(m, max_side) if tile_cols is None else max(1, min(m, int(tile_cols)))
    if tile_rows is not None:
        r_size = max(1, min(n, int(tile_rows)))
    else:
        est_r = estimate_chunk_size(
            n_voxels=max(n, 1),
            n_timepoints=max(c_guess, 1),
            n_regressors=4,
            device=device,
            operation="glm",
            min_chunk_size=64,
            use_double=use_double,
            empty_cache=False,
        )
        r_size = max(64, min(n, max_side, int(est_r)))
    if tile_cols is not None:
        c_size = max(1, min(m, int(tile_cols)))
    else:
        est_c = estimate_chunk_size(
            n_voxels=max(m, 1),
            n_timepoints=max(r_size, 1),
            n_regressors=4,
            device=device,
            operation="glm",
            min_chunk_size=64,
            use_double=use_double,
            empty_cache=False,
        )
        c_size = max(64, min(m, max_side, int(est_c)))
    return min(n, r_size), min(m, c_size)


def _prepare_tiled_factors(
    fx: torch.Tensor | None,
    fy: torch.Tensor | None,
    *,
    feat_scale: float,
    phi_x: torch.Tensor | None,
    phi_y: torch.Tensor | None,
    m_xy: torch.Tensor | None,
    row_bias: torch.Tensor | None,
    col_bias: torch.Tensor | None,
    n: int,
    m: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Validate and prepare on-device tiled cost factors."""
    fx_t = fy_t = fx_sq = fy_sq = None
    if fx is not None or fy is not None:
        if fx is None or fy is None:
            raise ValueError("Provide both fx and fy, or neither")
        fx_t = _to_device_dtype(fx, device, dtype)
        fy_t = _to_device_dtype(fy, device, dtype)
        if fx_t.ndim != 2 or fy_t.ndim != 2:
            raise ValueError(
                f"fx and fy must be 2-D, got {tuple(fx_t.shape)} and {tuple(fy_t.shape)}"
            )
        if fx_t.shape[0] != n or fy_t.shape[0] != m or fx_t.shape[1] != fy_t.shape[1]:
            raise ValueError(
                f"Feature shape mismatch: fx {tuple(fx_t.shape)}, fy {tuple(fy_t.shape)}, "
                f"expected ({n}, d) and ({m}, d)"
            )
        if feat_scale != 0.0:
            fx_sq = (fx_t * fx_t).sum(dim=1)
            fy_sq = (fy_t * fy_t).sum(dim=1)

    phi_x_m = phi_y_t = None
    if phi_x is not None or phi_y is not None:
        if phi_x is None or phi_y is None:
            raise ValueError("Provide both phi_x and phi_y, or neither")
        px_t = _to_device_dtype(phi_x, device, dtype)
        phi_y_t = _to_device_dtype(phi_y, device, dtype)
        if px_t.ndim != 2 or phi_y_t.ndim != 2 or px_t.shape[0] != n or phi_y_t.shape[0] != m:
            raise ValueError(
                f"Low-rank factor shape mismatch: phi_x {tuple(px_t.shape)}, "
                f"phi_y {tuple(phi_y_t.shape)}, expected ({n}, k_x) and ({m}, k_y)"
            )
        if m_xy is not None:
            m_t = _to_device_dtype(m_xy, device, dtype)
            if m_t.shape != (px_t.shape[1], phi_y_t.shape[1]):
                raise ValueError(
                    f"m_xy shape {tuple(m_t.shape)} incompatible with "
                    f"phi_x {tuple(px_t.shape)} and phi_y {tuple(phi_y_t.shape)}"
                )
            phi_x_m = px_t @ m_t
        else:
            if px_t.shape[1] != phi_y_t.shape[1]:
                raise ValueError(
                    f"phi_x and phi_y column mismatch ({px_t.shape[1]} vs {phi_y_t.shape[1]}) "
                    "without m_xy"
                )
            phi_x_m = px_t

    rb_t = None
    if row_bias is not None:
        rb_t = _to_device_dtype(row_bias, device, dtype).reshape(-1)
        if rb_t.shape[0] != n:
            raise ValueError(f"row_bias length {rb_t.shape[0]} != {n}")

    cb_t = None
    if col_bias is not None:
        cb_t = _to_device_dtype(col_bias, device, dtype).reshape(-1)
        if cb_t.shape[0] != m:
            raise ValueError(f"col_bias length {cb_t.shape[0]} != {m}")

    return fx_t, fy_t, fx_sq, fy_sq, phi_x_m, phi_y_t, rb_t, cb_t


def _cost_tile_core(
    r0: int,
    r1: int,
    c0: int,
    c1: int,
    *,
    fx: torch.Tensor | None,
    fy: torch.Tensor | None,
    fx_sq: torch.Tensor | None,
    fy_sq: torch.Tensor | None,
    feat_scale: float,
    phi_x_m: torch.Tensor | None,
    phi_y: torch.Tensor | None,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Evaluate non-separable cost tile ``C0[r0:r1, c0:c1]`` on the fly."""
    c_tile: torch.Tensor | None = None
    if (
        fx is not None
        and fy is not None
        and fx_sq is not None
        and fy_sq is not None
        and feat_scale != 0.0
    ):
        d_sq = (
            fx_sq[r0:r1].unsqueeze(1) + fy_sq[c0:c1].unsqueeze(0) - 2.0 * (fx[r0:r1] @ fy[c0:c1].T)
        ).clamp_min_(0.0)
        c_tile = d_sq * feat_scale if feat_scale != 1.0 else d_sq
    if phi_x_m is not None and phi_y is not None:
        cross = phi_x_m[r0:r1] @ phi_y[c0:c1].T
        c_tile = cross if c_tile is None else c_tile + cross
    if c_tile is None:
        c_tile = torch.zeros((r1 - r0, c1 - c0), dtype=dtype, device=device)
    return c_tile


def _tiled_logsumexp_rows(
    n: int,
    m: int,
    v_eff: torch.Tensor,
    row_shift: torch.Tensor | None,
    inv_eps: float,
    r_tile: int,
    c_tile_size: int,
    *,
    fx: torch.Tensor | None,
    fy: torch.Tensor | None,
    fx_sq: torch.Tensor | None,
    fy_sq: torch.Tensor | None,
    feat_scale: float,
    phi_x_m: torch.Tensor | None,
    phi_y: torch.Tensor | None,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Online log-sum-exp over columns for every row without materializing ``(n, m)``."""
    out = torch.empty(n, dtype=dtype, device=device)
    for r0 in range(0, n, r_tile):
        r1 = min(r0 + r_tile, n)
        m_acc: torch.Tensor | None = None
        s_acc: torch.Tensor | None = None
        for c0 in range(0, m, c_tile_size):
            c1 = min(c0 + c_tile_size, m)
            c_tile = _cost_tile_core(
                r0,
                r1,
                c0,
                c1,
                fx=fx,
                fy=fy,
                fx_sq=fx_sq,
                fy_sq=fy_sq,
                feat_scale=feat_scale,
                phi_x_m=phi_x_m,
                phi_y=phi_y,
                dtype=dtype,
                device=device,
            )
            logits = v_eff[c0:c1].unsqueeze(0) - c_tile * inv_eps
            tile_max = logits.max(dim=1).values
            tile_sum = torch.exp(logits - tile_max.unsqueeze(1)).sum(dim=1)
            if m_acc is None or s_acc is None:
                m_acc = tile_max
                s_acc = tile_sum
            else:
                new_max = torch.maximum(m_acc, tile_max)
                s_acc = s_acc * torch.exp(m_acc - new_max) + tile_sum * torch.exp(
                    tile_max - new_max
                )
                m_acc = new_max
        assert m_acc is not None and s_acc is not None
        out[r0:r1] = m_acc + torch.log(s_acc)
    if row_shift is not None:
        out = out + row_shift
    return out


def _tiled_logsumexp_cols(
    n: int,
    m: int,
    u_eff: torch.Tensor,
    col_shift: torch.Tensor | None,
    inv_eps: float,
    r_tile: int,
    c_tile_size: int,
    *,
    fx: torch.Tensor | None,
    fy: torch.Tensor | None,
    fx_sq: torch.Tensor | None,
    fy_sq: torch.Tensor | None,
    feat_scale: float,
    phi_x_m: torch.Tensor | None,
    phi_y: torch.Tensor | None,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Online log-sum-exp over rows for every column without materializing ``(n, m)``."""
    out = torch.empty(m, dtype=dtype, device=device)
    for c0 in range(0, m, c_tile_size):
        c1 = min(c0 + c_tile_size, m)
        m_acc: torch.Tensor | None = None
        s_acc: torch.Tensor | None = None
        for r0 in range(0, n, r_tile):
            r1 = min(r0 + r_tile, n)
            c_tile = _cost_tile_core(
                r0,
                r1,
                c0,
                c1,
                fx=fx,
                fy=fy,
                fx_sq=fx_sq,
                fy_sq=fy_sq,
                feat_scale=feat_scale,
                phi_x_m=phi_x_m,
                phi_y=phi_y,
                dtype=dtype,
                device=device,
            )
            logits = u_eff[r0:r1].unsqueeze(1) - c_tile * inv_eps
            tile_max = logits.max(dim=0).values
            tile_sum = torch.exp(logits - tile_max.unsqueeze(0)).sum(dim=0)
            if m_acc is None or s_acc is None:
                m_acc = tile_max
                s_acc = tile_sum
            else:
                new_max = torch.maximum(m_acc, tile_max)
                s_acc = s_acc * torch.exp(m_acc - new_max) + tile_sum * torch.exp(
                    tile_max - new_max
                )
                m_acc = new_max
        assert m_acc is not None and s_acc is not None
        out[c0:c1] = m_acc + torch.log(s_acc)
    if col_shift is not None:
        out = out + col_shift
    return out


def sinkhorn_log_tiled(
    fx: torch.Tensor | None = None,
    fy: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    *,
    feat_scale: float = 1.0,
    phi_x: torch.Tensor | None = None,
    phi_y: torch.Tensor | None = None,
    m_xy: torch.Tensor | None = None,
    row_bias: torch.Tensor | None = None,
    col_bias: torch.Tensor | None = None,
    eps: float = 0.05,
    rho: float | None = None,
    max_iter: int = 500,
    tol: float = 1e-6,
    tile_rows: int | None = None,
    tile_cols: int | None = None,
    device: torch.device | None = None,
    u_init: torch.Tensor | None = None,
    v_init: torch.Tensor | None = None,
) -> TiledSinkhornResult:
    """$O(N + M)$-memory tiled online-logsumexp Sinkhorn for balanced & unbalanced OT.

    Evaluates the cost tile on the fly as::

        C[i, j] = feat_scale * ||fx[i] - fy[j]||^2
                  + (phi_x @ m_xy @ phi_y^T)[i, j]
                  + row_bias[i] + col_bias[j]

    without ever materializing an ``(N, M)`` cost or transport-plan matrix.
    Tile dimensions are chosen automatically via
    :func:`fastfuncstuff.memory.estimate_chunk_size`.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    balanced = rho is None or math.isinf(rho)
    if not balanced and rho is not None and rho <= 0.0:
        raise ValueError(f"rho must be positive or None/inf, got {rho}")

    ref_tensors = [
        t for t in (fx, fy, phi_x, phi_y, row_bias, col_bias, a, b, u_init, v_init) if t is not None
    ]
    if not ref_tensors:
        raise ValueError("Provide at least one factor or weight tensor to determine problem size")

    target_device = device if device is not None else ref_tensors[0].device
    dtype = next((t.dtype for t in ref_tensors if torch.is_floating_point(t)), torch.float32)

    n_src = next((t.shape[0] for t in (fx, phi_x, row_bias, a, u_init) if t is not None), None)
    m_tgt = next((t.shape[0] for t in (fy, phi_y, col_bias, b, v_init) if t is not None), None)
    if n_src is None or m_tgt is None:
        raise ValueError("Cannot infer both source (n) and target (m) sizes from inputs")
    n, m = int(n_src), int(m_tgt)

    fx_t, fy_t, fx_sq, fy_sq, phi_x_m, phi_y_t, rb_t, cb_t = _prepare_tiled_factors(
        fx,
        fy,
        feat_scale=feat_scale,
        phi_x=phi_x,
        phi_y=phi_y,
        m_xy=m_xy,
        row_bias=row_bias,
        col_bias=col_bias,
        n=n,
        m=m,
        device=target_device,
        dtype=dtype,
    )

    a_w = _resolve_weights(a, n, device=target_device, dtype=dtype)
    b_w = _resolve_weights(b, m, device=target_device, dtype=dtype)
    tiny = torch.finfo(dtype).tiny
    log_a = torch.log(a_w.clamp_min(tiny))
    log_b = torch.log(b_w.clamp_min(tiny))

    inv_eps = 1.0 / eps
    row_shift = -rb_t * inv_eps if rb_t is not None else None
    col_shift = -cb_t * inv_eps if cb_t is not None else None

    tau = 1.0 if balanced else float(rho / (rho + eps))

    u = (
        torch.zeros(n, dtype=dtype, device=target_device)
        if u_init is None
        else _to_device_dtype(u_init, target_device, dtype).clone()
    )
    v = (
        torch.zeros(m, dtype=dtype, device=target_device)
        if v_init is None
        else _to_device_dtype(v_init, target_device, dtype).clone()
    )

    r_tile, c_tile_size = _plan_tile_sizes(
        n, m, target_device, dtype, tile_rows=tile_rows, tile_cols=tile_cols
    )

    converged = False
    n_iter = 0
    err = float("inf")
    cached_row_lse: torch.Tensor | None = None

    for it in range(1, max_iter + 1):
        n_iter = it
        u_prev = u
        if cached_row_lse is not None:
            lse_row = cached_row_lse
            cached_row_lse = None
        else:
            v_eff = v + log_b if col_shift is None else v + log_b + col_shift
            lse_row = _tiled_logsumexp_rows(
                n,
                m,
                v_eff,
                row_shift,
                inv_eps,
                r_tile,
                c_tile_size,
                fx=fx_t,
                fy=fy_t,
                fx_sq=fx_sq,
                fy_sq=fy_sq,
                feat_scale=feat_scale,
                phi_x_m=phi_x_m,
                phi_y=phi_y_t,
                dtype=dtype,
                device=target_device,
            )
        u = -tau * lse_row

        u_eff = u + log_a if row_shift is None else u + log_a + row_shift
        lse_col = _tiled_logsumexp_cols(
            n,
            m,
            u_eff,
            col_shift,
            inv_eps,
            r_tile,
            c_tile_size,
            fx=fx_t,
            fy=fy_t,
            fx_sq=fx_sq,
            fy_sq=fy_sq,
            feat_scale=feat_scale,
            phi_x_m=phi_x_m,
            phi_y=phi_y_t,
            dtype=dtype,
            device=target_device,
        )
        v = -tau * lse_col

        if it % 5 == 0 or it == max_iter:
            du = float((u - u_prev).abs().max().item())
            if balanced:
                v_eff = v + log_b if col_shift is None else v + log_b + col_shift
                row_lse = _tiled_logsumexp_rows(
                    n,
                    m,
                    v_eff,
                    row_shift,
                    inv_eps,
                    r_tile,
                    c_tile_size,
                    fx=fx_t,
                    fy=fy_t,
                    fx_sq=fx_sq,
                    fy_sq=fy_sq,
                    feat_scale=feat_scale,
                    phi_x_m=phi_x_m,
                    phi_y=phi_y_t,
                    dtype=dtype,
                    device=target_device,
                )
                row_marg = torch.exp(u + log_a + row_lse)
                err = float((row_marg - a_w).abs().max().item())
                if max(du, err) < tol:
                    converged = True
                    break
                cached_row_lse = row_lse
            else:
                err = du
                if du < tol:
                    converged = True
                    break

    tp = TiledPlan(
        u=u,
        v=v,
        log_a=log_a,
        log_b=log_b,
        eps=eps,
        n=n,
        m=m,
        fx=fx_t,
        fy=fy_t,
        feat_scale=feat_scale,
        phi_x=_to_device_dtype(phi_x, target_device, dtype) if phi_x is not None else None,
        phi_y=phi_y_t,
        m_xy=_to_device_dtype(m_xy, target_device, dtype) if m_xy is not None else None,
        row_bias=rb_t,
        col_bias=cb_t,
        tile_rows=tile_rows,
        tile_cols=tile_cols,
    )
    return TiledSinkhornResult(
        tiled_plan=tp,
        u=u,
        v=v,
        log_a=log_a,
        log_b=log_b,
        n_iter=n_iter,
        converged=converged,
        marginal_err=err,
    )


def apply_tiled_plan(
    u: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    log_b: torch.Tensor,
    fx: torch.Tensor | None,
    fy: torch.Tensor | None,
    x: torch.Tensor,
    *,
    eps: float = 0.05,
    feat_scale: float = 1.0,
    phi_x: torch.Tensor | None = None,
    phi_y: torch.Tensor | None = None,
    m_xy: torch.Tensor | None = None,
    row_bias: torch.Tensor | None = None,
    col_bias: torch.Tensor | None = None,
    transpose: bool = False,
    tile_rows: int | None = None,
    tile_cols: int | None = None,
) -> torch.Tensor:
    """Apply implicit plan ``P @ x`` or ``P^T @ x`` in $O(N + M)$ memory by streaming tiles."""
    device = u.device
    dtype = u.dtype
    n, m = int(u.shape[0]), int(v.shape[0])
    inv_eps = 1.0 / eps

    fx_t, fy_t, fx_sq, fy_sq, phi_x_m, phi_y_t, rb_t, cb_t = _prepare_tiled_factors(
        fx,
        fy,
        feat_scale=feat_scale,
        phi_x=phi_x,
        phi_y=phi_y,
        m_xy=m_xy,
        row_bias=row_bias,
        col_bias=col_bias,
        n=n,
        m=m,
        device=device,
        dtype=dtype,
    )
    u_eff = u + log_a if rb_t is None else u + log_a - rb_t * inv_eps
    v_eff = v + log_b if cb_t is None else v + log_b - cb_t * inv_eps

    x_t = _to_device_dtype(x, device, dtype)
    squeeze_1d = x_t.ndim == 1
    if squeeze_1d:
        x_t = x_t.unsqueeze(1)
    if x_t.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D tensor x, got shape {tuple(x_t.shape)}")

    expected_rows = n if transpose else m
    if x_t.shape[0] != expected_rows:
        raise ValueError(
            f"x row count {x_t.shape[0]} does not match expected {expected_rows} "
            f"(transpose={transpose}, plan shape=({n}, {m}))"
        )

    r_tile, c_tile_size = _plan_tile_sizes(
        n, m, device, dtype, tile_rows=tile_rows, tile_cols=tile_cols
    )
    k = x_t.shape[1]

    if not transpose:
        out = torch.empty((n, k), dtype=dtype, device=device)
        for r0 in range(0, n, r_tile):
            r1 = min(r0 + r_tile, n)
            acc = torch.zeros((r1 - r0, k), dtype=dtype, device=device)
            for c0 in range(0, m, c_tile_size):
                c1 = min(c0 + c_tile_size, m)
                c_tile = _cost_tile_core(
                    r0,
                    r1,
                    c0,
                    c1,
                    fx=fx_t,
                    fy=fy_t,
                    fx_sq=fx_sq,
                    fy_sq=fy_sq,
                    feat_scale=feat_scale,
                    phi_x_m=phi_x_m,
                    phi_y=phi_y_t,
                    dtype=dtype,
                    device=device,
                )
                p_tile = torch.exp(
                    u_eff[r0:r1].unsqueeze(1) + v_eff[c0:c1].unsqueeze(0) - c_tile * inv_eps
                )
                acc = acc + p_tile @ x_t[c0:c1]
            out[r0:r1] = acc
    else:
        out = torch.zeros((m, k), dtype=dtype, device=device)
        for r0 in range(0, n, r_tile):
            r1 = min(r0 + r_tile, n)
            x_slice = x_t[r0:r1]
            for c0 in range(0, m, c_tile_size):
                c1 = min(c0 + c_tile_size, m)
                c_tile = _cost_tile_core(
                    r0,
                    r1,
                    c0,
                    c1,
                    fx=fx_t,
                    fy=fy_t,
                    fx_sq=fx_sq,
                    fy_sq=fy_sq,
                    feat_scale=feat_scale,
                    phi_x_m=phi_x_m,
                    phi_y=phi_y_t,
                    dtype=dtype,
                    device=device,
                )
                p_tile = torch.exp(
                    u_eff[r0:r1].unsqueeze(1) + v_eff[c0:c1].unsqueeze(0) - c_tile * inv_eps
                )
                out[c0:c1] = out[c0:c1] + p_tile.T @ x_slice

    return out.squeeze(1) if squeeze_1d else out


def tiled_plan_marginals(
    u: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    log_b: torch.Tensor,
    fx: torch.Tensor | None,
    fy: torch.Tensor | None,
    *,
    eps: float = 0.05,
    feat_scale: float = 1.0,
    phi_x: torch.Tensor | None = None,
    phi_y: torch.Tensor | None = None,
    m_xy: torch.Tensor | None = None,
    row_bias: torch.Tensor | None = None,
    col_bias: torch.Tensor | None = None,
    tile_rows: int | None = None,
    tile_cols: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact row and column marginals ``(P 1, P^T 1)`` in one $O(N + M)$ pass."""
    device = u.device
    dtype = u.dtype
    n, m = int(u.shape[0]), int(v.shape[0])
    inv_eps = 1.0 / eps

    fx_t, fy_t, fx_sq, fy_sq, phi_x_m, phi_y_t, rb_t, cb_t = _prepare_tiled_factors(
        fx,
        fy,
        feat_scale=feat_scale,
        phi_x=phi_x,
        phi_y=phi_y,
        m_xy=m_xy,
        row_bias=row_bias,
        col_bias=col_bias,
        n=n,
        m=m,
        device=device,
        dtype=dtype,
    )
    u_eff = u + log_a if rb_t is None else u + log_a - rb_t * inv_eps
    v_eff = v + log_b if cb_t is None else v + log_b - cb_t * inv_eps

    r_tile, c_tile_size = _plan_tile_sizes(
        n, m, device, dtype, tile_rows=tile_rows, tile_cols=tile_cols
    )
    p_s = torch.zeros(n, dtype=dtype, device=device)
    p_t = torch.zeros(m, dtype=dtype, device=device)
    for r0 in range(0, n, r_tile):
        r1 = min(r0 + r_tile, n)
        for c0 in range(0, m, c_tile_size):
            c1 = min(c0 + c_tile_size, m)
            c_tile = _cost_tile_core(
                r0,
                r1,
                c0,
                c1,
                fx=fx_t,
                fy=fy_t,
                fx_sq=fx_sq,
                fy_sq=fy_sq,
                feat_scale=feat_scale,
                phi_x_m=phi_x_m,
                phi_y=phi_y_t,
                dtype=dtype,
                device=device,
            )
            p_tile = torch.exp(
                u_eff[r0:r1].unsqueeze(1) + v_eff[c0:c1].unsqueeze(0) - c_tile * inv_eps
            )
            p_s[r0:r1] = p_s[r0:r1] + p_tile.sum(dim=1)
            p_t[c0:c1] = p_t[c0:c1] + p_tile.sum(dim=0)
    return p_s, p_t


def materialize_plan(
    u: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    log_b: torch.Tensor,
    fx: torch.Tensor | None,
    fy: torch.Tensor | None,
    *,
    eps: float = 0.05,
    feat_scale: float = 1.0,
    phi_x: torch.Tensor | None = None,
    phi_y: torch.Tensor | None = None,
    m_xy: torch.Tensor | None = None,
    row_bias: torch.Tensor | None = None,
    col_bias: torch.Tensor | None = None,
    tile_rows: int | None = None,
    tile_cols: int | None = None,
) -> torch.Tensor:
    """Materialize the dense ``(n, m)`` plan from tiled Sinkhorn factors (small problems)."""
    device = u.device
    dtype = u.dtype
    n, m = int(u.shape[0]), int(v.shape[0])
    inv_eps = 1.0 / eps

    fx_t, fy_t, fx_sq, fy_sq, phi_x_m, phi_y_t, rb_t, cb_t = _prepare_tiled_factors(
        fx,
        fy,
        feat_scale=feat_scale,
        phi_x=phi_x,
        phi_y=phi_y,
        m_xy=m_xy,
        row_bias=row_bias,
        col_bias=col_bias,
        n=n,
        m=m,
        device=device,
        dtype=dtype,
    )
    u_eff = u + log_a if rb_t is None else u + log_a - rb_t * inv_eps
    v_eff = v + log_b if cb_t is None else v + log_b - cb_t * inv_eps

    r_tile, c_tile_size = _plan_tile_sizes(
        n, m, device, dtype, tile_rows=tile_rows, tile_cols=tile_cols
    )
    plan = torch.empty((n, m), dtype=dtype, device=device)
    for r0 in range(0, n, r_tile):
        r1 = min(r0 + r_tile, n)
        for c0 in range(0, m, c_tile_size):
            c1 = min(c0 + c_tile_size, m)
            c_tile = _cost_tile_core(
                r0,
                r1,
                c0,
                c1,
                fx=fx_t,
                fy=fy_t,
                fx_sq=fx_sq,
                fy_sq=fy_sq,
                feat_scale=feat_scale,
                phi_x_m=phi_x_m,
                phi_y=phi_y_t,
                dtype=dtype,
                device=device,
            )
            plan[r0:r1, c0:c1] = torch.exp(
                u_eff[r0:r1].unsqueeze(1) + v_eff[c0:c1].unsqueeze(0) - c_tile * inv_eps
            )
    return plan


def tiled_plan_expected_distance(
    tiled_plan: TiledPlan,
    coords_s: torch.Tensor,
    coords_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expected Euclidean displacement per source & target vertex in $O(N + M)$ memory."""
    device = tiled_plan.u.device
    dtype = tiled_plan.u.dtype
    n, m = tiled_plan.n, tiled_plan.m
    inv_eps = 1.0 / tiled_plan.eps

    fx_t, fy_t, fx_sq, fy_sq, phi_x_m, phi_y_t, rb_t, cb_t = _prepare_tiled_factors(
        tiled_plan.fx,
        tiled_plan.fy,
        feat_scale=tiled_plan.feat_scale,
        phi_x=tiled_plan.phi_x,
        phi_y=tiled_plan.phi_y,
        m_xy=tiled_plan.m_xy,
        row_bias=tiled_plan.row_bias,
        col_bias=tiled_plan.col_bias,
        n=n,
        m=m,
        device=device,
        dtype=dtype,
    )
    u_eff = (
        tiled_plan.u + tiled_plan.log_a
        if rb_t is None
        else tiled_plan.u + tiled_plan.log_a - rb_t * inv_eps
    )
    v_eff = (
        tiled_plan.v + tiled_plan.log_b
        if cb_t is None
        else tiled_plan.v + tiled_plan.log_b - cb_t * inv_eps
    )
    cs_t = _to_device_dtype(coords_s, device, dtype)
    ct_t = _to_device_dtype(coords_t, device, dtype)

    r_tile, c_tile_size = _plan_tile_sizes(
        n, m, device, dtype, tile_rows=tiled_plan.tile_rows, tile_cols=tiled_plan.tile_cols
    )
    disp_s_num = torch.zeros(n, dtype=dtype, device=device)
    disp_t_num = torch.zeros(m, dtype=dtype, device=device)
    p_s = torch.zeros(n, dtype=dtype, device=device)
    p_t = torch.zeros(m, dtype=dtype, device=device)

    for r0 in range(0, n, r_tile):
        r1 = min(r0 + r_tile, n)
        for c0 in range(0, m, c_tile_size):
            c1 = min(c0 + c_tile_size, m)
            c_tile = _cost_tile_core(
                r0,
                r1,
                c0,
                c1,
                fx=fx_t,
                fy=fy_t,
                fx_sq=fx_sq,
                fy_sq=fy_sq,
                feat_scale=tiled_plan.feat_scale,
                phi_x_m=phi_x_m,
                phi_y=phi_y_t,
                dtype=dtype,
                device=device,
            )
            p_tile = torch.exp(
                u_eff[r0:r1].unsqueeze(1) + v_eff[c0:c1].unsqueeze(0) - c_tile * inv_eps
            )
            dist_tile = torch.cdist(cs_t[r0:r1], ct_t[c0:c1], p=2.0)
            pd = p_tile * dist_tile
            disp_s_num[r0:r1] = disp_s_num[r0:r1] + pd.sum(dim=1)
            disp_t_num[c0:c1] = disp_t_num[c0:c1] + pd.sum(dim=0)
            p_s[r0:r1] = p_s[r0:r1] + p_tile.sum(dim=1)
            p_t[c0:c1] = p_t[c0:c1] + p_tile.sum(dim=0)

    return disp_s_num / p_s.clamp_min(1e-12), disp_t_num / p_t.clamp_min(1e-12)


def _kl_div(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Generalized KL divergence sum(p * log(p / q) - p + q)."""
    tiny = torch.finfo(p.dtype).tiny
    p_safe = p.clamp_min(tiny)
    q_safe = q.clamp_min(tiny)
    # Terms where p == 0 contribute 0 to p * log(p / q).
    log_term = torch.where(p > 0, p * (torch.log(p_safe) - torch.log(q_safe)), torch.zeros_like(p))
    return (log_term - p + q).sum()


def _gw_gradient_dense(
    d_x: torch.Tensor,
    d_y: torch.Tensor,
    plan: torch.Tensor,
    d_x_sq: torch.Tensor,
    d_y_sq: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Factored $O(n^2)$ GW linear cost matrix $G(P)$ and scalar GW value.

    Returns ``(G, gw_val)`` where
        G_{ij} = (D_x^2 p_s)_i + (D_y^2 p_t)_j - 2 (D_x P D_y^T)_{ij}
        gw_val = <G, P> = sum_{i,j,k,l} |D_x(i,k) - D_y(j,l)|^2 P_{ij} P_{kl}.
    """
    p_s = plan.sum(dim=1)
    p_t = plan.sum(dim=0)
    term_x = d_x_sq @ p_s  # (n,)
    term_y = d_y_sq @ p_t  # (m,)
    cross = (d_x @ plan) @ d_y.T  # (n, m)
    g = term_x.unsqueeze(1) + term_y.unsqueeze(0) - 2.0 * cross
    gw_val = (g * plan).sum()
    return g, gw_val


def _sq_dist_sq_matvec(phi: torch.Tensor, nrm: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Compute ``sum_k w_k * (nrm_i + nrm_k - 2 phi_i . phi_k)^2`` in $O(N k^2)$."""
    s_w = w.sum()
    s_wn = (w * nrm).sum()
    s_wn2 = (w * nrm * nrm).sum()
    v_phi = w @ phi  # (k,)
    v_nphi = (w * nrm) @ phi  # (k,)
    # Weighted second moment M = sum_k w_k phi_k phi_k^T, shape (k, k).
    m_mat = (phi * w.unsqueeze(1)).T @ phi
    quad = ((phi @ m_mat) * phi).sum(dim=1)  # (N,)
    dot_v = phi @ v_phi  # (N,)
    dot_nv = phi @ v_nphi  # (N,)
    return (
        nrm * nrm * s_w + s_wn2 + 2.0 * nrm * s_wn - 4.0 * nrm * dot_v - 4.0 * dot_nv + 4.0 * quad
    )


def _gw_lowrank_factors(phi: torch.Tensor, norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(S, T)`` of shape ``(N, k+2)`` such that ``D_{ik} = ||phi_i - phi_k||^2 = (S T^T)_{ik}``."""
    sqrt2 = math.sqrt(2.0)
    ones = torch.ones_like(norm).unsqueeze(1)
    s_mat = torch.cat([norm.unsqueeze(1), ones, -sqrt2 * phi], dim=1)
    t_mat = torch.cat([ones, norm.unsqueeze(1), sqrt2 * phi], dim=1)
    return s_mat, t_mat


def _gw_gradient_lowrank(
    phi_x: torch.Tensor,
    phi_y: torch.Tensor,
    plan: torch.Tensor,
    norm_x: torch.Tensor,
    norm_y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Matrix-free GW gradient using squared spectral/Euclidean distances.

    Uses $D_X(i, k) = \\|\\phi_X(i) - \\phi_X(k)\\|^2$ (and similarly for $Y$)
    without ever materializing the $N_s \\times N_s$ or $N_t \\times N_t$
    distance matrices. Complexity is $O((N_s + N_t) k^2 + N_s N_t k)$.
    """
    p_s = plan.sum(dim=1)  # (n,)
    p_t = plan.sum(dim=0)  # (m,)
    mass = p_s.sum()

    term_x = _sq_dist_sq_matvec(phi_x, norm_x, p_s)  # (n,)
    term_y = _sq_dist_sq_matvec(phi_y, norm_y, p_t)  # (m,)

    s_x, t_x = _gw_lowrank_factors(phi_x, norm_x)
    s_y, t_y = _gw_lowrank_factors(phi_y, norm_y)

    mid = (t_x.T @ plan) @ t_y  # (k+2, k+2)
    cross = (s_x @ mid) @ s_y.T  # (n, m)

    # Guard against tiny numerical negatives from cancellation when mass ~ 0.
    if float(mass.item()) == 0.0:
        return torch.zeros_like(plan), torch.zeros((), dtype=plan.dtype, device=plan.device)
    g = term_x.unsqueeze(1) + term_y.unsqueeze(0) - 2.0 * cross
    gw_val = (g * plan).sum()
    return g, gw_val


def _fugw_objective(
    plan: torch.Tensor,
    c_feat: torch.Tensor,
    gw_val: torch.Tensor,
    a_w: torch.Tensor,
    b_w: torch.Tensor,
    *,
    alpha: float,
    rho: float | None,
    eps: float,
) -> float:
    feat_term = (1.0 - alpha) * (c_feat * plan).sum()
    gw_term = alpha * gw_val
    ent_term = eps * _kl_div(plan, a_w.unsqueeze(1) * b_w.unsqueeze(0))
    total = feat_term + gw_term + ent_term
    if rho is not None and not math.isinf(rho):
        p_s = plan.sum(dim=1)
        p_t = plan.sum(dim=0)
        total = total + rho * (_kl_div(p_s, a_w) + _kl_div(p_t, b_w))
    return float(total.item())


def fugw_align(
    cost_feat: torch.Tensor,
    *,
    d_x: torch.Tensor | None = None,
    d_y: torch.Tensor | None = None,
    geom_x: torch.Tensor | None = None,
    geom_y: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    b: torch.Tensor | None = None,
    alpha: float = 0.5,
    rho: float | None = 1.0,
    eps: float = 0.05,
    max_iter: int = 40,
    sinkhorn_max_iter: int = 200,
    tol: float = 1e-5,
    sinkhorn_tol: float = 1e-6,
    device: torch.device | None = None,
    verbose: bool = False,
) -> FUGWResult:
    """Fused Unbalanced Gromov-Wasserstein (FUGW) alignment via block-coordinate descent.

    Provide either dense pairwise distance matrices ``(d_x, d_y)`` OR low-rank
    geometric embeddings ``(geom_x, geom_y)`` (e.g. Laplace-Beltrami spectral
    coordinates or 3-D coordinates), in which case squared Euclidean distance
    in embedding space is used without materializing $N \\times N$ matrices.

    When ``alpha == 0``, reduces directly to a single entropic OT solve on
    ``cost_feat`` (pure functional alignment).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}")

    target_device = device if device is not None else cost_feat.device
    c_f = torch.as_tensor(cost_feat, device=target_device)
    if not torch.is_floating_point(c_f):
        c_f = c_f.to(torch.float32)
    n, m = c_f.shape
    dtype = c_f.dtype

    a_w = _resolve_weights(a, n, device=target_device, dtype=dtype)
    b_w = _resolve_weights(b, m, device=target_device, dtype=dtype)

    if alpha == 0.0:
        sr = sinkhorn_log(
            c_f,
            a_w,
            b_w,
            eps=eps,
            rho=rho,
            max_iter=sinkhorn_max_iter,
            tol=sinkhorn_tol,
            device=target_device,
            return_result=True,
        )
        assert isinstance(sr, SinkhornResult)
        loss = _fugw_objective(
            sr.plan,
            c_f,
            torch.zeros((), dtype=dtype, device=target_device),
            a_w,
            b_w,
            alpha=0.0,
            rho=rho,
            eps=eps,
        )
        return FUGWResult(
            plan=sr.plan,
            loss_history=[loss],
            n_iter=1,
            converged=sr.converged,
            alpha=alpha,
            rho=rho,
            eps=eps,
        )

    use_dense = d_x is not None and d_y is not None
    use_lowrank = geom_x is not None and geom_y is not None
    if not use_dense and not use_lowrank:
        raise ValueError("Provide either (d_x, d_y) or (geom_x, geom_y) when alpha > 0")

    dx_t = dy_t = dx_sq = dy_sq = None
    phi_x = phi_y = norm_x = norm_y = None

    if use_dense:
        dx_t = torch.as_tensor(d_x, dtype=dtype, device=target_device)
        dy_t = torch.as_tensor(d_y, dtype=dtype, device=target_device)
        if dx_t.shape != (n, n) or dy_t.shape != (m, m):
            raise ValueError(
                f"Expected d_x ({n}, {n}) and d_y ({m}, {m}), "
                f"got {tuple(dx_t.shape)} and {tuple(dy_t.shape)}"
            )
        # Normalize distance scale so alpha balances feature and geometry terms cleanly.
        d_scale = max(float(dx_t.max().item()), float(dy_t.max().item()), 1e-8)
        dx_t = dx_t / d_scale
        dy_t = dy_t / d_scale
        dx_sq = dx_t * dx_t
        dy_sq = dy_t * dy_t
    else:
        phi_x = torch.as_tensor(geom_x, dtype=dtype, device=target_device)
        phi_y = torch.as_tensor(geom_y, dtype=dtype, device=target_device)
        if phi_x.shape[0] != n or phi_y.shape[0] != m:
            raise ValueError(
                f"Geometry row mismatch: cost_feat is ({n}, {m}), "
                f"geom_x is {tuple(phi_x.shape)}, geom_y is {tuple(phi_y.shape)}"
            )
        # Scale embeddings so typical squared distances are O(1).
        rms = max(
            float(torch.sqrt(((phi_x - phi_x.mean(0, keepdim=True)) ** 2).sum(1).mean()).item()),
            float(torch.sqrt(((phi_y - phi_y.mean(0, keepdim=True)) ** 2).sum(1).mean()).item()),
            1e-8,
        )
        phi_x = (phi_x - phi_x.mean(0, keepdim=True)) / rms
        phi_y = (phi_y - phi_y.mean(0, keepdim=True)) / rms
        norm_x = (phi_x * phi_x).sum(dim=1)
        norm_y = (phi_y * phi_y).sum(dim=1)

    def _compute_gw(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if use_dense:
            assert dx_t is not None and dy_t is not None and dx_sq is not None and dy_sq is not None
            return _gw_gradient_dense(dx_t, dy_t, p, dx_sq, dy_sq)
        assert phi_x is not None and phi_y is not None and norm_x is not None and norm_y is not None
        return _gw_gradient_lowrank(phi_x, phi_y, p, norm_x, norm_y)

    # Initialize from independent coupling a x b (or feature OT when alpha < 1).
    if alpha < 1.0:
        sr_init = sinkhorn_log(
            c_f,
            a_w,
            b_w,
            eps=max(eps, 0.05),
            rho=rho,
            max_iter=min(100, sinkhorn_max_iter),
            tol=sinkhorn_tol,
            device=target_device,
            return_result=True,
        )
        assert isinstance(sr_init, SinkhornResult)
        plan = sr_init.plan
        u_warm, v_warm = sr_init.u, sr_init.v
    else:
        plan = a_w.unsqueeze(1) * b_w.unsqueeze(0)
        u_warm, v_warm = None, None

    g_mat, gw_val = _compute_gw(plan)
    loss_curr = _fugw_objective(plan, c_f, gw_val, a_w, b_w, alpha=alpha, rho=rho, eps=eps)
    loss_history = [loss_curr]
    converged = False
    n_iter = 0

    iterator = tqdm(
        range(1, max_iter + 1),
        desc="FUGW",
        leave=True,
        disable=not verbose or max_iter < 5,
    )
    for it in iterator:
        n_iter = it
        # Exact first-order gradient of alpha * <G(P), P> is 2 * alpha * G(P).
        c_lin = (1.0 - alpha) * c_f + 2.0 * alpha * g_mat
        sr = sinkhorn_log(
            c_lin,
            a_w,
            b_w,
            eps=eps,
            rho=rho,
            max_iter=sinkhorn_max_iter,
            tol=sinkhorn_tol,
            device=target_device,
            u_init=u_warm,
            v_init=v_warm,
            return_result=True,
        )
        assert isinstance(sr, SinkhornResult)
        cand = sr.plan
        u_warm, v_warm = sr.u, sr.v

        # Backtracking line search along P + eta * (cand - P) guarantees
        # monotonic decrease of the non-convex FUGW objective.
        step = 1.0
        accepted = False
        best_plan = plan
        best_g = g_mat
        best_loss = loss_curr
        for _ in range(8):
            trial = (1.0 - step) * plan + step * cand if step < 1.0 else cand
            g_trial, gw_trial = _compute_gw(trial)
            loss_trial = _fugw_objective(
                trial, c_f, gw_trial, a_w, b_w, alpha=alpha, rho=rho, eps=eps
            )
            if loss_trial <= loss_curr + 1e-10:
                best_plan = trial
                best_g = g_trial
                best_loss = loss_trial
                accepted = True
                break
            step *= 0.5

        plan_diff = float((best_plan - plan).abs().max().item())
        rel_drop = abs(loss_curr - best_loss) / max(abs(loss_curr), 1e-12)
        plan, g_mat, loss_curr = best_plan, best_g, best_loss
        loss_history.append(loss_curr)

        if not accepted or (plan_diff < tol and rel_drop < tol):
            converged = True
            break

    return FUGWResult(
        plan=plan,
        loss_history=loss_history,
        n_iter=n_iter,
        converged=converged,
        alpha=alpha,
        rho=rho,
        eps=eps,
    )


def _farthest_point_landmarks(coords: torch.Tensor, n_landmarks: int) -> torch.Tensor:
    """Deterministic farthest-point sampling on ``coords`` ``(N, d)``."""
    n = coords.shape[0]
    k = min(n, max(1, int(n_landmarks)))
    if k == n:
        return torch.arange(n, dtype=torch.long, device=coords.device)
    chosen = torch.empty(k, dtype=torch.long, device=coords.device)
    # Start at the point closest to the centroid for determinism.
    centroid = coords.mean(dim=0, keepdim=True)
    chosen[0] = torch.argmin(((coords - centroid) ** 2).sum(dim=1))
    min_dist = ((coords - coords[chosen[0]]) ** 2).sum(dim=1)
    for i in range(1, k):
        nxt = int(torch.argmax(min_dist).item())
        chosen[i] = nxt
        d_new = ((coords - coords[nxt]) ** 2).sum(dim=1)
        min_dist = torch.minimum(min_dist, d_new)
    return chosen


def fugw_coarse_to_fine(
    feat_x: torch.Tensor,
    feat_y: torch.Tensor,
    geom_x: torch.Tensor,
    geom_y: torch.Tensor,
    *,
    n_landmarks: int = 128,
    alpha: float = 0.5,
    rho: float | None = 1.0,
    eps: float = 0.05,
    max_iter: int = 30,
    fine_polish_iter: int = 5,
    max_dense_elements: int = 4_000_000,
    tile_rows: int | None = None,
    tile_cols: int | None = None,
    device: torch.device | None = None,
    verbose: bool = False,
) -> FUGWResult:
    """Landmark-accelerated coarse-to-fine FUGW for large cortical meshes.

    1. Selects ``n_landmarks`` spatially uniform landmarks on source and target
       via farthest-point sampling in ``geom_x`` / ``geom_y``.
    2. Pools functional features and geometry onto Voronoi cells around each
       landmark, weighted by cell sizes ``(a_c, b_c)``.
    3. Solves FUGW on the coarse ``(L_x, L_y)`` problem.
    4. Prolongates the coarse plan to full resolution and performs
       ``fine_polish_iter`` linearized Sinkhorn refinement steps. When
       ``n_s * n_t > max_dense_elements``, runs strictly in $O(N + M)$ memory
       using :func:`sinkhorn_log_tiled` and returns ``plan=None`` alongside
       ``tiled_plan`` (running at least 1 fine polish step so the returned
       :class:`TiledPlan` is valid).
    """
    target_device = device if device is not None else feat_x.device
    fx = torch.as_tensor(feat_x, dtype=torch.float32, device=target_device)
    fy = torch.as_tensor(feat_y, dtype=torch.float32, device=target_device)
    gx = torch.as_tensor(geom_x, dtype=torch.float32, device=target_device)
    gy = torch.as_tensor(geom_y, dtype=torch.float32, device=target_device)

    n_s, n_t = fx.shape[0], fy.shape[0]
    use_tiled = n_s * n_t > max_dense_elements

    if not use_tiled and n_s <= n_landmarks and n_t <= n_landmarks:
        c_feat = torch.cdist(fx, fy, p=2.0).pow(2)
        c_scale = max(float(c_feat.mean().item()), 1e-8)
        return fugw_align(
            c_feat / c_scale,
            geom_x=gx,
            geom_y=gy,
            alpha=alpha,
            rho=rho,
            eps=eps,
            max_iter=max_iter,
            device=target_device,
            verbose=verbose,
        )

    lm_x = _farthest_point_landmarks(gx, n_landmarks)
    lm_y = _farthest_point_landmarks(gy, n_landmarks)
    lx, ly = int(lm_x.shape[0]), int(lm_y.shape[0])

    # Assign every fine vertex to its nearest landmark.
    assign_x = torch.argmin(torch.cdist(gx, gx[lm_x]), dim=1)  # (n_s,)
    assign_y = torch.argmin(torch.cdist(gy, gy[lm_y]), dim=1)  # (n_t,)

    counts_x = torch.bincount(assign_x, minlength=lx).to(torch.float32).clamp_min(1.0)
    counts_y = torch.bincount(assign_y, minlength=ly).to(torch.float32).clamp_min(1.0)

    # Pool features and geometry per Voronoi cell.
    fx_c = torch.zeros((lx, fx.shape[1]), dtype=fx.dtype, device=target_device)
    fy_c = torch.zeros((ly, fy.shape[1]), dtype=fy.dtype, device=target_device)
    gx_c = torch.zeros((lx, gx.shape[1]), dtype=gx.dtype, device=target_device)
    gy_c = torch.zeros((ly, gy.shape[1]), dtype=gy.dtype, device=target_device)

    fx_c.index_add_(0, assign_x, fx)
    fy_c.index_add_(0, assign_y, fy)
    gx_c.index_add_(0, assign_x, gx)
    gy_c.index_add_(0, assign_y, gy)
    fx_c = fx_c / counts_x.unsqueeze(1)
    fy_c = fy_c / counts_y.unsqueeze(1)
    gx_c = gx_c / counts_x.unsqueeze(1)
    gy_c = gy_c / counts_y.unsqueeze(1)

    a_c = counts_x / counts_x.sum()
    b_c = counts_y / counts_y.sum()

    c_coarse = torch.cdist(fx_c, fy_c, p=2.0).pow(2)
    c_scale = max(float(c_coarse.mean().item()), 1e-8)
    coarse_res = fugw_align(
        c_coarse / c_scale,
        geom_x=gx_c,
        geom_y=gy_c,
        a=a_c,
        b=b_c,
        alpha=alpha,
        rho=rho,
        eps=eps,
        max_iter=max_iter,
        device=target_device,
        verbose=verbose,
    )
    assert coarse_res.plan is not None

    rms = max(
        float(torch.sqrt(((gx - gx.mean(0, keepdim=True)) ** 2).sum(1).mean()).item()),
        float(torch.sqrt(((gy - gy.mean(0, keepdim=True)) ** 2).sum(1).mean()).item()),
        1e-8,
    )
    phi_x = (gx - gx.mean(0, keepdim=True)) / rms
    phi_y = (gy - gy.mean(0, keepdim=True)) / rms
    norm_x = (phi_x * phi_x).sum(dim=1)
    norm_y = (phi_y * phi_y).sum(dim=1)
    a_f = _resolve_weights(None, n_s, device=target_device, dtype=fx.dtype)
    b_f = _resolve_weights(None, n_t, device=target_device, dtype=fy.dtype)

    loss_history = list(coarse_res.loss_history)

    if use_tiled:
        n_polish = max(1, int(fine_polish_iter))
        s_x, t_x = _gw_lowrank_factors(phi_x, norm_x)
        s_y, t_y = _gw_lowrank_factors(phi_y, norm_y)
        k_ext = t_x.shape[1]
        fx_sq = (fx * fx).sum(dim=1)
        fy_sq = (fy * fy).sum(dim=1)

        # Exact prolongated marginals and GW cross-term without materializing (n_s, n_t).
        p_s = (coarse_res.plan.sum(dim=1) / counts_x)[assign_x]
        p_t = (coarse_res.plan.sum(dim=0) / counts_y)[assign_y]
        tx_bar = torch.zeros((lx, k_ext), dtype=fx.dtype, device=target_device)
        ty_bar = torch.zeros((ly, k_ext), dtype=fy.dtype, device=target_device)
        tx_bar.index_add_(0, assign_x, t_x)
        ty_bar.index_add_(0, assign_y, t_y)
        tx_bar = tx_bar / counts_x.unsqueeze(1)
        ty_bar = ty_bar / counts_y.unsqueeze(1)
        mid = (tx_bar.T @ coarse_res.plan) @ ty_bar

        # Permutation/sign maps from shared basis B = [1, norm, phi] to S and T.
        sqrt2 = math.sqrt(2.0)
        b_x = torch.cat([torch.ones_like(norm_x).unsqueeze(1), norm_x.unsqueeze(1), phi_x], dim=1)
        b_y = torch.cat([torch.ones_like(norm_y).unsqueeze(1), norm_y.unsqueeze(1), phi_y], dim=1)
        t_perm = torch.zeros((k_ext, k_ext), dtype=fx.dtype, device=target_device)
        t_perm[0, 0] = 1.0
        t_perm[1, 1] = 1.0
        s_perm = torch.zeros((k_ext, k_ext), dtype=fx.dtype, device=target_device)
        s_perm[1, 0] = 1.0
        s_perm[0, 1] = 1.0
        for d_idx in range(2, k_ext):
            t_perm[d_idx, d_idx] = sqrt2
            s_perm[d_idx, d_idx] = -sqrt2

        u_warm = v_warm = None
        tiled_plan: TiledPlan | None = None
        feat_scale = (1.0 - alpha) / c_scale

        for _ in range(n_polish):
            if alpha > 0.0:
                term_x = _sq_dist_sq_matvec(phi_x, norm_x, p_s)
                term_y = _sq_dist_sq_matvec(phi_y, norm_y, p_t)
                row_bias = 2.0 * alpha * term_x
                col_bias = 2.0 * alpha * term_y
                m_xy = -4.0 * alpha * mid
                px_cost: torch.Tensor | None = s_x
                py_cost: torch.Tensor | None = s_y
            else:
                term_x = term_y = row_bias = col_bias = m_xy = px_cost = py_cost = None

            tsr = sinkhorn_log_tiled(
                fx,
                fy,
                a_f,
                b_f,
                feat_scale=feat_scale,
                phi_x=px_cost,
                phi_y=py_cost,
                m_xy=m_xy,
                row_bias=row_bias,
                col_bias=col_bias,
                eps=eps,
                rho=rho,
                max_iter=80,
                tol=1e-5,
                tile_rows=tile_rows,
                tile_cols=tile_cols,
                device=target_device,
                u_init=u_warm,
                v_init=v_warm,
            )
            tiled_plan = tsr.tiled_plan
            u_warm, v_warm = tsr.u, tsr.v

            p_s, p_t = tiled_plan.marginals()
            # <c_fine, P> = (fx_sq . p_s + fy_sq . p_t - 2 <fx, P fy>) / c_scale.
            p_fy = tiled_plan.apply(fy, transpose=False)
            feat_inner = (
                (fx_sq * p_s).sum() + (fy_sq * p_t).sum() - 2.0 * (fx * p_fy).sum()
            ).clamp_min(0.0) / c_scale

            if alpha > 0.0:
                assert term_x is not None and term_y is not None
                q_mat = b_x.T @ tiled_plan.apply(b_y, transpose=False)
                mid_prev = mid
                mid = (t_perm.T @ q_mat) @ t_perm
                s_cross = (s_perm.T @ q_mat) @ s_perm
                # Linearized GW cost under previous iterate (needed for exact entropic KL).
                g_prev_inner = (
                    (term_x * p_s).sum() + (term_y * p_t).sum() - 2.0 * (mid_prev * s_cross).sum()
                )
                # True GW objective at current iterate P.
                term_x_new = _sq_dist_sq_matvec(phi_x, norm_x, p_s)
                term_y_new = _sq_dist_sq_matvec(phi_y, norm_y, p_t)
                gw_val = (
                    (term_x_new * p_s).sum()
                    + (term_y_new * p_t).sum()
                    - 2.0 * (mid * s_cross).sum()
                )
                c_lin_inner = (1.0 - alpha) * feat_inner + 2.0 * alpha * g_prev_inner
            else:
                gw_val = torch.zeros((), dtype=fx.dtype, device=target_device)
                c_lin_inner = feat_inner

            # Exact eps * KL(P || a x b) from log P = u + v - C_lin/eps + log a + log b.
            ent_term = (
                eps * ((tsr.u * p_s).sum() + (tsr.v * p_t).sum() - p_s.sum() + 1.0) - c_lin_inner
            )
            total = (1.0 - alpha) * feat_inner + alpha * gw_val + ent_term
            if rho is not None and not math.isinf(rho):
                total = total + rho * (_kl_div(p_s, a_f) + _kl_div(p_t, b_f))
            loss_history.append(float(total.item()))

        return FUGWResult(
            plan=None,
            loss_history=loss_history,
            n_iter=coarse_res.n_iter + n_polish,
            converged=coarse_res.converged,
            alpha=alpha,
            rho=rho,
            eps=eps,
            tiled_plan=tiled_plan,
        )

    # Dense fine-scale path for small meshes (n_s * n_t <= max_dense_elements).
    # Prolongate coarse plan to fine resolution: P_fine[i, j] = P_coarse[c(i), c(j)] / (|c(i)| |c(j)|)
    p_cell = coarse_res.plan / (counts_x.unsqueeze(1) * counts_y.unsqueeze(0))
    plan = p_cell[assign_x][:, assign_y]

    c_fine = torch.cdist(fx, fy, p=2.0).pow(2) / c_scale
    u_warm = v_warm = None
    for _ in range(max(0, int(fine_polish_iter))):
        if alpha > 0.0:
            g_mat, gw_val = _gw_gradient_lowrank(phi_x, phi_y, plan, norm_x, norm_y)
            c_lin = (1.0 - alpha) * c_fine + 2.0 * alpha * g_mat
        else:
            gw_val = torch.zeros((), dtype=fx.dtype, device=target_device)
            c_lin = c_fine
        sr = sinkhorn_log(
            c_lin,
            a_f,
            b_f,
            eps=eps,
            rho=rho,
            max_iter=80,
            tol=1e-5,
            device=target_device,
            u_init=u_warm,
            v_init=v_warm,
            return_result=True,
        )
        assert isinstance(sr, SinkhornResult)
        plan = sr.plan
        u_warm, v_warm = sr.u, sr.v
        if alpha > 0.0:
            _, gw_val = _gw_gradient_lowrank(phi_x, phi_y, plan, norm_x, norm_y)
        loss_history.append(
            _fugw_objective(plan, c_fine, gw_val, a_f, b_f, alpha=alpha, rho=rho, eps=eps)
        )

    return FUGWResult(
        plan=plan,
        loss_history=loss_history,
        n_iter=coarse_res.n_iter + max(0, int(fine_polish_iter)),
        converged=coarse_res.converged,
        alpha=alpha,
        rho=rho,
        eps=eps,
    )
