"""GPU-accelerated log-domain entropic Optimal Transport and FUGW solvers.

Implements:
- ``sinkhorn_log``: numerically stable log-domain Sinkhorn-Knopp for both
  balanced (``rho=None`` / ``rho=inf``) and unbalanced KL-relaxed
  (``rho < inf``) optimal transport, with memory-aware row/column chunking via
  :func:`fastfuncstuff.memory.estimate_chunk_size`.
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
  vertex counts.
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
class FUGWResult:
    """Output of :func:`fugw_align` and :func:`fugw_coarse_to_fine`."""

    plan: torch.Tensor
    loss_history: list[float]
    n_iter: int
    converged: bool
    alpha: float
    rho: float | None
    eps: float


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

    def _sq_dist_sq_matvec(phi: torch.Tensor, nrm: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # Computes sum_k w_k * (nrm_i + nrm_k - 2 phi_i . phi_k)^2 in O(N k^2).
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
            nrm * nrm * s_w
            + s_wn2
            + 2.0 * nrm * s_wn
            - 4.0 * nrm * dot_v
            - 4.0 * dot_nv
            + 4.0 * quad
        )

    term_x = _sq_dist_sq_matvec(phi_x, norm_x, p_s)  # (n,)
    term_y = _sq_dist_sq_matvec(phi_y, norm_y, p_t)  # (m,)

    # Cross term: (D_X P D_Y^T)_{ij} where D_X = nrm_x 1^T + 1 nrm_x^T - 2 phi_x phi_x^T.
    # Let S_X = [nrm_x, 1, -sqrt(2) phi_x], T_X = [1, nrm_x, sqrt(2) phi_x] so D_X = S_X T_X^T.
    # Similarly D_Y = S_Y T_Y^T. Then D_X P D_Y^T = S_X (T_X^T P T_Y) S_Y^T.
    sqrt2 = math.sqrt(2.0)
    ones_x = torch.ones_like(norm_x).unsqueeze(1)
    ones_y = torch.ones_like(norm_y).unsqueeze(1)
    s_x = torch.cat([norm_x.unsqueeze(1), ones_x, -sqrt2 * phi_x], dim=1)  # (n, k+2)
    t_x = torch.cat([ones_x, norm_x.unsqueeze(1), sqrt2 * phi_x], dim=1)  # (n, k+2)
    s_y = torch.cat([norm_y.unsqueeze(1), ones_y, -sqrt2 * phi_y], dim=1)  # (m, k+2)
    t_y = torch.cat([ones_y, norm_y.unsqueeze(1), sqrt2 * phi_y], dim=1)  # (m, k+2)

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
    device: torch.device | None = None,
    verbose: bool = False,
) -> FUGWResult:
    """Landmark-accelerated coarse-to-fine FUGW for large cortical meshes.

    1. Selects ``n_landmarks`` spatially uniform landmarks on source and target
       via farthest-point sampling in ``geom_x`` / ``geom_y``.
    2. Pools functional features and geometry onto Voronoi cells around each
       landmark, weighted by cell sizes ``(a_c, b_c)``.
    3. Solves FUGW on the coarse ``(L_x, L_y)`` problem.
    4. Prolongates the coarse plan to full resolution via soft Voronoi lifting
       and performs ``fine_polish_iter`` linearized Sinkhorn refinement steps.
    """
    target_device = device if device is not None else feat_x.device
    fx = torch.as_tensor(feat_x, dtype=torch.float32, device=target_device)
    fy = torch.as_tensor(feat_y, dtype=torch.float32, device=target_device)
    gx = torch.as_tensor(geom_x, dtype=torch.float32, device=target_device)
    gy = torch.as_tensor(geom_y, dtype=torch.float32, device=target_device)

    n_s, n_t = fx.shape[0], fy.shape[0]
    if n_s <= n_landmarks and n_t <= n_landmarks:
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

    # Prolongate coarse plan to fine resolution: P_fine[i, j] = P_coarse[c(i), c(j)] / (|c(i)| |c(j)|)
    p_cell = coarse_res.plan / (counts_x.unsqueeze(1) * counts_y.unsqueeze(0))
    plan = p_cell[assign_x][:, assign_y]

    # Fine-scale polish with low-rank GW gradient.
    c_fine = torch.cdist(fx, fy, p=2.0).pow(2) / c_scale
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
