"""Optimization for warp parameters.

AFNI uses Powell's NEWUOA (derivative-free, quadratic-model trust-region)
optimizer. We use scipy's Powell method with properly tuned parameters,
plus a batched Adam optimizer for GPU-parallel patch processing.

Key fixes vs initial version:
  - maxfev matches AFNI's PRED10 formula: (n+4)*(n+3)//2 + 10
  - Initial directions scaled to param_max (not unit vectors)
  - Proper ftol relative to cost magnitude
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg

from ..utils import linalg_lstsq


class BatchOptStats(NamedTuple):
    """Optimizer-budget telemetry for one batched-patch optimization call."""

    steps_run: int  # Adam steps actually executed (<= max_iter)
    n_patches: int  # number of patches in the batch
    hit_budget: int  # patches still improving when the loop hit max_iter


def optimize_warp_params_torch(
    cost_fn: Callable[[Tensor], float],
    n_params: int,
    param_max: float,
    device: torch.device,
    max_iter: int = 200,
    prad: float = 0.333,
    tolerance: float = 0.003,
) -> tuple[Tensor, float]:
    """Optimize warp parameters using derivative-free optimization.

    Uses scipy Powell with properly scaled initial directions and generous
    function evaluation budget matching AFNI's NEWUOA settings.

    Args:
        cost_fn: Function mapping parameter tensor (n_params,) -> scalar cost.
        n_params: Number of parameters.
        param_max: Maximum absolute value for each parameter.
        device: Torch device.
        max_iter: Maximum optimization iterations.
        prad: Initial search radius (fraction of param_max).
        tolerance: Convergence tolerance (relative).

    Returns:
        (best_params, best_cost): Optimized parameters and final cost.
    """
    params = torch.zeros(n_params, dtype=torch.float32, device=device)
    best_cost = cost_fn(params)
    best_params = params.clone()

    try:
        from scipy.optimize import minimize as scipy_minimize

        def scipy_cost(x: np.ndarray) -> float:
            p = torch.from_numpy(x.astype(np.float32)).to(device)
            return cost_fn(p)

        x0 = np.zeros(n_params, dtype=np.float64)

        # Match AFNI's PRED10 formula for function evaluation budget:
        #   PRED10(n) = (n+4)*(n+3)/2 + 10
        # NEWUOA uses this as iteration count where each iter is ~1-3 evals.
        # For Powell, each "iteration" (full direction sweep) costs ~n evals,
        # so we multiply by 3 to compensate.
        afni_budget = (n_params + 4) * (n_params + 3) // 2 + 10
        maxfev = afni_budget * 3

        # Initial search directions scaled to param_max
        # Powell's default unit vectors are way too large for our param range
        initial_step = prad * param_max
        direc = np.eye(n_params, dtype=np.float64) * initial_step

        # ftol: relative tolerance on cost improvement
        ftol = tolerance * max(abs(best_cost), 1e-6)

        result = scipy_minimize(
            scipy_cost,
            x0,
            method="Powell",
            options={
                "maxiter": max_iter,
                "maxfev": maxfev,
                "ftol": ftol,
                "direc": direc,
            },
        )

        final_params = torch.from_numpy(
            np.clip(result.x, -param_max, param_max).astype(np.float32)
        ).to(device)
        final_cost = cost_fn(final_params)

        if final_cost < best_cost:
            return final_params, final_cost
        else:
            return best_params, best_cost

    except ImportError:
        # Fallback: coordinate descent with quadratic interpolation
        return _coordinate_descent(cost_fn, n_params, param_max, device, max_iter, prad)


def _coordinate_descent(
    cost_fn: Callable[[Tensor], float],
    n_params: int,
    param_max: float,
    device: torch.device,
    max_iter: int,
    prad: float,
) -> tuple[Tensor, float]:
    """Coordinate descent optimizer with quadratic interpolation step."""
    params = torch.zeros(n_params, dtype=torch.float32, device=device)
    best_cost = cost_fn(params)
    radius = prad * param_max

    for _iter in range(max_iter):
        improved = False
        for i in range(n_params):
            orig = params[i].item()

            # Evaluate at +radius
            params[i] = max(-param_max, min(param_max, orig + radius))
            cost_p = cost_fn(params)

            if cost_p < best_cost:
                best_cost = cost_p
                improved = True
                continue

            # Evaluate at -radius
            params[i] = max(-param_max, min(param_max, orig - radius))
            cost_m = cost_fn(params)

            if cost_m < best_cost:
                best_cost = cost_m
                improved = True
                continue

            # Neither worked, restore
            params[i] = orig

        if not improved:
            radius *= 0.5
            if radius < 0.001 * param_max:
                break

    return params, best_cost


def _project_params(params: Tensor, param_max: float, ball_radius: float | None) -> Tensor:
    """Bring (B, n) parameters back inside their limits: the box ``|p_i| <= param_max``,
    or, with ``ball_radius``, the L2 ball of that radius per row."""
    if ball_radius is None:
        return params.clamp(-param_max, param_max)
    norm = params.norm(dim=-1, keepdim=True)
    return params * (ball_radius / norm.clamp_min(ball_radius))


def optimize_warp_params_batched(
    batched_cost_fn: Callable[[Tensor], Tensor],
    B: int,
    n_params: int,
    param_max: float,
    device: torch.device,
    max_iter: int = 50,
    lr: float = 0.005,
    tolerance: float = 1e-4,
    patience: int = 5,
    clip_group_size: int | None = None,
    init: Tensor | None = None,
    value_and_grad_fn: Callable[[Tensor], tuple[Tensor, Tensor]] | None = None,
    ball_radius: float | None = None,
) -> tuple[Tensor, Tensor, BatchOptStats]:
    """Optimize parameters for B patches simultaneously using autograd.

    All patches are optimized in parallel via Adam with box constraints,
    cosine annealing LR schedule, and gradient clipping.

    Args:
        batched_cost_fn: Maps (B, n_params) tensor -> (B,) cost tensor.
        B: Number of patches.
        n_params: Parameters per patch.
        param_max: Box constraint on each parameter.
        device: Torch device.
        max_iter: Maximum optimizer steps.
        lr: Learning rate for Adam.
        tolerance: Per-patch relative-improvement threshold for "stalled".
        patience: Consecutive stalled steps before a patch is considered
            converged. The loop stops only once ALL patches have converged.
        init: Optional (B, n_params) starting point; zeros (the identity warp) if
            omitted.
        value_and_grad_fn: Optional params (B, n_params) -> (costs (B,), grad
            (B, n_params)) used instead of ``batched_cost_fn`` plus a backward
            pass -- for callers that can form the gradient without autograd. Every
            point is then scored by it alone, so two scores never differ by route.
        ball_radius: constrain each patch to the L2 ball of this radius instead of
            the box, as :func:`optimize_warp_params_gauss_newton` does.
        clip_group_size: If set, clip the gradient norm independently over
            consecutive groups of this many rows (to ``max_norm=1.0`` each),
            instead of one global norm over the whole batch. Used by the
            source-batched qwarp so a batch of ``N`` volumes clips exactly as
            the ``N`` single-volume runs would (each volume is its own group);
            without it, stacking volumes inflates the shared norm and shrinks
            every step. ``None`` (default) keeps the original global clip so the
            single-volume path is byte-for-byte unchanged.

    Returns:
        (best_params, best_costs, stats): (B, n_params), (B,), and budget stats.
    """
    # ``init`` warm-starts from another optimiser's answer (the hybrid hands over
    # Gauss-Newton's). Safe in either direction: the first pass scores it and it is
    # only ever replaced by a point that scored better, so a polish pass cannot
    # return worse than what it was given.
    start = (
        torch.zeros(B, n_params, device=device, dtype=torch.float32)
        if init is None
        else init.detach().clone().to(device=device, dtype=torch.float32)
    )
    params = start.requires_grad_(True)

    optimizer = torch.optim.Adam([params], lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_iter)

    best_costs = torch.full((B,), float("inf"), device=device, dtype=torch.float32)
    best_params = params.detach().clone()
    prev_costs = best_costs

    # Per-patch early stopping: each patch tracks its OWN no-improvement streak,
    # and the loop only stops once EVERY patch has stalled (or the budget is
    # hit). The old code stopped on the *summed* cost, so once the easy patches
    # plateaued the whole batch broke -- starving the few stubborn patches that
    # were still improving (a real under-warp source). Gradients are per-patch
    # independent (loss is a sum of independent per-patch costs), so keeping
    # converged patches in the loop costs nothing, and best_params tracking
    # protects them from late drift.
    no_improve = torch.zeros(B, dtype=torch.int32, device=device)

    steps_run = 0
    for _step in range(max_iter):
        steps_run += 1
        optimizer.zero_grad(set_to_none=True)

        if value_and_grad_fn is not None:
            costs, params.grad = value_and_grad_fn(params.detach())
        else:
            costs = batched_cost_fn(params)  # (B,) differentiable
            costs.sum().backward()
        costs = costs.detach()

        # Keep the point these costs belong to, before the step below moves it: saved
        # after the step, the answer was always one unscored step past the best one.
        improved = costs < best_costs
        best_costs = torch.where(improved, costs, best_costs)
        best_params = torch.where(improved.unsqueeze(1), params.detach(), best_params)

        # Per-patch relative improvement vs the previous step (never "stalled" on the
        # first, which has no previous)
        rel = (prev_costs - costs).abs() / prev_costs.abs().clamp_min(1e-6)
        no_improve = torch.where(rel < tolerance, no_improve + 1, torch.zeros_like(no_improve))
        prev_costs = costs

        # One GPU→CPU sync per step (same cadence as the old loss.item())
        if bool((no_improve >= patience).all()):
            break

        # Gradient clipping to prevent explosion. Grouped clipping keeps each
        # group's step size identical to running that group as its own batch
        # (matches clip_grad_norm_'s max_norm/(norm+1e-6) rescale, per group).
        if clip_group_size is not None and clip_group_size > 0 and params.grad is not None:
            with torch.no_grad():
                g = params.grad.view(B // clip_group_size, clip_group_size * n_params)
                norms = g.norm(dim=1, keepdim=True)
                g.mul_((1.0 / (norms + 1e-6)).clamp(max=1.0))
        else:
            torch.nn.utils.clip_grad_norm_([params], max_norm=1.0)

        optimizer.step()
        scheduler.step()
        params.data.copy_(_project_params(params.detach(), param_max, ball_radius))
    else:
        # Out of budget: the last step has not been scored yet.
        last = params.detach()
        costs = (
            value_and_grad_fn(last)[0] if value_and_grad_fn is not None else batched_cost_fn(last)
        ).detach()
        improved = costs < best_costs
        best_costs = torch.where(improved, costs, best_costs)
        best_params = torch.where(improved.unsqueeze(1), last, best_params)

    # Patches still improving (not yet stalled) when we ran out of budget.
    hit_budget = int((no_improve < patience).sum().item()) if steps_run >= max_iter else 0
    return best_params, best_costs, BatchOptStats(steps_run, B, hit_budget)


def optimize_warp_params_gauss_newton(
    normal_eqs_fn: Callable[[Tensor], tuple[Tensor, Tensor]],
    cost_fn: Callable[[Tensor], Tensor],
    B: int,
    n_params: int,
    param_max: float,
    device: torch.device,
    max_iter: int = 8,
    lam0: float = 1e-3,
    lam_up: float = 4.0,
    lam_down: float = 0.33,
    tolerance: float = 1e-5,
    stop_rule: str = "first_reject",
    ball_radius: float | None = None,
    step_fracs: tuple[float, ...] = (1.0,),
    on_trial_take: Callable[[Tensor | None], None] | None = None,
    on_accept: Callable[[Tensor], None] | None = None,
    gain_tolerance: float | None = None,
    even_damping: bool = False,
) -> tuple[Tensor, Tensor, BatchOptStats]:
    """Levenberg-damped Gauss-Newton over B patches at once.

    The alternative to :func:`optimize_warp_params_batched`, which reaches the same
    place by Adam. Adam needs a backward pass per step, and on a real 193^3 fit that
    was 58% of the whole runtime for ~24 steps per patch group. Gauss-Newton builds
    ``(JᵀJ, Jᵀr)`` directly from the steepest-descent images, so there is no backward
    pass at all, and a quadratic model converges in single-figure iterations.

    **GN proposes, the true cost decides.** The normal equations are built from a
    least-squares surrogate (the zero-normalised NCC residual), which is not exactly
    the functional the engine reports -- ``pearclp`` clips, for one. So every step is
    accepted only if it improves the *real* cost, and rejected steps raise the
    damping. That keeps the answer defined by the cost the user asked for while
    letting the surrogate do the steering, and it makes a poor local quadratic model
    a slowdown rather than a wrong result.

    Damping is per patch: patches in a batch are separate problems and one badly
    conditioned patch must not force caution on the rest -- to each according to its
    need.

    Args:
        normal_eqs_fn: params (B, n) -> (hmat (B, n, n), grad (B, n)).
        cost_fn: params (B, n) -> (B,) true cost, lower is better.
        B, n_params, param_max: batch size, parameters per patch, box bound.
        max_iter: GN iterations (each is one solve plus one cost evaluation).
        lam0: initial Levenberg damping, relative to the diagonal of JᵀJ.
        tolerance: stop once every patch improves by less than this, relatively.
        stop_rule: ``"first_reject"`` ends the loop once every patch either was
            rejected or gained < tolerance in the same iteration -- so one all-reject
            round ends the fit, which at level 0 and the coarse levels (1-6 patches)
            it routinely does. ``"freeze"`` treats a rejection as Levenberg intends:
            raise the damping and retry. A patch freezes only when an *accepted* step
            gains < tolerance or its damping reaches the cap; the loop ends when
            every patch is frozen or the budget is spent.
        ball_radius: if set, constrain each patch's parameters to the L2 ball of
            this radius (AFNI's BALLOPT) instead of the box ``|p_i| <= param_max``;
            a trial outside it is scaled back onto the sphere.
        step_fracs: fractions of the GN step to try each iteration, keeping the one
            with the lowest true cost per patch. ``(1.0,)`` is the plain step. The GN
            model sees only the correlation residual, so the full step can buy
            correlation at a disproportionate penalty and still be accepted; a short
            search on the true total lets the penalty choose the step length too.
        gain_tolerance: replace ``tolerance`` by a share of the patch's own gain so
            far: a step is too small when it gains less than this much of it.
        even_damping: brake every direction by the patch's average curvature rather than by
            its own, so directions the cost hardly feels stay near where they started.

    Returns:
        (best_params, best_costs, stats).
    """
    params = torch.zeros(B, n_params, device=device, dtype=torch.float32)
    best_costs = cost_fn(params).detach()
    start_costs = best_costs
    if on_trial_take is not None:
        on_trial_take(None)
    if on_accept is not None:
        on_accept(torch.ones(B, dtype=torch.bool, device=device))
    best_params = params.clone()
    lam = torch.full((B, 1, 1), lam0, device=device, dtype=torch.float32)

    if stop_rule not in ("first_reject", "freeze"):
        raise ValueError(f"unknown GN stop rule {stop_rule!r}")
    freeze = stop_rule == "freeze"
    frozen = torch.zeros(B, dtype=torch.bool, device=device)
    lam_cap = 1e6

    n_evals = 1
    iters_done = 0
    hmat = grad = None
    for _ in range(max_iter):
        iters_done += 1
        # After a round in which no patch moved, the parameters -- and so the
        # normal equations -- are exactly what they were; only the damping changed.
        if hmat is None or grad is None:
            hmat, grad = normal_eqs_fn(best_params)

        # Marquardt scaling: damp each parameter by its own curvature rather than
        # by a shared absolute value, so the step is invariant to how the basis
        # happens to be scaled.
        damped = hmat.clone()
        diag = torch.diagonal(damped, dim1=-2, dim2=-1)
        size = diag.mean(-1, keepdim=True) if even_damping else diag
        diag += lam[:, 0] * size.clamp_min(1e-12) + 1e-9
        try:
            delta = plinalg.solve(damped, grad.unsqueeze(-1)).squeeze(-1)
        except RuntimeError:
            delta = linalg_lstsq(damped, grad.unsqueeze(-1)).solution.squeeze(-1)
        delta = torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)

        trial = trial_costs = None
        for frac in step_fracs:
            cand = best_params + delta if frac == 1.0 else best_params + frac * delta
            cand = _project_params(cand, param_max, ball_radius)
            cand_costs = cost_fn(cand).detach()
            n_evals += 1
            if trial is None or trial_costs is None:
                trial, trial_costs = cand, cand_costs
                if on_trial_take is not None:
                    on_trial_take(None)
            else:
                take = cand_costs < trial_costs
                trial = torch.where(take.unsqueeze(-1), cand, trial)
                trial_costs = torch.where(take, cand_costs, trial_costs)
                if on_trial_take is not None:
                    on_trial_take(take)
        assert trial is not None and trial_costs is not None

        better = trial_costs < best_costs
        if freeze:
            better = better & ~frozen
        gain = (best_costs - trial_costs).abs()
        if gain_tolerance is None:
            small = gain / best_costs.abs().clamp_min(1e-12) < tolerance
        else:
            small = gain < gain_tolerance * (start_costs - trial_costs)
        best_params = torch.where(better.unsqueeze(-1), trial, best_params)
        best_costs = torch.where(better, trial_costs, best_costs)
        if freeze:
            capped = (~better) & (lam.view(B) * lam_up >= lam_cap)
            frozen = frozen | (better & small) | capped
            done = frozen.sum()
        else:
            done = ((~better) | small).sum()
        n_done, moved = torch.stack([done, better.any()]).tolist()  # one sync for both
        if on_accept is not None and moved:
            on_accept(better)
        if n_done == B:
            break
        # Classic Levenberg feedback, per patch: trust the model more when it
        # worked, less when it did not.
        lam = (lam * torch.where(better, lam_down, lam_up).view(B, 1, 1)).clamp_(1e-9, lam_cap)
        if moved or not freeze:
            hmat = grad = None

    stats = BatchOptStats(
        steps_run=iters_done,
        n_patches=B,
        # A GN loop that used its whole budget is one whose quadratic model never
        # settled; same meaning as the Adam path's, so the same telemetry reads it.
        hit_budget=B if iters_done >= max_iter else 0,
    )
    return best_params, best_costs, stats
