"""Exact O(T) semiseparable ARMA(1,1) Cholesky whitening and REML grid search.

For a stationary ARMA(1,1) noise correlation matrix (uncensored or with arbitrary
censoring timestamps ``tau``),

    R[i, j] = 1                                if i == j
            = lam * a^(|tau[i] - tau[j]| - 1)  if i != j

the lower triangle of R is exact rank-1 semiseparable (or tridiagonal for a=0).
Consequently, its exact Cholesky factor L has a 1-state O(T) factorization and
both forward whitening ``w = L^-1 y`` and adjoint ``u = L^-T q`` reduce to a
3-vector 1-state linear recurrence:

    z[t] = alpha[t] * z[t-1] + beta[t] * w[t-1]
    w[t] = (y[t] - z[t]) * inv_s[t]

Setting ``alpha[run_start] = beta[run_start] = 0`` resets the state at every run
boundary automatically, so one branchless loop over ``t = 0..T-1`` handles
multi-run unequal lengths and arbitrary censoring identically to block-diagonal
dense Cholesky (max diff ~1e-12 in float64).

In REML grid search, Pythagorean RSS = ||L^-1 y||^2 - ||Q^T L^-1 y||^2 becomes:
  1. ||L^-1 y||^2 computed in O(T) via a fused kernel reading Y once from memory
     (SIMD across candidate grid points on CPU via Numba; tiled on CUDA via
     Triton) with float64 accumulation and zero materialized Y_w tensor.
  2. Q^T (L^-1 y) = (L^-T Q)^T y = P^T y via a small O(K*T*V) BLAS-3 GEMM
     instead of O(T^2*V) dense whitening.

For ``afni_faithful`` mode (where R is truncated to bandwidth ``bmax`` and is no
longer rank-1 semiseparable), callers stay on the dense RunWhitener path.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.glm.whiten import RunWhitener, run_bounds

_NUMBA_LOADED = False
_NUMBA_KERNELS: dict | None = None
_TRITON_LOADED = False
_TRITON_KERNELS: dict | None = None


def _get_numba_kernels() -> dict | None:
    """Lazily import Numba and compile/load cached O(T) ARMA(1,1) CPU kernels."""
    global _NUMBA_LOADED, _NUMBA_KERNELS
    if _NUMBA_LOADED:
        return _NUMBA_KERNELS
    _NUMBA_LOADED = True
    try:
        import numba
        from numba import prange
    except ImportError:
        _NUMBA_KERNELS = None
        return None

    @numba.njit(cache=True)
    def _factor_grid_f64(a_arr, b_arr, lam_arr, tau_arr, is_run_start):
        """Build exact (inv_s, alpha, beta) of shape (G, T) and logdet (G,) in f64."""
        G = a_arr.shape[0]
        T = tau_arr.shape[0]
        inv_s = np.empty((G, T), dtype=np.float64)
        alpha = np.zeros((G, T), dtype=np.float64)
        beta = np.zeros((G, T), dtype=np.float64)
        logdet = np.zeros(G, dtype=np.float64)
        log1 = 2.0 * math.log(1.0 + 1e-10)
        for g in range(G):
            a = a_arr[g]
            lam = lam_arr[g]
            ld = 0.0
            if lam == 0.0:
                for t in range(T):
                    inv_s[g, t] = 1.0
                    ld += log1
                logdet[g] = ld
                continue
            if abs(a) < 1e-12:
                # Pure MA(1): tridiagonal covariance -> bidiagonal Cholesky
                s_prev = 1.0
                for t in range(T):
                    if is_run_start[t]:
                        inv_s[g, t] = 1.0
                        alpha[g, t] = 0.0
                        beta[g, t] = 0.0
                        s_prev = 1.0
                        ld += log1
                    else:
                        dt = tau_arr[t] - tau_arr[t - 1]
                        e = lam if dt == 1 else 0.0
                        ell = e / s_prev
                        d = 1.0 - ell * ell
                        if d < 1e-15:
                            d = 1e-15
                        s = math.sqrt(d)
                        inv_s[g, t] = 1.0 / s
                        alpha[g, t] = 0.0
                        beta[g, t] = ell
                        s_prev = s
                        ld += 2.0 * math.log(s + 1e-10)
                logdet[g] = ld
                continue

            # General ARMA(1,1): rank-1 semiseparable lower triangle
            c = lam / a
            P = 0.0
            g_prev = c
            for t in range(T):
                if is_run_start[t]:
                    inv_s[g, t] = 1.0
                    alpha[g, t] = 0.0
                    beta[g, t] = 0.0
                    P = 0.0
                    g_prev = c
                    ld += log1
                else:
                    dt = tau_arr[t] - tau_arr[t - 1]
                    r = a**dt
                    P = r * r * (P + g_prev * g_prev)
                    d = 1.0 - P
                    if d < 1e-15:
                        d = 1e-15
                    s = math.sqrt(d)
                    inv_s[g, t] = 1.0 / s
                    alpha[g, t] = r
                    beta[g, t] = r * g_prev
                    g_prev = (c - P) / s
                    ld += 2.0 * math.log(s + 1e-10)
            logdet[g] = ld
        return inv_s, alpha, beta, logdet

    @numba.njit(parallel=True, cache=True)
    def _apply_linv_cols_batch(M, inv_s, alpha, beta):
        """Compute L_g^-1 @ M for M (T, K) across all G pairs -> (G, T, K)."""
        G, T = inv_s.shape
        K = M.shape[1]
        out = np.empty((G, T, K), dtype=M.dtype)
        for g in prange(G):
            for k in range(K):
                w_prev = M[0, k] * inv_s[g, 0]
                out[g, 0, k] = w_prev
                z = 0.0
                for t in range(1, T):
                    z = alpha[g, t] * z + beta[g, t] * w_prev
                    w = (M[t, k] - z) * inv_s[g, t]
                    out[g, t, k] = w
                    w_prev = w
        return out

    @numba.njit(parallel=True, cache=True)
    def _apply_linv_t_cols_batch(Q_batch, inv_s, alpha, beta):
        """Compute L_g^-T @ Q_batch[g] for Q_batch (G, T, K) -> (G, T, K)."""
        G, T, K = Q_batch.shape
        out = np.empty((G, T, K), dtype=Q_batch.dtype)
        for g in prange(G):
            for k in range(K):
                z_next = 0.0
                for t in range(T - 1, -1, -1):
                    if t < T - 1:
                        w_bar = Q_batch[g, t, k] + beta[g, t + 1] * z_next
                        a_next = alpha[g, t + 1]
                    else:
                        w_bar = Q_batch[g, t, k]
                        a_next = 0.0
                    u = inv_s[g, t] * w_bar
                    out[g, t, k] = u
                    z_next = a_next * z_next - u
        return out

    @numba.njit(parallel=True, cache=True)
    def _whiten_rows_cpu(Y, inv_s, alpha, beta):
        """Compute Y @ L^-T for Y (V, T) and 1-D (inv_s, alpha, beta) -> (V, T)."""
        V, T = Y.shape
        out = np.empty((V, T), dtype=Y.dtype)
        for v in prange(V):
            w_prev = Y[v, 0] * inv_s[0]
            out[v, 0] = w_prev
            z = 0.0
            for t in range(1, T):
                z = alpha[t] * z + beta[t] * w_prev
                w = (Y[v, t] - z) * inv_s[t]
                out[v, t] = w
                w_prev = w
        return out

    @numba.njit(parallel=True, cache=True, fastmath={"contract"})
    def _energy_all_pairs_cpu(Y, inv_s_tg, alpha_tg, beta_tg):
        """||L_g^-1 y_v||^2 for all V voxels x G pairs -> (V, G) float64.

        Reads each voxel's time series Y[v] once from memory while inner loop
        SIMD-vectorizes across G independent candidate pairs.
        """
        V, T = Y.shape
        G = inv_s_tg.shape[1]
        out = np.empty((V, G), dtype=np.float64)
        for v in prange(V):
            z = np.zeros(G, dtype=Y.dtype)
            w_prev = np.empty(G, dtype=Y.dtype)
            acc = np.empty(G, dtype=np.float64)
            y0 = Y[v, 0]
            for g in range(G):
                w0 = y0 * inv_s_tg[0, g]
                w_prev[g] = w0
                acc[g] = np.float64(w0) * np.float64(w0)
            for t in range(1, T):
                yt = Y[v, t]
                for g in range(G):
                    zg = alpha_tg[t, g] * z[g] + beta_tg[t, g] * w_prev[g]
                    wg = (yt - zg) * inv_s_tg[t, g]
                    z[g] = zg
                    w_prev[g] = wg
                    acc[g] += np.float64(wg) * np.float64(wg)
            for g in range(G):
                out[v, g] = acc[g]
        return out

    @numba.njit(parallel=True, cache=True, fastmath={"contract"})
    def _energy_selected_pairs_cpu(Y, cand_idx, inv_s_gt, alpha_gt, beta_gt):
        """||L_g^-1 y_v||^2 for per-voxel candidate list cand_idx (V, M) -> (V, M) f64.

        Used by hierarchical fine refinement where each voxel evaluates only
        its own <= 8 unevaluated neighbours around its coarse optimum.
        """
        V, T = Y.shape
        M = cand_idx.shape[1]
        out = np.empty((V, M), dtype=np.float64)
        for v in prange(V):
            # Pack valid candidate indices for this voxel into a small stack array.
            cnt = 0
            local_g = np.empty(M, dtype=np.int64)
            local_slot = np.empty(M, dtype=np.int64)
            for m in range(M):
                g = cand_idx[v, m]
                if g >= 0:
                    local_g[cnt] = g
                    local_slot[cnt] = m
                    cnt += 1
                else:
                    out[v, m] = 0.0
            if cnt == 0:
                continue
            z = np.zeros(cnt, dtype=Y.dtype)
            w_prev = np.empty(cnt, dtype=Y.dtype)
            acc = np.empty(cnt, dtype=np.float64)
            y0 = Y[v, 0]
            for j in range(cnt):
                g = local_g[j]
                w0 = y0 * inv_s_gt[g, 0]
                w_prev[j] = w0
                acc[j] = np.float64(w0) * np.float64(w0)
            for t in range(1, T):
                yt = Y[v, t]
                for j in range(cnt):
                    g = local_g[j]
                    zg = alpha_gt[g, t] * z[j] + beta_gt[g, t] * w_prev[j]
                    wg = (yt - zg) * inv_s_gt[g, t]
                    z[j] = zg
                    w_prev[j] = wg
                    acc[j] += np.float64(wg) * np.float64(wg)
            for j in range(cnt):
                out[v, local_slot[j]] = acc[j]
        return out

    _NUMBA_KERNELS = {
        "factor_grid": _factor_grid_f64,
        "linv_cols_batch": _apply_linv_cols_batch,
        "linv_t_cols_batch": _apply_linv_t_cols_batch,
        "whiten_rows": _whiten_rows_cpu,
        "energy_all_pairs": _energy_all_pairs_cpu,
        "energy_selected_pairs": _energy_selected_pairs_cpu,
    }
    return _NUMBA_KERNELS


def _get_triton_kernels() -> dict | None:
    """Lazily compile Triton CUDA kernels for O(T) ARMA(1,1) energy & whitening."""
    global _TRITON_LOADED, _TRITON_KERNELS
    if _TRITON_LOADED:
        return _TRITON_KERNELS
    _TRITON_LOADED = True
    try:
        import triton
        import triton.language as tl
    except ImportError:
        _TRITON_KERNELS = None
        return None
    from fastfuncstuff.triton_key import install_triton_key_cache

    install_triton_key_cache()

    @triton.jit
    def _energy_all_pairs_triton_kernel(
        Y_ptr,
        inv_s_ptr,
        alpha_ptr,
        beta_ptr,
        out_ptr,
        V,
        T,
        G,
        stride_yv,
        stride_yt,
        stride_pt,
        stride_pg,
        stride_ov,
        stride_og,
        BLOCK_V: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        mask_v = offs_v < V
        mask_g = offs_g < G
        mask_vg = mask_v[:, None] & mask_g[None, :]

        y0 = tl.load(Y_ptr + offs_v * stride_yv, mask=mask_v, other=0.0)
        is0 = tl.load(inv_s_ptr + offs_g * stride_pg, mask=mask_g, other=1.0)
        w_prev = y0[:, None] * is0[None, :]
        z = tl.zeros((BLOCK_V, BLOCK_G), dtype=w_prev.dtype)
        w0_f64 = w_prev.to(tl.float64)
        acc = w0_f64 * w0_f64

        for t in range(1, T):
            yt = tl.load(Y_ptr + offs_v * stride_yv + t * stride_yt, mask=mask_v, other=0.0)
            al = tl.load(alpha_ptr + t * stride_pt + offs_g * stride_pg, mask=mask_g, other=0.0)
            be = tl.load(beta_ptr + t * stride_pt + offs_g * stride_pg, mask=mask_g, other=0.0)
            is_t = tl.load(inv_s_ptr + t * stride_pt + offs_g * stride_pg, mask=mask_g, other=1.0)
            z = al[None, :] * z + be[None, :] * w_prev
            w_prev = (yt[:, None] - z) * is_t[None, :]
            wf64 = w_prev.to(tl.float64)
            acc += wf64 * wf64

        tl.store(
            out_ptr + offs_v[:, None] * stride_ov + offs_g[None, :] * stride_og,
            acc,
            mask=mask_vg,
        )

    @triton.jit
    def _whiten_rows_triton_kernel(
        Y_ptr,
        inv_s_ptr,
        alpha_ptr,
        beta_ptr,
        out_ptr,
        V,
        T,
        stride_yv,
        stride_yt,
        stride_ov,
        stride_ot,
        BLOCK_V: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_v = offs_v < V

        y0 = tl.load(Y_ptr + offs_v * stride_yv, mask=mask_v, other=0.0)
        is0 = tl.load(inv_s_ptr)
        w_prev = y0 * is0
        tl.store(out_ptr + offs_v * stride_ov, w_prev, mask=mask_v)
        z = tl.zeros((BLOCK_V,), dtype=w_prev.dtype)

        for t in range(1, T):
            yt = tl.load(Y_ptr + offs_v * stride_yv + t * stride_yt, mask=mask_v, other=0.0)
            al = tl.load(alpha_ptr + t)
            be = tl.load(beta_ptr + t)
            is_t = tl.load(inv_s_ptr + t)
            z = al * z + be * w_prev
            w_prev = (yt - z) * is_t
            tl.store(out_ptr + offs_v * stride_ov + t * stride_ot, w_prev, mask=mask_v)

    _TRITON_KERNELS = {
        "triton": triton,
        "energy_all_pairs": _energy_all_pairs_triton_kernel,
        "whiten_rows": _whiten_rows_triton_kernel,
    }
    return _TRITON_KERNELS


def semiseparable_search_available(device: torch.device) -> bool:
    """True when a fused O(T) semiseparable kernel is available on ``device``."""
    if device.type == "cpu":
        return _get_numba_kernels() is not None
    if device.type == "cuda":
        return _get_triton_kernels() is not None
    return False


def _torch_linv_cols_batch(M: Tensor, inv_s: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
    """Pure-PyTorch O(G*T*K) forward recurrence fallback (works on any device)."""
    G, T = inv_s.shape
    K = M.shape[1]
    out = torch.empty((G, T, K), device=M.device, dtype=M.dtype)
    w_prev = inv_s[:, 0:1] * M[0:1, :]  # (G, K)
    out[:, 0, :] = w_prev
    z = torch.zeros_like(w_prev)
    for t in range(1, T):
        z = alpha[:, t : t + 1] * z + beta[:, t : t + 1] * w_prev
        w_prev = (M[t : t + 1, :] - z) * inv_s[:, t : t + 1]
        out[:, t, :] = w_prev
    return out


def _torch_linv_t_cols_batch(Q_batch: Tensor, inv_s: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
    """Pure-PyTorch O(G*T*K) backward recurrence fallback (works on any device)."""
    G, T, K = Q_batch.shape
    out = torch.empty_like(Q_batch)
    z_next = torch.zeros((G, K), device=Q_batch.device, dtype=Q_batch.dtype)
    for t in range(T - 1, -1, -1):
        if t < T - 1:
            w_bar = Q_batch[:, t, :] + beta[:, t + 1 : t + 2] * z_next
            u = inv_s[:, t : t + 1] * w_bar
            z_next = alpha[:, t + 1 : t + 2] * z_next - u
        else:
            u = inv_s[:, t : t + 1] * Q_batch[:, t, :]
            z_next = -u
        out[:, t, :] = u
    return out


def _triton_whiten_rows(Y: Tensor, inv_s: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
    """``Y @ L^-T`` for Y (V, T) on CUDA, one whitener; Y may be strided (e.g. ``M.T``)."""
    tk = _get_triton_kernels()
    assert tk is not None
    V, T = Y.shape
    out = torch.empty_like(Y)
    BLOCK_V = 64
    grid = (tk["triton"].cdiv(V, BLOCK_V),)
    tk["whiten_rows"][grid](
        Y,
        inv_s,
        alpha,
        beta,
        out,
        V,
        T,
        Y.stride(0),
        Y.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_V=BLOCK_V,
    )
    return out


class SemiseparableWhitener(RunWhitener):
    """Exact O(T) run-block ARMA(1,1) whitener storing 3 vectors of length T."""

    def __init__(self, inv_s: Tensor, alpha: Tensor, beta: Tensor):
        self.inv_s = inv_s.contiguous()
        self.alpha = alpha.contiguous()
        self.beta = beta.contiguous()
        self.groups = []
        self.n = int(inv_s.shape[0])

    @property
    def device(self) -> torch.device:
        return self.inv_s.device

    @property
    def dtype(self) -> torch.dtype:
        return self.inv_s.dtype

    @property
    def nbytes(self) -> int:
        return int(self.inv_s.nbytes + self.alpha.nbytes + self.beta.nbytes)

    def to(self, device, dtype=None) -> SemiseparableWhitener:
        dt = dtype or self.dtype
        if device == self.device and dt == self.dtype:
            return self
        return SemiseparableWhitener(
            self.inv_s.to(device=device, dtype=dt),
            self.alpha.to(device=device, dtype=dt),
            self.beta.to(device=device, dtype=dt),
        )

    def cols(self, M: Tensor) -> Tensor:
        """``L^-1 @ M`` for M of shape (T, k) or (T,)."""
        squeeze = M.ndim == 1
        M2 = M.unsqueeze(1) if squeeze else M
        res = stack_semisep_cols([self], M2)[0]
        return res.squeeze(1) if squeeze else res

    def t_cols(self, M: Tensor) -> Tensor:
        """``L^-T @ M`` for M of shape (T, k) or (T,)."""
        squeeze = M.ndim == 1
        M2 = M.unsqueeze(1) if squeeze else M
        res = stack_semisep_t_cols([self], M2.unsqueeze(0))[0]
        return res.squeeze(1) if squeeze else res

    def rows(self, Y: Tensor) -> Tensor:
        """``Y @ L^-T`` for Y of shape (V, T): each row whitened in O(T)."""
        inv_s = self.inv_s.to(device=Y.device, dtype=Y.dtype).contiguous()
        alpha = self.alpha.to(device=Y.device, dtype=Y.dtype).contiguous()
        beta = self.beta.to(device=Y.device, dtype=Y.dtype).contiguous()
        Yc = Y.contiguous()

        if Yc.device.type == "cpu":
            nk = _get_numba_kernels()
            if nk is not None:
                from fastfuncstuff.processing.numba_kernels import numba_threads

                with numba_threads():
                    out_np = nk["whiten_rows"](
                        Yc.numpy(), inv_s.numpy(), alpha.numpy(), beta.numpy()
                    )
                return torch.from_numpy(out_np)

        if Yc.device.type == "cuda" and _get_triton_kernels() is not None:
            return _triton_whiten_rows(Yc, inv_s, alpha, beta)

        # Pure-PyTorch fallback
        V, T = Yc.shape
        out = torch.empty_like(Yc)
        w_prev = Yc[:, 0] * inv_s[0]
        out[:, 0] = w_prev
        z = torch.zeros_like(w_prev)
        for t in range(1, T):
            z = alpha[t] * z + beta[t] * w_prev
            w_prev = (Yc[:, t] - z) * inv_s[t]
            out[:, t] = w_prev
        return out


def stack_semisep_cols(whiteners: Sequence[SemiseparableWhitener], M: Tensor) -> Tensor:
    """``[w.cols(M) for w in whiteners]`` as one (G, T, K) tensor in O(G*T*K)."""
    inv_s = (
        torch.stack([w.inv_s for w in whiteners]).to(device=M.device, dtype=M.dtype).contiguous()
    )
    alpha = (
        torch.stack([w.alpha for w in whiteners]).to(device=M.device, dtype=M.dtype).contiguous()
    )
    beta = torch.stack([w.beta for w in whiteners]).to(device=M.device, dtype=M.dtype).contiguous()
    Mc = M.contiguous()
    if Mc.device.type == "cpu":
        nk = _get_numba_kernels()
        if nk is not None:
            from fastfuncstuff.processing.numba_kernels import numba_threads

            with numba_threads():
                out_np = nk["linv_cols_batch"](
                    Mc.numpy(), inv_s.numpy(), alpha.numpy(), beta.numpy()
                )
            return torch.from_numpy(out_np)
    if Mc.device.type == "cuda" and _get_triton_kernels() is not None:
        # L^-1 M is M.T's rows whitened: one Triton launch per pair, against the
        # fallback's T Python steps (~46 ms per pair at T=600, 55 pairs per fit).
        return torch.stack(
            [
                _triton_whiten_rows(Mc.T, inv_s[g], alpha[g], beta[g]).T
                for g in range(inv_s.shape[0])
            ]
        )
    return _torch_linv_cols_batch(Mc, inv_s, alpha, beta)


def stack_semisep_t_cols(whiteners: Sequence[SemiseparableWhitener], Q_batch: Tensor) -> Tensor:
    """``[w.t_cols(Q_batch[i]) for i, w in enumerate(whiteners)]`` -> (G, T, K)."""
    inv_s = (
        torch.stack([w.inv_s for w in whiteners])
        .to(device=Q_batch.device, dtype=Q_batch.dtype)
        .contiguous()
    )
    alpha = (
        torch.stack([w.alpha for w in whiteners])
        .to(device=Q_batch.device, dtype=Q_batch.dtype)
        .contiguous()
    )
    beta = (
        torch.stack([w.beta for w in whiteners])
        .to(device=Q_batch.device, dtype=Q_batch.dtype)
        .contiguous()
    )
    Qc = Q_batch.contiguous()
    if Qc.device.type == "cpu":
        nk = _get_numba_kernels()
        if nk is not None:
            from fastfuncstuff.processing.numba_kernels import numba_threads

            with numba_threads():
                out_np = nk["linv_t_cols_batch"](
                    Qc.numpy(), inv_s.numpy(), alpha.numpy(), beta.numpy()
                )
            return torch.from_numpy(out_np)
    return _torch_linv_t_cols_batch(Qc, inv_s, alpha, beta)


def arma11_semiseparable_whiteners(
    a_grid: Tensor,
    b_grid: Tensor,
    n: int,
    *,
    run_starts=None,
    tau: Tensor | None = None,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[SemiseparableWhitener], Tensor, list[tuple[float, float]]]:
    """Build exact O(T) semiseparable whiteners + logdet(R) for all valid (a, b).

    Matches ``build_arma11_covariance_batch``'s validity filtering and exact
    Cholesky factors to float64 rounding (~1e-12), without forming any m x m
    matrix. Requires ``_REML_MODE.afni_faithful == False``.
    """
    from fastfuncstuff.glm.arma import _compute_arma11_lambda

    # Mirror build_arma11_covariance_batch's exact validity filter in caller dtype
    # so param_list matches the dense path pair-for-pair.
    a_cpu = a_grid.detach().to(device="cpu", dtype=dtype)
    b_cpu = b_grid.detach().to(device="cpu", dtype=dtype)
    a_mesh, b_mesh = torch.meshgrid(a_cpu, b_cpu, indexing="ij")
    a_flat = a_mesh.reshape(-1)
    b_flat = b_mesh.reshape(-1)

    valid_mask = (torch.abs(a_flat) < 1.0) & (torch.abs(b_flat) < 1.0)
    denom = 1.0 - a_flat**2
    valid_mask &= torch.abs(denom) >= 1e-6
    gamma0 = (1.0 + b_flat**2 + 2.0 * a_flat * b_flat) / (denom + 1e-10)
    valid_mask &= gamma0 > 0

    a_valid = a_flat[valid_mask]
    b_valid = b_flat[valid_mask]
    if len(a_valid) == 0:
        return [], torch.empty(0, device=device, dtype=dtype), []

    rho1_valid = _compute_arma11_lambda(a_valid, b_valid)
    assert isinstance(rho1_valid, Tensor)
    lambda_mask = rho1_valid >= 0
    a_valid = a_valid[lambda_mask]
    b_valid = b_valid[lambda_mask]
    if len(a_valid) == 0:
        return [], torch.empty(0, device=device, dtype=dtype), []

    param_list = [(float(a.item()), float(b.item())) for a, b in zip(a_valid, b_valid, strict=True)]

    # Factor in float64 for full precision, then cast to storage dtype.
    a64 = a_valid.to(torch.float64)
    b64 = b_valid.to(torch.float64)
    lam64 = _compute_arma11_lambda(a64, b64)
    assert isinstance(lam64, Tensor)
    lam64 = lam64.clamp(min=0.0)

    bounds = run_bounds(n, run_starts)
    is_start = np.zeros(n, dtype=np.bool_)
    for s, _e in bounds:
        is_start[s] = True

    if tau is None:
        tau_np = np.arange(n, dtype=np.int64)
    else:
        tau_np = tau.detach().to(device="cpu", dtype=torch.int64).flatten().numpy()

    nk = _get_numba_kernels()
    if nk is not None:
        inv_s_np, alpha_np, beta_np, logdet_np = nk["factor_grid"](
            a64.numpy(), b64.numpy(), lam64.numpy(), tau_np, is_start
        )
        inv_s_all = torch.from_numpy(inv_s_np).to(device=device, dtype=dtype)
        alpha_all = torch.from_numpy(alpha_np).to(device=device, dtype=dtype)
        beta_all = torch.from_numpy(beta_np).to(device=device, dtype=dtype)
        logdet = torch.from_numpy(logdet_np).to(device=device, dtype=dtype)
    else:
        G = len(param_list)
        inv_s_np = np.empty((G, n), dtype=np.float64)
        alpha_np = np.zeros((G, n), dtype=np.float64)
        beta_np = np.zeros((G, n), dtype=np.float64)
        logdet_np = np.zeros(G, dtype=np.float64)
        log1 = 2.0 * math.log(1.0 + 1e-10)
        a_l = a64.tolist()
        lam_l = lam64.tolist()
        tau_l = tau_np.tolist()
        starts_l = is_start.tolist()
        for g in range(G):
            av = a_l[g]
            lv = lam_l[g]
            ld = 0.0
            if lv == 0.0:
                inv_s_np[g, :] = 1.0
                logdet_np[g] = n * log1
            elif abs(av) < 1e-12:
                s_prev = 1.0
                for t in range(n):
                    if starts_l[t]:
                        inv_s_np[g, t] = 1.0
                        s_prev = 1.0
                        ld += log1
                    else:
                        e = lv if (tau_l[t] - tau_l[t - 1] == 1) else 0.0
                        ell = e / s_prev
                        s = math.sqrt(max(1e-15, 1.0 - ell * ell))
                        inv_s_np[g, t] = 1.0 / s
                        beta_np[g, t] = ell
                        s_prev = s
                        ld += 2.0 * math.log(s + 1e-10)
                logdet_np[g] = ld
            else:
                c = lv / av
                P = 0.0
                g_prev = c
                for t in range(n):
                    if starts_l[t]:
                        inv_s_np[g, t] = 1.0
                        P = 0.0
                        g_prev = c
                        ld += log1
                    else:
                        r = av ** (tau_l[t] - tau_l[t - 1])
                        P = r * r * (P + g_prev * g_prev)
                        s = math.sqrt(max(1e-15, 1.0 - P))
                        inv_s_np[g, t] = 1.0 / s
                        alpha_np[g, t] = r
                        beta_np[g, t] = r * g_prev
                        g_prev = (c - P) / s
                        ld += 2.0 * math.log(s + 1e-10)
                logdet_np[g] = ld
        inv_s_all = torch.from_numpy(inv_s_np).to(device=device, dtype=dtype)
        alpha_all = torch.from_numpy(alpha_np).to(device=device, dtype=dtype)
        beta_all = torch.from_numpy(beta_np).to(device=device, dtype=dtype)
        logdet = torch.from_numpy(logdet_np).to(device=device, dtype=dtype)

    whiteners = [
        SemiseparableWhitener(inv_s_all[i].clone(), alpha_all[i].clone(), beta_all[i].clone())
        for i in range(len(param_list))
    ]
    return whiteners, logdet, param_list


def _energy_all_pairs(Y: Tensor, inv_s_gt: Tensor, alpha_gt: Tensor, beta_gt: Tensor) -> Tensor:
    """Compute ||L_g^-1 y_v||^2 -> (V, G) float64 on CPU (Numba) or CUDA (Triton)."""
    Yc = Y.contiguous()
    # Transpose (G, T) -> (T, G) contiguous for SIMD-over-G / coalesced Triton loads.
    inv_s_tg = inv_s_gt.transpose(0, 1).contiguous()
    alpha_tg = alpha_gt.transpose(0, 1).contiguous()
    beta_tg = beta_gt.transpose(0, 1).contiguous()

    if Yc.device.type == "cpu":
        nk = _get_numba_kernels()
        assert nk is not None
        from fastfuncstuff.processing.numba_kernels import numba_threads

        with numba_threads():
            out_np = nk["energy_all_pairs"](
                Yc.numpy(), inv_s_tg.numpy(), alpha_tg.numpy(), beta_tg.numpy()
            )
        return torch.from_numpy(out_np)

    if Yc.device.type == "cuda":
        tk = _get_triton_kernels()
        assert tk is not None
        V, T = Yc.shape
        G = inv_s_tg.shape[1]
        out = torch.empty((V, G), device=Yc.device, dtype=torch.float64)
        BLOCK_V = 32
        BLOCK_G = 16
        grid = (tk["triton"].cdiv(V, BLOCK_V), tk["triton"].cdiv(G, BLOCK_G))
        tk["energy_all_pairs"][grid](
            Yc,
            inv_s_tg,
            alpha_tg,
            beta_tg,
            out,
            V,
            T,
            G,
            Yc.stride(0),
            Yc.stride(1),
            inv_s_tg.stride(0),
            inv_s_tg.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_V=BLOCK_V,
            BLOCK_G=BLOCK_G,
        )
        return out

    raise RuntimeError(f"Semiseparable energy kernel unavailable on {Yc.device}")


def _eval_lik_all_pairs(
    Y_batch: Tensor,
    whiteners: Sequence[SemiseparableWhitener],
    P_list: Sequence[Tensor],
    const_g: Tensor,
    T_minus_K: int,
) -> Tensor:
    """Compute exact REML neg-log-likelihood (V, G) in out_dtype for G pairs.

    Uses fused O(T) energy + chunked BLAS-3 GEMM ``Y_chunk @ P_all`` so
    intermediate memory stays small (~24 MiB) even for huge V or G.
    """
    V, T = Y_batch.shape
    G = len(whiteners)
    dev = Y_batch.device
    dt = Y_batch.dtype
    K = P_list[0].shape[1]

    inv_s_gt = torch.stack([w.inv_s for w in whiteners]).to(device=dev, dtype=dt)
    alpha_gt = torch.stack([w.alpha for w in whiteners]).to(device=dev, dtype=dt)
    beta_gt = torch.stack([w.beta for w in whiteners]).to(device=dev, dtype=dt)

    # Term 1: ||L_g^-1 y_v||^2 in float64 without materializing Y_w
    energy = _energy_all_pairs(Y_batch, inv_s_gt, alpha_gt, beta_gt)  # (V, G) f64

    # Term 2: ||P_g^T y_v||^2 where P_g = L_g^-T Q_g via chunked BLAS-3 GEMM
    if K > 0:
        # Stack P as (T, G * K) contiguous for one high-efficiency GEMM per voxel chunk.
        P_flat = torch.cat([p.to(device=dev, dtype=dt) for p in P_list], dim=1).contiguous()
        # Keep temporary (chunk_v, G * K) under ~24 MiB so it stays cache/VRAM friendly.
        bpe = Y_batch.element_size()
        target_bytes = 24 * 1024 * 1024
        chunk_v = max(128, min(V, target_bytes // max(1, G * K * bpe)))
        for v0 in range(0, V, chunk_v):
            v1 = min(v0 + chunk_v, V)
            proj = plinalg.stable_mm(Y_batch[v0:v1], P_flat).view(v1 - v0, G, K)
            energy[v0:v1] -= proj.pow(2).sum(dim=2, dtype=torch.float64)

    const_f64 = const_g.to(dev).to(torch.float64)
    lik = (const_f64.unsqueeze(0) + float(T_minus_K) * torch.log(energy + 1e-10)).to(dt)
    return lik


def search_semisep_exhaustive(
    Y_batch: Tensor,
    param_list: list[tuple[float, float]],
    precomputed_grid: dict,
    T_minus_K: int,
    *,
    return_profile: bool = False,
) -> tuple:
    """Fused O(T) exhaustive REML grid search over all pairs in ``precomputed_grid``."""
    dev = Y_batch.device
    dt = Y_batch.dtype

    whiteners = [precomputed_grid[k]["whitener"] for k in param_list]
    P_list = [precomputed_grid[k]["P"] for k in param_list]
    const_g = torch.tensor(
        [
            float(precomputed_grid[k]["logdet_Rcorr"].item())
            + float(precomputed_grid[k]["logdet_XwTXw"].item())
            for k in param_list
        ],
        device=dev,
        dtype=torch.float64,
    )

    lik = _eval_lik_all_pairs(Y_batch, whiteners, P_list, const_g, T_minus_K)  # (V, G)
    best_lik, best_idx = torch.min(lik, dim=1)
    params_t = torch.tensor(param_list, device=dev, dtype=dt)
    best_params = params_t[best_idx]
    if return_profile:
        return best_params, best_lik, lik, param_list
    return best_params, best_lik


def search_semisep_hierarchical(
    Y_batch: Tensor,
    key_table: list[list[tuple[float, float] | None]],
    precomputed_grid: dict,
    a_vals_sorted: list[float],
    b_vals_sorted: list[float],
    zero_a_idx: int,
    zero_b_idx: int,
    levels: list[int],
    T_minus_K: int,
) -> tuple[Tensor, Tensor]:
    """Fused O(T) hierarchical REML search (exact AFNI power-of-2 descent).

    Coarsest pass evaluates (0, 0) + all stride-``2^ltop`` points in a single
    fused SIMD/Triton energy pass + chunked BLAS-3 GEMM. Fine passes evaluate
    only each voxel's own unevaluated <=8 neighbours.
    """
    V, T = Y_batch.shape
    dev = Y_batch.device
    dt = Y_batch.dtype
    n_a = len(a_vals_sorted)
    n_b = len(b_vals_sorted)

    # Flatten all valid grid points into a dense 0..G_total-1 table so fine passes
    # can index directly by integer pair id.
    all_keys: list[tuple[float, float]] = []
    grid_id: list[list[int]] = [[-1] * n_b for _ in range(n_a)]
    for ai in range(n_a):
        for bi in range(n_b):
            k = key_table[ai][bi]
            if k is not None:
                grid_id[ai][bi] = len(all_keys)
                all_keys.append(k)
    G_total = len(all_keys)

    all_whiteners: list[SemiseparableWhitener] = [precomputed_grid[k]["whitener"] for k in all_keys]
    all_P: list[Tensor] = [precomputed_grid[k]["P"].to(device=dev, dtype=dt) for k in all_keys]
    all_const = torch.tensor(
        [
            float(precomputed_grid[k]["logdet_Rcorr"].item())
            + float(precomputed_grid[k]["logdet_XwTXw"].item())
            for k in all_keys
        ],
        device=dev,
        dtype=torch.float64,
    )

    best_a_idx = torch.full((V,), zero_a_idx, dtype=torch.long, device=dev)
    best_b_idx = torch.full((V,), zero_b_idx, dtype=torch.long, device=dev)
    best_lik = torch.full((V,), float("inf"), dtype=dt, device=dev)

    # Step 1: (0, 0) + coarsest pass (all points at stride 2^ltop) in one fused call.
    ltop = levels[0]
    step0 = 1 << ltop
    coarse_coords: list[tuple[int, int]] = []
    seen_coarse: set[tuple[int, int]] = set()
    if key_table[zero_a_idx][zero_b_idx] is not None:
        coarse_coords.append((zero_a_idx, zero_b_idx))
        seen_coarse.add((zero_a_idx, zero_b_idx))
    for bi in range(0, n_b, step0):
        for ai in range(0, n_a, step0):
            if key_table[ai][bi] is not None and (ai, bi) not in seen_coarse:
                coarse_coords.append((ai, bi))
                seen_coarse.add((ai, bi))

    coarse_gids = [grid_id[ai][bi] for ai, bi in coarse_coords]
    coarse_lik = _eval_lik_all_pairs(
        Y_batch,
        [all_whiteners[g] for g in coarse_gids],
        [all_P[g] for g in coarse_gids],
        all_const[coarse_gids],
        T_minus_K,
    )  # (V, G_coarse)
    # torch.min returns the FIRST index on ties, matching sequential strict `<`.
    min_lik, min_pos = torch.min(coarse_lik, dim=1)
    coarse_a = torch.tensor([c[0] for c in coarse_coords], dtype=torch.long, device=dev)
    coarse_b = torch.tensor([c[1] for c in coarse_coords], dtype=torch.long, device=dev)
    best_lik = min_lik
    best_a_idx = coarse_a[min_pos]
    best_b_idx = coarse_b[min_pos]

    if len(levels) == 1:
        a_vals_t = torch.tensor(a_vals_sorted, dtype=dt, device=dev)
        b_vals_t = torch.tensor(b_vals_sorted, dtype=dt, device=dev)
        return torch.stack([a_vals_t[best_a_idx], b_vals_t[best_b_idx]], dim=1), best_lik

    # Pre-stack full (G_total, T) factor arrays for fine-level per-voxel lookup.
    inv_s_gt = torch.stack([w.inv_s for w in all_whiteners]).to(device=dev, dtype=dt).contiguous()
    alpha_gt = torch.stack([w.alpha for w in all_whiteners]).to(device=dev, dtype=dt).contiguous()
    beta_gt = torch.stack([w.beta for w in all_whiteners]).to(device=dev, dtype=dt).contiguous()
    K = all_P[0].shape[1]

    # Step 2: Fine levels (step = 2^(ltop-1) .. 1).
    for lev in levels[1:]:
        step = 1 << lev
        a_lo = (best_a_idx - step).clamp_(0, n_a - 1)
        a_hi = (best_a_idx + step).clamp_(0, n_a - 1)
        b_lo = (best_b_idx - step).clamp_(0, n_b - 1)
        b_hi = (best_b_idx + step).clamp_(0, n_b - 1)

        if dev.type == "cpu":
            # Build per-voxel candidate list of up to 9 points in its ±step window
            # (skipping coarse-already-evaluated points) so the Numba fine kernel
            # reads each voxel's Y[v] ONCE into L1 cache!
            grid_id_np = np.array(grid_id, dtype=np.int64)
            ba_np = best_a_idx.numpy()
            bb_np = best_b_idx.numpy()
            # At level `lev`, valid coordinates are multiples of `step` within ±step
            # of (best_a, best_b). Offsets in {-step, 0, +step} cover all of them
            # when best is already on the 2*step grid, and in general any multiple
            # of `step` in [best - step, best + step] has at most 3 values per axis!
            cand_g = np.full((V, 9), -1, dtype=np.int64)
            cand_a = np.zeros((V, 9), dtype=np.int64)
            cand_b = np.zeros((V, 9), dtype=np.int64)
            # Vectorized candidate enumeration over the <= 3x3 fine-grid points
            # around each voxel's current best.
            lo_a = np.maximum(0, ba_np - step)
            hi_a = np.minimum(n_a - 1, ba_np + step)
            lo_b = np.maximum(0, bb_np - step)
            hi_b = np.minimum(n_b - 1, bb_np + step)
            # First multiple of `step` >= lo
            start_a = ((lo_a + step - 1) // step) * step
            start_b = ((lo_b + step - 1) // step) * step
            slot = 0
            for db in range(3):
                bv = start_b + db * step
                ok_b = bv <= hi_b
                bv_safe = np.where(ok_b, bv, 0)
                for da in range(3):
                    av = start_a + da * step
                    ok = ok_b & (av <= hi_a)
                    av_safe = np.where(ok, av, 0)
                    gid = np.where(ok, grid_id_np[av_safe, bv_safe], -1)
                    # Skip points already evaluated at the coarsest level if lev == ltop-1
                    if lev == ltop - 1:
                        already = ((av_safe % step0 == 0) & (bv_safe % step0 == 0)) | (
                            (av_safe == zero_a_idx) & (bv_safe == zero_b_idx)
                        )
                        gid = np.where(already, -1, gid)
                    cand_g[:, slot] = gid
                    cand_a[:, slot] = av_safe
                    cand_b[:, slot] = bv_safe
                    slot += 1

            nk = _get_numba_kernels()
            assert nk is not None
            from fastfuncstuff.processing.numba_kernels import numba_threads

            with numba_threads():
                E_cand = nk["energy_selected_pairs"](
                    Y_batch.contiguous().numpy(),
                    cand_g,
                    inv_s_gt.numpy(),
                    alpha_gt.numpy(),
                    beta_gt.numpy(),
                )  # (V, 9) f64

            # Subtract ||P_g^T y_v||^2 for each voxel's active fine candidates.
            if K > 0:
                valid_mask = cand_g >= 0
                active_g_np = np.unique(cand_g[valid_mask])
                G_act = int(active_g_np.size)
                if G_act > 0 and G_act * K <= 2048:
                    # Stacked BLAS-3 GEMM over active fine pairs avoids 70+ Y_batch
                    # row copies (index_select) while staying inside a 24 MiB chunk.
                    g_to_local = np.full(G_total, -1, dtype=np.int64)
                    g_to_local[active_g_np] = np.arange(G_act, dtype=np.int64)
                    local_idx = np.where(valid_mask, g_to_local[np.maximum(cand_g, 0)], 0)
                    P_fine = torch.cat([all_P[int(g)] for g in active_g_np], dim=1).contiguous()
                    bpe = Y_batch.element_size()
                    chunk_v = max(128, min(V, (24 * 1024 * 1024) // max(1, G_act * K * bpe)))
                    for v0 in range(0, V, chunk_v):
                        v1 = min(v0 + chunk_v, V)
                        nv = v1 - v0
                        proj_sq = (
                            plinalg.stable_mm(Y_batch[v0:v1], P_fine)
                            .view(nv, G_act, K)
                            .pow(2)
                            .sum(dim=2, dtype=torch.float64)
                            .numpy()
                        )
                        rows_local = np.arange(nv)[:, None]
                        gathered = proj_sq[rows_local, local_idx[v0:v1]]
                        E_cand[v0:v1] -= np.where(valid_mask[v0:v1], gathered, 0.0)
                elif G_act > 0:
                    # Large-K fallback: single O(9V) bucket sort instead of G_total scans.
                    vs_all, slots_all = np.nonzero(valid_mask)
                    gs_all = cand_g[vs_all, slots_all]
                    order = np.argsort(gs_all, kind="mergesort")
                    gs_sorted = gs_all[order]
                    vs_sorted = vs_all[order]
                    slots_sorted = slots_all[order]
                    starts = np.searchsorted(gs_sorted, active_g_np, side="left")
                    ends = np.searchsorted(gs_sorted, active_g_np, side="right")
                    for idx_g, g in enumerate(active_g_np):
                        s0, s1 = int(starts[idx_g]), int(ends[idx_g])
                        vs = vs_sorted[s0:s1]
                        slots = slots_sorted[s0:s1]
                        v_idx = torch.from_numpy(vs)
                        Y_sub = Y_batch.index_select(0, v_idx)
                        proj = plinalg.stable_mm(Y_sub, all_P[int(g)])
                        E_cand[vs, slots] -= proj.pow(2).sum(dim=1, dtype=torch.float64).numpy()

            # Compute likelihoods and update best strictly on `<`
            E_t = torch.from_numpy(E_cand)
            cand_g_t = torch.from_numpy(cand_g)
            valid_c = cand_g_t >= 0
            safe_g = cand_g_t.clamp(min=0)
            lik_c = (all_const[safe_g] + float(T_minus_K) * torch.log(E_t + 1e-10)).to(dt)
            lik_c = torch.where(valid_c, lik_c, torch.full_like(lik_c, float("inf")))
            best_c_lik, best_c_slot = torch.min(lik_c, dim=1)
            improve = best_c_lik < best_lik
            if bool(improve.any()):
                rows = improve.nonzero(as_tuple=True)[0]
                sl = best_c_slot[rows]
                best_lik[rows] = best_c_lik[rows]
                best_a_idx[rows] = torch.from_numpy(cand_a)[rows, sl]
                best_b_idx[rows] = torch.from_numpy(cand_b)[rows, sl]
        else:
            # CUDA path: cohort-evaluate active fine pairs via Triton energy + GEMM
            for bi in range(0, n_b, step):
                in_b = (bi >= b_lo) & (bi <= b_hi)
                if not bool(in_b.any()):
                    continue
                for ai in range(0, n_a, step):
                    if key_table[ai][bi] is None:
                        continue
                    if lev == ltop - 1 and (
                        (ai % step0 == 0 and bi % step0 == 0)
                        or (ai == zero_a_idx and bi == zero_b_idx)
                    ):
                        continue
                    in_window = in_b & (ai >= a_lo) & (ai <= a_hi)
                    if not bool(in_window.any()):
                        continue
                    active_idx = in_window.nonzero(as_tuple=True)[0]
                    g = grid_id[ai][bi]
                    Y_sub = Y_batch.index_select(0, active_idx)
                    lik = _eval_lik_all_pairs(
                        Y_sub, [all_whiteners[g]], [all_P[g]], all_const[g : g + 1], T_minus_K
                    ).squeeze(1)
                    cur = best_lik.index_select(0, active_idx)
                    imp = lik < cur
                    if bool(imp.any()):
                        ig = active_idx.masked_select(imp)
                        best_lik[ig] = lik.masked_select(imp)
                        best_a_idx[ig] = ai
                        best_b_idx[ig] = bi

    a_vals_t = torch.tensor(a_vals_sorted, dtype=dt, device=dev)
    b_vals_t = torch.tensor(b_vals_sorted, dtype=dt, device=dev)
    return torch.stack([a_vals_t[best_a_idx], b_vals_t[best_b_idx]], dim=1), best_lik
