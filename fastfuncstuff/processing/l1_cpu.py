"""Per-voxel L1 (least absolute deviation) fit on the CPU: ``censor.l1_detrend``'s
Frisch-Newton interior point, one voxel at a time.

The batched torch step makes ~170 elementwise passes over a (T, chunk) block and is bound
by memory; here a voxel's whole iterate (14 rows of T) sits in L1 cache for the whole solve.
"""

from __future__ import annotations

import functools
import math

import numba
import numpy as np
from numba import prange

# NumPy division rules: Python's zero check is a branch that keeps a dividing loop scalar.
njit = functools.partial(numba.njit, cache=True, error_model="numpy")
_FAST = {"reassoc", "contract", "nsz", "arcp"}


@njit(fastmath=_FAST)
def _gram(X, q, A):  # pragma: no cover - compiled
    p, T = X.shape
    for i in range(p):
        for j in range(i + 1):
            xi, xj = X[i], X[j]
            acc = 0.0
            for t in range(T):
                acc += q[t] * xi[t] * xj[t]
            A[i, j] = acc


@njit()
def _cholesky(A, L):  # pragma: no cover - compiled
    p = A.shape[0]
    for i in range(p):
        for j in range(i + 1):
            acc = A[i, j]
            for k in range(j):
                acc -= L[i, k] * L[j, k]
            if i == j:
                if not acc > 0.0:
                    return False
                L[i, i] = math.sqrt(acc)
            else:
                L[i, j] = acc / L[j, j]
    return True


@njit(fastmath=_FAST)
def _solve(X, rhs, L, d):  # pragma: no cover - compiled
    """``L L' d = X rhs``."""
    p, T = X.shape
    for i in range(p):
        xi = X[i]
        acc = 0.0
        for t in range(T):
            acc += rhs[t] * xi[t]
        for k in range(i):
            acc -= L[i, k] * d[k]
        d[i] = acc / L[i, i]
    for i in range(p - 1, -1, -1):
        acc = d[i]
        for k in range(i + 1, p):
            acc -= L[k, i] * d[k]
        d[i] = acc / L[i, i]


@njit(fastmath=_FAST)
def _predict(X, d, out):  # pragma: no cover - compiled
    p, T = X.shape
    for t in range(T):
        out[t] = X[0, t] * d[0]
    for i in range(1, p):
        a, xi = d[i], X[i]
        for t in range(T):
            out[t] += a * xi[t]


@njit(fastmath=_FAST)
def _step_bound(v, dv, sign):  # pragma: no cover - compiled
    """Largest step keeping ``v + f * sign * dv >= 0``."""
    m = 0.0
    for t in range(v.shape[0]):
        r = -sign * dv[t] / v[t]
        m = r if r > m else m
    return 1.0 / m if m > 1e-20 else 1e20


@njit(fastmath=_FAST)
def _step(X, c, x, s, z, w, yd, W, A, L, dy):  # pragma: no cover - compiled
    """censor._ipm_step for one voxel, in place (``ds = -dx`` throughout). False when the
    normal matrix is singular; the iterate is then left at its last finite value."""
    beta = 0.99995
    p, T = X.shape
    q, r, rhs, dx, dz, dw, xi, fit = W[0], W[1], W[2], W[3], W[4], W[5], W[6], W[7]
    for t in range(T):
        q[t] = 1.0 / (z[t] / x[t] + w[t] / s[t])
        r[t] = z[t] - w[t]
        rhs[t] = q[t] * r[t]
    _gram(X, q, A)
    if not _cholesky(A, L):
        return False
    _solve(X, rhs, L, dy)
    _predict(X, dy, fit)
    for t in range(T):
        dx[t] = q[t] * (fit[t] - r[t])
        dz[t] = -z[t] * (dx[t] / x[t] + 1.0)
        dw[t] = -w[t] * (1.0 - dx[t] / s[t])
    fp = min(beta * min(_step_bound(x, dx, 1.0), _step_bound(s, dx, -1.0)), 1.0)
    fd = min(beta * min(_step_bound(w, dw, 1.0), _step_bound(z, dz, 1.0)), 1.0)
    if min(fp, fd) < 1.0:  # Mehrotra corrector
        mu = 0.0
        g = 0.0
        for t in range(T):
            mu += z[t] * x[t] + w[t] * s[t]
            g += (z[t] + fd * dz[t]) * (x[t] + fp * dx[t])
            g += (w[t] + fd * dw[t]) * (s[t] - fp * dx[t])
        mu = mu * (g / mu) ** 3 / (2.0 * T)
        for t in range(T):
            xi[t] = dx[t] * dz[t] + dx[t] * dw[t] - mu * (1.0 / x[t] - 1.0 / s[t])
            rhs[t] += q[t] * xi[t]
        _solve(X, rhs, L, dy)
        _predict(X, dy, fit)
        for t in range(T):
            step = q[t] * (fit[t] - r[t] - xi[t])
            dz[t] = (mu - z[t] * step) / x[t] - z[t] - dx[t] * dz[t]
            dw[t] = (mu + w[t] * step) / s[t] - w[t] + dx[t] * dw[t]
            dx[t] = step
        fp = min(beta * min(_step_bound(x, dx, 1.0), _step_bound(s, dx, -1.0)), 1.0)
        fd = min(beta * min(_step_bound(w, dw, 1.0), _step_bound(z, dz, 1.0)), 1.0)
    if not _finite(dy, fp, fd):
        return False
    for i in range(p):
        yd[i] += fd * dy[i]
    for t in range(T):
        x[t] += fp * dx[t]
        s[t] -= fp * dx[t]
        w[t] += fd * dw[t]
        z[t] += fd * dz[t]
    return True


@njit()
def _finite(d, fp, fd):  # pragma: no cover - compiled
    for v in d:
        if not math.isfinite(v):
            return False
    return math.isfinite(fp) and math.isfinite(fd)


@njit(parallel=True, fastmath=_FAST)
def _l1_kernel(Y, X, yd0, max_iter, rtol, tiny, res):  # pragma: no cover - compiled
    p, T = X.shape
    V = Y.shape[1]
    block = 64
    half = np.empty(p)
    for i in range(p):
        half[i] = 0.5 * X[i].sum()
    for b in prange((V + block - 1) // block):  # ty: ignore[not-iterable]  # numba prange
        W = np.empty((14, T))
        A = np.empty((p, p))
        L = np.zeros((p, p))
        dy = np.empty(p)
        yd = np.empty(p)
        c, x, s, z, w, fit = W[8], W[9], W[10], W[11], W[12], W[13]
        for v in range(b * block, min(V, (b + 1) * block)):
            for i in range(p):
                yd[i] = yd0[i, v]
            _predict(X, yd, fit)
            total = 0.0
            for t in range(T):
                c[t] = -Y[t, v]
                total += abs(c[t])
                x[t] = 0.5
                s[t] = 0.5
                r = c[t] - fit[t]
                z[t] = max(r, 0.0)
                w[t] = z[t] - r
            tol = rtol * max(total, tiny)
            for _ in range(max_iter):
                gap = 0.0
                for t in range(T):
                    gap += c[t] * x[t] + w[t]
                for i in range(p):
                    gap -= yd[i] * half[i]
                if gap <= tol or not _step(X, c, x, s, z, w, yd, W, A, L, dy):
                    break
            _predict(X, yd, fit)
            for t in range(T):
                res[t, v] = fit[t] - c[t]


def l1_residuals(
    y: np.ndarray, basis: np.ndarray, start: np.ndarray, max_iter: int, rtol: float
) -> np.ndarray:
    """Residuals of the L1 fit of every column of ``y`` (T, V) on ``basis`` (T, p), float64.
    ``start`` (p, V) is the least-squares fit of ``-y``."""
    from .numba_kernels import numba_threads

    res = np.empty_like(y)
    with numba_threads():
        _l1_kernel(
            y, np.ascontiguousarray(basis.T), np.ascontiguousarray(start),
            max_iter, rtol, np.finfo(np.float64).tiny, res,
        )  # fmt: skip
    return res
