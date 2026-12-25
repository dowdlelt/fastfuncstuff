"""Compiled conjugate-gradient solve for a blip-up/down pair on the CPU.

Solves ``(Sᵀ [a + b D + Dᵀ b + Dᵀ cc D] S + lam K + ridge) x = rhs`` for the spline
coefficients of one Gauss-Newton step: ``S`` expands coefficients to voxels, ``D`` is the
central difference along the PE axis, ``a, b, cc`` are per-voxel weights and ``K`` the
bending penalty, a sum of Kronecker products of narrow bands.

The order is what makes it fast. Coefficients are expanded along x first, while the array is
still small; every later pass is then a sum of whole contiguous x rows, which vectorises.
Expanding along x last picks four scattered values for each of a quarter of a million voxels.
"""

from __future__ import annotations

import functools

import numba
import numpy as np
from numba import prange

# No fastmath, not even fused multiply-adds: the copy of a parallel kernel that numba caches is
# optimised once more than the one that runs right after compiling, and fused differently.
njit = functools.partial(numba.njit, cache=True, error_model="numpy")


@njit(inline="always")
def _diff_rows(i, n):
    # penalty._central_diff_batched at index i of n: one-sided at the two ends.
    if i == 0:
        return 0, 1, 1.0
    if i == n - 1:
        return n - 2, n - 1, 1.0
    return i - 1, i + 1, 0.5


@njit(inline="always")
def _rows4(src, first, w, out):
    """``out`` = four consecutive rows of ``src`` weighted by ``w``."""
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    r0, r1, r2, r3 = src[first], src[first + 1], src[first + 2], src[first + 3]
    for x in range(out.size):
        out[x] = w0 * r0[x] + w1 * r1[x] + w2 * r2[x] + w3 * r3[x]


@njit(inline="always")
def _add_row(out, w, row):
    for x in range(out.size):
        out[x] += w * row[x]


@njit(inline="always")
def _add_rows3(out, w, r):
    w0, w1, w2 = w
    r0, r1, r2 = r
    for x in range(out.size):
        out[x] += w0 * r0[x] + w1 * r1[x] + w2 * r2[x]


@njit(inline="always")
def _add_band(out, w, k, at, a, i, y, over_z):
    """``out`` += w x row ``at`` of the banded matrix ``k`` (2h + 1, n) times the rows of
    ``a[i]`` along z at row ``y``, or along y at slice ``y``. Three rows a loop: with more,
    LLVM stops checking that they do not overlap ``out`` and does not vectorise."""
    h = k.shape[0] // 2
    lo, hi = max(at - h, 0), min(at + h + 1, k.shape[1])
    j = lo
    while j < hi:
        d = j - at + h
        if j + 3 <= hi:
            c = (w * k[d, at], w * k[d + 1, at], w * k[d + 2, at])
            if over_z:
                _add_rows3(out, c, (a[i, j, y], a[i, j + 1, y], a[i, j + 2, y]))
            else:
                _add_rows3(out, c, (a[i, y, j], a[i, y, j + 1], a[i, y, j + 2]))
            j += 3
        else:
            _add_row(out, w * k[d, at], a[i, j, y] if over_z else a[i, y, j])
            j += 1


@njit(parallel=True)
def _expand_x(p, sx, wx, tx, bands, terms, xy, zy):
    """``tx`` (kz, ky, nx): ``p`` expanded along x. ``zy`` (nk, kz, ky, kx): the penalty's x
    and y factors applied, summed over the terms that share a z factor."""
    kz, ky, kx = p.shape
    _, by, bx = bands
    tk, tj, ti, tw = terms
    for k0 in prange(kz):
        c = np.int64(k0)
        hx = bx.shape[1] // 2
        padded = np.zeros(kx + 2 * hx, p.dtype)
        for y in range(ky):
            row = p[c, y]
            for x in range(sx.size):
                s = sx[x]
                tx[c, y, x] = (
                    wx[x, 0] * row[s] + wx[x, 1] * row[s + 1]
                    + wx[x, 2] * row[s + 2] + wx[x, 3] * row[s + 3]
                )  # fmt: skip
            for x in range(kx):
                padded[hx + x] = row[x]
            for i in range(bx.shape[0]):
                out = xy[i, c, y]
                out[:] = 0
                for d in range(2 * hx + 1):
                    k, shifted = bx[i, d], padded[d : d + kx]
                    for x in range(kx):
                        out[x] += k[x] * shifted[x]
        for k in range(zy.shape[0]):
            zy[k, c] = 0
        for t in range(tk.size):
            for y in range(ky):
                _add_band(zy[tk[t], c, y], tw[t], by[tj[t]], y, xy, ti[t], c, False)


@njit(parallel=True)
def _image_pass(tx, sz, wz, sy, wy, a, b, cc, pe_x, rows, az):
    """Each slice of voxels: expand along z and y, apply the weights and differences, and
    gather back along y into ``az`` (nz, ky, nx). A slice's scratch stays in the cache."""
    nz, ny, nx = a.shape
    ky = tx.shape[1]
    for z in prange(nz):
        az[z] = 0
        y0, y1 = rows[z, 0], rows[z, 1]  # where any weight is non-zero, and a row around it
        if y0 >= y1:
            continue
        dt = a.dtype
        tz, f, g = np.empty((ky, nx), dt), np.empty((ny, nx), dt), np.empty((ny, nx), dt)
        back, one = np.empty(nx, dt), dt.type(1.0)
        s = sz[z]
        w0, w1, w2, w3 = wz[z, 0], wz[z, 1], wz[z, 2], wz[z, 3]
        for c in range(sy[y0], sy[y1 - 1] + 4):
            r0, r1, r2, r3 = tx[s, c], tx[s + 1, c], tx[s + 2, c], tx[s + 3, c]
            out = tz[c]
            for x in range(nx):
                out[x] = w0 * r0[x] + w1 * r1[x] + w2 * r2[x] + w3 * r3[x]
        for y in range(y0, y1):
            _rows4(tz, sy[y], wy[y], f[y])
            g[y] = 0
        for y in range(y0, y1):
            av, bv, cv, fy, gy = a[z, y], b[z, y], cc[z, y], f[y], g[y]
            if pe_x:
                for x in range(nx):
                    lo, hi, scale = _diff_rows(x, nx)
                    d = dt.type(scale) * (fy[hi] - fy[lo])
                    back[x] = dt.type(scale) * (bv[x] * fy[x] + cv[x] * d)
                    gy[x] += av[x] * fy[x] + bv[x] * d
                for x in range(1, nx - 1):
                    gy[x + 1] += back[x]
                for x in range(1, nx - 1):
                    gy[x - 1] -= back[x]
                for x in (0, nx - 1):
                    lo, hi, _ = _diff_rows(x, nx)
                    gy[hi] += back[x]
                    gy[lo] -= back[x]
                continue
            lo, hi, scale = _diff_rows(y, ny)
            if lo < y0 or hi >= y1:  # the outer rows of the span carry no weight
                continue
            sc, fl, fh, gl, gh = dt.type(scale), f[lo], f[hi], g[lo], g[hi]
            for x in range(nx):
                d = sc * (fh[x] - fl[x])
                back[x] = sc * (bv[x] * fy[x] + cv[x] * d)
                gy[x] += av[x] * fy[x] + bv[x] * d
            _add_row(gh, one, back)
            _add_row(gl, -one, back)
        for y in range(y0, y1):
            for i in range(4):
                _add_row(az[z, sy[y] + i], wy[y, i], g[y])


@njit(parallel=True)
def _gather_zx(az, sz, wz, z_of, sx, wx, bands, zy, p, lam, ridge, out, dots):
    """``out`` = the z and x gather of ``az``, plus the penalty's z factor and the ridge;
    ``dots`` the float64 ``<p, out>`` of each coefficient slice."""
    kz, ky, kx = p.shape
    nx = az.shape[2]
    bz = bands[0]
    for k0 in prange(kz):
        c = np.int64(k0)  # prange counts unsigned, and c - h must not wrap
        row = np.empty(nx, p.dtype)
        dot = 0.0
        for y in range(ky):
            row[:] = 0
            for z in range(z_of[0][c], z_of[1][c]):
                _add_row(row, wz[z, c - sz[z]], az[z, y])
            o, q = out[c, y], p[c, y]
            for x in range(kx):
                o[x] = ridge * q[x]
            for x in range(nx):
                s, v = sx[x], row[x]
                o[s] += wx[x, 0] * v
                o[s + 1] += wx[x, 1] * v
                o[s + 2] += wx[x, 2] * v
                o[s + 3] += wx[x, 3] * v
            for k in range(zy.shape[0]):
                _add_band(o, lam, bz[k], c, zy, k, y, True)
            for x in range(kx):
                dot += float(q[x]) * float(o[x])
        dots[c] = dot


@njit(parallel=True)
def _step(x, r, p, ap, alpha, dots):
    for c in prange(x.shape[0]):
        dot = 0.0
        for y in range(x.shape[1]):
            xr, rr, pr, ar = x[c, y], r[c, y], p[c, y], ap[c, y]
            for i in range(xr.size):
                xr[i] += alpha * pr[i]
                rr[i] -= alpha * ar[i]
                dot += float(rr[i]) * float(rr[i])
        dots[c] = dot


@njit(parallel=True)
def _direction(p, r, beta):
    for c in prange(p.shape[0]):
        for y in range(p.shape[1]):
            pr, rr = p[c, y], r[c, y]
            for i in range(pr.size):
                pr[i] = rr[i] + beta * pr[i]


@njit
def _ordered_sum(v):
    s = 0.0
    for i in range(v.size):
        s += v[i]
    return s


@njit
def _apply(v, taps, z_of, weights, pe_x, rows, bands, terms, lam, ridge, work, out, dots):
    """``out`` = the operator on ``v``; returns ``<v, out>``."""
    (sz, wz), (sy, wy), (sx, wx) = taps
    a, b, cc = weights
    tx, az, xy, zy = work
    _expand_x(v, sx, wx, tx, bands, terms, xy, zy)
    _image_pass(tx, sz, wz, sy, wy, a, b, cc, pe_x, rows, az)
    _gather_zx(az, sz, wz, z_of, sx, wx, bands, zy, v, lam, ridge, out, dots)
    return _ordered_sum(dots)


@njit
def _work(shape, weights, bands):
    kz, ky, kx = shape
    a = weights[0]
    nz, nx, dt = a.shape[0], a.shape[2], a.dtype
    return (
        np.empty((kz, ky, nx), dt),
        np.empty((nz, ky, nx), dt),
        np.empty((bands[2].shape[0], kz, ky, kx), dt),
        np.empty((bands[0].shape[0], kz, ky, kx), dt),
    )


@njit
def _solve(rhs, max_iter, tol, taps, z_of, weights, pe_x, rows, bands, terms, lam, ridge):
    x, r, p, ap = np.zeros_like(rhs), rhs.copy(), rhs.copy(), np.empty_like(rhs)
    work, dots = _work(rhs.shape, weights, bands), np.empty(rhs.shape[0])
    rs0 = 0.0
    for v in rhs.flat:
        rs0 += float(v) * float(v)
    rs = rs0
    if rs0 <= 0.0:
        return x, 0
    for it in range(max_iter):
        p_ap = _apply(p, taps, z_of, weights, pe_x, rows, bands, terms, lam, ridge, work, ap, dots)
        _step(x, r, p, ap, rhs.dtype.type(rs / max(p_ap, 1e-30)), dots)
        new = _ordered_sum(dots)
        if new <= tol * tol * rs0:
            return x, it + 1
        _direction(p, r, rhs.dtype.type(new / rs))
        rs = new
    return x, max_iter


@njit(parallel=True)
def weighted_rows(a, b, cc, pe_x):
    """``(nz, 2)`` first and past-last y row each slice's weights reach, one more on each side
    where the difference runs along y."""
    nz, ny, nx = a.shape
    out = np.zeros((nz, 2), np.int64)
    for z in prange(nz):
        lo, hi = ny, 0
        for y in range(ny):
            for x in range(nx):
                if a[z, y, x] != 0 or b[z, y, x] != 0 or cc[z, y, x] != 0:
                    lo, hi = min(lo, y), y + 1
                    break
        if lo < hi and not pe_x:
            lo, hi = max(lo - 1, 0), min(hi + 1, ny)
        out[z, 0], out[z, 1] = lo, hi
    return out


class PairOperator:
    """The operator of the module's first line, on numpy arrays of one dtype.

    ``taps`` are ``(start, weights)`` for z, y and x; ``z_of`` the slices each z knot reaches;
    ``weights`` ``(a, b, cc)`` (nz, ny, nx); ``penalty`` ``(kz, ky, kx, w)``, stacks of dense
    1-D factors and the weight of each combination, or None."""

    def __init__(self, taps, z_of, pe_x: bool, penalty):
        self.taps, self.z_of, self.pe_x = taps, z_of, bool(pe_x)
        dt = taps[0][1].dtype
        if penalty is None:
            self.bands = tuple(np.zeros((0, 1, 1), dt) for _ in range(3))
            self.terms = (*(np.zeros(0, np.int64) for _ in range(3)), np.zeros(0, dt))
            return
        *factors, w = penalty
        self.bands = tuple(_bands(f).astype(dt) for f in factors)
        at = np.nonzero(w)
        self.terms = (*(np.ascontiguousarray(i, np.int64) for i in at), w[at].astype(dt))

    def load(self, weights) -> None:
        from .numba_kernels import numba_threads

        self.weights = tuple(np.ascontiguousarray(w) for w in weights)
        with numba_threads():
            self.rows = weighted_rows(*self.weights, self.pe_x)

    def _args(self, lam):
        dt = self.weights[0].dtype.type
        return (
            self.taps, self.z_of, self.weights, self.pe_x, self.rows, self.bands, self.terms,
            dt(lam), dt(1e-8),
        )  # fmt: skip

    def solve(self, rhs, max_iter: int, tol: float, lam: float):
        """``(x, iterations)`` of conjugate gradients from 0."""
        from .numba_kernels import numba_threads

        with numba_threads():
            return _solve(rhs, int(max_iter), float(tol), *self._args(lam))

    def apply(self, v, lam: float):
        from .numba_kernels import numba_threads

        out = np.empty_like(v)
        with numba_threads():
            work = _work(v.shape, self.weights, self.bands)
            _apply(v, *self._args(lam), work, out, np.empty(v.shape[0]))
        return out


def _bands(factors: np.ndarray) -> np.ndarray:
    """(n, 2h + 1, k) diagonals of a stack of (k, k) matrices, h the widest of them."""
    from .numba_kernels import band_diagonals

    h = max(int(np.abs(np.diff(np.argwhere(m != 0), axis=1)).max(initial=0)) for m in factors)
    return np.stack([band_diagonals(m, h) for m in factors])
