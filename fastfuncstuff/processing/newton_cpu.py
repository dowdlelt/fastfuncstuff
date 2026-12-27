"""Compiled CPU loops for qwarp's steps on its reported cost: the twins of
:mod:`newton_triton`. Sums are cut into fixed pieces, never by thread count, so a fit does
not depend on how many threads ran it."""

from __future__ import annotations

import numpy as np
import torch
from numba import njit, prange
from torch import Tensor

from .numba_kernels import _with_threads

_FAST = {"reassoc", "contract"}
_BLOCK = 128
_PIECE = 1 << 15  # voxels per task where there are fewer patches than threads could use


@njit(inline="always")
def _clip(v, mode, lo, hi, below, above):
    """``cost.apply_incor_clip`` for one value, and whether it was replaced or clamped."""
    if mode == 0:
        return v, False
    if mode == 1:
        return min(max(v, lo), hi), v < lo or v > hi
    if v <= lo:
        return below, True
    if v >= hi:
        return above, True
    return v, False


@njit(parallel=True, cache=True, fastmath=_FAST)
def _moments_kernel(x, y, w, xm, xc, ym, yc, piece, out):
    B, V = x.shape
    n = out.shape[1]
    for task in prange(B * n):  # ty: ignore[not-iterable]
        b, s = task // n, task % n
        t0 = t1 = t2 = t3 = t4 = t5 = 0.0
        for v in range(s * piece, min(V, (s + 1) * piece)):
            wv = np.float64(w[b, v])
            if wv <= 0.0:
                continue
            xv, cx = _clip(x[b, v], xm, xc[0], xc[1], xc[2], xc[3])
            yv, cy = _clip(y[b, v], ym, yc[0], yc[1], yc[2], yc[3])
            hit = (1 if cx and xm == 2 else 0) + (1 if cy and ym == 2 else 0)
            if hit:
                wv /= 1.0 + hit
            wx, wy = wv * xv, wv * yv
            t0 += wv
            t1 += wx
            t2 += wy
            t3 += wx * xv
            t4 += wy * yv
            t5 += wx * yv
        out[b, s, 0], out[b, s, 1], out[b, s, 2] = t0, t1, t2
        out[b, s, 3], out[b, s, 4], out[b, s, 5] = t3, t4, t5


@njit(parallel=True, cache=True, fastmath=_FAST)
def _slope_kernel(src, x, y, z, out):
    nz, ny, nx = src.shape
    n = x.size
    for blk in prange((n + 4095) // 4096):  # ty: ignore[not-iterable]
        for p in range(blk * 4096, min(n, (blk + 1) * 4096)):
            fx, fy, fz = np.floor(x[p]), np.floor(y[p]), np.floor(z[p])
            u, v, w = x[p] - fx, y[p] - fy, z[p] - fz
            i0, i1 = min(max(int(fx), 0), nx - 1), min(max(int(fx) + 1, 0), nx - 1)
            j0, j1 = min(max(int(fy), 0), ny - 1), min(max(int(fy) + 1, 0), ny - 1)
            k0, k1 = min(max(int(fz), 0), nz - 1), min(max(int(fz) + 1, 0), nz - 1)
            a00, b00, a10, b10 = src[k0, j0, i0], src[k0, j0, i1], src[k0, j1, i0], src[k0, j1, i1]
            a01, b01, a11, b11 = src[k1, j0, i0], src[k1, j0, i1], src[k1, j1, i0], src[k1, j1, i1]
            q, s, t = np.float32(1) - u, np.float32(1) - v, np.float32(1) - w
            out[0, p] = t * (s * (b00 - a00) + v * (b10 - a10)) + w * (
                s * (b01 - a01) + v * (b11 - a11)
            )
            out[1, p] = t * (q * (a10 - a00) + u * (b10 - b00)) + w * (
                q * (a11 - a01) + u * (b11 - b01)
            )
            out[2, p] = s * (q * (a01 - a00) + u * (b01 - b00)) + v * (
                q * (a11 - a10) + u * (b11 - b10)
            )


def linear_slope_cpu(vol: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    """:func:`interp.linear_slope` in one compiled loop."""
    out = np.empty((3, x.numel()), dtype=np.float32)
    at = [t.contiguous().reshape(-1).numpy() for t in (x, y, z)]
    _with_threads(_slope_kernel, vol.contiguous().numpy(), *at, out)
    return torch.from_numpy(out).reshape(3, *x.shape)


def _clip_args(clip: tuple[float, ...] | None) -> tuple[int, np.ndarray]:
    c = tuple(clip or ())
    return {0: 0, 2: 1, 4: 2}[len(c)], np.array((c + (0.0,) * 4)[:4], dtype=np.float32)


def moments_cpu(x: Tensor, y: Tensor, w: Tensor, x_clip, y_clip) -> Tensor:
    """(B, 6) float64 weighted sums ``w, wx, wy, wxx, wyy, wxy`` of clipped (B, V) patches."""
    b, v = x.shape
    out = np.empty((b, -(-v // _PIECE), 6))
    xm, xc = _clip_args(x_clip)
    ym, yc = _clip_args(y_clip)
    arrays = [t.detach().contiguous().numpy() for t in (x, y, w)]
    _with_threads(_moments_kernel, *arrays, xm, xc, ym, yc, _PIECE, out)
    return torch.from_numpy(out.sum(1))


@njit(parallel=True, cache=True, fastmath=_FAST)
def _newton_kernel(x, y, w, g, hw, bt, stats, xm, xc, ym, yc, piece, hpart, gpart):
    """As ``numba_kernels._gn_normal_eqs_kernel``, with the row weights and residuals of
    ``BatchedIncrementalCorrelation.evaluate_parts`` worked out in place."""
    nd, nb = g.shape[0], bt.shape[1]
    ncol = nd * nb
    B, V = x.shape
    n = hpart.shape[1]
    for task in prange(B * n):  # ty: ignore[not-iterable]
        b, s = task // n, task % n
        a, c, xbar, ybar, curv = stats[0, b], stats[1, b], stats[2, b], stats[3, b], stats[4, b]
        root = np.sqrt(curv)
        cb = np.empty((ncol, _BLOCK), np.float32)
        rb = np.empty(_BLOCK, np.float32)
        h, gr = hpart[b, s], gpart[b, s]
        v, vend = s * piece, min(V, (s + 1) * piece)
        while v < vend:
            k = 0
            while k < _BLOCK and v < vend:
                wv = w[b, v]
                if wv > 0:
                    yv, cy = _clip(y[b, v], ym, yc[0], yc[1], yc[2], yc[3])
                    if not cy:  # a replaced value does not follow the image
                        xv, cx = _clip(x[b, v], xm, xc[0], xc[1], xc[2], xc[3])
                        if cx and xm == 2:
                            wv = wv * np.float32(0.5)
                        rw = np.sqrt(wv)
                        inv = rw * root
                        for d in range(nd):
                            gd = g[d, b, v] * hw[d] * inv
                            for m in range(nb):
                                cb[d * nb + m, k] = gd * bt[v, m]
                        rb[k] = rw * (a * (xv - xbar) - c * (yv - ybar)) / root
                        k += 1
                v += 1
            for p in range(ncol):
                acc = np.float32(0.0)
                for t in range(k):
                    acc += cb[p, t] * rb[t]
                gr[p] += acc
                for q in range(p, ncol):
                    acc = np.float32(0.0)
                    for t in range(k):
                        acc += cb[p, t] * cb[q, t]
                    h[p, q] += acc


def _symmetric(h: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(h.shape[-1], 1)
    h[:, iu[1], iu[0]] = h[:, iu[0], iu[1]]
    return h


def newton_eqs_cpu(
    x: Tensor,
    y: Tensor,
    w: Tensor,
    stats: Tensor,
    x_clip,
    y_clip,
    g: Tensor,
    hw: Tensor,
    bt: Tensor,
) -> tuple[Tensor, Tensor]:
    """``(hmat, grad)`` of the correlation for (B, V) patches: ``stats`` (5, B) holds a, b,
    xbar, ybar, curv; ``g`` (D, B, V) the source gradient, ``bt`` (V, nb) the basis."""
    b, v = x.shape
    ncol = g.shape[0] * bt.shape[1]
    piece = v if b >= 64 else min(v, 1 << 14)
    n = -(-v // piece)
    hpart, gpart = np.zeros((b, n, ncol, ncol)), np.zeros((b, n, ncol))
    xm, xc = _clip_args(x_clip)
    ym, yc = _clip_args(y_clip)
    arrays = [t.detach().contiguous().numpy() for t in (x, y, w, g)]
    _with_threads(
        _newton_kernel, *arrays, hw.reshape(-1).contiguous().numpy(), bt.contiguous().numpy(),
        stats.contiguous().numpy(), xm, xc, ym, yc, piece, hpart, gpart,
    )  # fmt: skip
    h = _symmetric(hpart.sum(1)).astype(np.float32)
    return torch.from_numpy(h), torch.from_numpy(gpart.sum(1).astype(np.float32))


@njit(inline="always")
def _strain(v, b, k, j, i, k1, j1, i1):
    """Derivatives of one displacement along x, y, z in one hexahedron."""
    h = np.float32(0.5)
    c0, c7 = v[b, k, j, i], v[b, k1, j1, i1]
    return (
        h * ((v[b, k, j, i1] - c0) + (c7 - v[b, k1, j1, i])),
        h * ((v[b, k, j1, i] - c0) + (c7 - v[b, k1, j, i1])),
        h * ((v[b, k1, j, i] - c0) + (c7 - v[b, k, j1, i1])),
    )


@njit(inline="always")
def _det_and_size(xd, yd, zd, b, k, j, i, k1, j1, i1):
    one, two = np.float32(1.0), np.float32(2.0)
    fxx, fyx, fzx = _strain(xd, b, k, j, i, k1, j1, i1)
    fxy, fyy, fzy = _strain(yd, b, k, j, i, k1, j1, i1)
    fxz, fyz, fzz = _strain(zd, b, k, j, i, k1, j1, i1)
    fxx, fyy, fzz = fxx + one, fyy + one, fzz + one
    det = (
        fxx * (fyy * fzz - fyz * fzy)
        - fxy * (fyx * fzz - fyz * fzx)
        + fxz * (fyx * fzy - fyy * fzx)
    )
    r1, r2, r3 = fyz - fzy, fxz - fzx, fxy - fyx
    size = (
        fxx * fxx + fxy * fxy + fxz * fxz + fyx * fyx + fyy * fyy + fyz * fyz
        + fzx * fzx + fzy * fzy + fzz * fzz + two * (r1 * r1 + r2 * r2 + r3 * r3)
    )  # fmt: skip
    return det, size


@njit(cache=True, fastmath=_FAST)
def _live_cells(xd, yd, zd, b, k, j, cut, det, size, live):
    """The cells of one row past the deadband, into ``live``; returns how many. The
    energies need a root of the determinant, but whether they pass the cut does not:
    ``size / det^(2/3) - 3 > cut`` is ``size^3 > (3 + cut)^3 det^2``."""
    nz, ny, nx = xd.shape[1:]
    k1, j1 = min(k + 1, nz - 1), min(j + 1, ny - 1)
    for i in range(nx - 1):
        det[i], size[i] = _det_and_size(xd, yd, zd, b, k, j, i, k1, j1, i + 1)
    det[nx - 1], size[nx - 1] = _det_and_size(xd, yd, zd, b, k, j, nx - 1, k1, j1, nx - 1)
    lo, hi, one = np.float32(0.1), np.float32(10.0), np.float32(1.0)
    bulk, shear = np.float32(3.0 * cut), np.float32((3.0 + cut) ** 3)
    n = 0
    for i in range(nx):
        d = min(max(det[i], lo), hi)
        e = d - one / d
        t = size[i]
        if e * e > bulk or t * t * t > shear * d * d:
            live[n] = i
            n += 1
    return n


@njit(inline="always")
def _energies(det, size):
    d = min(max(np.float64(det), 0.1), 10.0)
    e = d - 1.0 / d
    return e * e / 3.0, max(size * d ** (-2.0 / 3.0) - 3.0, 0.0)


@njit(parallel=True, cache=True)
def _penalty_sums_kernel(xd, yd, zd, cut, out):
    B, nz, ny, nx = xd.shape
    for task in prange(B * nz):  # ty: ignore[not-iterable]
        b, k = task // nz, task % nz
        det, size = np.empty(nx, np.float32), np.empty(nx, np.float32)
        live = np.empty(nx, np.int64)
        acc = 0.0
        for j in range(ny):
            for c in range(_live_cells(xd, yd, zd, b, k, j, cut, det, size, live)):
                je, se = _energies(det[live[c]], size[live[c]])
                acc += max(je - cut, 0.0) ** 4 + max(se - cut, 0.0) ** 4
        out[b, k] = acc


def penalty_sums_cpu(xd: Tensor, yd: Tensor, zd: Tensor, cut: float) -> Tensor:
    """``hexahedron_penalty_energy(...).sum((1, 2, 3))`` of (B, nz, ny, nx) fields, float64."""
    out = np.empty(xd.shape[:2])
    arrays = [t.detach().contiguous().numpy() for t in (xd, yd, zd)]
    _with_threads(_penalty_sums_kernel, *arrays, float(cut), out)
    return torch.from_numpy(out.sum(1))


@njit(parallel=True, cache=True, fastmath=_FAST)
def _penalty_newton_kernel(xd, yd, zd, cut, db, hw, dims, n_task, hpart, gpart, spart):
    B, nz, ny, nx = xd.shape
    nb, nd = db.shape[2], dims.shape[0]
    ncol = nd * nb
    per = -(-nz // n_task)
    for task in prange(B * n_task):  # ty: ignore[not-iterable]
        b, s = task // n_task, task % n_task
        det, size = np.empty(nx, np.float32), np.empty(nx, np.float32)
        live = np.empty(nx, np.int64)
        f, cof, own = np.empty((3, 3)), np.empty((3, 3)), np.empty((3, 3))
        gj, gs = np.empty(ncol), np.empty(ncol)
        h, gr = hpart[b, s], gpart[b, s]
        for k in range(s * per, min(nz, (s + 1) * per)):
            for j in range(ny):
                for at in range(_live_cells(xd, yd, zd, b, k, j, cut, det, size, live)):
                    i = live[at]
                    je, se = _energies(det[i], size[i])
                    oj, os = max(je - cut, 0.0), max(se - cut, 0.0)
                    spart[b, s] += oj**4 + os**4
                    k1, j1, i1 = min(k + 1, nz - 1), min(j + 1, ny - 1), min(i + 1, nx - 1)
                    f[0, 0], f[1, 0], f[2, 0] = _strain(xd, b, k, j, i, k1, j1, i1)
                    f[0, 1], f[1, 1], f[2, 1] = _strain(yd, b, k, j, i, k1, j1, i1)
                    f[0, 2], f[1, 2], f[2, 2] = _strain(zd, b, k, j, i, k1, j1, i1)
                    for q in range(3):
                        f[q, q] += 1.0
                    # penalty._strain_energy_grads
                    d = min(max(np.float64(det[i]), 0.1), 10.0)
                    free = 1.0 if d == det[i] else 0.0
                    inv, scale = 1.0 / d, d ** (-2.0 / 3.0)
                    sj = free * (2.0 / 3.0) * (d - inv) * (1.0 + inv * inv)
                    sc = -free * (2.0 / 3.0) * size[i] * scale * inv
                    for p in range(3):
                        p1, p2 = (p + 1) % 3, (p + 2) % 3
                        for q in range(3):
                            q1, q2 = (q + 1) % 3, (q + 2) % 3
                            cof[p, q] = f[p1, q1] * f[p2, q2] - f[p1, q2] * f[p2, q1]
                            own[p, q] = scale * (2.0 * f[p, q] + 4.0 * (f[p, q] - f[q, p]))
                    v = (k * ny + j) * nx + i
                    for e in range(nd):
                        q = dims[e]
                        for m in range(nb):
                            c = (
                                db[v, 0, m] * cof[0, q]
                                + db[v, 1, m] * cof[1, q]
                                + db[v, 2, m] * cof[2, q]
                            )
                            o = (
                                db[v, 0, m] * own[0, q]
                                + db[v, 1, m] * own[1, q]
                                + db[v, 2, m] * own[2, q]
                            )
                            gj[e * nb + m] = hw[e] * sj * c
                            gs[e * nb + m] = hw[e] * (o + sc * c)
                    oj3, os3 = 4.0 * oj**3, 4.0 * os**3
                    oj2, os2 = 12.0 * oj**2, 12.0 * os**2
                    for p in range(ncol):
                        gr[p] += oj3 * gj[p] + os3 * gs[p]
                        for q in range(p, ncol):
                            h[p, q] += oj2 * gj[p] * gj[q] + os2 * gs[p] * gs[q]


def penalty_newton_cpu(
    xd: Tensor, yd: Tensor, zd: Tensor, cut: float, pen_fac: float, external_sums: Tensor,
    dbasis: Tensor, half_widths: Tensor, dims: list[int],
) -> tuple[Tensor, Tensor]:  # fmt: skip
    """``(slope (B, n), curvature (B, n, n))``: see :func:`penalty.penalty_newton`."""
    b, nz = xd.shape[:2]
    ncol = len(dims) * dbasis.shape[1]
    n = 1 if b >= 64 else nz
    hpart, gpart, spart = np.zeros((b, n, ncol, ncol)), np.zeros((b, n, ncol)), np.zeros((b, n))
    arrays = [t.detach().contiguous().numpy() for t in (xd, yd, zd)]
    _with_threads(
        _penalty_newton_kernel, *arrays, float(cut), dbasis.permute(2, 0, 1).contiguous().numpy(),
        half_widths.double().contiguous().numpy(), np.array(dims, dtype=np.int64), n,
        hpart, gpart, spart,
    )  # fmt: skip
    total = np.maximum(external_sums.double().numpy() + spart.sum(1), 1e-30)
    coef = 0.25 * pen_fac * total**-0.75
    ds = gpart.sum(1)
    h = _symmetric(hpart.sum(1)) - ds[:, :, None] * ds[:, None, :] * (0.75 / total)[:, None, None]
    slope = (ds * coef[:, None]).astype(np.float32)
    return torch.from_numpy(slope), torch.from_numpy((h * coef[:, None, None]).astype(np.float32))
