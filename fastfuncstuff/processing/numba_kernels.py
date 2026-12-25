"""Fused Numba kernels for the CPU: displacement-field work and separable filtering.

Imported lazily (Numba's import and first compile are not free), and only on the CPU
path: CUDA keeps the batched torch implementations, which are launch-bound in a way
this does not help.
"""

from __future__ import annotations

import contextlib
import functools
import math
import platform

import llvmlite.binding
import numba
import numpy as np
import torch
from numba import prange
from torch import Tensor

from .prefiltered_interp import PREFILTERED, prefilter_bands, tap_polynomials

# Python's division rules put a zero check, hence a branch that can raise, inside every
# loop that divides, and LLVM will not vectorise those. NumPy's rules give inf/nan instead.
njit = functools.partial(numba.njit, error_model="numpy")

# torch's arm64 build compiles ATen with multiply-add contraction, so the float32
# arithmetic inside one fused ATen kernel (grid_sampler and its backward) rounds
# through FMA; the x86 wheels do not. LLVM only fuses when told to, so a kernel that
# replays grid_sampler to the bit has to match that per platform (measured: 7772 of
# 20000 trilinear samples one ULP off on an M-series without it, 0 with it). Kernels
# that replay a chain of separate torch elementwise ops (the Jacobian) must NOT
# contract: each of those ops rounds on its own.
_ATEN_CONTRACTS = platform.machine().lower() in {"arm64", "aarch64"}
njit_aten = functools.partial(njit, fastmath={"contract"} if _ATEN_CONTRACTS else False)

_F1 = np.float32(1.0)
_F2 = np.float32(2.0)
_F0 = np.float32(0.0)
_F05 = np.float32(0.5)


@contextlib.contextmanager
def numba_threads(n: int | None = None):
    """Run numba parallel kernels on ``n`` threads (default: torch's count), then put
    both thread counts back.

    Without TBB, numba's threading layer is OpenMP -- the same libgomp torch uses --
    and numba's thread count is OpenMP's for the calling thread. Restoring numba's
    default afterwards (its pool: every CPU the process can see) therefore lifted every
    later torch op to the whole machine: on a 239-CPU pod a ``-device cpu,4`` blipflip
    ran ~475 threads at ~5000% CPU and took 4620 s instead of ~90 (2026-11-30). Hence
    torch's count is re-asserted on the way out.
    """
    t = torch.get_num_threads()
    prev = numba.get_num_threads()
    numba.set_num_threads(max(1, min(int(n or t), prev)))
    try:
        yield
    finally:
        numba.set_num_threads(prev)
        torch.set_num_threads(t)


@njit(inline="always")
def _border_index(coord, size):
    # grid_sampler_compute_source_index for align_corners=True, padding 'border':
    # normalise exactly as the torch caller does, unnormalise as ATen does, then clip.
    if size > 1:
        g = (coord * _F2) / np.float32(size - 1) - _F1
    else:
        g = coord * _F0
    ix = ((g + _F1) / _F2) * np.float32(size - 1)
    return min(np.float32(size - 1), max(ix, _F0))


@njit(inline="always")
def _trilinear3(f, x, y, z):
    """ATen's scalar 3-D trilinear (border, align_corners) on an interleaved
    (nz, ny, nx, 3) field: one cache line per corner instead of three."""
    nz, ny, nx = f.shape[0], f.shape[1], f.shape[2]
    ix = _border_index(x, nx)
    iy = _border_index(y, ny)
    iz = _border_index(z, nz)
    x0 = np.floor(ix)
    y0 = np.floor(iy)
    z0 = np.floor(iz)
    x1 = x0 + _F1
    y1 = y0 + _F1
    z1 = z0 + _F1
    tnw = (x1 - ix) * (y1 - iy) * (z1 - iz)
    tne = (ix - x0) * (y1 - iy) * (z1 - iz)
    tsw = (x1 - ix) * (iy - y0) * (z1 - iz)
    tse = (ix - x0) * (iy - y0) * (z1 - iz)
    bnw = (x1 - ix) * (y1 - iy) * (iz - z0)
    bne = (ix - x0) * (y1 - iy) * (iz - z0)
    bsw = (x1 - ix) * (iy - y0) * (iz - z0)
    bse = (ix - x0) * (iy - y0) * (iz - z0)
    i0, j0, k0 = int(x0), int(y0), int(z0)
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
    ok_i1, ok_j1, ok_k1 = i1 < nx, j1 < ny, k1 < nz
    a = _F0
    b = _F0
    c = _F0
    # Accumulated in ATen's corner order so the float32 sums round identically.
    a += f[k0, j0, i0, 0] * tnw
    b += f[k0, j0, i0, 1] * tnw
    c += f[k0, j0, i0, 2] * tnw
    if ok_i1:
        a += f[k0, j0, i1, 0] * tne
        b += f[k0, j0, i1, 1] * tne
        c += f[k0, j0, i1, 2] * tne
    if ok_j1:
        a += f[k0, j1, i0, 0] * tsw
        b += f[k0, j1, i0, 1] * tsw
        c += f[k0, j1, i0, 2] * tsw
    if ok_i1 and ok_j1:
        a += f[k0, j1, i1, 0] * tse
        b += f[k0, j1, i1, 1] * tse
        c += f[k0, j1, i1, 2] * tse
    if ok_k1:
        a += f[k1, j0, i0, 0] * bnw
        b += f[k1, j0, i0, 1] * bnw
        c += f[k1, j0, i0, 2] * bnw
    if ok_k1 and ok_i1:
        a += f[k1, j0, i1, 0] * bne
        b += f[k1, j0, i1, 1] * bne
        c += f[k1, j0, i1, 2] * bne
    if ok_k1 and ok_j1:
        a += f[k1, j1, i0, 0] * bsw
        b += f[k1, j1, i0, 1] * bsw
        c += f[k1, j1, i0, 2] * bsw
    if ok_k1 and ok_i1 and ok_j1:
        a += f[k1, j1, i1, 0] * bse
        b += f[k1, j1, i1, 1] * bse
        c += f[k1, j1, i1, 2] * bse
    return a, b, c


@njit_aten(parallel=True, cache=True)
def _invert_field_kernel(f, n_iter, ex, ey, ez, step_per_slice):
    nz, ny, nx = f.shape[0], f.shape[1], f.shape[2]
    for k in prange(nz):  # ty: ignore[not-iterable]
        worst = _F0
        kf = np.float32(k)
        for j in range(ny):
            jf = np.float32(j)
            for i in range(nx):
                fi = np.float32(i)
                e0 = -f[k, j, i, 0]
                e1 = -f[k, j, i, 1]
                e2 = -f[k, j, i, 2]
                for sweep in range(n_iter):
                    d0, d1, d2 = _trilinear3(f, fi + e0, jf + e1, kf + e2)
                    if sweep == n_iter - 1:
                        worst = max(worst, abs(-d0 - e0), abs(-d1 - e1), abs(-d2 - e2))
                    e0 = -d0
                    e1 = -d1
                    e2 = -d2
                ex[k, j, i] = e0
                ey[k, j, i] = e1
                ez[k, j, i] = e2
        step_per_slice[k] = worst


def invert_displacement_field_cpu(
    xd: Tensor, yd: Tensor, zd: Tensor, n_iter: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``e(x) = -d(x + e(x))`` by fixed-point iteration, every sweep fused per voxel.

    Each voxel's iterate depends only on its own previous value (the field it samples,
    ``d``, never changes), so the sweeps need no whole-volume barrier between them: one
    pass runs all ``n_iter`` per voxel while its neighbourhood is in cache. Same float32
    arithmetic as the torch sweep through ``grid_sample``.
    """
    if xd.dtype != torch.float32:
        raise TypeError("invert_displacement_field_cpu is float32-only")
    field = torch.stack([t.detach() for t in (xd, yd, zd)], dim=-1).numpy()
    out = [np.empty(field.shape[:3], dtype=np.float32) for _ in range(3)]
    steps = np.zeros(field.shape[0], dtype=np.float32)
    with numba_threads():
        _invert_field_kernel(field, int(n_iter), *out, steps)
    ex, ey, ez = (torch.from_numpy(a) for a in out)
    return ex, ey, ez, torch.tensor(float(steps.max()) if steps.size else 0.0)


_HALF = np.float32(0.5)


@njit(inline="always")
def _cdiff(v, k, j, i, axis, min_n):
    # Central difference, one-sided on the faces, in float32 order. Zero on an axis
    # shorter than ``min_n``: 3 for formwarp._grad3, 2 for penalty._central_diff_batched
    # (which takes a one-sided difference on a 2-voxel axis where _grad3 gives zero).
    n = v.shape[axis]
    if axis == 0:
        if n < min_n:
            return _F0
        if k == 0:
            return v[1, j, i] - v[0, j, i]
        if k == n - 1:
            return v[n - 1, j, i] - v[n - 2, j, i]
        return _HALF * (v[k + 1, j, i] - v[k - 1, j, i])
    if axis == 1:
        if n < min_n:
            return _F0
        if j == 0:
            return v[k, 1, i] - v[k, 0, i]
        if j == n - 1:
            return v[k, n - 1, i] - v[k, n - 2, i]
        return _HALF * (v[k, j + 1, i] - v[k, j - 1, i])
    if n < min_n:
        return _F0
    if i == 0:
        return v[k, j, 1] - v[k, j, 0]
    if i == n - 1:
        return v[k, j, n - 1] - v[k, j, n - 2]
    return _HALF * (v[k, j, i + 1] - v[k, j, i - 1])


@njit(parallel=True, cache=True)
def _jacobian_kernel(xd, yd, zd, cut, want_owing, det_out, owing_out):
    nz, ny, nx = xd.shape
    min_n = 2 if want_owing else 3
    for k in prange(nz):  # ty: ignore[not-iterable]
        for j in range(ny):
            for i in range(nx):
                a11 = _F1 + _cdiff(xd, k, j, i, 2, min_n)
                a12 = _cdiff(xd, k, j, i, 1, min_n)
                a13 = _cdiff(xd, k, j, i, 0, min_n)
                a21 = _cdiff(yd, k, j, i, 2, min_n)
                a22 = _F1 + _cdiff(yd, k, j, i, 1, min_n)
                a23 = _cdiff(yd, k, j, i, 0, min_n)
                a31 = _cdiff(zd, k, j, i, 2, min_n)
                a32 = _cdiff(zd, k, j, i, 1, min_n)
                a33 = _F1 + _cdiff(zd, k, j, i, 0, min_n)
                det = (
                    a11 * (a22 * a33 - a23 * a32)
                    - a12 * (a21 * a33 - a23 * a31)
                    + a13 * (a21 * a32 - a22 * a31)
                )
                det_out[k, j, i] = det
                if want_owing:
                    dm = det - _F1
                    je = dm * dm
                    s1 = _HALF * (a12 + a21)
                    s2 = _HALF * (a13 + a31)
                    s3 = _HALF * (a23 + a32)
                    s4 = _HALF * (a12 - a21)
                    s5 = _HALF * (a13 - a31)
                    s6 = _HALF * (a23 - a32)
                    d1 = a11 - _F1
                    d2 = a22 - _F1
                    d3 = a33 - _F1
                    se = (
                        s1 * s1 + s2 * s2 + s3 * s3 + s4 * s4 + s5 * s5 + s6 * s6
                        + _HALF * (d1 * d1 + d2 * d2 + d3 * d3)
                    )  # fmt: skip
                    ej = max(je - cut, _F0)
                    es = max(se - cut, _F0)
                    owing_out[k, j, i] = (ej * ej * ej * ej + es * es * es * es) > _F0


def jacobian_cpu(xd: Tensor, yd: Tensor, zd: Tensor, cut: float | None = None):
    """det(I + grad d) per voxel in one fused pass; with ``cut``, the voxels whose
    :func:`penalty.penalty_energy` is positive (the fold penalty's offenders) instead,
    and the determinant then follows the penalty's stencil (see ``_cdiff``).

    The torch version allocates nine derivative volumes and a few dozen temporaries for
    what is a 27-point stencil per voxel: 0.33 s against tens of ms here at 193x229x193.
    """
    arrays = [t.detach().contiguous().numpy() for t in (xd, yd, zd)]
    if arrays[0].dtype != np.float32:
        raise TypeError("jacobian_cpu is float32-only")
    det = np.empty_like(arrays[0])
    owing = np.empty(arrays[0].shape if cut is not None else (1, 1, 1), dtype=np.bool_)
    with numba_threads():
        _jacobian_kernel(
            *arrays, np.float32(0.0 if cut is None else cut), cut is not None, det, owing
        )
    return torch.from_numpy(det), (torch.from_numpy(owing) if cut is not None else None)


# correlate1d edge rules: replicate, zero, and reflect without repeating the edge sample
# (both ends, as 3dmerge's edges). The reflection needs a radius below the axis.
EDGE_REPLICATE, EDGE_ZERO, EDGE_REFLECT = 0, 1, 2


@njit(inline="always")
def _tap_index(p, n, edge):
    # Where tap position p reads from, or -1 for a tap that falls off a zero-padded edge.
    if p < 0:
        if edge == 1:
            return -1
        return 0 if edge == 0 else -p
    if p >= n:
        if edge == 1:
            return -1
        if edge == 0:
            return n - 1
        return 2 * n - 2 - p
    return p


@njit(parallel=True, cache=True)
def _correlate_axis0(src, w, edge, out):
    nz, ny, nx = src.shape
    r = w.shape[0] // 2
    for j in prange(ny):  # ty: ignore[not-iterable]
        acc = np.empty(nx, np.float64)
        for k in range(nz):
            acc[:] = 0.0
            for t in range(w.shape[0]):
                kk = _tap_index(k + t - r, nz, edge)
                if kk >= 0:
                    wt = w[t]
                    for i in range(nx):
                        acc[i] += wt * src[kk, j, i]
            for i in range(nx):
                out[k, j, i] = acc[i]


@njit(parallel=True, cache=True)
def _correlate_axis1(src, w, edge, out):
    nz, ny, nx = src.shape
    r = w.shape[0] // 2
    for k in prange(nz):  # ty: ignore[not-iterable]
        acc = np.empty(nx, np.float64)
        for j in range(ny):
            acc[:] = 0.0
            for t in range(w.shape[0]):
                jj = _tap_index(j + t - r, ny, edge)
                if jj >= 0:
                    wt = w[t]
                    for i in range(nx):
                        acc[i] += wt * src[k, jj, i]
            for i in range(nx):
                out[k, j, i] = acc[i]


@njit(parallel=True, cache=True)
def _correlate_axis2(src, w, edge, out):
    nz, ny, nx = src.shape
    r = w.shape[0] // 2
    for k in prange(nz):  # ty: ignore[not-iterable]
        buf = np.empty(nx + 2 * r, np.float64)
        acc = np.empty(nx, np.float64)
        for j in range(ny):
            for i in range(nx):
                buf[i + r] = src[k, j, i]
            for i in range(r):
                lo = _tap_index(-1 - i, nx, edge)
                hi = _tap_index(nx + i, nx, edge)
                buf[r - 1 - i] = 0.0 if lo < 0 else src[k, j, lo]
                buf[nx + r + i] = 0.0 if hi < 0 else src[k, j, hi]
            acc[:] = 0.0
            for t in range(w.shape[0]):
                wt = w[t]
                for i in range(nx):
                    acc[i] += wt * buf[i + t]
            for i in range(nx):
                out[k, j, i] = acc[i]


_CORRELATE_AXIS = (_correlate_axis0, _correlate_axis1, _correlate_axis2)


def correlate1d_cpu(
    arr: np.ndarray, weights: np.ndarray, axis: int, zero_edges: bool, *, edge: int | None = None
):
    """1-D correlation of each (D, H, W) volume of a (G, D, H, W) array along ``axis``
    (0..2 of the volume), edges replicated or zero. Accumulated in double, in tap order:
    the same numbers as ``scipy.ndimage.correlate1d`` (mode 'nearest' / 'constant').
    ``edge`` (an ``EDGE_*``) overrides ``zero_edges`` with one of the mirror rules.

    Each output row is a weighted sum of whole input rows on the two strided axes, and
    of shifted copies of one buffered row on the contiguous one, so the inner loop is a
    plain vector multiply-add: 13 ms per axis at 193x229x193 on 6 threads, against 25 ms
    for ndimage threaded over slabs (which walks every line through a scalar buffer).
    """
    mode = (EDGE_ZERO if zero_edges else EDGE_REPLICATE) if edge is None else int(edge)
    if mode >= EDGE_REFLECT and (len(weights) - 1) // 2 >= arr.shape[axis + 1]:
        raise ValueError("a mirrored edge needs a kernel radius below the axis length")
    out = np.empty_like(arr)
    w = np.ascontiguousarray(weights, dtype=np.float64)
    kernel = _CORRELATE_AXIS[axis]
    with numba_threads():
        for g in range(arr.shape[0]):
            kernel(arr[g], w, mode, out[g])
    return out


@njit(inline="always")
def _border_index_grad(coord, size):
    # _border_index plus d(index)/d(coord) as ATen and autograd compose it: the
    # unnormalise factor (size-1)/2 times the clip gate (0 at or beyond either face),
    # then autograd's chain back through the caller's ``2*x/(size-1) - 1``.
    if size <= 1:
        return _F0, _F0
    g = (coord * _F2) / np.float32(size - 1) - _F1
    ix = ((g + _F1) / _F2) * np.float32(size - 1)
    lim = np.float32(size - 1)
    mult = lim / _F2
    if ix <= _F0:
        return _F0, _F0
    if ix >= lim:
        return lim, _F0
    return ix, mult


@njit_aten(parallel=True, cache=True)
def _warp_linear_fwd(src, xd, yd, zd, out):
    nz, ny, nx = src.shape
    for k in prange(nz):  # ty: ignore[not-iterable]
        kf = np.float32(k)
        for j in range(ny):
            jf = np.float32(j)
            for i in range(nx):
                ix = _border_index(np.float32(i) + xd[k, j, i], nx)
                iy = _border_index(jf + yd[k, j, i], ny)
                iz = _border_index(kf + zd[k, j, i], nz)
                x0 = np.floor(ix)
                y0 = np.floor(iy)
                z0 = np.floor(iz)
                x1 = x0 + _F1
                y1 = y0 + _F1
                z1 = z0 + _F1
                i0, j0, k0 = int(x0), int(y0), int(z0)
                i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
                oi, oj, ok = i1 < nx, j1 < ny, k1 < nz
                a = src[k0, j0, i0] * ((x1 - ix) * (y1 - iy) * (z1 - iz))
                if oi:
                    a += src[k0, j0, i1] * ((ix - x0) * (y1 - iy) * (z1 - iz))
                if oj:
                    a += src[k0, j1, i0] * ((x1 - ix) * (iy - y0) * (z1 - iz))
                if oi and oj:
                    a += src[k0, j1, i1] * ((ix - x0) * (iy - y0) * (z1 - iz))
                if ok:
                    a += src[k1, j0, i0] * ((x1 - ix) * (y1 - iy) * (iz - z0))
                if ok and oi:
                    a += src[k1, j0, i1] * ((ix - x0) * (y1 - iy) * (iz - z0))
                if ok and oj:
                    a += src[k1, j1, i0] * ((x1 - ix) * (iy - y0) * (iz - z0))
                if ok and oi and oj:
                    a += src[k1, j1, i1] * ((ix - x0) * (iy - y0) * (iz - z0))
                out[k, j, i] = a


@njit_aten(parallel=True, cache=True)
def _warp_linear_bwd(src, xd, yd, zd, gout, gx_out, gy_out, gz_out):
    nz, ny, nx = src.shape
    sx2 = np.float32(nx - 1)
    sy2 = np.float32(ny - 1)
    sz2 = np.float32(nz - 1)
    for k in prange(nz):  # ty: ignore[not-iterable]
        kf = np.float32(k)
        for j in range(ny):
            jf = np.float32(j)
            for i in range(nx):
                ix, mx = _border_index_grad(np.float32(i) + xd[k, j, i], nx)
                iy, my = _border_index_grad(jf + yd[k, j, i], ny)
                iz, mz = _border_index_grad(kf + zd[k, j, i], nz)
                go = gout[k, j, i]
                x0 = np.floor(ix)
                y0 = np.floor(iy)
                z0 = np.floor(iz)
                x1 = x0 + _F1
                y1 = y0 + _F1
                z1 = z0 + _F1
                i0, j0, k0 = int(x0), int(y0), int(z0)
                i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
                oi, oj, ok = i1 < nx, j1 < ny, k1 < nz
                gix = _F0
                giy = _F0
                giz = _F0
                # ATen grid_sampler_3d_backward's corner terms, in its order.
                v = src[k0, j0, i0]
                gix -= v * (y1 - iy) * (z1 - iz) * go
                giy -= v * (x1 - ix) * (z1 - iz) * go
                giz -= v * (x1 - ix) * (y1 - iy) * go
                if oi:
                    v = src[k0, j0, i1]
                    gix += v * (y1 - iy) * (z1 - iz) * go
                    giy -= v * (ix - x0) * (z1 - iz) * go
                    giz -= v * (ix - x0) * (y1 - iy) * go
                if oj:
                    v = src[k0, j1, i0]
                    gix -= v * (iy - y0) * (z1 - iz) * go
                    giy += v * (x1 - ix) * (z1 - iz) * go
                    giz -= v * (x1 - ix) * (iy - y0) * go
                if oi and oj:
                    v = src[k0, j1, i1]
                    gix += v * (iy - y0) * (z1 - iz) * go
                    giy += v * (ix - x0) * (z1 - iz) * go
                    giz -= v * (ix - x0) * (iy - y0) * go
                if ok:
                    v = src[k1, j0, i0]
                    gix -= v * (y1 - iy) * (iz - z0) * go
                    giy -= v * (x1 - ix) * (iz - z0) * go
                    giz += v * (x1 - ix) * (y1 - iy) * go
                if ok and oi:
                    v = src[k1, j0, i1]
                    gix += v * (y1 - iy) * (iz - z0) * go
                    giy -= v * (ix - x0) * (iz - z0) * go
                    giz += v * (ix - x0) * (y1 - iy) * go
                if ok and oj:
                    v = src[k1, j1, i0]
                    gix -= v * (iy - y0) * (iz - z0) * go
                    giy += v * (x1 - ix) * (iz - z0) * go
                    giz += v * (x1 - ix) * (iy - y0) * go
                if ok and oi and oj:
                    v = src[k1, j1, i1]
                    gix += v * (iy - y0) * (iz - z0) * go
                    giy += v * (ix - x0) * (iz - z0) * go
                    giz += v * (ix - x0) * (iy - y0) * go
                gx_out[k, j, i] = ((mx * gix) / sx2) * _F2 if nx > 1 else _F0
                gy_out[k, j, i] = ((my * giy) / sy2) * _F2 if ny > 1 else _F0
                gz_out[k, j, i] = ((mz * giz) / sz2) * _F2 if nz > 1 else _F0


def _with_threads(fn, *args):
    with numba_threads():
        fn(*args)


class WarpLinearCPU(torch.autograd.Function):
    """``out[p] = src[p + d(p)]``, trilinear with border clamping, differentiable in d.

    The numbers of ``formwarp._warp_diff`` (grid normalisation, ATen's sampler and its
    grid backward, autograd's chain back through the normalisation) in one pass each
    way, without the stacked grid, the lane split or the chain's temporaries.
    """

    @staticmethod
    def forward(ctx, src: Tensor, xd: Tensor, yd: Tensor, zd: Tensor) -> Tensor:
        arrays = [t.detach().contiguous().numpy() for t in (src, xd, yd, zd)]
        out = np.empty_like(arrays[0])
        _with_threads(_warp_linear_fwd, *arrays, out)
        ctx.arrays = arrays
        return torch.from_numpy(out)

    @staticmethod
    def backward(ctx, *grad_outputs: Tensor):
        (grad,) = grad_outputs
        g = grad.detach().contiguous().numpy()
        outs = [np.empty_like(g) for _ in range(3)]
        _with_threads(_warp_linear_bwd, *ctx.arrays, g, *outs)
        return None, *(torch.from_numpy(o) for o in outs)


@njit(parallel=True, cache=True)
def _moments5_kernel(a, b, w, out):
    nz, ny, nx = a.shape
    for k in prange(nz):  # ty: ignore[not-iterable]
        for j in range(ny):
            for i in range(nx):
                wv = w[k, j, i]
                av = a[k, j, i]
                bv = b[k, j, i]
                wa = wv * av
                wb = wv * bv
                out[0, k, j, i] = wa
                out[1, k, j, i] = wb
                out[2, k, j, i] = wa * av
                out[3, k, j, i] = wb * bv
                out[4, k, j, i] = wa * bv


def moments5_cpu(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``w a, w b, w a a, w b b, w a b`` stacked, in torch's left-to-right op order."""
    out = np.empty((5, *a.shape), dtype=a.dtype)
    _with_threads(_moments5_kernel, a, b, w, out)
    return out


@njit(parallel=True, cache=True)
def _local_corr_kernel(s0, s, w, mode, want_grad, grads, part_total, part_w):
    nz, ny, nx = s0.shape
    if mode == 0:  # lpa: cost.py _local_pearson_from_moments
        eps = np.float32(1e-10)
    else:  # cc: formwarp._local_cc_cost
        eps = np.float32(1e-6)
    two = np.float32(2.0)
    for k in prange(nz):  # ty: ignore[not-iterable]
        tot = 0.0
        wt = 0.0
        for j in range(ny):
            for i in range(nx):
                wv = w[k, j, i]
                sw = max(s0[k, j, i], eps)
                mx = s[0, k, j, i] / sw
                my = s[1, k, j, i] / sw
                a0 = s[2, k, j, i] / sw - mx * mx
                b0 = s[3, k, j, i] / sw - my * my
                av = max(a0, eps)
                bv = max(b0, eps)
                c = s[4, k, j, i] / sw - mx * my
                q = np.sqrt(av * bv)
                r = c / q
                if mode == 0:
                    phi = abs(r)
                else:
                    phi = c * c / (av * bv)
                tot += wv * phi
                wt += wv
                if want_grad:
                    if mode == 0:
                        sgn = _F1 if r > _F0 else (-_F1 if r < _F0 else _F0)
                        gr = wv * sgn
                        gc = gr / q
                        ga = -gr * r / (two * av) if a0 >= eps else _F0
                        gb = -gr * r / (two * bv) if b0 >= eps else _F0
                    else:
                        gc = wv * two * c / (av * bv)
                        ga = -wv * phi / av if a0 >= eps else _F0
                        gb = -wv * phi / bv if b0 >= eps else _F0
                    grads[0, k, j, i] = (ga * (-two * mx) - gc * my) / sw
                    grads[1, k, j, i] = (gb * (-two * my) - gc * mx) / sw
                    grads[2, k, j, i] = ga / sw
                    grads[3, k, j, i] = gb / sw
                    grads[4, k, j, i] = gc / sw
        part_total[k] = tot
        part_w[k] = wt


def local_corr_cpu(s0: np.ndarray, s: np.ndarray, w: np.ndarray, mode: int, want_grad: bool):
    """Sum of ``w * phi`` and of ``w`` over the volume, plus d(w phi)/d(filtered moment)
    for the five moving moments when ``want_grad`` (phi = |r| for mode 0, r^2 for 1)."""
    nz = s0.shape[0]
    grads = np.empty((5, *s0.shape) if want_grad else (5, 1, 1, 1), dtype=s0.dtype)
    part_total = np.zeros(nz)
    part_w = np.zeros(nz)
    _with_threads(_local_corr_kernel, s0, s, w, mode, want_grad, grads, part_total, part_w)
    return float(part_total.sum()), float(part_w.sum()), grads


@njit(parallel=True, cache=True)
def _combine_grad_kernel(a, b, w, h, scale, ga, gb):
    nz, ny, nx = a.shape
    two = np.float32(2.0)
    for k in prange(nz):  # ty: ignore[not-iterable]
        for j in range(ny):
            for i in range(nx):
                av = a[k, j, i]
                bv = b[k, j, i]
                ws = w[k, j, i] * scale
                ga[k, j, i] = ws * (h[0, k, j, i] + two * av * h[2, k, j, i] + bv * h[4, k, j, i])
                gb[k, j, i] = ws * (h[1, k, j, i] + two * bv * h[3, k, j, i] + av * h[4, k, j, i])


def combine_local_corr_grad_cpu(a, b, w, h, scale: float):
    """Chain the adjoint-filtered moment gradients ``h`` back to the two images."""
    ga = np.empty_like(a)
    gb = np.empty_like(a)
    _with_threads(_combine_grad_kernel, a, b, w, h, np.float32(scale), ga, gb)
    return ga, gb


@njit(inline="always")
def _corner_weights(ix, iy, iz, nx, ny, nz):
    # ATen grid_sampler_3d's trilinear corner indices and weights, from a border-
    # clipped unnormalised position, in its expression order.
    x0 = np.floor(ix)
    y0 = np.floor(iy)
    z0 = np.floor(iz)
    x1 = x0 + _F1
    y1 = y0 + _F1
    z1 = z0 + _F1
    tnw = (x1 - ix) * (y1 - iy) * (z1 - iz)
    tne = (ix - x0) * (y1 - iy) * (z1 - iz)
    tsw = (x1 - ix) * (iy - y0) * (z1 - iz)
    tse = (ix - x0) * (iy - y0) * (z1 - iz)
    bnw = (x1 - ix) * (y1 - iy) * (iz - z0)
    bne = (ix - x0) * (y1 - iy) * (iz - z0)
    bsw = (x1 - ix) * (iy - y0) * (iz - z0)
    bse = (ix - x0) * (iy - y0) * (iz - z0)
    i0, j0, k0 = int(x0), int(y0), int(z0)
    return i0, j0, k0, i0 + 1 < nx, j0 + 1 < ny, k0 + 1 < nz, tnw, tne, tsw, tse, bnw, bne, bsw, bse


@njit(inline="always")
def _sample_planar(v, c, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse):
    # One channel of a (C, nz, ny, nx) volume, accumulated in ATen's corner order.
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1
    a = _F0
    a += v[c, k0, j0, i0] * tnw
    if oi:
        a += v[c, k0, j0, i1] * tne
    if oj:
        a += v[c, k0, j1, i0] * tsw
    if oi and oj:
        a += v[c, k0, j1, i1] * tse
    if ok:
        a += v[c, k1, j0, i0] * bnw
    if ok and oi:
        a += v[c, k1, j0, i1] * bne
    if ok and oj:
        a += v[c, k1, j1, i0] * bsw
    if ok and oi and oj:
        a += v[c, k1, j1, i1] * bse
    return a


@njit_aten(parallel=True, cache=True)
def _compose_sample_kernel(
    src, warp, px, py, pz, bi, bj, bk, slo, sxhi, syhi, szhi, grad, want_grad, out, gout
):
    nz, ny, nx = src.shape[1], src.shape[2], src.shape[3]
    fx, fy, fz = np.float32(nx - 1), np.float32(ny - 1), np.float32(nz - 1)
    n = px.shape[0]
    block = 4096
    for blk in prange((n + block - 1) // block):  # ty: ignore[not-iterable]
        for p in range(blk * block, min(n, (blk + 1) * block)):
            hx, hy, hz = px[p], py[p], pz[p]
            # The query point, clamped as the torch path clamps before normalising.
            xq = min(max(bi[p] + hx, _F0), fx)
            yq = min(max(bj[p] + hy, _F0), fy)
            zq = min(max(bk[p] + hz, _F0), fz)
            i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse = _corner_weights(
                _border_index(xq, nx), _border_index(yq, ny), _border_index(zq, nz), nx, ny, nz
            )
            ax = hx + _sample_planar(
                warp, 0, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
            )
            ay = hy + _sample_planar(
                warp, 1, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
            )
            az = hz + _sample_planar(
                warp, 2, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
            )
            sx = min(max(ax + bi[p], slo), sxhi)
            sy = min(max(ay + bj[p], slo), syhi)
            sz = min(max(az + bk[p], slo), szhi)
            i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse = _corner_weights(
                _border_index(sx, nx), _border_index(sy, ny), _border_index(sz, nz), nx, ny, nz
            )
            out[0, p] = _sample_planar(
                src, 0, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
            )
            out[1, p] = ax
            out[2, p] = ay
            out[3, p] = az
            if want_grad:
                gout[0, p] = _sample_planar(
                    grad, 0, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
                )
                gout[1, p] = _sample_planar(
                    grad, 1, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
                )
                gout[2, p] = _sample_planar(
                    grad, 2, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
                )


def compose_and_sample_cpu(
    source: Tensor,
    warp_3ch: Tensor,
    patch_xd: Tensor,
    patch_yd: Tensor,
    patch_zd: Tensor,
    base_i: Tensor,
    base_j: Tensor,
    base_k: Tensor,
    grad_3ch: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    """qwarp's compose-and-sample, ``interp.batched_compose_and_interpolate``, in one pass.

    Per patch voxel: sample the global warp at ``base + h``, add ``h``, sample the
    source at the composed position -- and, given ``grad_3ch``, the source gradient
    at that same position, which Gauss-Newton wants next. Bit-identical to the
    grid_sample route: same clamps, same normalise/unnormalise round trip, same
    corner order. Returns (B, V) warped values and composed displacements, plus the
    (3, B, V) gradient sample or None.
    """
    b, v = patch_xd.shape
    nz, ny, nx = source.shape
    flat = [t.detach().contiguous().reshape(-1).numpy() for t in (patch_xd, patch_yd, patch_zd)]
    bases = [t.contiguous().reshape(-1).numpy() for t in (base_i, base_j, base_k)]
    want = grad_3ch is not None
    out = np.empty((4, b * v), dtype=np.float32)
    gout = np.empty((3, b * v) if want else (3, 1), dtype=np.float32)
    grad = grad_3ch.contiguous().numpy() if want else np.empty((3, 1, 1, 1), np.float32)
    _with_threads(
        _compose_sample_kernel,
        source.contiguous().numpy()[None],
        warp_3ch.contiguous().numpy(),
        *flat,
        *bases,
        np.float32(-0.499),
        np.float32(nx - 0.501),
        np.float32(ny - 0.501),
        np.float32(nz - 0.501),
        grad,
        want,
        out,
        gout,
    )
    res = torch.from_numpy(out).reshape(4, b, v)
    g = torch.from_numpy(gout).reshape(3, b, v) if want else None
    return res[0], res[1], res[2], res[3], g


_GN_BLOCK = 128
# Tasks a phase with few patches is cut into. A constant, never the thread count: the
# cut decides where each partial sum starts, so a thread-dependent cut moved the GN
# step (and the whole warp) with -device cpu,N. 64 keeps 32 threads busy twice over.
_GN_SPLIT_TASKS = 64


# reassoc lets LLVM vectorise the block dot products (and contract fuses them); the
# kernel promises float32 rounding, not bit-identity, so neither costs a guarantee.
@njit(parallel=True, cache=True, fastmath={"reassoc", "contract"})
def _gn_normal_eqs_kernel(g, hw, bt, scale, omega, res, mean, has_mean, nsplit, hpart, gpart):
    nd, nb = g.shape[0], bt.shape[1]
    ncol = nd * nb
    nv = g.shape[2]
    per = (nv + nsplit - 1) // nsplit
    for task in prange(g.shape[1] * nsplit):  # ty: ignore[not-iterable]
        b = task // nsplit
        s = task % nsplit
        # Columns of up to _GN_BLOCK voxels, transposed so each (p, q) term of the
        # rank-k update is one contiguous dot product. Summed in float32 within a
        # block (128 terms), across blocks in float64.
        cb = np.empty((ncol, _GN_BLOCK), np.float32)
        rb = np.empty(_GN_BLOCK, np.float32)
        h = hpart[b, s]
        gr = gpart[b, s]
        v = s * per
        vend = min(nv, (s + 1) * per)
        while v < vend:
            k = 0
            while k < _GN_BLOCK and v < vend:
                om = omega[b, v]
                if om > _F0:  # sqrt(omega) = 0 adds exactly nothing
                    rw = np.sqrt(om)
                    inv = rw / scale[b, v]
                    # The columns as _gn_weighted_columns builds them, in its op order.
                    for d in range(nd):
                        gd = g[d, b, v]
                        for n in range(nb):
                            col = d * nb + n
                            x = gd * (hw[d] * bt[v, n])
                            if has_mean:
                                x = x - mean[b, col]
                            cb[col, k] = x * inv
                    rb[k] = rw * res[b, v]
                    k += 1
                v += 1
            for p in range(ncol):
                acc = _F0
                for t in range(k):
                    acc += cb[p, t] * rb[t]
                gr[p] += acc
                for q in range(p, ncol):
                    acc = _F0
                    for t in range(k):
                        acc += cb[p, t] * cb[q, t]
                    h[p, q] += acc


def gn_normal_eqs_cpu(
    g: Tensor,
    hw: Tensor,
    bt: Tensor,
    scale: Tensor,
    omega: Tensor,
    res: Tensor,
    mean_cols: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """``warp._gn_accumulate`` without building the steepest-descent columns.

    The CPU twin of ``gn_triton``: per patch, each voxel's column vector is formed
    on the stack and folded straight into ``J' W J`` and ``J' W r``. Accumulated in
    float64, so it agrees with the chunked einsum to float32 rounding (and is the
    closer of the two to a float64 reference). When a phase has few patches -- level
    0 is one patch -- each patch's voxels are split into a fixed number of pieces and
    the partial tiles summed in order, so the result is the same at any thread count.
    """
    d, b, v = g.shape
    ncol = d * bt.shape[1]
    nsplit = max(1, min(-(-_GN_SPLIT_TASKS // b), v // 4096)) if b < _GN_SPLIT_TASKS else 1
    hpart = np.zeros((b, nsplit, ncol, ncol))
    gpart = np.zeros((b, nsplit, ncol))
    mean = (
        mean_cols.reshape(b, ncol).contiguous().numpy()
        if mean_cols is not None
        else np.zeros((1, 1), np.float32)
    )
    _with_threads(
        _gn_normal_eqs_kernel,
        g.numpy(),
        hw.reshape(-1).contiguous().numpy(),
        bt.contiguous().numpy(),
        scale.numpy(),
        omega.contiguous().numpy(),
        res.contiguous().numpy(),
        mean,
        mean_cols is not None,
        nsplit,
        hpart,
        gpart,
    )
    h = hpart.sum(1)
    iu = np.triu_indices(ncol, 1)
    h[:, iu[1], iu[0]] = h[:, iu[0], iu[1]]
    return torch.from_numpy(h.astype(np.float32)), torch.from_numpy(gpart.sum(1).astype(np.float32))


@njit(inline="always")
def _sq(x):
    return x * x


@njit(parallel=True, cache=True)
def _hexahedron_penalty_kernel(xd, yd, zd, cut, out):
    nb, nz, ny, nx = xd.shape
    half = _HALF
    third = np.float32(1.0 / 3.0)
    two = _F2
    three = np.float32(3.0)
    lo = np.float32(0.1)
    hi = np.float32(10.0)
    p23 = np.float32(2.0 / 3.0)
    p4 = np.float32(4.0)
    for task in prange(nb * nz):  # ty: ignore[not-iterable]
        b = task // nz
        k = task % nz
        k1 = min(k + 1, nz - 1)  # replicate padding on the far faces
        for j in range(ny):
            j1 = min(j + 1, ny - 1)
            for i in range(nx):
                i1 = min(i + 1, nx - 1)
                # penalty.compute_hexahedron_energy, op for op in float32: corner
                # c0 = (k, j, i), c1 = +i, c2 = +j, c3 = +ij, c4 = +k, c5 = +ki,
                # c6 = +kj, c7 = +kji.
                fx = np.empty(3, np.float32)
                fy = np.empty(3, np.float32)
                fz = np.empty(3, np.float32)
                for c in range(3):
                    v = xd if c == 0 else (yd if c == 1 else zd)
                    c0 = v[b, k, j, i]
                    c1 = v[b, k, j, i1]
                    c2 = v[b, k, j1, i]
                    c3 = v[b, k, j1, i1]
                    c4 = v[b, k1, j, i]
                    c5 = v[b, k1, j, i1]
                    c6 = v[b, k1, j1, i]
                    c7 = v[b, k1, j1, i1]
                    fx[c] = half * ((c1 - c0) + (c7 - c6))
                    fy[c] = half * ((c2 - c0) + (c7 - c5))
                    fz[c] = half * ((c4 - c0) + (c7 - c3))
                fxx = fx[0] + _F1
                fxy = fx[1]
                fxz = fx[2]
                fyx = fy[0]
                fyy = fy[1] + _F1
                fyz = fy[2]
                fzx = fz[0]
                fzy = fz[1]
                fzz = fz[2] + _F1
                det = (
                    fxx * (fyy * fzz - fyz * fzy)
                    - fxy * (fyx * fzz - fyz * fzx)
                    + fxz * (fyx * fzy - fyy * fzx)
                )
                det = min(max(det, lo), hi)
                je = third * _sq(det - _F1 / det)
                norm = _sq(fxx) + _sq(fxy)
                norm = norm + _sq(fxz)
                norm = norm + _sq(fyx)
                norm = norm + _sq(fyy)
                norm = norm + _sq(fyz)
                norm = norm + _sq(fzx)
                norm = norm + _sq(fzy)
                norm = norm + _sq(fzz)
                vort = two * ((_sq(fyz - fzy) + _sq(fxz - fzx)) + _sq(fxy - fyx))
                se = max((norm + vort) / det**p23 - three, _F0)
                ej = max(je - cut, _F0)
                es = max(se - cut, _F0)
                out[b, k, j, i] = ej**p4 + es**p4


def hexahedron_penalty_energy_cpu(xd: Tensor, yd: Tensor, zd: Tensor, cut: float) -> Tensor:
    """``penalty_energy(*compute_hexahedron_energy(xd, yd, zd), cut)`` in one stencil pass.

    The torch form builds eight padded corner views per component and ~40 full-size
    temporaries; this reads the eight corners and writes one number per voxel, in
    the same float32 op order. Any leading batch dimensions are kept.
    """
    shape = xd.shape
    arrs = [t.detach().reshape(-1, *shape[-3:]).contiguous().numpy() for t in (xd, yd, zd)]
    out = np.empty_like(arrs[0])
    _with_threads(_hexahedron_penalty_kernel, *arrs, np.float32(cut), out)
    return torch.from_numpy(out).reshape(shape)


@njit(parallel=True, cache=True)
def _shear_axis0(src, sh, w, out):
    nz, ny, nx = src.shape
    nt = w.shape[2]
    for j in prange(ny):  # ty: ignore[not-iterable]
        for i in range(nx):
            s0 = sh[j, i]
            for k in range(nz):
                acc = 0.0
                base = k + s0
                for t in range(nt):
                    kk = base + t
                    if 0 <= kk < nz:
                        acc += w[j, i, t] * src[kk, j, i]
                out[k, j, i] = acc


@njit(parallel=True, cache=True)
def _shear_axis1(src, sh, w, out):
    nz, ny, nx = src.shape
    nt = w.shape[2]
    for k in prange(nz):  # ty: ignore[not-iterable]
        for i in range(nx):
            s0 = sh[k, i]
            for j in range(ny):
                acc = 0.0
                base = j + s0
                for t in range(nt):
                    jj = base + t
                    if 0 <= jj < ny:
                        acc += w[k, i, t] * src[k, jj, i]
                out[k, j, i] = acc


@njit(parallel=True, cache=True)
def _shear_axis2(src, sh, w, out):
    nz, ny, nx = src.shape
    nt = w.shape[2]
    for k in prange(nz):  # ty: ignore[not-iterable]
        for j in range(ny):
            s0 = sh[k, j]
            for i in range(nx):
                acc = 0.0
                base = i + s0
                for t in range(nt):
                    ii = base + t
                    if 0 <= ii < nx:
                        acc += w[k, j, t] * src[k, j, ii]
                out[k, j, i] = acc


_SHEAR_AXIS = (_shear_axis0, _shear_axis1, _shear_axis2)


def shear_1d_cpu(vol: Tensor, dim: int, shifts: Tensor, weights: Tensor) -> Tensor:
    """Fused 1-D fractional shear along ``dim`` (0..2) with zero-fill outside [0, n).

    Replaces the multi-pass eager gather (6 full-volume ops per tap) and the
    oneDNN-dependent grouped conv1d with one threaded C-speed pass per axis.
    """
    src = vol.detach().contiguous().numpy()
    sh = shifts.detach().contiguous().numpy()
    w = weights.detach().contiguous().numpy()
    out = np.empty_like(src)
    _with_threads(_SHEAR_AXIS[dim], src, sh, w, out)
    return torch.from_numpy(out)


# ---------------------------------------------------------------------------
# Batched 4-shear rigid resample (the CPU twin of shear_triton)
# ---------------------------------------------------------------------------
# Mode ids match shear_triton._MODE_ID; 0 is nearest (floor) for completeness.
SHEAR_MODE_ID = {"nn": 0, "linear": 1, "cubic": 2, "quintic": 4, "heptic": 5, "wsinc5": 72}


_f32 = np.float32
_ROW_PAD = 16  # zeros either side of a gathered row (see _shift_row)


# AFNI's raw shear window uses 0.19999, not exactly 1/5.
_SHEAR_ANGLE = math.pi * 0.19999
_SHEAR_COS = np.cos(_SHEAR_ANGLE * np.arange(-4, 6))
_SHEAR_SIN = np.sin(_SHEAR_ANGLE * np.arange(-4, 6))


@njit(inline="always")
def _wsinc_window(c):
    return 0.4243801 + 0.4973406 * c + 0.0782793 * (2.0 * c * c - 1.0)


@njit(inline="always")
def _shear_row_weights(x, mode, w):
    """AFNI floor-kernel weights at fraction ``x`` in [0, 1) into ``w``; returns the
    first tap offset and the tap count. Same polynomials as shear_triton."""
    x2m1 = x * x - 1.0
    x2m4 = x * x - 4.0
    x2m9 = x * x - 9.0
    if mode == 5:
        w[0] = x * x2m1 * x2m4 * (x - 3.0) * (4.0 - x) * 0.0001984126984
        w[1] = x * x2m1 * (x - 2.0) * x2m9 * (x - 4.0) * 0.001388888889
        w[2] = x * (x - 1.0) * x2m4 * x2m9 * (4.0 - x) * 0.004166666667
        w[3] = x2m1 * x2m4 * x2m9 * (x - 4.0) * 0.006944444444
        w[4] = x * (x + 1.0) * x2m4 * x2m9 * (4.0 - x) * 0.006944444444
        w[5] = x * x2m1 * (x + 2.0) * x2m9 * (x - 4.0) * 0.004166666667
        w[6] = x * x2m1 * x2m4 * (x + 3.0) * (4.0 - x) * 0.001388888889
        w[7] = x * x2m1 * x2m4 * x2m9 * 0.0001984126984
        return -3, 8
    if mode == 4:
        w[0] = x * x2m1 * (2.0 - x) * (x - 3.0) * 0.008333333
        w[1] = x * x2m4 * (x - 1.0) * (x - 3.0) * 0.041666667
        w[2] = x2m4 * x2m1 * (3.0 - x) * 0.083333333
        w[3] = x * x2m4 * (x + 1.0) * (x - 3.0) * 0.083333333
        w[4] = x * x2m1 * (x + 2.0) * (3.0 - x) * 0.041666667
        w[5] = x * x2m1 * x2m4 * 0.008333333
        return -2, 6
    if mode == 2:
        w[0] = -x * (x - 1.0) * (x - 2.0) * 0.16666666666
        w[1] = 3.0 * (x + 1.0) * (x - 1.0) * (x - 2.0) * 0.16666666666
        w[2] = -3.0 * x * (x + 1.0) * (x - 2.0) * 0.16666666666
        w[3] = x * (x + 1.0) * (x - 1.0) * 0.16666666666
        return -1, 4
    if mode == 1:
        w[0] = 1.0 - x
        w[1] = x
        return 0, 2
    if mode == 0:
        w[0] = 1.0
        return 0, 1
    # As in _separable_taps, integer offsets only flip the sinc numerator's
    # sign. Shears retain their own small-distance expansion and raw weights.
    # Reflect about 0.5 to avoid cancellation near pi for the k=1 tap.
    sp = math.sin(math.pi * min(x, 1.0 - x))
    ca = math.cos(_SHEAR_ANGLE * x)
    sa = math.sin(_SHEAR_ANGLE * x)
    for t in range(10):
        u = x - (t - 4)
        d = abs(u)
        sc = (-sp if t & 1 else sp) / (math.pi * u) if d > 0.01 else 1.0 - 1.6449341 * d * d
        c = ca * _SHEAR_COS[t] + sa * _SHEAR_SIN[t]
        w[t] = sc * _wsinc_window(c)
    return -4, 10


@njit(inline="always")
def _shift_row(src, dst, n, af, mode, w):
    """dst[p] = row[p - af], zero outside [0, n), where row = src[_ROW_PAD:_ROW_PAD + n].

    ``src`` carries _ROW_PAD zeros on each side of the row, so the taps of nearly
    every output land in the buffer and run without bounds checks (EPI rows are
    short: 34 along z, where unpadded edges were a quarter of the outputs). The
    shift is constant along the row, so the weights are evaluated once.
    """
    nsh = -af
    fl = math.floor(nsh)
    x = nsh - fl
    if not (abs(fl) < n + 16):  # wholly outside (or non-finite): AFNI's zero-fill
        for p in range(n):
            dst[p] = 0.0
        return
    ia = int(fl)
    if x == 0.0:  # integer shift: move, don't interpolate
        for p in range(n):
            q = p + ia
            dst[p] = src[_ROW_PAD + q] if 0 <= q < n else 0.0
        return
    klo, nt = _shear_row_weights(x, mode, w)
    off = ia + klo + _ROW_PAD  # buffer index of output 0's first tap
    m = n + 2 * _ROW_PAD
    p0 = min(n, max(0, -off))
    p1 = max(p0, min(n, m - off - nt + 1))
    for p in range(p0):
        acc = 0.0
        for t in range(nt):
            q = p + off + t
            if 0 <= q < m:
                acc += w[t] * src[q]
        dst[p] = acc
    # Interior. A literal tap count with the weights in float32 locals lets LLVM
    # unroll and vectorise across p, but only through VIEWS indexed from 0: with
    # ``src[p + off + t]`` it cannot prove the index non-negative, and numba's
    # negative-index wraparound select blocks vectorisation (2.6 -> 0.5 ns per
    # output; the generic loop was 8.8). Heptic (the default) and wsinc5 get
    # their own loops.
    d = dst[p0:p1]
    sv = src[p0 + off : p1 + off + nt - 1]
    if nt == 8:
        w0, w1, w2, w3 = _f32(w[0]), _f32(w[1]), _f32(w[2]), _f32(w[3])
        w4, w5, w6, w7 = _f32(w[4]), _f32(w[5]), _f32(w[6]), _f32(w[7])
        for k in range(d.shape[0]):
            d[k] = (
                w0 * sv[k] + w1 * sv[k + 1] + w2 * sv[k + 2] + w3 * sv[k + 3]
                + w4 * sv[k + 4] + w5 * sv[k + 5] + w6 * sv[k + 6] + w7 * sv[k + 7]
            )  # fmt: skip
    elif nt == 10:
        w0, w1, w2, w3, w4 = _f32(w[0]), _f32(w[1]), _f32(w[2]), _f32(w[3]), _f32(w[4])
        w5, w6, w7, w8, w9 = _f32(w[5]), _f32(w[6]), _f32(w[7]), _f32(w[8]), _f32(w[9])
        for k in range(d.shape[0]):
            d[k] = (
                w0 * sv[k] + w1 * sv[k + 1] + w2 * sv[k + 2] + w3 * sv[k + 3]
                + w4 * sv[k + 4] + w5 * sv[k + 5] + w6 * sv[k + 6] + w7 * sv[k + 7]
                + w8 * sv[k + 8] + w9 * sv[k + 9]
            )  # fmt: skip
    else:
        for k in range(d.shape[0]):
            acc = 0.0
            for t in range(nt):
                acc += w[t] * sv[k + t]
            d[k] = acc
    for p in range(p1, n):
        acc = 0.0
        for t in range(nt):
            q = p + off + t
            if 0 <= q < m:
                acc += w[t] * src[q]
        dst[p] = acc


@njit(cache=True)
def _shear_plane(v, ax, a, b, s, mode, outer, rin, rout, w):
    """One shear step on the rows of ``v`` (a contiguous volume) that share outer
    index ``outer``.

    ``outer`` is z for x- and y-shears and y for z-shears, so consecutive rows
    are x-neighbours and a strided row's reads share cache lines. One call site
    for the inlined row shift: three (one per axis) took the two kernels' cold
    compile from 7 s to 46 s, which every fresh install pays, and with the padded
    row buffer this one is as fast.
    """
    nz, ny, nx = v.shape
    cx, cy, cz = 0.5 * (nx - 1), 0.5 * (ny - 1), 0.5 * (nz - 1)
    nrow = ny if ax == 0 else nx
    n = nx if ax == 0 else (ny if ax == 1 else nz)
    for t in range(_ROW_PAD + n, 2 * _ROW_PAD + n):
        rin[t] = 0.0  # a longer row from an earlier step may have left data here
    for r in range(nrow):
        if ax == 0:  # rows (outer=k, j)
            af = a * (r - cy) + b * (outer - cz) + s
            for t in range(n):
                rin[_ROW_PAD + t] = v[outer, r, t]
        elif ax == 1:  # rows (outer=k, i)
            af = a * (r - cx) + b * (outer - cz) + s
            for t in range(n):
                rin[_ROW_PAD + t] = v[outer, t, r]
        else:  # rows (outer=j, i)
            af = a * (r - cx) + b * (outer - cy) + s
            for t in range(n):
                rin[_ROW_PAD + t] = v[t, outer, r]
        _shift_row(rin, rout, n, af, mode, w)
        if ax == 0:
            for t in range(n):
                v[outer, r, t] = rout[t]
        elif ax == 1:
            for t in range(n):
                v[outer, t, r] = rout[t]
        else:
            for t in range(n):
                v[t, outer, r] = rout[t]


_STRIP = 32  # float32 samples in an Apple cache line, two of an x86 one


def _strip_sum(nt: int):
    """Compiled ``out[o + l] = sum_t W[t * 32 + l] buf[(p + t) * 32 + l]`` for 32 lanes."""
    import llvmlite.ir as ir
    from numba import types
    from numba.extending import intrinsic

    flags = ("contract", "reassoc", "nsz")
    i64, vec = ir.IntType(64), ir.VectorType(ir.FloatType(), _STRIP)

    @intrinsic
    def strip_sum(typingctx, buf, p, W, out, o):
        def codegen(context, b, sig, args):
            def at(k, offset):
                ptr = context.make_array(sig.args[k])(context, b, args[k]).data
                return b.bitcast(b.gep(ptr, [offset]), vec.as_pointer())

            acc = None
            for t in range(nt):
                row = b.mul(b.add(args[1], ir.Constant(i64, t)), ir.Constant(i64, _STRIP))
                term = b.fmul(
                    b.load(at(0, row), align=4),
                    b.load(at(2, ir.Constant(i64, t * _STRIP)), align=4),
                    flags=flags,
                )
                acc = term if acc is None else b.fadd(acc, term, flags=flags)
            b.store(acc, at(3, args[4]), align=4)
            return context.get_dummy_value()

        return types.void(buf, types.int64, W, out, types.int64), codegen

    return strip_sum


@functools.cache
def _strip_weights(nt: int, nc: int):
    """Compiled ``W[t * 32 + l] = sum_k coef[k, t] x[l]**k`` for ``nt`` taps, 32 lanes;
    ``coef`` flat with 10 taps per power. LLVM left the plain loop scalar."""
    import llvmlite.ir as ir
    from numba import types
    from numba.extending import intrinsic

    flags = ("contract", "reassoc", "nsz")
    i32, i64, vec = ir.IntType(32), ir.IntType(64), ir.VectorType(ir.FloatType(), _STRIP)
    und, same = ir.Constant(vec, ir.Undefined), ir.Constant(ir.VectorType(i32, _STRIP), None)

    @intrinsic
    def strip_weights(typingctx, coef, x, W):
        def codegen(context, b, sig, args):
            ptr = [
                context.make_array(ty)(context, b, v).data
                for ty, v in zip(sig.args, args, strict=True)
            ]

            def power(k, t):
                c = b.load(b.gep(ptr[0], [ir.Constant(i64, 10 * k + t)]))
                return b.shuffle_vector(b.insert_element(und, c, i32(0)), und, same)

            xv = b.load(b.bitcast(ptr[1], vec.as_pointer()), align=4)
            for t in range(nt):
                r = power(nc - 1, t)
                for k in range(nc - 2, -1, -1):
                    r = b.fadd(b.fmul(r, xv, flags=flags), power(k, t), flags=flags)
                at = b.bitcast(b.gep(ptr[2], [ir.Constant(i64, t * _STRIP)]), vec.as_pointer())
                b.store(r, at, align=4)
            return context.get_dummy_value()

        return types.void(coef, x, W), codegen

    return strip_weights


_strip_weights_4, _strip_weights_6, _strip_weights_8, _strip_weights_10 = (
    _strip_weights(nt, nc) for nt, nc in ((4, 4), (6, 6), (8, 8), (10, 12))
)
_strip_sum_4, _strip_sum_6, _strip_sum_8, _strip_sum_10 = map(_strip_sum, (4, 6, 8, 10))


def _shear_tap_polynomials() -> np.ndarray:
    """:func:`_shear_row_weights` for cubic, quintic, heptic and wsinc5 as one polynomial
    per tap in ``2 x - 1``: ``[kernel, power, tap]`` (within 4e-8, float32 rounding)."""
    out = np.zeros((4, 12, 10), np.float32)
    x = np.cos(np.pi * (np.arange(64) + 0.5) / 64)
    for m, (mode, nt, deg) in enumerate(((2, 4, 3), (4, 6, 5), (5, 8, 7), (72, 10, 11))):
        w = np.empty((64, 10))
        for i in range(64):
            _shear_row_weights.py_func((x[i] + 1) / 2, mode, w[i])
        cheb = np.polynomial.chebyshev.chebfit(x, w[:, :nt], deg)
        for j in range(nt):
            out[m, : deg + 1, j] = np.polynomial.chebyshev.cheb2poly(cheb[:, j])
    return out


_SHEAR_POLY = _shear_tap_polynomials()


@njit(cache=True)
def _shear_strips(v, ax, a, b, s, mode, outer, buf, W, tail):
    """One y- or z-shear (``ax`` 1 or 2) on the rows of float32 ``v`` that share ``outer``,
    32 x-neighbours at a time.

    A row at a time loads a cache line per sample and uses one float of it, 32 times
    over; when the planes are a whole number of 4 KB apart (64 or 128 square EPI) the
    lines do not even survive until the next row, and z-shears took 8x as long. Each lane
    is copied in at its own whole-voxel shift, zeros past the ends, so that one set of tap
    rows serves all 32.
    """
    nz, ny, nx = v.shape
    n = ny if ax == 1 else nz
    c0 = 0.5 * (nx - 1)
    af0 = b * (outer - 0.5 * ((nz if ax == 1 else ny) - 1)) + s
    flat = v.reshape(-1)
    start, step = (outer * ny * nx, nx) if ax == 1 else (outer * nx, ny * nx)
    m = 3 if mode == 72 else 2 if mode == 5 else 1 if mode == 4 else 0
    nt = 4 + 2 * m
    klo = 1 - nt // 2
    x = np.empty(_STRIP, np.float32)
    whole = np.empty(_STRIP, np.int64)
    for x0 in range(0, nx, _STRIP):
        width = min(_STRIP, nx - x0)
        for l in range(_STRIP):
            nsh = -(a * (x0 + l - c0) + af0)
            fl = math.floor(nsh)
            # wholly outside, or non-finite: AFNI's zero-fill
            whole[l] = int(fl) if abs(fl) < n + 16 else 2 * n + 64
            x[l] = 2.0 * (nsh - fl) - 1.0 if abs(fl) < n + 16 else -1.0
        coef = _SHEAR_POLY[m].reshape(-1)
        if m == 3:
            _strip_weights_10(coef, x, W)
        elif m == 2:
            _strip_weights_8(coef, x, W)
        elif m == 1:
            _strip_weights_6(coef, x, W)
        else:
            _strip_weights_4(coef, x, W)
        for l in range(_STRIP):
            if x[l] == _f32(-1):  # a whole-voxel shift moves samples, exactly
                for t in range(nt):
                    W[t * _STRIP + l] = _f32(1) if t == -klo else _f32(0)
        l0 = 0
        while l0 < width:
            l1 = l0 + 1
            while l1 < width and whole[l1] == whole[l0]:
                l1 += 1
            first = klo + whole[l0]
            for t in range(n + nt - 1):
                q = t + first
                d = t * _STRIP
                i = start + q * step + x0
                if q < 0 or q >= n:
                    for l in range(l0, l1):
                        buf[d + l] = _f32(0)
                elif l1 - l0 == _STRIP:
                    for l in range(_STRIP):
                        buf[d + l] = flat[i + l]
                else:
                    for l in range(l0, l1):
                        buf[d + l] = flat[i + l]
            l0 = l1
        for p in range(n):
            i = start + p * step + x0
            o, out = (i, flat) if width == _STRIP else (0, tail)
            if nt == 8:
                _strip_sum_8(buf, p, W, out, o)
            elif nt == 10:
                _strip_sum_10(buf, p, W, out, o)
            elif nt == 6:
                _strip_sum_6(buf, p, W, out, o)
            else:
                _strip_sum_4(buf, p, W, out, o)
            if width < _STRIP:
                for l in range(width):
                    flat[i + l] = tail[l]


@njit(cache=True)
def _shear4_volume(v, ax, a, b, s, mode, bi):
    """The four steps of plan ``bi`` applied to ``v`` in place."""
    nz, ny, nx = v.shape
    nmax = max(nx, ny, nz)
    rin = np.zeros(nmax + 2 * _ROW_PAD, dtype=v.dtype)
    rout = np.empty(nmax, dtype=v.dtype)
    w = np.empty(10, dtype=np.float64)
    buf = np.zeros((nmax + 9) * _STRIP, np.float32)
    W = np.zeros(10 * _STRIP, np.float32)
    tail = np.empty(_STRIP, np.float32)
    for step in range(4):
        if a[bi, step] == 0.0 and b[bi, step] == 0.0 and s[bi, step] == 0.0:
            continue  # identity step (a padded 3-shear plan)
        axs = ax[bi, step]
        nouter = ny if axs == 2 else nz
        for o in range(nouter):
            if axs == 0 or mode < 2:
                _shear_plane(v, axs, a[bi, step], b[bi, step], s[bi, step], mode, o, rin, rout, w)
            else:
                _shear_strips(v, axs, a[bi, step], b[bi, step], s[bi, step], mode, o, buf, W, tail)


@njit(parallel=True, cache=True)
def _shear4_per_volume(out, ax, a, b, s, mode, valid):
    """All four steps of each volume on one thread: the volume stays in cache
    between steps, and a thread never waits on another (niimath's -moco layout)."""
    for bi in prange(out.shape[0]):  # ty: ignore[not-iterable]
        if valid[bi]:
            _shear4_volume(out[bi], ax, a, b, s, mode, bi)


@njit(parallel=True, cache=True)
def _shear4_gn_rhs(src, sel, ax, a, b, s, mode, valid, base, wt, wj, rhs, slots, saved):
    """Gauss-Newton right-hand side per volume, fused with its warp.

    For plan ``p`` (volume ``sel[p]`` of ``src``): warp a thread-local copy, then
    ``rhs[p, c] = sum_n wt[n] (base[n] - warped[n]) wj[c, n]`` while the warped
    volume is still in cache, so the (B, N) residual is never written out.
    Float64 accumulation.
    """
    nz, ny, nx = src.shape[1], src.shape[2], src.shape[3]
    nvox = nz * ny * nx
    for p in prange(sel.shape[0]):  # ty: ignore[not-iterable]
        v = src[sel[p]].copy()
        if valid[p]:
            _shear4_volume(v, ax, a, b, s, mode, p)
        flat = v.reshape(-1)
        if slots.size and slots[p] >= 0:
            saved[slots[p], :] = flat
        r0 = r1 = r2 = r3 = r4 = r5 = 0.0
        for n in range(nvox):
            r = wt[n] * (base[n] - flat[n])
            r0 += r * wj[0, n]
            r1 += r * wj[1, n]
            r2 += r * wj[2, n]
            r3 += r * wj[3, n]
            r4 += r * wj[4, n]
            r5 += r * wj[5, n]
        rhs[p, 0], rhs[p, 1], rhs[p, 2] = r0, r1, r2
        rhs[p, 3], rhs[p, 4], rhs[p, 5] = r3, r4, r5


@njit(parallel=True, cache=True)
def _shear_step_rows(out, ax, a, b, s, mode, valid, step):
    """One step across every (volume, plane): for batches too small to fill the
    threads one volume each."""
    B, nz, ny, nx = out.shape
    nmax = max(nx, ny, nz)
    nouter = max(ny, nz)
    for task in prange(B * nouter):  # ty: ignore[not-iterable]
        bi = task // nouter
        o = task - bi * nouter
        axs = ax[bi, step]
        if not valid[bi] or o >= (ny if axs == 2 else nz):
            continue
        rin = np.zeros(nmax + 2 * _ROW_PAD, dtype=out.dtype)
        rout = np.empty(nmax, dtype=out.dtype)
        w = np.empty(10, dtype=np.float64)
        if axs == 0 or mode < 2:
            _shear_plane(out[bi], axs, a[bi, step], b[bi, step], s[bi, step], mode, o, rin, rout, w)
        else:
            buf = np.zeros((nmax + 9) * _STRIP, np.float32)
            W = np.zeros(10 * _STRIP, np.float32)
            tail = np.empty(_STRIP, np.float32)
            _shear_strips(
                out[bi], axs, a[bi, step], b[bi, step], s[bi, step], mode, o, buf, W, tail
            )


def shear4_batched_cpu(
    sources: Tensor, ax: Tensor, a: Tensor, b: Tensor, s: Tensor, valid: Tensor, mode: str
) -> Tensor:
    """Apply per-volume 4-shear plans to ``sources`` (B, nz, ny, nx) on the CPU.

    ``ax``/``a``/``b``/``s`` are (B, 4) as shear_triton unpacks them. Volumes with
    ``valid`` False come back unmodified, as from the Triton kernel's caller.
    """
    from fastfuncstuff.utils import hugepage_empty

    out_t = hugepage_empty(tuple(sources.shape), sources.dtype)
    out_t.copy_(sources.detach())
    out = out_t.numpy()
    args = (
        ax.to(torch.int64).contiguous().numpy(),
        a.to(torch.float64).contiguous().numpy(),
        b.to(torch.float64).contiguous().numpy(),
        s.to(torch.float64).contiguous().numpy(),
        SHEAR_MODE_ID[mode],
        valid.contiguous().numpy(),
    )
    with numba_threads():
        if out.shape[0] >= numba.get_num_threads():
            _shear4_per_volume(out, *args)
        else:
            for step in range(4):
                _shear_step_rows(out, *args, step)
    return out_t


def shear4_gn_rhs_cpu(
    sources: Tensor,
    sel: Tensor,
    ax: Tensor,
    a: Tensor,
    b: Tensor,
    s: Tensor,
    valid: Tensor,
    mode: str,
    base_flat: Tensor,
    weight_flat: Tensor,
    WJ: Tensor,
    save: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """(P, 6) float64 ``sum w (base - warp(sources[sel])) WJ`` per plan, fused."""
    rhs = np.zeros((sel.shape[0], 6), dtype=np.float64)
    if save is None:
        slots = np.empty(0, dtype=np.int64)
        saved = np.empty((0, 0), dtype=np.float32)
    else:
        indices, out = save
        if out.shape != (indices.numel(), base_flat.numel()):
            raise ValueError("Expected one flattened output per saved warp")
        slots = np.full(sel.numel(), -1, dtype=np.int64)
        slots[indices.numpy()] = np.arange(indices.numel())
        saved = out.numpy()
    src = sources.detach().contiguous().numpy()
    with numba_threads():
        _shear4_gn_rhs(
            src,
            sel.to(torch.int64).contiguous().numpy(),
            ax.to(torch.int64).contiguous().numpy(),
            a.to(torch.float64).contiguous().numpy(),
            b.to(torch.float64).contiguous().numpy(),
            s.to(torch.float64).contiguous().numpy(),
            SHEAR_MODE_ID[mode],
            valid.contiguous().numpy(),
            base_flat.detach().to(torch.float32).contiguous().numpy(),
            weight_flat.detach().to(torch.float32).contiguous().numpy(),
            WJ.detach().to(torch.float32).contiguous().numpy(),
            rhs,
            slots,
            saved,
        )
    return torch.from_numpy(rhs)


@njit(inline="always")
def _hex_cell_energy_and_scatter(xd, yd, zd, b, k, j, i, nz, ny, nx, cut, gx, gy, gz):
    """Evaluate one hexahedron cell; if it exceeds ``cut``, scatter 0.5*dE/dF to corners."""
    ip = i + 1 if i + 1 < nx else nx - 1
    jp = j + 1 if j + 1 < ny else ny - 1
    kp = k + 1 if k + 1 < nz else nz - 1

    x0 = xd[b, k, j, i]
    x1 = xd[b, k, j, ip]
    x2 = xd[b, k, jp, i]
    x3 = xd[b, k, jp, ip]
    x4 = xd[b, kp, j, i]
    x5 = xd[b, kp, j, ip]
    x6 = xd[b, kp, jp, i]
    x7 = xd[b, kp, jp, ip]

    y0 = yd[b, k, j, i]
    y1 = yd[b, k, j, ip]
    y2 = yd[b, k, jp, i]
    y3 = yd[b, k, jp, ip]
    y4 = yd[b, kp, j, i]
    y5 = yd[b, kp, j, ip]
    y6 = yd[b, kp, jp, i]
    y7 = yd[b, kp, jp, ip]

    z0 = zd[b, k, j, i]
    z1 = zd[b, k, j, ip]
    z2 = zd[b, k, jp, i]
    z3 = zd[b, k, jp, ip]
    z4 = zd[b, kp, j, i]
    z5 = zd[b, kp, j, ip]
    z6 = zd[b, kp, jp, i]
    z7 = zd[b, kp, jp, ip]

    half = _F05
    fxx = half * ((x1 - x0) + (x7 - x6)) + _F1
    fxy = half * ((y1 - y0) + (y7 - y6))
    fxz = half * ((z1 - z0) + (z7 - z6))
    fyx = half * ((x2 - x0) + (x7 - x5))
    fyy = half * ((y2 - y0) + (y7 - y5)) + _F1
    fyz = half * ((z2 - z0) + (z7 - z5))
    fzx = half * ((x4 - x0) + (x7 - x3))
    fzy = half * ((y4 - y0) + (y7 - y3))
    fzz = half * ((z4 - z0) + (z7 - z3)) + _F1

    cxx = fyy * fzz - fyz * fzy
    cxy = -(fyx * fzz - fyz * fzx)
    cxz = fyx * fzy - fyy * fzx
    det_raw = fxx * cxx + fxy * cxy + fxz * cxz

    lo = np.float32(0.1)
    hi = np.float32(10.0)
    det = det_raw
    if det < lo:
        det = lo
    elif det > hi:
        det = hi
    bulk = det - _F1 / det
    third = np.float32(1.0 / 3.0)
    je = third * bulk * bulk

    vyz = fyz - fzy
    vxz = fxz - fzx
    vxy = fxy - fyx
    matrix_norm = (
        fxx * fxx
        + fxy * fxy
        + fxz * fxz
        + fyx * fyx
        + fyy * fyy
        + fyz * fyz
        + fzx * fzx
        + fzy * fzy
        + fzz * fzz
    )
    vorticity = np.float32(2.0) * (vyz * vyz + vxz * vxz + vxy * vxy)
    d23 = det ** np.float32(2.0 / 3.0)
    se = (matrix_norm + vorticity) / d23 - np.float32(3.0)
    if se < _F0:
        se = _F0

    ej = je - cut
    if ej < _F0:
        ej = _F0
    es = se - cut
    if es < _F0:
        es = _F0
    if ej == _F0 and es == _F0:
        return _F0

    contrib = ej * ej * ej * ej + es * es * es * es
    four = np.float32(4.0)
    two = np.float32(2.0)
    dj = four * ej * ej * ej
    ds = four * es * es * es
    if det_raw > lo and det_raw < hi:
        ddet = dj * np.float32(2.0 / 3.0) * bulk * (_F1 + _F1 / (det * det)) - ds * np.float32(
            2.0 / 3.0
        ) * (matrix_norm + vorticity) / (d23 * det)
    else:
        ddet = _F0
    a = ds / d23

    cyx = -(fxy * fzz - fxz * fzy)
    cyy = fxx * fzz - fxz * fzx
    cyz = -(fxx * fzy - fxy * fzx)
    czx = fxy * fyz - fxz * fyy
    czy = -(fxx * fyz - fxz * fyx)
    czz = fxx * fyy - fxy * fyx

    gxx = half * (ddet * cxx + a * two * fxx)
    gxy = half * (ddet * cxy + a * (two * fxy + four * vxy))
    gxz = half * (ddet * cxz + a * (two * fxz + four * vxz))
    gyx = half * (ddet * cyx + a * (two * fyx - four * vxy))
    gyy = half * (ddet * cyy + a * two * fyy)
    gyz = half * (ddet * cyz + a * (two * fyz + four * vyz))
    gzx = half * (ddet * czx + a * (two * fzx - four * vxz))
    gzy = half * (ddet * czy + a * (two * fzy - four * vyz))
    gzz = half * (ddet * czz + a * two * fzz)

    gx[b, k, j, i] -= gxx + gyx + gzx
    gy[b, k, j, i] -= gxy + gyy + gzy
    gz[b, k, j, i] -= gxz + gyz + gzz

    gx[b, k, j, ip] += gxx
    gy[b, k, j, ip] += gxy
    gz[b, k, j, ip] += gxz

    gx[b, k, jp, i] += gyx
    gy[b, k, jp, i] += gyy
    gz[b, k, jp, i] += gyz

    gx[b, k, jp, ip] -= gzx
    gy[b, k, jp, ip] -= gzy
    gz[b, k, jp, ip] -= gzz

    gx[b, kp, j, i] += gzx
    gy[b, kp, j, i] += gzy
    gz[b, kp, j, i] += gzz

    gx[b, kp, j, ip] -= gyx
    gy[b, kp, j, ip] -= gyy
    gz[b, kp, j, ip] -= gyz

    gx[b, kp, jp, i] -= gxx
    gy[b, kp, jp, i] -= gxy
    gz[b, kp, jp, i] -= gxz

    gx[b, kp, jp, ip] += gxx + gyx + gzx
    gy[b, kp, jp, ip] += gxy + gyy + gzy
    gz[b, kp, jp, ip] += gxz + gyz + gzz

    return contrib


@njit(parallel=True, cache=True)
def _hex_penalty_vg_batch(xd, yd, zd, cut, pen_fac, ext_sums, values, grad):
    B, nz, ny, nx = xd.shape
    gx, gy, gz = grad[0], grad[1], grad[2]
    for b in prange(B):  # ty: ignore[not-iterable]
        total = np.float64(0.0)
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    total += _hex_cell_energy_and_scatter(
                        xd, yd, zd, b, k, j, i, nz, ny, nx, cut, gx, gy, gz
                    )
        hsum = ext_sums[b] + total
        if hsum > 0.0:
            values[b] = pen_fac * (hsum**0.25)
            if total > 0.0:
                hsum_safe = hsum if hsum > 1e-30 else 1e-30
                coef = np.float32(0.25 * pen_fac * (hsum_safe**-0.75))
                for k in range(nz):
                    for j in range(ny):
                        for i in range(nx):
                            gx[b, k, j, i] *= coef
                            gy[b, k, j, i] *= coef
                            gz[b, k, j, i] *= coef
        else:
            values[b] = _F0
            if total > 0.0:
                for k in range(nz):
                    for j in range(ny):
                        for i in range(nx):
                            gx[b, k, j, i] = _F0
                            gy[b, k, j, i] = _F0
                            gz[b, k, j, i] = _F0


@njit(parallel=True, cache=True)
def _hex_penalty_vg_slices(xd, yd, zd, cut, pen_fac, ext_sums, values, grad):
    """For small B, parallelise over k in two disjoint even/odd passes (zero contention)."""
    B, nz, ny, nx = xd.shape
    gx, gy, gz = grad[0], grad[1], grad[2]
    for b in range(B):
        k_sums = np.zeros(nz, np.float64)
        for parity in range(2):
            n_par = (nz - parity + 1) // 2
            for idx in prange(n_par):  # ty: ignore[not-iterable]
                k = parity + 2 * idx
                acc = np.float64(0.0)
                for j in range(ny):
                    for i in range(nx):
                        acc += _hex_cell_energy_and_scatter(
                            xd, yd, zd, b, k, j, i, nz, ny, nx, cut, gx, gy, gz
                        )
                k_sums[k] = acc
        total = np.float64(0.0)
        for k in range(nz):
            total += k_sums[k]
        hsum = ext_sums[b] + total
        if hsum > 0.0:
            values[b] = pen_fac * (hsum**0.25)
            if total > 0.0:
                hsum_safe = hsum if hsum > 1e-30 else 1e-30
                coef = np.float32(0.25 * pen_fac * (hsum_safe**-0.75))
                for k in prange(nz):  # ty: ignore[not-iterable]
                    for j in range(ny):
                        for i in range(nx):
                            gx[b, k, j, i] *= coef
                            gy[b, k, j, i] *= coef
                            gz[b, k, j, i] *= coef
        else:
            values[b] = _F0
            if total > 0.0:
                for k in prange(nz):  # ty: ignore[not-iterable]
                    for j in range(ny):
                        for i in range(nx):
                            gx[b, k, j, i] = _F0
                            gy[b, k, j, i] = _F0
                            gz[b, k, j, i] = _F0


def hexahedron_penalty_value_and_grad_cpu(
    xd: Tensor, yd: Tensor, zd: Tensor, cut: float, pen_fac: float, external_sums: Tensor
) -> tuple[Tensor, Tensor]:
    """Fused CPU counterpart of ``penalty_triton.penalty_value_and_grad_triton``.

    Skips cofactor and corner-scatter work for cells inside the ``cut`` deadband
    (>99% of voxels), eliminating the 80-pass PyTorch autograd backward on CPU.
    """
    b, nz, ny, nx = xd.shape
    arrs = [t.detach().contiguous().numpy() for t in (xd, yd, zd)]
    ext = external_sums.detach().to(torch.float64).broadcast_to(b).contiguous().numpy()
    values = np.empty(b, dtype=np.float32)
    grad = np.zeros((3, b, nz, ny, nx), dtype=np.float32)
    kernel = _hex_penalty_vg_batch if b >= 4 else _hex_penalty_vg_slices
    _with_threads(kernel, *arrs, np.float32(cut), np.float64(pen_fac), ext, values, grad)
    return torch.from_numpy(values), torch.from_numpy(grad)


@njit(inline="always")
def _apply_clip_scalar(val, mode, c0, c1, c2, c3):
    """mode: 0=none, 1=clamp(c0,c1), 2=AFNI incor_clipate(cbot,ctop,dbot,dtop).
    Returns (clipped_val, was_clipped_for_weight, is_live_for_grad)."""
    if mode == 0:
        return val, 0, True
    if mode == 1:
        if val < c0:
            return c0, 0, False
        if val > c1:
            return c1, 0, False
        return val, 0, True
    if val < c0:
        return c2, 1, False
    if val > c1:
        return c3, 1, False
    return val, 0, True


@njit(parallel=True, cache=True)
def _incor_eval_kernel(
    base,
    src,
    wt,
    sw_f,
    swx_f,
    swy_f,
    swxx_f,
    swyy_f,
    swxy_f,
    b_mode,
    b0,
    b1,
    b2,
    b3,
    s_mode,
    s0,
    s1,
    s2,
    s3,
    fisher_z,
    want_grad,
    out_r,
    out_g,
):
    B, V = base.shape
    for b in prange(B):  # ty: ignore[not-iterable]
        sw = sw_f[b]
        swx = swx_f[b]
        swy = swy_f[b]
        swxx = swxx_f[b]
        swyy = swyy_f[b]
        swxy = swxy_f[b]
        for v in range(V):
            wv = float(wt[b, v])
            if wv == 0.0:
                continue
            xv, nb, _ = _apply_clip_scalar(float(base[b, v]), b_mode, b0, b1, b2, b3)
            yv, ns, _ = _apply_clip_scalar(float(src[b, v]), s_mode, s0, s1, s2, s3)
            n = nb + ns
            if n == 1:
                wv *= 0.5
            elif n == 2:
                wv *= 1.0 / 3.0
            sw += wv
            wx = wv * xv
            wy = wv * yv
            swx += wx
            swy += wy
            swxx += wx * xv
            swyy += wy * yv
            swxy += wx * yv

        sw_safe = sw if sw > 1e-10 else 1e-10
        inv_sw = 1.0 / sw_safe
        xbar = swx * inv_sw
        ybar = swy * inv_sw
        vxx = swxx * inv_sw - xbar * xbar
        if vxx < 1e-20:
            vxx = 1e-20
        vyy = swyy * inv_sw - ybar * ybar
        if vyy < 1e-20:
            vyy = 1e-20
        vxy = swxy * inv_sw - xbar * ybar
        sd = math.sqrt(vxx * vyy)
        r = vxy / sd

        if fisher_z:
            rc = r
            if rc < -0.9999:
                rc = -0.9999
            elif rc > 0.9999:
                rc = 0.9999
            out_r[b] = math.atanh(rc)
        else:
            out_r[b] = r

        if want_grad:
            a = inv_sw / sd
            bb = r * inv_sw / vyy
            if fisher_z:
                if -0.9999 < r < 0.9999:
                    fz = 1.0 / (1.0 - r * r)
                    a *= fz
                    bb *= fz
                else:
                    a = 0.0
                    bb = 0.0
            for v in range(V):
                wv = float(wt[b, v])
                if wv == 0.0:
                    out_g[b, v] = _F0
                    continue
                yv, ns, live = _apply_clip_scalar(float(src[b, v]), s_mode, s0, s1, s2, s3)
                if not live:
                    out_g[b, v] = _F0
                    continue
                xv, nb, _ = _apply_clip_scalar(float(base[b, v]), b_mode, b0, b1, b2, b3)
                n = nb + ns
                if n == 1:
                    wv *= 0.5
                elif n == 2:
                    wv *= 1.0 / 3.0
                out_g[b, v] = wv * (a * (xv - xbar) - bb * (yv - ybar))


def _unpack_clip(clip: tuple[float, ...] | None) -> tuple[int, float, float, float, float]:
    if not clip:
        return 0, 0.0, 0.0, 0.0, 0.0
    if len(clip) == 2:
        return 1, float(clip[0]), float(clip[1]), 0.0, 0.0
    return 2, float(clip[0]), float(clip[1]), float(clip[2]), float(clip[3])


def incor_eval_cpu(
    base_patches: Tensor,
    source_patches: Tensor,
    weight_patches: Tensor,
    sw_fixed: Tensor,
    swx_fixed: Tensor,
    swy_fixed: Tensor,
    swxx_fixed: Tensor,
    swyy_fixed: Tensor,
    swxy_fixed: Tensor,
    base_clip: tuple[float, ...] | None,
    source_clip: tuple[float, ...] | None,
    fisher_z: bool,
    want_grad: bool,
) -> tuple[Tensor, Tensor | None]:
    """Fused CPU ``BatchIncor.evaluate`` / ``evaluate_with_grad`` (zero temp volumes)."""
    B, V = base_patches.shape
    bm, b0, b1, b2, b3 = _unpack_clip(base_clip)
    sm, s0, s1, s2, s3 = _unpack_clip(source_clip)
    out_r = np.empty(B, dtype=np.float32)
    out_g = np.empty((B, V), dtype=np.float32) if want_grad else np.empty((1, 1), dtype=np.float32)
    _with_threads(
        _incor_eval_kernel,
        base_patches.detach().contiguous().numpy(),
        source_patches.detach().contiguous().numpy(),
        weight_patches.detach().contiguous().numpy(),
        sw_fixed.detach().to(torch.float64).contiguous().numpy(),
        swx_fixed.detach().to(torch.float64).contiguous().numpy(),
        swy_fixed.detach().to(torch.float64).contiguous().numpy(),
        swxx_fixed.detach().to(torch.float64).contiguous().numpy(),
        swyy_fixed.detach().to(torch.float64).contiguous().numpy(),
        swxy_fixed.detach().to(torch.float64).contiguous().numpy(),
        bm,
        b0,
        b1,
        b2,
        b3,
        sm,
        s0,
        s1,
        s2,
        s3,
        fisher_z,
        want_grad,
        out_r,
        out_g,
    )
    return torch.from_numpy(out_r), (torch.from_numpy(out_g) if want_grad else None)


@njit(cache=True)
def _scatter_last_wins_4(f0, f1, f2, f3, idx, v0, v1, v2, v3):
    n = idx.shape[0]
    for k in range(n):
        j = idx[k]
        f0[j] = v0[k]
        f1[j] = v1[k]
        f2[j] = v2[k]
        f3[j] = v3[k]


def scatter_last_wins_cpu(
    fields: tuple[Tensor, Tensor, Tensor, Tensor],
    flat_idx: Tensor,
    vals: tuple[Tensor, Tensor, Tensor, Tensor],
) -> None:
    """Write four patch value buffers into four global volumes in lattice order.

    Bit-identical to ``_dedup_last_wins`` + four ``index_put_`` calls, without
    sorting millions of indices per checkerboard phase on the CPU.
    """
    _scatter_last_wins_4(
        fields[0].view(-1).numpy(),
        fields[1].view(-1).numpy(),
        fields[2].view(-1).numpy(),
        fields[3].view(-1).numpy(),
        flat_idx.detach().contiguous().reshape(-1).numpy(),
        vals[0].detach().contiguous().reshape(-1).numpy(),
        vals[1].detach().contiguous().reshape(-1).numpy(),
        vals[2].detach().contiguous().reshape(-1).numpy(),
        vals[3].detach().contiguous().reshape(-1).numpy(),
    )


@njit(parallel=True, cache=True)
def _slicetime_fir_cpu_numba(
    vol_in: np.ndarray,
    vol_out: np.ndarray,
    slices: np.ndarray,
    offset_0: int,
    weights: np.ndarray,
    ignore: int,
) -> None:
    """Fused detrend -> FIR shift -> clamp -> retrend -> clamp on CPU.

    Processes contiguous 32-voxel spatial tiles so DRAM reads/writes along
    ``(nt, nz, ny*nx)`` hit sequential cache lines while each voxel's time series
    stays L1-resident in float64 across detrend, shift, and retrend.
    """
    nt_total = vol_in.shape[0]
    n_vox = vol_in.shape[2]
    nt = nt_total - ignore
    n_slices = slices.shape[0]
    k_len = weights.shape[0]
    t_mean = 0.5 * (nt - 1)
    t_var = 0.0
    for t in range(nt):
        dt = t - t_mean
        t_var += dt * dt
    inv_nt = 1.0 / nt
    inv_tvar = 1.0 / t_var if t_var > 0.0 else 0.0

    tile = 32
    n_tiles = (n_vox + tile - 1) // tile
    total_tasks = n_slices * n_tiles

    for task in prange(total_tasks):  # ty: ignore[not-iterable]
        si = task // n_tiles
        ti = task - si * n_tiles
        kk = slices[si]
        v0 = ti * tile
        v1 = v0 + tile
        if v1 > n_vox:
            v1 = n_vox
        nv = v1 - v0

        tile_in = np.empty((nv, nt), dtype=np.float32)
        tile_out = np.empty((nv, nt), dtype=np.float32)
        for t in range(nt):
            t_in = ignore + t
            for dv in range(nv):
                tile_in[dv, t] = vol_in[t_in, kk, v0 + dv]

        buf = np.empty(nt, dtype=np.float64)
        for dv in range(nv):
            # 1. Copy to float64 + orig range + linear trend
            x0 = float(tile_in[dv, 0])
            orig_min = x0
            orig_max = x0
            sum_x = 0.0
            sum_tx = 0.0
            for t in range(nt):
                x = float(tile_in[dv, t])
                buf[t] = x
                if x < orig_min:
                    orig_min = x
                if x > orig_max:
                    orig_max = x
                sum_x += x
                sum_tx += (t - t_mean) * x
            mean = sum_x * inv_nt
            slope = sum_tx * inv_tvar

            # 2. Detrend + detrended range
            d0 = buf[0] - (mean + slope * (0 - t_mean))
            buf[0] = d0
            dt_min = d0
            dt_max = d0
            for t in range(1, nt):
                d = buf[t] - (mean + slope * (t - t_mean))
                buf[t] = d
                if d < dt_min:
                    dt_min = d
                if d > dt_max:
                    dt_max = d

            # 3. FIR shift + clamp + retrend + clamp
            for t in range(nt):
                s0 = t + offset_0
                acc = 0.0
                j_start = 0 if s0 >= 0 else -s0
                j_end = k_len if s0 + k_len <= nt else nt - s0
                for j in range(j_start, j_end):
                    acc += weights[j] * buf[s0 + j]
                if acc < dt_min:
                    acc = dt_min
                elif acc > dt_max:
                    acc = dt_max
                acc += mean + slope * (t - t_mean)
                if acc < orig_min:
                    acc = orig_min
                elif acc > orig_max:
                    acc = orig_max
                tile_out[dv, t] = np.float32(acc)

        for t in range(nt):
            t_out = ignore + t
            for dv in range(nv):
                vol_out[t_out, kk, v0 + dv] = tile_out[dv, t]


def slicetime_fir_cpu(
    vol_in: np.ndarray,
    vol_out: np.ndarray,
    slices: np.ndarray,
    offset_0: int,
    weights: np.ndarray,
    ignore: int,
) -> None:
    """Run fused tiled CPU FIR slice-timing correction under torch's thread cap."""
    _with_threads(
        _slicetime_fir_cpu_numba, vol_in, vol_out, slices, int(offset_0), weights, int(ignore)
    )


# ---------------------------------------------------------------------------
# blipflip: the Gauss-Newton CG matvec J^T J v for a blip pair, CPU
# ---------------------------------------------------------------------------
# The torch matvec is ~60 small calls (dense spline einsums with their permutes and
# copies, then ~10 volume-sized elementwise ops); on the CPU the call count, not the
# arithmetic, set the wall (2026-11-30 profile). Here: three separable 4-tap spline
# passes out, two voxel passes, three passes back. Each B-spline row has at most four
# nonzeros, so the taps also drop the dense contraction's work by n_knots / 4.


def spline_taps(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(first knot, 4 weights) per voxel row of a dense cubic B-spline axis matrix."""
    n_vox, n_k = B.shape
    # The tap kernels read knots start..start+3 unchecked; blipflip's axes always have
    # ceil((n - 1) / h) + 3 >= 4 knots.
    if n_k < 4:
        raise ValueError(f"need >= 4 knots per axis, got {n_k}")
    start = np.zeros(n_vox, np.int64)
    w = np.zeros((n_vox, 4), B.dtype)
    for i in range(n_vox):
        nz = np.flatnonzero(B[i])
        s = int(nz[0]) if len(nz) else 0
        s = min(s, max(0, n_k - 4))
        start[i] = s
        m = min(4, n_k - s)
        w[i, :m] = B[i, s : s + m]
    return start, w


@njit(parallel=True, cache=True)
def _taps_fwd0(src, start, w, out):  # out[Z, b, a] = sum_t w[Z, t] src[start[Z] + t, b, a]
    nz, nb, na = out.shape
    for Z in prange(nz):  # ty: ignore[not-iterable]
        s = start[Z]
        for b in range(nb):
            for a in range(na):
                out[Z, b, a] = 0
        for t in range(4):
            wt = w[Z, t]
            for b in range(nb):
                for a in range(na):
                    out[Z, b, a] += wt * src[s + t, b, a]


@njit(parallel=True, cache=True)
def _taps_fwd1(src, start, w, out):  # along dim 1
    nz, ny, na = out.shape
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for Y in range(ny):
            s = start[Y]
            for a in range(na):
                out[Z, Y, a] = 0
            for t in range(4):
                wt = w[Y, t]
                for a in range(na):
                    out[Z, Y, a] += wt * src[Z, s + t, a]


@njit(parallel=True, cache=True)
def _taps_fwd2(src, start, w, out):  # along dim 2
    nz, ny, nx = out.shape
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for Y in range(ny):
            for X in range(nx):
                s = start[X]
                out[Z, Y, X] = 0
                for t in range(4):
                    out[Z, Y, X] += w[X, t] * src[Z, Y, s + t]


@njit(parallel=True, cache=True)
def _taps_adj0(g, start, w, out):  # out[c, b, a] = sum_Z B[Z, c] g[Z, b, a]
    nzv, nb, na = g.shape
    nk = out.shape[0]
    for b in prange(nb):  # ty: ignore[not-iterable]
        for c in range(nk):
            for a in range(na):
                out[c, b, a] = 0
        for Z in range(nzv):
            s = start[Z]
            for t in range(4):
                wt = w[Z, t]
                for a in range(na):
                    out[s + t, b, a] += wt * g[Z, b, a]


@njit(parallel=True, cache=True)
def _taps_adj1(g, start, w, out):  # along dim 1
    nz, nyv, na = g.shape
    nk = out.shape[1]
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for c in range(nk):
            for a in range(na):
                out[Z, c, a] = 0
        for Y in range(nyv):
            s = start[Y]
            for t in range(4):
                wt = w[Y, t]
                for a in range(na):
                    out[Z, s + t, a] += wt * g[Z, Y, a]


@njit(parallel=True, cache=True)
def _taps_adj2(g, start, w, out):  # along dim 2
    nz, ny, nx = g.shape
    nk = out.shape[2]
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for Y in range(ny):
            for c in range(nk):
                out[Z, Y, c] = 0
            for X in range(nx):
                s = start[X]
                gx = g[Z, Y, X]
                for t in range(4):
                    out[Z, Y, s + t] += w[X, t] * gx


@njit(inline="always")
def _cdiff_line(f, i, n):
    # penalty._central_diff_batched: one-sided at the faces, central inside. The 0.5 is
    # exact in either precision.
    if i == 0:
        return f[1] - f[0]
    if i == n - 1:
        return f[n - 1] - f[n - 2]
    return (f[i + 1] - f[i - 1]) * 0.5


@njit(cache=True)
def _pair_line(f, dp, dq, half, b2, w, back, g):
    # One PE line: w = half (dp f + dq D f); back = dq w + b2 D f; g = dp w + D^T back.
    n = f.shape[0]
    if n < 2:
        for i in range(n):
            g[i] = 0
        return
    for i in range(n):
        d = _cdiff_line(f, i, n)
        w[i] = half[i] * (dp[i] * f[i] + dq[i] * d)
        back[i] = dq[i] * w[i] + b2[i] * d
    for j in range(n):
        acc = dp[j] * w[j]
        # D^T in gather form (_central_diff_pe_adjoint; interior rows are 1..n-2).
        if 1 <= j - 1 <= n - 2:
            acc += back[j - 1] * 0.5
        if 1 <= j + 1 <= n - 2:
            acc -= back[j + 1] * 0.5
        if j == 0:
            acc -= back[0]
        if j == 1:
            acc += back[0]
        if j == n - 1:
            acc += back[n - 1]
        if j == n - 2:
            acc -= back[n - 1]
        g[j] = acc


@njit(inline="always")
def _cd_rows(f, Z, Y, n, axis):
    # (lo, hi, scale) of the central difference at plane index Y (axis 1) or Z (axis 0).
    i = Y if axis == 1 else Z
    if i == 0:
        return 0, 1, 1.0
    if i == n - 1:
        return n - 2, n - 1, 1.0
    return i - 1, i + 1, 0.5


@njit(parallel=True, cache=True)
def _pair_wb_y(f, dp, dq, half, b2, w, back):  # PE along tensor dim 1, x innermost
    nz, ny, nx = f.shape
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for Y in range(ny):
            lo, hi, sc = _cd_rows(f, Z, Y, ny, 1)
            for X in range(nx):
                d = (f[Z, hi, X] - f[Z, lo, X]) * sc
                wv = half[Z, Y, X] * (dp[Z, Y, X] * f[Z, Y, X] + dq[Z, Y, X] * d)
                w[Z, Y, X] = wv
                back[Z, Y, X] = dq[Z, Y, X] * wv + b2[Z, Y, X] * d


@njit(parallel=True, cache=True)
def _pair_g_y(dp, w, back, g):
    nz, ny, nx = w.shape
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for Y in range(ny):
            for X in range(nx):
                g[Z, Y, X] = dp[Z, Y, X] * w[Z, Y, X]
            _adj_rows_y(back, g, Z, Y, ny)


@njit(inline="always")
def _adj_rows_y(back, g, Z, j, n):
    # D^T in gather form (_central_diff_pe_adjoint; interior rows are 1..n-2).
    nx = g.shape[2]
    if 1 <= j - 1 <= n - 2:
        for X in range(nx):
            g[Z, j, X] += back[Z, j - 1, X] * 0.5
    if 1 <= j + 1 <= n - 2:
        for X in range(nx):
            g[Z, j, X] -= back[Z, j + 1, X] * 0.5
    if j == 0:
        for X in range(nx):
            g[Z, j, X] -= back[Z, 0, X]
    if j == 1:
        for X in range(nx):
            g[Z, j, X] += back[Z, 0, X]
    if j == n - 1:
        for X in range(nx):
            g[Z, j, X] += back[Z, n - 1, X]
    if j == n - 2:
        for X in range(nx):
            g[Z, j, X] -= back[Z, n - 1, X]


def _pair_voxels_y(f, dp, dq, half, b2, g, w, back):
    _pair_wb_y(f, dp, dq, half, b2, w, back)
    _pair_g_y(dp, w, back, g)


def _pair_voxels_z(f, dp, dq, half, b2, g, w, back):
    # PE along tensor dim 0: the y kernels on the (y, z, x) view (strided, but rare).
    v = [a.transpose(1, 0, 2) for a in (f, dp, dq, half, b2, g, w, back)]
    _pair_wb_y(v[0], v[1], v[2], v[3], v[4], v[6], v[7])
    _pair_g_y(v[1], v[6], v[7], v[5])


@njit(parallel=True, cache=True)
def _pair_voxels_x_kernel(f, dp, dq, half, b2, g):  # PE along tensor dim 2
    nz, ny, nx = f.shape
    for Z in prange(nz):  # ty: ignore[not-iterable]
        w = np.empty(nx, f.dtype)
        back = np.empty(nx, f.dtype)
        for Y in range(ny):
            _pair_line(f[Z, Y], dp[Z, Y], dq[Z, Y], half[Z, Y], b2[Z, Y], w, back, g[Z, Y])


def _pair_voxels_x(f, dp, dq, half, b2, g, w, back):  # PE along x: lines are contiguous
    _pair_voxels_x_kernel(f, dp, dq, half, b2, g)


_PAIR_VOXELS = (_pair_voxels_z, _pair_voxels_y, _pair_voxels_x)


@njit(inline="always")
def _cd_index(i, n):
    # (lo, hi, scale) of penalty._central_diff_batched at index i of n.
    if i == 0:
        return 0, 1, 1.0
    if i == n - 1:
        return n - 2, n - 1, 1.0
    return i - 1, i + 1, 0.5


@njit(inline="always")
def _cd_adj_weights(j, n):
    # Weights of back[j-1], back[j+1], back[0], back[n-1] in (D^T back)[j], the gather
    # form of _central_diff_pe_adjoint (interior rows are 1..n-2).
    wm = 0.5 if 1 <= j - 1 <= n - 2 else 0.0
    wp = -0.5 if 1 <= j + 1 <= n - 2 else 0.0
    w0 = (-1.0 if j == 0 else 0.0) + (1.0 if j == 1 else 0.0)
    wn = (1.0 if j == n - 1 else 0.0) + (-1.0 if j == n - 2 else 0.0)
    return wm, wp, w0, wn


@njit(parallel=True, cache=True)
def _pair_slab_y(t2, sx, wx, a, b, cc, a1):
    """Per z slice, PE along y: f = x-expansion of t2, then
    g = a f + b D f + D^T (b f + cc D f), then the x adjoint into a1. The slice stays
    in cache; only t2, the three weights and a1 cross memory."""
    nz, ny, nx = a.shape
    kx = t2.shape[2]
    for Z in prange(nz):  # ty: ignore[not-iterable]
        fs = np.empty((ny, nx), a.dtype)
        bk = np.empty((ny, nx), a.dtype)
        gs = np.empty((ny, nx), a.dtype)
        for Y in range(ny):
            for X in range(nx):
                s = sx[X]
                fs[Y, X] = (wx[X, 0] * t2[Z, Y, s] + wx[X, 1] * t2[Z, Y, s + 1]
                            + wx[X, 2] * t2[Z, Y, s + 2] + wx[X, 3] * t2[Z, Y, s + 3])  # fmt: skip
        for Y in range(ny):
            lo, hi, sc = _cd_index(Y, ny)
            for X in range(nx):
                d = (fs[hi, X] - fs[lo, X]) * sc
                bk[Y, X] = b[Z, Y, X] * fs[Y, X] + cc[Z, Y, X] * d
                gs[Y, X] = a[Z, Y, X] * fs[Y, X] + b[Z, Y, X] * d
        for Y in range(ny):
            wm, wp, w0, wn = _cd_adj_weights(Y, ny)
            ym, yp = max(Y - 1, 0), min(Y + 1, ny - 1)
            for X in range(nx):
                gs[Y, X] += wm * bk[ym, X] + wp * bk[yp, X] + w0 * bk[0, X] + wn * bk[ny - 1, X]
        for Y in range(ny):
            for c in range(kx):
                a1[Z, Y, c] = 0
            for X in range(nx):
                s = sx[X]
                g = gs[Y, X]
                a1[Z, Y, s] += wx[X, 0] * g
                a1[Z, Y, s + 1] += wx[X, 1] * g
                a1[Z, Y, s + 2] += wx[X, 2] * g
                a1[Z, Y, s + 3] += wx[X, 3] * g


@njit(parallel=True, cache=True)
def _pair_slab_x(t2, sx, wx, a, b, cc, a1):
    """As :func:`_pair_slab_y`, PE along x (the differences run along each row)."""
    nz, ny, nx = a.shape
    kx = t2.shape[2]
    for Z in prange(nz):  # ty: ignore[not-iterable]
        fr = np.empty(nx, a.dtype)
        bk = np.empty(nx, a.dtype)
        gr = np.empty(nx, a.dtype)
        for Y in range(ny):
            for X in range(nx):
                s = sx[X]
                fr[X] = (wx[X, 0] * t2[Z, Y, s] + wx[X, 1] * t2[Z, Y, s + 1]
                         + wx[X, 2] * t2[Z, Y, s + 2] + wx[X, 3] * t2[Z, Y, s + 3])  # fmt: skip
            for X in range(nx):
                lo, hi, sc = _cd_index(X, nx)
                d = (fr[hi] - fr[lo]) * sc
                bk[X] = b[Z, Y, X] * fr[X] + cc[Z, Y, X] * d
                gr[X] = a[Z, Y, X] * fr[X] + b[Z, Y, X] * d
            for X in range(nx):
                wm, wp, w0, wn = _cd_adj_weights(X, nx)
                gr[X] += (wm * bk[max(X - 1, 0)] + wp * bk[min(X + 1, nx - 1)]
                          + w0 * bk[0] + wn * bk[nx - 1])  # fmt: skip
            for c in range(kx):
                a1[Z, Y, c] = 0
            for X in range(nx):
                s = sx[X]
                g = gr[X]
                a1[Z, Y, s] += wx[X, 0] * g
                a1[Z, Y, s + 1] += wx[X, 1] * g
                a1[Z, Y, s + 2] += wx[X, 2] * g
                a1[Z, Y, s + 3] += wx[X, 3] * g


def pair_weights(dp, dq, half, b2):
    """(a, b, cc) of the pair's data block in symmetric form, from P0-P1, Q0-Q1, the data
    weight / 2 and the summed barrier weight: with w = half (dp f + dq D f),
    dp w + D^T (dq w + b2 D f) = a f + b D f + D^T (b f + cc D f)."""
    a = half * dp * dp
    b = half * dp * dq
    cc = half * dq * dq + b2
    return a, b, cc


def blip_pair_normal_slab_cpu(c, taps, a, b, cc, td, bufs):
    """:func:`blip_pair_normal_cpu` with the symmetric weights and the x passes fused
    per z slice (PE along y or x). ``bufs`` = ``(t1 (nz,ky,kx), t2 (nz,ny,kx),
    a1 (nz,ny,kx), a2 (nz,ky,kx))``."""
    (sz, wz), (sy, wy), (sx, wx) = taps
    t1, t2, a1, a2 = bufs
    out = np.empty_like(c)
    with numba_threads():
        _taps_fwd0(c, sz, wz, t1)
        _taps_fwd1(t1, sy, wy, t2)
        (_pair_slab_y if td == 1 else _pair_slab_x)(t2, sx, wx, a, b, cc, a1)
        _taps_adj1(a1, sy, wy, a2)
        _taps_adj0(a2, sz, wz, out)
    return out


def blip_pair_normal_cpu(c, taps, dp, dq, half, b2, td, bufs):
    """Data block of the blip-pair J^T J on the knot grid: B^T (pair operator) B c.

    ``taps`` = ((start, w) for z, y, x), ``bufs`` = preallocated
    ``(t1 (nz,ky,kx), t2 (nz,ny,kx), f, g, w, back (nz,ny,nx), a1 (nz,ny,kx),
    a2 (nz,ky,kx))``; returns a new (kz, ky, kx) array.
    """
    (sz, wz), (sy, wy), (sx, wx) = taps
    t1, t2, f, g, w, back, a1, a2 = bufs
    out = np.empty_like(c)
    with numba_threads():
        _taps_fwd0(c, sz, wz, t1)
        _taps_fwd1(t1, sy, wy, t2)
        _taps_fwd2(t2, sx, wx, f)
        _PAIR_VOXELS[td](f, dp, dq, half, b2, g, w, back)
        _taps_adj2(g, sx, wx, a1)
        _taps_adj1(a1, sy, wy, a2)
        _taps_adj0(a2, sz, wz, out)
    return out


# --- the whole Gauss-Newton CG solve for a blip pair, one compiled call -------------
# Per CG iteration the torch loop paid ~1 ms of glue around ~1.5 ms of kernels (penalty
# einsums, reshapes, float64 dots, vector updates). Here the loop, the penalty (banded
# 1-D Gram stencils on the knot grid) and the dots run compiled; only the data block
# kernels above open parallel regions.


def band_diagonals(K: np.ndarray, hw: int) -> np.ndarray:
    """(2 hw + 1, n) diagonals of a banded square matrix: D[hw + d, A] = K[A, A + d]."""
    n = K.shape[0]
    D = np.zeros((2 * hw + 1, n), K.dtype)
    for d in range(-hw, hw + 1):
        lo, hi = max(0, -d), min(n, n - d)
        D[hw + d, lo:hi] = K[np.arange(lo, hi), np.arange(lo, hi) + d]
    return D


@njit(parallel=True, cache=True)
def _bandd0(src, D, out):  # out[A] = sum_d D[d, A] src[A + d - hw], along dim 0
    n0, n1, n2 = src.shape
    hw = (D.shape[0] - 1) // 2
    for A in prange(n0):  # ty: ignore[not-iterable]
        for b in range(n1):
            for a in range(n2):
                out[A, b, a] = 0
        for d in range(-hw, hw + 1):
            C = A + d
            if 0 <= C < n0:
                k = D[hw + d, A]
                for b in range(n1):
                    for a in range(n2):
                        out[A, b, a] += k * src[C, b, a]


@njit(parallel=True, cache=True)
def _bandd1(src, D, out):  # along dim 1
    n0, n1, n2 = src.shape
    hw = (D.shape[0] - 1) // 2
    for Z in prange(n0):  # ty: ignore[not-iterable]
        for A in range(n1):
            for a in range(n2):
                out[Z, A, a] = 0
            for d in range(-hw, hw + 1):
                C = A + d
                if 0 <= C < n1:
                    k = D[hw + d, A]
                    for a in range(n2):
                        out[Z, A, a] += k * src[Z, C, a]


@njit(parallel=True, cache=True)
def _bandd2(src, D, out):  # along dim 2: diagonal by diagonal, contiguous inner loops
    n0, n1, n2 = src.shape
    hw = (D.shape[0] - 1) // 2
    for Z in prange(n0):  # ty: ignore[not-iterable]
        for Y in range(n1):
            for A in range(n2):
                out[Z, Y, A] = 0
            for d in range(-hw, hw + 1):
                lo, hi = max(0, -d), min(n2, n2 - d)
                for A in range(lo, hi):
                    out[Z, Y, A] += D[hw + d, A] * src[Z, Y, A + d]


@njit(parallel=True, cache=True)
def _to_xfirst(c, out):  # out[a, Z, Y] = c[Z, Y, a]
    n0, n1, n2 = c.shape
    for a in prange(n2):  # ty: ignore[not-iterable]
        for Z in range(n0):
            for Y in range(n1):
                out[a, Z, Y] = c[Z, Y, a]


@njit(parallel=True, cache=True)
def _from_xfirst(t, out):  # out[Z, Y, a] = t[a, Z, Y]
    n2, n0, n1 = t.shape
    for Z in prange(n0):  # ty: ignore[not-iterable]
        for Y in range(n1):
            for a in range(n2):
                out[Z, Y, a] = t[a, Z, Y]


@njit(cache=True)
def _kron_penalty(c, dz, dy, dx, w, t1, t2, m, tmp, out):
    """sum_t w_t (Kz (x) Ky (x) Kx) c with the factors as diagonals (band_diagonals) and
    stacked as in blipflip._KronSum: every x factor, the y factors a term uses, the
    weighted sum per z factor, then the z factors."""
    nzu, nyu, nxu = w.shape
    # The x factors through an x-first copy: a band along the last axis runs on short
    # rows, where loop setup outweighs the arithmetic (0.8 ms against 0.07 ms on axis 0).
    n0, n1, n2 = c.shape
    ct = np.empty((n2, n0, n1), c.dtype)
    rt = np.empty((n2, n0, n1), c.dtype)
    _to_xfirst(c, ct)
    for i in range(nxu):
        _bandd0(ct, dx[i], rt)
        _from_xfirst(rt, t1[i])
    for j in range(nyu):
        for i in range(nxu):
            used = False
            for k in range(nzu):
                used = used or w[k, j, i] != 0
            if used:
                _bandd1(t1[i], dy[j], t2[j, i])
    of = out.ravel()
    mf = m.ravel()
    tf = tmp.ravel()
    of[:] = 0
    for k in range(nzu):
        mf[:] = 0
        for j in range(nyu):
            for i in range(nxu):
                wt = w[k, j, i]
                if wt != 0:
                    sf = t2[j, i].ravel()
                    for q in range(mf.size):
                        mf[q] += wt * sf[q]
        _bandd0(m, dz[k], tmp)
        for q in range(of.size):
            of[q] += tf[q]


@njit(cache=True)
def _dot64(x, y):
    xf, yf = x.ravel(), y.ravel()
    acc = 0.0
    for i in range(xf.size):
        acc += np.float64(xf[i]) * np.float64(yf[i])
    return acc


@njit(cache=True)
def _pair_matvec(p, taps_s, taps_w, a, b, cc, td, t1, t2, a1, a2, pen, kz, ky, kx, w,
                 kt1, kt2, km, ktmp, lam, ridge, out):  # fmt: skip
    _taps_fwd0(p, taps_s[0], taps_w[0], t1)
    _taps_fwd1(t1, taps_s[1], taps_w[1], t2)
    if td == 1:
        _pair_slab_y(t2, taps_s[2], taps_w[2], a, b, cc, a1)
    else:
        _pair_slab_x(t2, taps_s[2], taps_w[2], a, b, cc, a1)
    _taps_adj1(a1, taps_s[1], taps_w[1], a2)
    _taps_adj0(a2, taps_s[0], taps_w[0], out)
    if lam != 0:
        _kron_penalty(p, kz, ky, kx, w, kt1, kt2, km, ktmp, pen)
        # torch: (data + lam * penalty) + 1e-8 * v, each op rounding in float32
        out += lam * pen
    out += ridge * p


@njit(cache=True)
def _cg_pair(bvec, max_iter, tol, taps_s, taps_w, a, b, cc, td, t1, t2, a1, a2, pen,
             kz, ky, kx, w, kt1, kt2, km, ktmp, lam, ridge):  # fmt: skip
    # blipflip._cg_solve step for step: x0 = 0, float64 inner products, updates in the
    # vectors' dtype (alpha and beta rounded to it first, as torch's .to(dt) does).
    x = np.zeros_like(bvec)
    r = bvec.copy()
    p = r.copy()
    ap = np.empty_like(bvec)
    rs = _dot64(r, r)
    rs0 = rs
    if rs0 <= 0:
        return x, 0
    for it in range(max_iter):
        _pair_matvec(p, taps_s, taps_w, a, b, cc, td, t1, t2, a1, a2, pen, kz, ky, kx, w,
                     kt1, kt2, km, ktmp, lam, ridge, ap)  # fmt: skip
        alpha = bvec.dtype.type(rs / max(_dot64(p, ap), 1e-30))
        x += alpha * p
        r -= alpha * ap
        rs_new = _dot64(r, r)
        if rs_new <= tol * tol * rs0:
            return x, it + 1
        beta = bvec.dtype.type(rs_new / rs)
        p[:] = r + beta * p
        rs = rs_new
    return x, max_iter


def build_knot_ranges(start: np.ndarray, n_knots: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-knot contiguous voxel intervals ``(v_lo[c], v_hi[c])`` for branchless gather adjoints."""
    n_vox = int(start.shape[0])
    v_lo = np.full(n_knots, n_vox, dtype=np.int32)
    v_hi = np.zeros(n_knots, dtype=np.int32)
    for v in range(n_vox):
        s = int(start[v])
        for o in range(4):
            c = s + o
            if v < v_lo[c]:
                v_lo[c] = v
            if v + 1 > v_hi[c]:
                v_hi[c] = v + 1
    return v_lo, v_hi


@njit(parallel=True, cache=True)
def _spline_field_fused_cpu(c, sz, wz, sy, wy, sx, wx, out):  # pragma: no cover - compiled
    """4-tap separable cubic B-spline expansion ``(kz,ky,kx) -> (nz,ny,nx)`` in one prange(nz)."""
    nz, ny, nx = out.shape
    _, ky, kx = c.shape
    for Z in prange(nz):  # ty: ignore[not-iterable]
        s0 = sz[Z]
        w0, w1, w2, w3 = wz[Z, 0], wz[Z, 1], wz[Z, 2], wz[Z, 3]
        tz = np.empty((ky, kx), c.dtype)
        for Y in range(ky):
            for X in range(kx):
                tz[Y, X] = (
                    w0 * c[s0, Y, X]
                    + w1 * c[s0 + 1, Y, X]
                    + w2 * c[s0 + 2, Y, X]
                    + w3 * c[s0 + 3, Y, X]
                )
        row_t2 = np.empty(kx, c.dtype)
        for Y in range(ny):
            sy0 = sy[Y]
            wy0, wy1, wy2, wy3 = wy[Y, 0], wy[Y, 1], wy[Y, 2], wy[Y, 3]
            for ck in range(kx):
                row_t2[ck] = (
                    wy0 * tz[sy0, ck]
                    + wy1 * tz[sy0 + 1, ck]
                    + wy2 * tz[sy0 + 2, ck]
                    + wy3 * tz[sy0 + 3, ck]
                )
            for X in range(nx):
                sx0 = sx[X]
                out[Z, Y, X] = (
                    wx[X, 0] * row_t2[sx0]
                    + wx[X, 1] * row_t2[sx0 + 1]
                    + wx[X, 2] * row_t2[sx0 + 2]
                    + wx[X, 3] * row_t2[sx0 + 3]
                )


@njit(parallel=True, cache=True)
def _spline_adj_xy_cpu(g, sy, wy, sx, wx, vx_lo, vx_hi, a2):  # pragma: no cover - compiled
    """X+Y 4-tap adjoint ``(nz,ny,nx) -> (nz,ky,kx)`` in one prange(nz)."""
    nz, ny, nx = g.shape
    _, ky, kx = a2.shape
    zero = g.dtype.type(0.0)
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for cy in range(ky):
            for cx in range(kx):
                a2[Z, cy, cx] = zero
        for Y in range(ny):
            sy0 = sy[Y]
            wy0, wy1, wy2, wy3 = wy[Y, 0], wy[Y, 1], wy[Y, 2], wy[Y, 3]
            for c in range(kx):
                xl = vx_lo[c]
                xh = vx_hi[c]
                acc = zero
                for X in range(xl, xh):
                    acc += wx[X, c - sx[X]] * g[Z, Y, X]
                a2[Z, sy0, c] += wy0 * acc
                a2[Z, sy0 + 1, c] += wy1 * acc
                a2[Z, sy0 + 2, c] += wy2 * acc
                a2[Z, sy0 + 3, c] += wy3 * acc


def spline_field_cpu(c: torch.Tensor, taps) -> torch.Tensor:
    """Fast CPU 4-tap B-spline field expansion matching ``SplineFieldBasis.field``."""
    (sz, wz), (sy, wy), (sx, wx) = taps
    nz, ny, nx = sz.shape[0], sy.shape[0], sx.shape[0]
    cn = np.ascontiguousarray(c.detach().numpy())
    out = np.empty((nz, ny, nx), dtype=cn.dtype)
    with numba_threads():
        _spline_field_fused_cpu(cn, sz, wz, sy, wy, sx, wx, out)
    return torch.from_numpy(out)


def spline_field_adjoint_cpu(g: torch.Tensor, taps, knot_ranges, coeff_shape) -> torch.Tensor:
    """Fast CPU 4-tap B-spline adjoint matching ``SplineFieldBasis.field_adjoint``."""
    (sz, wz), (sy, wy), (sx, wx) = taps
    vx_lo, vx_hi = knot_ranges[2]
    kz, ky, kx = coeff_shape
    gn = np.ascontiguousarray(g.detach().numpy())
    nz = gn.shape[0]
    a2 = np.empty((nz, ky, kx), dtype=gn.dtype)
    out = np.empty((kz, ky, kx), dtype=gn.dtype)
    with numba_threads():
        _spline_adj_xy_cpu(gn, sy, wy, sx, wx, vx_lo, vx_hi, a2)
        _taps_adj0(a2, sz, wz, out)
    return torch.from_numpy(out)


@njit(parallel=True, cache=True)
def _compute_active_spans_y(a, b, cc):  # pragma: no cover - compiled
    """Exact per-(Z, Y) active X spans for PE=y, dilated by +-1 in Y for D_y / D_y^T."""
    nz, ny, nx = a.shape
    raw_lo = np.full((nz, ny), nx, np.int32)
    raw_hi = np.zeros((nz, ny), np.int32)
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for Y in range(ny):
            lo = nx
            hi = 0
            for X in range(nx):
                if a[Z, Y, X] != 0.0 or b[Z, Y, X] != 0.0 or cc[Z, Y, X] != 0.0:
                    if X < lo:
                        lo = X
                    hi = X + 1
            raw_lo[Z, Y] = lo
            raw_hi[Z, Y] = hi
    fs_lo = np.full((nz, ny), nx, np.int32)
    fs_hi = np.zeros((nz, ny), np.int32)
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for Y in range(ny):
            lo = raw_lo[Z, Y]
            hi = raw_hi[Z, Y]
            if Y > 0:
                if raw_lo[Z, Y - 1] < lo:
                    lo = raw_lo[Z, Y - 1]
                if raw_hi[Z, Y - 1] > hi:
                    hi = raw_hi[Z, Y - 1]
            if Y + 1 < ny:
                if raw_lo[Z, Y + 1] < lo:
                    lo = raw_lo[Z, Y + 1]
                if raw_hi[Z, Y + 1] > hi:
                    hi = raw_hi[Z, Y + 1]
            fs_lo[Z, Y] = lo
            fs_hi[Z, Y] = hi
    return raw_lo, raw_hi, fs_lo, fs_hi


@njit(parallel=True, cache=True)
def _compute_active_spans_x(a, b, cc):  # pragma: no cover - compiled
    """Exact per-(Z, Y) active X spans for PE=x, dilated by +-1 in X for D_x / D_x^T."""
    nz, ny, nx = a.shape
    raw_lo = np.full((nz, ny), nx, np.int32)
    raw_hi = np.zeros((nz, ny), np.int32)
    fs_lo = np.full((nz, ny), nx, np.int32)
    fs_hi = np.zeros((nz, ny), np.int32)
    for Z in prange(nz):  # ty: ignore[not-iterable]
        for Y in range(ny):
            lo = nx
            hi = 0
            for X in range(nx):
                if a[Z, Y, X] != 0.0 or b[Z, Y, X] != 0.0 or cc[Z, Y, X] != 0.0:
                    if X < lo:
                        lo = X
                    hi = X + 1
            raw_lo[Z, Y] = lo
            raw_hi[Z, Y] = hi
            if lo < hi:
                fs_lo[Z, Y] = lo - 1 if lo > 0 else 0
                fs_hi[Z, Y] = hi + 1 if hi < nx else nx
    return raw_lo, raw_hi, fs_lo, fs_hi


@njit(parallel=True, cache=True)
def _data_fused_y(
    p,
    sz,
    wz,
    sy,
    wy,
    sx,
    wx,
    vx_lo,
    vx_hi,
    a,
    b,
    cc,
    raw_lo,
    raw_hi,
    fs_lo,
    fs_hi,
    fs_all,
    bk_all,
    tz_all,
    row_t2_all,
    row_g_all,
    a2,
):  # pragma: no cover - compiled
    """Fused fwd0 + fwd1 + fwd2 + PE=y pair op + branchless adj2 + adj1 in one prange(nz)."""
    nz, ny, nx = a.shape
    _, ky, kx = p.shape
    zero = p.dtype.type(0.0)
    for Z in prange(nz):  # ty: ignore[not-iterable]
        y0 = ny
        y1 = 0
        xmin = nx
        xmax = 0
        for Y in range(ny):
            xl = fs_lo[Z, Y]
            xh = fs_hi[Z, Y]
            if xl < xh:
                if Y < y0:
                    y0 = Y
                y1 = Y + 1
                if xl < xmin:
                    xmin = xl
                if xh > xmax:
                    xmax = xh
        for cy in range(ky):
            for cx in range(kx):
                a2[Z, cy, cx] = zero
        if y0 >= y1:
            continue
        cy_lo = sy[y0]
        cy_hi = sy[y1 - 1] + 4
        s0 = sz[Z]
        w0, w1, w2, w3 = wz[Z, 0], wz[Z, 1], wz[Z, 2], wz[Z, 3]
        for cy in range(cy_lo, cy_hi):
            for cx in range(kx):
                tz_all[Z, cy, cx] = (
                    w0 * p[s0, cy, cx]
                    + w1 * p[s0 + 1, cy, cx]
                    + w2 * p[s0 + 2, cy, cx]
                    + w3 * p[s0 + 3, cy, cx]
                )
        # Zero bk_all on the padded active bounding box so reused scratch never leaks stale rows.
        by0 = y0 - 1 if y0 > 0 else 0
        by1 = y1 + 1 if y1 < ny else ny
        for Y in range(by0, by1):
            for X in range(xmin, xmax):
                bk_all[Z, Y, X] = zero
        for Y in range(y0, y1):
            x0 = fs_lo[Z, Y]
            x1 = fs_hi[Z, Y]
            if x0 >= x1:
                continue
            sy0 = sy[Y]
            wy0, wy1, wy2, wy3 = wy[Y, 0], wy[Y, 1], wy[Y, 2], wy[Y, 3]
            c_lo = sx[x0]
            c_hi = sx[x1 - 1] + 4
            for c in range(c_lo, c_hi):
                row_t2_all[Z, c] = (
                    wy0 * tz_all[Z, sy0, c]
                    + wy1 * tz_all[Z, sy0 + 1, c]
                    + wy2 * tz_all[Z, sy0 + 2, c]
                    + wy3 * tz_all[Z, sy0 + 3, c]
                )
            for X in range(x0, x1):
                sx0 = sx[X]
                fs_all[Z, Y, X] = (
                    wx[X, 0] * row_t2_all[Z, sx0]
                    + wx[X, 1] * row_t2_all[Z, sx0 + 1]
                    + wx[X, 2] * row_t2_all[Z, sx0 + 2]
                    + wx[X, 3] * row_t2_all[Z, sx0 + 3]
                )
        for Y in range(y0, y1):
            x0 = raw_lo[Z, Y]
            x1 = raw_hi[Z, Y]
            if x0 >= x1:
                continue
            lo, hi, sc = _cd_index(Y, ny)
            for X in range(x0, x1):
                d = (fs_all[Z, hi, X] - fs_all[Z, lo, X]) * sc
                bk_all[Z, Y, X] = b[Z, Y, X] * fs_all[Z, Y, X] + cc[Z, Y, X] * d
        for Y in range(y0, y1):
            x0 = fs_lo[Z, Y]
            x1 = fs_hi[Z, Y]
            if x0 >= x1:
                continue
            lo, hi, sc = _cd_index(Y, ny)
            wm, wp, w0c, wnc = _cd_adj_weights(Y, ny)
            ym, yp = max(Y - 1, 0), min(Y + 1, ny - 1)
            for X in range(x0, x1):
                d = (fs_all[Z, hi, X] - fs_all[Z, lo, X]) * sc
                row_g_all[Z, X] = (
                    a[Z, Y, X] * fs_all[Z, Y, X]
                    + b[Z, Y, X] * d
                    + wm * bk_all[Z, ym, X]
                    + wp * bk_all[Z, yp, X]
                    + w0c * bk_all[Z, 0, X]
                    + wnc * bk_all[Z, ny - 1, X]
                )
            c_lo = sx[x0]
            c_hi = sx[x1 - 1] + 4
            sy0 = sy[Y]
            wy0, wy1, wy2, wy3 = wy[Y, 0], wy[Y, 1], wy[Y, 2], wy[Y, 3]
            for c in range(c_lo, c_hi):
                xl = vx_lo[c]
                if xl < x0:
                    xl = x0
                xh = vx_hi[c]
                if xh > x1:
                    xh = x1
                acc = zero
                for X in range(xl, xh):
                    acc += wx[X, c - sx[X]] * row_g_all[Z, X]
                a2[Z, sy0, c] += wy0 * acc
                a2[Z, sy0 + 1, c] += wy1 * acc
                a2[Z, sy0 + 2, c] += wy2 * acc
                a2[Z, sy0 + 3, c] += wy3 * acc


@njit(parallel=True, cache=True)
def _data_fused_x(
    p,
    sz,
    wz,
    sy,
    wy,
    sx,
    wx,
    vx_lo,
    vx_hi,
    a,
    b,
    cc,
    raw_lo,
    raw_hi,
    fs_lo,
    fs_hi,
    tz_all,
    row_t2_all,
    row_f_all,
    row_bk_all,
    row_g_all,
    a2,
):  # pragma: no cover - compiled
    """Fused fwd0 + fwd1 + fwd2 + PE=x pair op + branchless adj2 + adj1 in one prange(nz)."""
    nz, ny, nx = a.shape
    _, ky, kx = p.shape
    zero = p.dtype.type(0.0)
    for Z in prange(nz):  # ty: ignore[not-iterable]
        y0 = ny
        y1 = 0
        for Y in range(ny):
            if fs_lo[Z, Y] < fs_hi[Z, Y]:
                if Y < y0:
                    y0 = Y
                y1 = Y + 1
        for cy in range(ky):
            for cx in range(kx):
                a2[Z, cy, cx] = zero
        if y0 >= y1:
            continue
        cy_lo = sy[y0]
        cy_hi = sy[y1 - 1] + 4
        s0 = sz[Z]
        w0, w1, w2, w3 = wz[Z, 0], wz[Z, 1], wz[Z, 2], wz[Z, 3]
        for cy in range(cy_lo, cy_hi):
            for cx in range(kx):
                tz_all[Z, cy, cx] = (
                    w0 * p[s0, cy, cx]
                    + w1 * p[s0 + 1, cy, cx]
                    + w2 * p[s0 + 2, cy, cx]
                    + w3 * p[s0 + 3, cy, cx]
                )
        for Y in range(y0, y1):
            x0 = fs_lo[Z, Y]
            x1 = fs_hi[Z, Y]
            if x0 >= x1:
                continue
            rx0 = raw_lo[Z, Y]
            rx1 = raw_hi[Z, Y]
            sy0 = sy[Y]
            wy0, wy1, wy2, wy3 = wy[Y, 0], wy[Y, 1], wy[Y, 2], wy[Y, 3]
            c_lo = sx[x0]
            c_hi = sx[x1 - 1] + 4
            for c in range(c_lo, c_hi):
                row_t2_all[Z, c] = (
                    wy0 * tz_all[Z, sy0, c]
                    + wy1 * tz_all[Z, sy0 + 1, c]
                    + wy2 * tz_all[Z, sy0 + 2, c]
                    + wy3 * tz_all[Z, sy0 + 3, c]
                )
            bx0 = x0 - 1 if x0 > 0 else 0
            bx1 = x1 + 1 if x1 < nx else nx
            for X in range(bx0, bx1):
                row_bk_all[Z, X] = zero
            for X in range(x0, x1):
                sx0 = sx[X]
                row_f_all[Z, X] = (
                    wx[X, 0] * row_t2_all[Z, sx0]
                    + wx[X, 1] * row_t2_all[Z, sx0 + 1]
                    + wx[X, 2] * row_t2_all[Z, sx0 + 2]
                    + wx[X, 3] * row_t2_all[Z, sx0 + 3]
                )
            for X in range(rx0, rx1):
                lo, hi, sc = _cd_index(X, nx)
                d = (row_f_all[Z, hi] - row_f_all[Z, lo]) * sc
                row_bk_all[Z, X] = b[Z, Y, X] * row_f_all[Z, X] + cc[Z, Y, X] * d
            for X in range(x0, x1):
                lo, hi, sc = _cd_index(X, nx)
                d = (row_f_all[Z, hi] - row_f_all[Z, lo]) * sc
                wm, wp, w0c, wnc = _cd_adj_weights(X, nx)
                xm = X - 1 if X > 0 else 0
                xp = X + 1 if X + 1 < nx else nx - 1
                row_g_all[Z, X] = (
                    a[Z, Y, X] * row_f_all[Z, X]
                    + b[Z, Y, X] * d
                    + wm * row_bk_all[Z, xm]
                    + wp * row_bk_all[Z, xp]
                    + w0c * row_bk_all[Z, 0]
                    + wnc * row_bk_all[Z, nx - 1]
                )
            for c in range(c_lo, c_hi):
                xl = vx_lo[c]
                if xl < x0:
                    xl = x0
                xh = vx_hi[c]
                if xh > x1:
                    xh = x1
                acc = zero
                for X in range(xl, xh):
                    acc += wx[X, c - sx[X]] * row_g_all[Z, X]
                a2[Z, sy0, c] += wy0 * acc
                a2[Z, sy0 + 1, c] += wy1 * acc
                a2[Z, sy0 + 2, c] += wy2 * acc
                a2[Z, sy0 + 3, c] += wy3 * acc


@njit(parallel=True, fastmath=True, cache=True)
def _y_band_par(tx_list, dy, tk, tj, ti, tw, kz_in):  # pragma: no cover - compiled
    nzu, kz, ky, kx = kz_in.shape
    bw = dy.shape[1]
    hw = (bw - 1) // 2
    nt = tk.shape[0]
    zero = kz_in.dtype.type(0.0)
    for Z in prange(kz):  # ty: ignore[not-iterable]
        for k in range(nzu):
            for Y in range(ky):
                for A in range(kx):
                    kz_in[k, Z, Y, A] = zero
        for t in range(nt):
            k = tk[t]
            j = tj[t]
            i = ti[t]
            wt = tw[t]
            for di in range(bw):
                d = di - hw
                ylo = 0 if d >= 0 else -d
                yhi = ky - d if d >= 0 else ky
                for Y in range(ylo, yhi):
                    kv = wt * dy[j, di, Y]
                    sy = Y + d
                    for A in range(kx):
                        kz_in[k, Z, Y, A] += kv * tx_list[i, Z, sy, A]


@njit(cache=True)
def _kron_hybrid(
    c, kz_m, dy, kx_t, tk, tj, ti, tw, tx_list, kz_in, out
):  # pragma: no cover - compiled
    """Exact Kronecker penalty via CBLAS GEMM on x/z and banded y (4x-40x faster than _kron_penalty)."""
    kz, ky, kx = c.shape
    nzu = kz_m.shape[0]
    nxu = kx_t.shape[0]
    c2d = np.ascontiguousarray(c).reshape(kz * ky, kx)
    for i in range(nxu):
        tx_list[i] = (c2d @ kx_t[i]).reshape(kz, ky, kx)
    if kz * ky * kx >= 12000:
        _y_band_par(tx_list, dy, tk, tj, ti, tw, kz_in)
    else:
        bw = dy.shape[1]
        hw = (bw - 1) // 2
        nt = tk.shape[0]
        kz_in[:] = 0
        for Z in range(kz):
            for t in range(nt):
                k = tk[t]
                j = tj[t]
                i = ti[t]
                wt = tw[t]
                for di in range(bw):
                    d = di - hw
                    ylo = 0 if d >= 0 else -d
                    yhi = ky - d if d >= 0 else ky
                    for Y in range(ylo, yhi):
                        kv = wt * dy[j, di, Y]
                        sy = Y + d
                        for A in range(kx):
                            kz_in[k, Z, Y, A] += kv * tx_list[i, Z, sy, A]
    out2d = out.reshape(kz, ky * kx)
    out2d[:] = kz_m[0] @ kz_in[0].reshape(kz, ky * kx)
    for k in range(1, nzu):
        out2d += kz_m[k] @ kz_in[k].reshape(kz, ky * kx)


@njit(parallel=True, cache=True)
def _finish_matvec_dot64(
    a2, sz, wz, vz_lo, vz_hi, pen, p, lam, ridge, has_pen, out, z_dots
):  # pragma: no cover - compiled
    """Fused z-adjoint + (lam * pen + ridge * p) + deterministic per-Z float64 <p, out>."""
    kz, ky, kx = out.shape
    zero = out.dtype.type(0.0)
    for c in prange(kz):  # ty: ignore[not-iterable]
        zl = vz_lo[c]
        zh = vz_hi[c]
        for Y in range(ky):
            for X in range(kx):
                out[c, Y, X] = zero
        for Z in range(zl, zh):
            wt = wz[Z, c - sz[Z]]
            for Y in range(ky):
                for X in range(kx):
                    out[c, Y, X] += wt * a2[Z, Y, X]
        acc = 0.0
        if has_pen:
            for Y in range(ky):
                for X in range(kx):
                    val = out[c, Y, X] + lam * pen[c, Y, X] + ridge * p[c, Y, X]
                    out[c, Y, X] = val
                    acc += np.float64(p[c, Y, X]) * np.float64(val)
        else:
            for Y in range(ky):
                for X in range(kx):
                    val = out[c, Y, X] + ridge * p[c, Y, X]
                    out[c, Y, X] = val
                    acc += np.float64(p[c, Y, X]) * np.float64(val)
        z_dots[c] = acc


@njit(parallel=True, cache=True)
def _cg_update_dot64_par(x, r, p, ap, alpha, z_dots):  # pragma: no cover - compiled
    kz, ky, kx = x.shape
    for c in prange(kz):  # ty: ignore[not-iterable]
        acc = 0.0
        for Y in range(ky):
            for X in range(kx):
                x[c, Y, X] += alpha * p[c, Y, X]
                rv = r[c, Y, X] - alpha * ap[c, Y, X]
                r[c, Y, X] = rv
                acc += np.float64(rv) * np.float64(rv)
        z_dots[c] = acc


@njit(parallel=True, cache=True)
def _cg_p_update_par(p, r, beta):  # pragma: no cover - compiled
    kz, ky, kx = p.shape
    for c in prange(kz):  # ty: ignore[not-iterable]
        for Y in range(ky):
            for X in range(kx):
                p[c, Y, X] = r[c, Y, X] + beta * p[c, Y, X]


@njit(cache=True)
def _cg_pair_fast(
    bvec,
    max_iter,
    tol,
    sz,
    wz,
    sy,
    wy,
    sx,
    wx,
    vz_lo,
    vz_hi,
    vx_lo,
    vx_hi,
    a,
    b,
    cc,
    raw_lo,
    raw_hi,
    fs_lo,
    fs_hi,
    td,
    fs_all,
    bk_all,
    tz_all,
    row_t2_all,
    row_f_all,
    row_bk_all,
    row_g_all,
    a2,
    pen,
    kz_m,
    dy_b,
    kx_t,
    tk,
    tj,
    ti,
    tw,
    tx_list,
    kz_in,
    lam,
    ridge,
    z_dots,
):  # pragma: no cover - compiled
    """Fused CPU CG solver for the blip-pair normal equations."""
    x = np.zeros_like(bvec)
    r = bvec.copy()
    p = r.copy()
    ap = np.empty_like(bvec)
    rs = _dot64(r, r)
    rs0 = rs
    if rs0 <= 0.0:
        return x, 0
    has_pen = lam != 0
    kz = bvec.shape[0]
    n_el = bvec.size
    use_par_vec = n_el >= 12000
    for it in range(max_iter):
        if td == 1:
            _data_fused_y(
                p,
                sz,
                wz,
                sy,
                wy,
                sx,
                wx,
                vx_lo,
                vx_hi,
                a,
                b,
                cc,
                raw_lo,
                raw_hi,
                fs_lo,
                fs_hi,
                fs_all,
                bk_all,
                tz_all,
                row_t2_all,
                row_g_all,
                a2,
            )
        else:
            _data_fused_x(
                p,
                sz,
                wz,
                sy,
                wy,
                sx,
                wx,
                vx_lo,
                vx_hi,
                a,
                b,
                cc,
                raw_lo,
                raw_hi,
                fs_lo,
                fs_hi,
                tz_all,
                row_t2_all,
                row_f_all,
                row_bk_all,
                row_g_all,
                a2,
            )
        if has_pen:
            _kron_hybrid(p, kz_m, dy_b, kx_t, tk, tj, ti, tw, tx_list, kz_in, pen)
        _finish_matvec_dot64(a2, sz, wz, vz_lo, vz_hi, pen, p, lam, ridge, has_pen, ap, z_dots)
        p_ap = 0.0
        for c in range(kz):
            p_ap += z_dots[c]
        alpha = bvec.dtype.type(rs / max(p_ap, 1e-30))
        if use_par_vec:
            _cg_update_dot64_par(x, r, p, ap, alpha, z_dots)
            rs_new = 0.0
            for c in range(kz):
                rs_new += z_dots[c]
        else:
            xf, rf, pf, apf = x.ravel(), r.ravel(), p.ravel(), ap.ravel()
            rs_new = 0.0
            for q in range(n_el):
                xf[q] += alpha * pf[q]
                rv = rf[q] - alpha * apf[q]
                rf[q] = rv
                rs_new += np.float64(rv) * np.float64(rv)
        if rs_new <= tol * tol * rs0:
            return x, it + 1
        beta = bvec.dtype.type(rs_new / rs)
        if use_par_vec:
            _cg_p_update_par(p, r, beta)
        else:
            rf, pf = r.ravel(), p.ravel()
            for q in range(n_el):
                pf[q] = rf[q] + beta * pf[q]
        rs = rs_new
    return x, max_iter


@njit(parallel=True, cache=True)
def fwhm_moments(vol, mask):  # pragma: no cover - compiled
    """Per sub-brick sums for 3dFWHMx's classic FWHM, in one pass and no temporaries.

    ``vol`` (T, s0, s1, s2) float32, zero outside ``mask`` (s0, s1, s2) bool. Returns
    ``(T, 8)`` float64: masked sum and sum of squares, then for each axis the sum and sum
    of squares of the forward difference over pairs with both voxels in the mask. Row
    sums in float64, as the torch form accumulates.
    """
    T, s0, s1, s2 = vol.shape
    out = np.zeros((T, 8))
    for t in prange(T):  # ty: ignore[not-iterable]  # numba prange
        f1 = f2 = d0 = q0 = d1 = q1 = d2 = q2 = 0.0
        for i in range(s0):
            for j in range(s1):
                for k in range(s2):
                    if not mask[i, j, k]:
                        continue
                    v = vol[t, i, j, k]
                    f1 += v
                    f2 += v * v
                    if i + 1 < s0 and mask[i + 1, j, k]:
                        d = vol[t, i + 1, j, k] - v
                        d0 += d
                        q0 += d * d
                    if j + 1 < s1 and mask[i, j + 1, k]:
                        d = vol[t, i, j + 1, k] - v
                        d1 += d
                        q1 += d * d
                    if k + 1 < s2 and mask[i, j, k + 1]:
                        d = vol[t, i, j, k + 1] - v
                        d2 += d
                        q2 += d * d
        out[t, 0], out[t, 1], out[t, 2], out[t, 3] = f1, f2, d0, q0
        out[t, 4], out[t, 5], out[t, 6], out[t, 7] = d1, q1, d2, q2
    return out


@njit(parallel=True, cache=True, fastmath={"reassoc"})
def acf_offset_sums(vol, maskf, mean, w, offs, kmin, kmax):  # pragma: no cover - compiled
    """Spatial ACF sums for 3dFWHMx: ``out[o] = sum_t w[t] * sum_v vd[t,v] * vd[t,v+offs[o]]``
    with ``vd = vol - mean*mask``. Parallel over sub-bricks, every offset while one
    demeaned volume sits in cache: an offset-outer loop re-reads each volume from memory
    once per offset (2x slower, 2026-12-09), and the torch form (a temporary per offset)
    4x slower again. Rows sum in float32, ``reassoc`` so they vectorise; the run in float64. Demeans in a per-brick buffer, ``vol - mean*mask``, so
    no demeaned 4-D copy is made. ``kmin``/``kmax`` bound each (i, j) row's mask voxels:
    outside them the buffer is zero, so the products skipped there are exactly zero.
    """
    T, s0, s1, s2 = vol.shape
    n = offs.shape[0]
    part = np.zeros((T, n))
    for t in prange(T):  # ty: ignore[not-iterable]  # numba prange
        wt = w[t]
        if wt == 0.0:
            continue
        mu = np.float32(mean[t])
        buf = np.empty((s0, s1, s2), np.float32)
        for i in range(s0):
            for j in range(s1):
                for k in range(s2):
                    buf[i, j, k] = vol[t, i, j, k] - mu * maskf[i, j, k]
        for o in range(n):
            o0, o1, o2 = offs[o, 0], offs[o, 1], offs[o, 2]
            a0, a1 = max(0, -o0), s0 - max(0, o0)
            b0, b1 = max(0, -o1), s1 - max(0, o1)
            c0, c1 = max(0, -o2), s2 - max(0, o2)
            s = 0.0
            for i in range(a0, a1):
                for j in range(b0, b1):
                    k0 = max(c0, kmin[i, j])
                    k1 = min(c1, kmax[i, j])
                    acc = _F0
                    for k in range(k0, k1):
                        acc += buf[i, j, k] * buf[i + o0, j + o1, k + o2]
                    s += acc
            part[t, o] = wt * s
    return part.sum(axis=0)


@njit(parallel=True, cache=True, fastmath={"reassoc"})
def local_acf_bins(xv, nrm, msk, offs, bin_id, zo0, slab, n_bins):  # pragma: no cover - compiled
    """Radius-binned local correlation curves for 3dLocalACF, one output z-slab.

    ``xv`` (nz_sub, ny, nx, T) float32, time innermost so each pair's dot is contiguous;
    ``nrm`` its per-voxel time norms; ``msk`` the sub-volume mask; output planes are the
    sub-volume's ``[zo0, zo0 + slab)``. A pair counts when both voxels are in the mask with
    a nonzero norm and the shifted voxel lies inside the sub-volume (which carries the
    whole halo, or stops at the volume edge). Same sums as the torch offset loop, which
    multiplies whole shifted boxes into temporaries (memory-bound) and visits voxels
    outside the mask; here a centre outside the mask costs nothing. Offsets run in the
    torch order, so each bin adds the same terms in the same order; only each dot's
    float32 summation order differs.
    """
    nzs, ny, nx, nt = xv.shape
    n_off = offs.shape[0]
    bsum = np.zeros((n_bins, slab, ny, nx), np.float32)
    bcnt = np.zeros((n_bins, slab, ny, nx), np.float32)
    for zy in prange(slab * ny):  # ty: ignore[not-iterable]  # numba prange
        tz = zy // ny
        y = zy - tz * ny
        z = zo0 + tz
        for x in range(nx):
            if not msk[z, y, x]:
                continue
            nc = nrm[z, y, x]
            if nc <= _F0:
                continue
            for o in range(n_off):
                zz = z + offs[o, 0]
                yy = y + offs[o, 1]
                xx = x + offs[o, 2]
                if zz < 0 or zz >= nzs or yy < 0 or yy >= ny or xx < 0 or xx >= nx:
                    continue
                if not msk[zz, yy, xx]:
                    continue
                ns = nrm[zz, yy, xx]
                if ns <= _F0:
                    continue
                acc = _F0
                for t in range(nt):
                    acc += xv[z, y, x, t] * xv[zz, yy, xx, t]
                b = bin_id[o]
                bsum[b, tz, y, x] += acc / max(nc * ns, np.float32(1e-20))
                bcnt[b, tz, y, x] += _F1
    return bsum, bcnt


@njit(inline="always")
def _acf_clip(v, lo, hi):  # pragma: no cover - compiled
    return max(min(v, hi), lo)


@njit(inline="always")
def _acf_cost(r, yv, wv, a, b, c):  # pragma: no cover - compiled
    s = 0.0
    for k in range(r.shape[0]):
        rk = r[k]
        res = (a * math.exp(-0.5 * rk * rk / (b * b)) + (1.0 - a) * math.exp(-rk / c) - yv[k]) * wv[
            k
        ]
        s += res * res
    return s


@njit(parallel=True, cache=True)
def acf_lm_fit(r, y, w, b0, c0, starts, n_iter, c_min=0.0):  # pragma: no cover - compiled
    """Bounded multi-start Levenberg-Marquardt fit of a exp(-r^2/2b^2) + (1-a) exp(-r/c),
    one voxel per lane: ``stats/localstat.py:fit_acf_batched``'s torch descent, step for
    step (same bounds, damping schedule, strict-improvement acceptance and lowest-cost
    start), without its dozen (V, K) temporaries per iteration. The 3x3 damped normal
    equations are solved by partial-pivot elimination; an exactly singular system takes
    no step (torch re-solves the whole batch by least squares there). ``c_min`` floors c
    (localstat.ACF_C_FLOOR_FRAC). Returns (V, 4): a, b, c, cost.
    """
    nv, nk = y.shape
    out = np.zeros((nv, 4))
    m = np.empty((nv, 3, 4))
    for v in prange(nv):  # ty: ignore[not-iterable]  # numba prange
        yv = y[v]
        wv = w[v]
        blo, bhi = 0.05 * b0[v], 5.55 * b0[v]
        clo = max(0.05 * c0[v], c_min)
        chi = max(5.55 * c0[v], clo)
        best = 0.0
        for s in range(starts.shape[0]):
            a = _acf_clip(starts[s, 0], 0.006, 0.994)
            b = _acf_clip(b0[v] * starts[s, 1], blo, bhi)
            c = _acf_clip(c0[v] * starts[s, 2], clo, chi)
            cur = _acf_cost(r, yv, wv, a, b, c)
            lam = 1e-3
            for _ in range(n_iter):
                saa = sbb = scc = sab = sac = sbc = ga = gb = gc = 0.0
                b3 = b**3
                cc2 = c * c
                for k in range(nk):
                    rk = r[k]
                    wk = wv[k]
                    ex = math.exp(-0.5 * rk * rk / (b * b))
                    fx = math.exp(-rk / c)
                    res = (a * ex + (1.0 - a) * fx - yv[k]) * wk
                    ja = (ex - fx) * wk
                    jb = (a * ex * (rk * rk) / b3) * wk
                    jc = ((1.0 - a) * fx * rk / cc2) * wk
                    saa += ja * ja
                    sbb += jb * jb
                    scc += jc * jc
                    sab += ja * jb
                    sac += ja * jc
                    sbc += jb * jc
                    ga += ja * res
                    gb += jb * res
                    gc += jc * res
                mv = m[v]
                mv[0, 0] = saa + lam * max(saa, 1e-12)
                mv[1, 1] = sbb + lam * max(sbb, 1e-12)
                mv[2, 2] = scc + lam * max(scc, 1e-12)
                mv[0, 1] = mv[1, 0] = sab
                mv[0, 2] = mv[2, 0] = sac
                mv[1, 2] = mv[2, 1] = sbc
                mv[0, 3] = -ga
                mv[1, 3] = -gb
                mv[2, 3] = -gc
                singular = False
                for col in range(3):
                    piv = col
                    for row in range(col + 1, 3):
                        if abs(mv[row, col]) > abs(mv[piv, col]):
                            piv = row
                    if mv[piv, col] == 0.0:
                        singular = True
                        break
                    if piv != col:
                        for j in range(4):
                            tmp = mv[col, j]
                            mv[col, j] = mv[piv, j]
                            mv[piv, j] = tmp
                    for row in range(col + 1, 3):
                        f = mv[row, col] / mv[col, col]
                        for j in range(col, 4):
                            mv[row, j] -= f * mv[col, j]
                if singular:
                    lam = min(lam * 2.5, 1e9)
                    continue
                dc = mv[2, 3] / mv[2, 2]
                db = (mv[1, 3] - mv[1, 2] * dc) / mv[1, 1]
                da = (mv[0, 3] - mv[0, 1] * db - mv[0, 2] * dc) / mv[0, 0]
                na = _acf_clip(a + da, 0.006, 0.994)
                nb = _acf_clip(b + db, blo, bhi)
                nc = _acf_clip(c + dc, clo, chi)
                new = _acf_cost(r, yv, wv, na, nb, nc)
                if new < cur:
                    a, b, c, cur = na, nb, nc, new
                    lam = max(lam * 0.4, 1e-9)
                else:
                    lam = min(lam * 2.5, 1e9)
            if s == 0 or cur < best:
                best = cur
                out[v, 0] = a
                out[v, 1] = b
                out[v, 2] = c
                out[v, 3] = cur
    return out


# kernel ids for separable_resample_cpu (the names interp._KERNELS uses)
SEPARABLE_KERNEL_IDS = {"wsinc5": 0, "cubic": 1, "quintic": 2, "heptic": 3}


@njit(inline="always")
def _separable_taps(fx, kid, irad, wrad, wcut, hamming, ck, sk, w):  # pragma: no cover - compiled
    """One axis's tap weights at fraction ``fx`` in [0, 1), into ``w``: interp's
    _wsinc5_taps / _cubic_kernel / _quintic_kernel / _heptic_kernel, in float64.

    wsinc5 without a taper cut takes three trig calls per axis, not three per tap: with
    k the tap offset, sin(pi (fx - k)) = (-1)^k sin(pi fx), and the window's
    cos(pi (fx - k) / wrad) is angle addition on ``ck``/``sk`` = cos/sin(pi k / wrad)."""
    if kid == 0:
        nt = 2 * irad
        tot = 0.0
        fast = wcut == 0.0
        spf = math.sin(math.pi * fx) if fast else 0.0
        ca = math.cos(math.pi * fx / wrad) if fast else 0.0
        sa = math.sin(math.pi * fx / wrad) if fast else 0.0
        for j in range(nt):
            k = j - (irad - 1)
            u = fx - k
            d = abs(u)
            if fast:
                if d < 1e-7:
                    w[j] = 1.0
                else:
                    sinc = (-spf if k & 1 else spf) / (math.pi * u)
                    c = ca * ck[j] + sa * sk[j]  # cos(pi d / wrad); d > 0, so the window applies
                    if hamming:
                        w[j] = sinc * (0.53836 + 0.46164 * c)
                    else:
                        w[j] = sinc * _wsinc_window(c)
                tot += w[j]
                continue
            sinc = 1.0 if d < 1e-7 else math.sin(math.pi * d) / (math.pi * d)
            xw = d / wrad
            win = 1.0
            if xw > wcut:
                arg = math.pi * (xw - wcut) / (1.0 - wcut)
                if hamming:
                    win = 0.53836 + 0.46164 * math.cos(arg)
                else:
                    win = 0.4243801 + 0.4973406 * math.cos(arg) + 0.0782793 * math.cos(2.0 * arg)
            w[j] = sinc * win
            tot += w[j]
        tot = max(tot, 1e-10)
        for j in range(nt):
            w[j] /= tot
        return nt
    x = fx
    if kid == 1:
        w[0] = -x * (x - 1) * (x - 2) / 6.0
        w[1] = 3 * (x + 1) * (x - 1) * (x - 2) / 6.0
        w[2] = -3 * x * (x + 1) * (x - 2) / 6.0
        w[3] = x * (x + 1) * (x - 1) / 6.0
        return 4
    x2 = x * x
    x2m1 = x2 - 1.0
    x2m4 = x2 - 4.0
    if kid == 2:
        w[0] = x * x2m1 * (2.0 - x) * (x - 3.0) * 0.008333333
        w[1] = x * x2m4 * (x - 1.0) * (x - 3.0) * 0.041666667
        w[2] = x2m4 * x2m1 * (3.0 - x) * 0.083333333
        w[3] = x * x2m4 * (x + 1.0) * (x - 3.0) * 0.083333333
        w[4] = x * x2m1 * (x + 2.0) * (3.0 - x) * 0.041666667
        w[5] = x * x2m1 * x2m4 * 0.008333333
        return 6
    x2m9 = x2 - 9.0
    w[0] = x * x2m1 * x2m4 * (x - 3.0) * (4.0 - x) * 0.0001984126984
    w[1] = x * x2m1 * (x - 2.0) * x2m9 * (x - 4.0) * 0.001388888889
    w[2] = x * (x - 1.0) * x2m4 * x2m9 * (4.0 - x) * 0.004166666667
    w[3] = x2m1 * x2m4 * x2m9 * (x - 4.0) * 0.006944444444
    w[4] = x * (x + 1.0) * x2m4 * x2m9 * (4.0 - x) * 0.006944444444
    w[5] = x * x2m1 * (x + 2.0) * x2m9 * (x - 4.0) * 0.004166666667
    w[6] = x * x2m1 * x2m4 * (x + 3.0) * (4.0 - x) * 0.001388888889
    w[7] = x * x2m1 * x2m4 * x2m9 * 0.0001984126984
    return 8


@njit(parallel=True, cache=True)
def _separable_resample_kernel(
    src, xs, ys, zs, kid, irad, wrad, wcut, hamming, ck, sk, out
):  # pragma: no cover
    nch, nz, ny, nx = src.shape
    npt = xs.shape[0]
    blk = 1024  # scratch per block of points: an allocation per point costs more than its taps
    for bi in prange((npt + blk - 1) // blk):  # ty: ignore[not-iterable]  # numba prange
        wx = np.empty(42)
        wy = np.empty(42)
        wz = np.empty(42)
        ix = np.empty(42, np.int64)
        for p in range(bi * blk, min(npt, (bi + 1) * blk)):
            _separable_point(
                src, xs, ys, zs, p, kid, irad, wrad, wcut, hamming, ck, sk, wx, wy, wz, ix, out
            )


@njit(inline="always")
def _separable_point(
    src, xs, ys, zs, p, kid, irad, wrad, wcut, hamming, ck, sk, wx, wy, wz, ix, out
):  # pragma: no cover
    nx = src.shape[3]
    xb = math.floor(xs[p])
    yb = math.floor(ys[p])
    zb = math.floor(zs[p])
    nt = _separable_taps(xs[p] - xb, kid, irad, wrad, wcut, hamming, ck, sk, wx)
    _separable_taps(ys[p] - yb, kid, irad, wrad, wcut, hamming, ck, sk, wy)
    _separable_taps(zs[p] - zb, kid, irad, wrad, wcut, hamming, ck, sk, wz)
    lo = 1 - nt // 2  # first tap offset from the floor: -(H - 1)
    # Only x must be interior. A zero-based view and a literal count let LLVM
    # unroll the row without changing the order of the float64 additions.
    x0 = int(xb) + lo
    if nt == 10 and 0 <= x0 <= nx - 10:
        _contract_point(src, p, yb, zb, lo, wx, wy, wz, None, x0, 10, out)
    else:
        for j in range(nt):
            ix[j] = min(max(x0 + j, 0), nx - 1)
        _contract_point(src, p, yb, zb, lo, wx, wy, wz, ix, 0, nt, out)


@njit(inline="always")
def _contract_point(src, p, yb, zb, lo, wx, wy, wz, ix, x0, nt, out):
    nch, nz, ny, _ = src.shape
    for ch in range(nch):
        acc = 0.0
        for t in range(nt):
            zz = min(max(int(zb) + lo + t, 0), nz - 1)
            sxy = 0.0
            for u in range(nt):
                yy = min(max(int(yb) + lo + u, 0), ny - 1)
                sx = 0.0
                if ix is None:
                    row = src[ch, zz, yy, x0 : x0 + 10]
                    for v in range(10):
                        sx += row[v] * wx[v]
                else:
                    for v in range(nt):
                        sx += src[ch, zz, yy, ix[v]] * wx[v]
                sxy += sx * wy[u]
            acc += sxy * wz[t]
        out[ch, p] = acc


def _point_sum(nt: int, lanes: int, nc: int, strided: bool, folded: bool = False):
    """Compiled ``sum_tuv wz[t] wy[u] wx[v] vol[row(t, u) + v]`` over an ``nt``**3 patch, its
    3 ``nt`` weights evaluated on the way as polynomials in ``tx, ty, tz``.

    ``coef`` is ``(nc, lanes)`` flattened, lowest power first, one lane per tap and zeros
    past ``nt``. ``row(t, u)`` is ``base + t sz + u sy`` when ``strided``, else
    ``base + zo[t] + yo[u]``. ``folded``: ``tx`` is an array of ``lanes`` x weights instead.
    Rows must be readable for ``lanes`` samples.

    Vector IR because no spelling of the loop made LLVM keep the partial sums in registers.
    The weights stay in registers too: evaluated beforehand and copied in per point they
    cost as much as the 1000 taps of a wsinc5 sum."""
    import llvmlite.ir as ir
    from numba import types
    from numba.extending import intrinsic

    flags = ("contract", "reassoc", "nsz")
    f32, i32, i64 = ir.FloatType(), ir.IntType(32), ir.IntType(64)
    vec = ir.VectorType(f32, lanes)
    und = ir.Constant(vec, ir.Undefined)

    @intrinsic
    def point_sum(typingctx, vol, base, sy, sz, coef, tx, ty, tz):
        def codegen(context, b, sig, args):
            def data(k):
                return context.make_array(sig.args[k])(context, b, args[k]).data

            def lane(v, k):
                return b.shuffle_vector(v, und, ir.Constant(ir.VectorType(i32, lanes), [k] * lanes))

            def row(ptr):
                return b.load(b.bitcast(ptr, vec.as_pointer()), align=4)

            def fma(x, y, z):
                xy = b.fmul(x, y, flags=flags)
                return xy if z is None else b.fadd(xy, z, flags=flags)

            def offsets(k):
                if strided:
                    return [b.mul(args[k], ir.Constant(i64, u)) for u in range(nt)]
                ptr = data(k)
                return [b.load(b.gep(ptr, [ir.Constant(i64, u)])) for u in range(nt)]

            vol_, coef_ = data(0), data(4)
            powers = [row(b.gep(coef_, [ir.Constant(i64, k * lanes)])) for k in range(nc)]

            def weights(x):
                x = lane(b.insert_element(und, x, ir.Constant(i32, 0)), 0)
                r = powers[-1]
                for c in reversed(powers[:-1]):
                    r = fma(r, x, c)
                return r

            wx = row(data(5)) if folded else weights(args[5])
            wy, wz = weights(args[6]), weights(args[7])
            yo, zo = offsets(2), offsets(3)
            acc = None
            for t in range(nt):
                plane = b.gep(vol_, [b.add(args[1], zo[t])])
                part = None
                for u in range(nt):
                    part = fma(row(b.gep(plane, [yo[u]])), lane(wy, u), part)
                acc = fma(part, lane(wz, t), acc)
            name = f"llvm.vector.reduce.fadd.v{lanes}f32"
            fn = b.module.globals.get(name) or ir.Function(
                b.module, ir.FunctionType(f32, [f32, vec]), name
            )
            r = fma(acc, wx, None)
            return b.call(fn, [ir.Constant(f32, 0.0), r], fastmath=flags)

        off = types.int64 if strided else sy
        return types.float32(
            vol,
            types.int64,
            off,
            off,
            coef,
            tx if folded else types.float32,
            types.float32,
            types.float32,
        ), codegen

    return point_sum


def _poly_block(nt: int, lanes: int, nc: int):
    """Resample points ``p0 .. p1`` with an ``nt``-tap kernel. One loop per tap count, with
    the point inlined: choosing the kernel per point cost 13 ns, three cubic sums."""
    inside, listed = _point_sum(nt, lanes, nc, True), _point_sum(nt, lanes, nc, False)
    folded = _point_sum(nt, lanes, nc, False, folded=True)
    lo = 1 - nt // 2

    @njit(inline="always")
    def border(
        vol, nz, ny, nx, sz, x0, y0, z0, coef, tx, ty, tz, yo, zo, w, wf, patch
    ):  # pragma: no cover - compiled
        for j in range(nt):
            yo[j] = min(max(y0 + j, 0), ny - 1) * nx
            zo[j] = min(max(z0 + j, 0), nz - 1) * sz
        if x0 >= 0 and x0 + lanes <= nx:
            return listed(vol, x0, yo, zo, coef, tx, ty, tz)
        if nx >= lanes:
            # Every row clamps alike in x: move the window inside and give the edge voxel
            # the weights of the taps beyond it. Copying the patch out costs 3x the sum.
            for v in range(lanes):
                w[v] = coef[(nc - 1) * lanes + v]
                wf[v] = 0.0
            for k in range(nc - 2, -1, -1):
                for v in range(lanes):
                    w[v] = w[v] * tx + coef[k * lanes + v]
            s = min(max(x0, 0), nx - lanes)
            for v in range(nt):
                wf[min(max(x0 + v, 0), nx - 1) - s] += w[v]
            return folded(vol, s, yo, zo, coef, wf, ty, tz)
        for t in range(nt):
            for u in range(nt):
                row = zo[t] + yo[u]
                q = (t * nt + u) * lanes
                for v in range(nt):
                    patch[q + v] = vol[row + min(max(x0 + v, 0), nx - 1)]
        return inside(patch, 0, lanes, nt * lanes, coef, tx, ty, tz)

    @njit
    def block(
        p0, p1, vol, nz, ny, nx, sz, xs, ys, zs, coef, zero_outside, out
    ):  # pragma: no cover - compiled
        yo = np.empty(nt, np.int64)
        zo = np.empty(nt, np.int64)
        w = np.empty(lanes, np.float32)
        wf = np.empty(lanes, np.float32)
        patch = np.zeros(nt * nt * lanes, np.float32)
        for p in range(p0, p1):
            x, y, z = xs[p], ys[p], zs[p]
            if zero_outside and not (
                -0.5 <= x <= nx - 0.5 and -0.5 <= y <= ny - 0.5 and -0.5 <= z <= nz - 0.5
            ):
                out[p] = 0.0
                continue
            bx, by, bz = math.floor(x), math.floor(y), math.floor(z)
            fx, fy, fz = x - bx, y - by, z - bz
            ix, iy, iz = int(bx), int(by), int(bz)
            if zero_outside == 1 and fx < 1e-4 and fy < 1e-4 and fz < 1e-4:  # on a node
                out[p] = vol[iz * sz + iy * nx + ix]
                continue
            tx = np.float32(2.0 * fx - 1.0)
            ty = np.float32(2.0 * fy - 1.0)
            tz = np.float32(2.0 * fz - 1.0)
            x0, y0, z0 = ix + lo, iy + lo, iz + lo
            if (
                x0 >= 0 and x0 + lanes <= nx and y0 >= 0 and y0 + nt <= ny
                and z0 >= 0 and z0 + nt <= nz
            ):  # fmt: skip
                out[p] = inside(vol, x0 + y0 * nx + z0 * sz, nx, sz, coef, tx, ty, tz)
            else:
                out[p] = border(
                    vol, nz, ny, nx, sz, x0, y0, z0, coef, tx, ty, tz, yo, zo, w, wf, patch
                )

    return block


# taps -> lanes: ten taps in three NEON registers (four cost 15% more) or an AVX2 one and a
# half; one register where AVX-512 has sixteen
_POLY_LANES = {
    4: 4,
    6: 8,
    8: 8,
    10: 16 if llvmlite.binding.get_host_cpu_features().get("avx512f") else 12,
}
_POLY_DEGREE = {4: 3, 6: 5, 8: 7, 10: 11}
_poly_block_4, _poly_block_6, _poly_block_8, _poly_block_10 = (
    _poly_block(nt, _POLY_LANES[nt], _POLY_DEGREE[nt] + 1) for nt in (4, 6, 8, 10)
)


@njit(parallel=True, cache=True)
def _poly_resample_kernel(
    vol, nz, ny, nx, sz, xs, ys, zs, nt, coef, zero_outside, out
):  # pragma: no cover - compiled
    npt = xs.shape[0]
    blk = 2048
    nb = (npt + blk - 1) // blk
    # Deal the blocks out in strides: points outside the volume cost nothing and come in
    # runs, so contiguous shares would leave some threads idle.
    step = max(1, int(nb * 0.381966))
    while math.gcd(step, nb) != 1:
        step += 1
    for bi in prange(nb):  # ty: ignore[not-iterable]  # numba prange
        p0 = (bi * step) % nb * blk
        a = (p0, min(npt, p0 + blk), vol, nz, ny, nx, sz, xs, ys, zs, coef, zero_outside, out)
        if nt == 10:
            _poly_block_10(*a)
        elif nt == 8:
            _poly_block_8(*a)
        elif nt == 6:
            _poly_block_6(*a)
        else:
            _poly_block_4(*a)


@njit(parallel=True, cache=True)
def _spread_planes(src, sz, out):  # pragma: no cover - compiled
    nz, ny, nx = src.shape
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        out[k * sz : k * sz + ny * nx] = src[k].reshape(-1)


def _friendly_stride(sz: int) -> int:
    """``sz`` float32, with a gap added if that is within 256 bytes of a multiple of 4 KB."""
    near = abs((sz + 512) % 1024 - 512) < 64
    return sz + (400 - sz) % 1024 if near else sz


def _cache_friendly_planes(vol: np.ndarray, n_points: int) -> tuple[np.ndarray, int]:
    """``(flat volume, samples from one plane to the next)``. A plane of a 64, 128, 256 or
    320 square grid is a whole number of 4 KB, so the ten planes under a wsinc5 patch
    compete for the same few cache sets and the sum takes twice as long. Those are copied
    with a gap after each plane, unless too few points are wanted to repay it."""
    nz, ny, nx = vol.shape
    sz = ny * nx
    gapped = _friendly_stride(sz)
    if nz == 1 or gapped == sz or n_points < vol.size // 8:
        return vol.reshape(-1), sz
    out = np.empty(gapped * nz, np.float32)
    _with_threads(_spread_planes, vol, gapped, out)
    return out, gapped


@njit(inline="always")
def _band_solve(buf, n, m, b):  # pragma: no cover - compiled
    """``prefiltered_interp.prefilter_bands`` along the first axis of ``buf`` ``(n, m)``."""
    for i in range(1, n):
        q = i * m
        b0, b1 = b[i, 0], b[i, 1]
        if i == 1 or b1 == _f32(0):
            for l in range(m):
                buf[q + l] -= b0 * buf[q - m + l]
        else:
            for l in range(m):
                buf[q + l] -= b0 * buf[q - m + l] + b1 * buf[q - 2 * m + l]
    for i in range(n - 1, -1, -1):
        q = i * m
        b2, b3, b4 = b[i, 2], b[i, 3], b[i, 4]
        if i == n - 1:
            for l in range(m):
                buf[q + l] = b4 * buf[q + l]
        elif i == n - 2 or b3 == _f32(0):
            for l in range(m):
                buf[q + l] = b4 * buf[q + l] - b2 * buf[q + m + l]
        else:
            for l in range(m):
                buf[q + l] = b4 * buf[q + l] - b2 * buf[q + m + l] - b3 * buf[q + 2 * m + l]


@njit(parallel=True, cache=True)
def _prefilter_kernel(src, sz, bz, by, bx, out):  # pragma: no cover - compiled
    nz, ny, nx = src.shape
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        # x: 32 rows side by side, since a sweep along a row cannot be vectorised
        buf = np.empty(nx * _STRIP, np.float32)
        plane = out[k * sz : k * sz + ny * nx]
        for j0 in range(0, ny, _STRIP):
            m = min(_STRIP, ny - j0)
            buf[:] = _f32(0)
            for l in range(m):
                for i in range(nx):
                    buf[i * _STRIP + l] = src[k, j0 + l, i]
            _band_solve(buf, nx, _STRIP, bx)
            for l in range(m):
                q = (j0 + l) * nx
                for i in range(nx):
                    plane[q + i] = buf[i * _STRIP + l]
        _band_solve(plane, ny, nx, by)
    if nz == 1:
        return
    for j in prange(ny):  # ty: ignore[not-iterable]  # numba prange
        buf = np.empty(nz * nx, np.float32)
        for k in range(nz):
            q = k * sz + j * nx
            buf[k * nx : (k + 1) * nx] = out[q : q + nx]
        _band_solve(buf, nz, nx, bz)
        for k in range(nz):
            q = k * sz + j * nx
            out[q : q + nx] = buf[k * nx : (k + 1) * nx]


def prefilter_cpu(vol: np.ndarray, name: str) -> tuple[np.ndarray, int]:
    """float32 samples ``(nz, ny, nx)`` to coefficients, ``(flat, plane stride)`` laid out
    as :func:`_cache_friendly_planes` would."""
    nz, ny, nx = vol.shape
    sz = _friendly_stride(ny * nx) if nz > 1 else ny * nx
    out = np.empty(sz * nz, np.float32)
    _with_threads(_prefilter_kernel, vol, sz, *(prefilter_bands(name, n) for n in vol.shape), out)
    return out, sz


@njit(cache=True)
def _taps_table(f, kid, wrad, hamming, ck, sk):  # pragma: no cover - compiled
    out = np.empty((f.shape[0], 10 if kid == 0 else 2 + 2 * kid))
    w = np.empty(42)
    for i in range(f.shape[0]):
        _separable_taps(f[i], kid, 5, wrad, 0.0, hamming, ck, sk, w)
        out[i] = w[: out.shape[1]]
    return out


@functools.lru_cache(maxsize=16)
def _tap_polynomials(kid: int, wrad: float, hamming: bool) -> tuple[int, np.ndarray]:
    """``(taps, coef)`` for ``_poly_resample_kernel``: :func:`_separable_taps` as one
    polynomial per tap in ``2 f - 1``, exact but for wsinc5, where a fit of degree 11 is
    within 4e-8 of the windowed sinc (float32 rounding)."""
    angle = np.pi * np.arange(-4, 6) / wrad
    t = np.cos(np.pi * (np.arange(64) + 0.5) / 64)
    y = _taps_table((t + 1) / 2, kid, wrad, hamming, np.cos(angle), np.sin(angle))
    nt = y.shape[1]
    deg = _POLY_DEGREE[nt]
    cheb = np.polynomial.chebyshev.chebfit(t, y, deg)
    coef = np.zeros((deg + 1, _POLY_LANES[nt]), np.float32)
    for j in range(nt):
        coef[:, j] = np.polynomial.chebyshev.cheb2poly(cheb[:, j])
    return nt, coef.reshape(-1)


def separable_resample_cpu(
    source: Tensor, xs: Tensor, ys: Tensor, zs: Tensor, kernel_name: str,
    wsinc5: tuple[int, float, float, bool], zero_outside: bool = False,
) -> Tensor:  # fmt: skip
    """``interp._separable_resample_3d``'s gather on the CPU without autograd, in one
    pass per point: floor, tap weights, clamped taps and the three-pass contraction
    (X, then Y, then accumulate Z, AFNI's wsinc5p order). The torch route builds
    (points, ntaps) weight and index tables and either materialises an (ntaps, ntaps)
    plane per z-tap (eager) or pays seconds of compile warm-up per process; this does
    neither. float32 sources take :func:`_poly_resample_kernel` (within 2e-6 of float64); a
    non-default wsinc5 radius or taper cut, or another dtype, takes the general one, in
    float64. ``wsinc5`` is interp's (irad, wrad, wcut, hamming). ``zero_outside`` (float32
    kernel only): 0 beyond half a voxel outside, and the voxel itself on a grid node.
    ``source`` (nz, ny, nx) or (C, nz, ny, nx); returns (M,) or (C, M)."""
    batched = source.dim() == 4
    src = source.detach().contiguous().numpy()
    if not batched:
        src = src[None]
    out = np.empty((src.shape[0], xs.shape[0]), dtype=src.dtype)
    irad, wrad, wcut, hamming = wsinc5
    pts = [t.detach().contiguous().numpy() for t in (xs, ys, zs)]
    if kernel_name in PREFILTERED:
        nt = tap_polynomials(kernel_name).shape[1]
        coef = np.zeros((nt, _POLY_LANES[nt]), np.float32)
        coef[:, :nt] = tap_polynomials(kernel_name)
        for ch in range(src.shape[0]):
            vol, plane = prefilter_cpu(src[ch], kernel_name)
            # 2: a coefficient is not the sample, so no shortcut on the grid nodes
            _with_threads(
                _poly_resample_kernel, vol, *src.shape[1:], plane, *pts,
                nt, coef.reshape(-1), 2 * zero_outside, out[ch],
            )  # fmt: skip
        res = torch.from_numpy(out)
        return res if batched else res[0]
    if src.dtype == np.float32 and (kernel_name != "wsinc5" or (irad == 5 and wcut == 0.0)):
        nt, coef = _tap_polynomials(SEPARABLE_KERNEL_IDS[kernel_name], float(wrad), bool(hamming))
        for ch in range(src.shape[0]):
            vol, plane = _cache_friendly_planes(src[ch], xs.shape[0])
            _with_threads(
                _poly_resample_kernel, vol, *src.shape[1:], plane, *pts,
                nt, coef, int(zero_outside), out[ch],
            )  # fmt: skip
        res = torch.from_numpy(out)
        return res if batched else res[0]
    assert not zero_outside, "only the float32 kernel tests the bounds itself"
    angle = np.pi * np.arange(-(int(irad) - 1), int(irad) + 1) / float(wrad)
    _with_threads(
        _separable_resample_kernel, src, *pts,
        SEPARABLE_KERNEL_IDS[kernel_name], int(irad), float(wrad), float(wcut), bool(hamming),
        np.cos(angle), np.sin(angle), out,
    )  # fmt: skip
    res = torch.from_numpy(out)
    return res if batched else res[0]


@njit(parallel=True, cache=True)
def _mrf_half_sweep(data, field, colour, mrf, wz, wy, wx):
    # One colour of the checkerboard: its neighbours are all the other colour, so the
    # in-place write is what spm_mrf.c does and matches the torch path's torch.where.
    nt, nz, ny, nx = data.shape
    for k in prange(nz):  # ty: ignore[not-iterable]
        tmp = np.empty(nt, np.float32)
        for j in range(ny):
            for i in range((colour + k + j) & 1, nx, 2):
                s = _F0
                for t in range(nt):
                    a = _F0
                    if k > 0:
                        a += wz * field[t, k - 1, j, i]
                    if k < nz - 1:
                        a += wz * field[t, k + 1, j, i]
                    if j > 0:
                        a += wy * field[t, k, j - 1, i]
                    if j < ny - 1:
                        a += wy * field[t, k, j + 1, i]
                    if i > 0:
                        a += wx * field[t, k, j, i - 1]
                    if i < nx - 1:
                        a += wx * field[t, k, j, i + 1]
                    u = data[t, k, j, i] * math.exp(mrf * (a / np.float32(6.0)))
                    tmp[t] = u
                    s += u
                s = max(s, np.float32(1e-20))
                for t in range(nt):
                    field[t, k, j, i] = tmp[t] / s


def mrf_red_black_cpu(data: Tensor, mrf: float, w: list[float], n_iter: int) -> Tensor:
    """``segment.mrf_cleanup`` on the CPU: ``data`` (tissue, z, y, x) float32, ``w`` the
    (z, y, x) neighbour weights. The state starts at zero, as SPM's does."""
    d = np.ascontiguousarray(data.numpy(), dtype=np.float32)
    field = np.zeros_like(d)
    wz, wy, wx = (np.float32(v) for v in w)
    with numba_threads():
        for _ in range(n_iter):
            for colour in (0, 1):
                _mrf_half_sweep(d, field, colour, np.float32(mrf), wz, wy, wx)
    return torch.from_numpy(field)


@njit(inline="always")
def _bspline_axis(t, size, degree, idx, w):
    # segment._bspline_taps for one coordinate: degree 2 clamps, degree 3 mirrors.
    if degree == 2:
        c = math.floor(t + 0.5)
        d = t - c
        w[0] = 0.5 * (0.5 - d) ** 2
        w[1] = 0.75 - d * d
        w[2] = 0.5 * (0.5 + d) ** 2
        for k in range(3):
            idx[k] = min(max(int(c) - 1 + k, 0), size - 1)
    else:
        c = math.floor(t)
        d = t - c
        e = 1.0 - d
        w[0] = (1.0 / 6.0) * e**3
        w[1] = (2.0 / 3.0) - d * d + 0.5 * d**3
        w[2] = (2.0 / 3.0) - e * e + 0.5 * e**3
        w[3] = (1.0 / 6.0) * d**3
        period = 2 * size - 2
        for k in range(4):
            i = int(c) - 1 + k
            if size == 1:
                i = 0
            else:
                i = abs(i) % period
                if i >= size:
                    i = period - i
            idx[k] = i


@njit(parallel=True, cache=True)
def _bspline_sample_kernel(vol, x, y, z, degree, out):
    n_chan, nz, ny, nx = vol.shape
    nt = degree + 1
    n = x.shape[0]
    n_blk = (n + 4095) // 4096
    for b in prange(n_blk):  # ty: ignore[not-iterable]
        ix = np.empty(4, np.int64)
        iy = np.empty(4, np.int64)
        iz = np.empty(4, np.int64)
        wx = np.empty(4, vol.dtype)
        wy = np.empty(4, vol.dtype)
        wz = np.empty(4, vol.dtype)
        for m in range(b * 4096, min(n, (b + 1) * 4096)):
            _bspline_axis(x[m], nx, degree, ix, wx)
            _bspline_axis(y[m], ny, degree, iy, wy)
            _bspline_axis(z[m], nz, degree, iz, wz)
            for c in range(n_chan):
                acc = 0.0
                for a in range(nt):
                    for bb in range(nt):
                        wab = wz[a] * wy[bb]
                        row = vol[c, iz[a], iy[bb]]
                        for g in range(nt):
                            acc += row[ix[g]] * (wab * wx[g])
                out[m, c] = acc


def bspline_sample_cpu(volume: Tensor, x: Tensor, y: Tensor, z: Tensor, degree: int) -> Tensor:
    """``segment.bspline_interpolate_multi`` without autograd on the CPU: ``(N, C)``.

    One pass per sample instead of a ``(C, taps, N)`` gather (27 or 64 taps per channel),
    which on a full-resolution grid was ~20 s of memory traffic."""
    vol = np.ascontiguousarray(volume.detach().numpy())
    dt = vol.dtype
    xs, ys, zs = (np.ascontiguousarray(t.detach().to(volume.dtype).numpy()) for t in (x, y, z))
    out = np.empty((xs.shape[0], vol.shape[0]), dtype=dt)
    with numba_threads():
        _bspline_sample_kernel(vol, xs, ys, zs, degree, out)
    return torch.from_numpy(out)


@njit(parallel=True, cache=True)
def _lanczos3_pe(src, shift, n, stride, out):
    for p in prange(src.size):  # ty: ignore[not-iterable]
        i = (p // stride) % n
        coord = np.float32(i) + shift[p]
        if not math.isfinite(coord):
            out[p] = np.nan
            continue
        coord = min(np.float32(n + 2), max(np.float32(-3), coord))
        left = int(math.floor(coord))
        f = np.float64(coord) - left
        if f == 0.0:
            out[p] = src[p + (min(n - 1, max(0, left)) - i) * stride]
            continue
        step = 1
        if f > 0.5:
            f = 1.0 - f
            left += 1
            step = -1
        # For integer j, normalisation cancels the common sin(pi*f).
        # (-1)^j sin(pi*(f-j)/3) repeats every three taps. Reflect about
        # the nearest node and scale by f² to avoid a pole near either end.
        angle = math.pi / 3 * f
        s = math.sin(angle)
        c = (math.sqrt(3.0) / 2) * math.cos(angle)
        a = (c - 0.5 * s) * f * f
        b = (-c - 0.5 * s) * f * f
        weights = (
            a / (f + 2) ** 2,
            b / (f + 1) ** 2,
            s,
            a / (f - 1) ** 2,
            b / (f - 2) ** 2,
            s * f * f / (f - 3) ** 2,
        )
        num = den = 0.0
        for j in range(6):
            tap = min(n - 1, max(0, left + (j - 2) * step))
            num += weights[j] * src[p + (tap - i) * stride]
            den += weights[j]
        out[p] = num / den


def lanczos3_pe_cpu(vol: Tensor, shift: Tensor, dim: int) -> Tensor:
    """Normalised 1-D Lanczos-3, float32 coordinates and float64 tap sums."""
    out = torch.empty_like(vol, memory_format=torch.contiguous_format)
    _with_threads(
        _lanczos3_pe,
        vol.detach().contiguous().numpy().reshape(-1),
        shift.detach().contiguous().numpy().reshape(-1),
        vol.shape[dim],
        out.stride(dim),
        out.numpy().reshape(-1),
    )
    return out


@njit(inline="always")
def _sym_mirror(idx: int, n: int) -> int:
    if n <= 1:
        return 0
    if idx < 0:
        return -1 - idx
    if idx >= n:
        return 2 * n - 1 - idx
    return idx


@njit(parallel=True, cache=True)
def _spm_vel2mom_kernel(
    u,
    out,
    wx100,
    wx010,
    wx001,
    wy100,
    wy010,
    wy001,
    wz100,
    wz010,
    wz001,
    lam0,
    w110,
    w101,
    w011,
    w200,
    w020,
    w002,
    inv_v0,
    inv_v1,
    inv_v2,
    w2,
):
    gz, gy, gx, _ = u.shape
    dt = u.dtype
    k_x = (dt.type(wx100), dt.type(wy100), dt.type(wz100))
    k_y = (dt.type(wx010), dt.type(wy010), dt.type(wz010))
    k_z = (dt.type(wx001), dt.type(wy001), dt.type(wz001))
    inv_v = (dt.type(inv_v0), dt.type(inv_v1), dt.type(inv_v2))
    lam0_t = dt.type(lam0)
    w110_t = dt.type(w110)
    w101_t = dt.type(w101)
    w011_t = dt.type(w011)
    w200_t = dt.type(w200)
    w020_t = dt.type(w020)
    w002_t = dt.type(w002)
    w2_t = dt.type(w2)
    has_110 = w110 != 0.0
    has_101 = w101 != 0.0
    has_011 = w011 != 0.0
    has_200 = w200 != 0.0
    has_020 = w020 != 0.0
    has_002 = w002 != 0.0
    has_w2 = w2 != 0.0

    for z in prange(gz):  # ty: ignore[not-iterable]
        zm1 = _sym_mirror(z - 1, gz)
        zp1 = _sym_mirror(z + 1, gz)
        zm2 = _sym_mirror(z - 2, gz)
        zp2 = _sym_mirror(z + 2, gz)
        hz_m = z > 0
        hz_p = z + 1 < gz
        for y in range(gy):
            ym1 = _sym_mirror(y - 1, gy)
            yp1 = _sym_mirror(y + 1, gy)
            ym2 = _sym_mirror(y - 2, gy)
            yp2 = _sym_mirror(y + 2, gy)
            hy_m = y > 0
            hy_p = y + 1 < gy
            for x in range(gx):
                xm1 = _sym_mirror(x - 1, gx)
                xp1 = _sym_mirror(x + 1, gx)
                xm2 = _sym_mirror(x - 2, gx)
                xp2 = _sym_mirror(x + 2, gx)
                hx_m = x > 0
                hx_p = x + 1 < gx

                for c in range(3):
                    ctr = u[z, y, x, c]
                    g = (
                        k_x[c] * ((u[z, y, xm1, c] - ctr) + (u[z, y, xp1, c] - ctr))
                        + k_y[c] * ((u[z, ym1, x, c] - ctr) + (u[z, yp1, x, c] - ctr))
                        + k_z[c] * ((u[zm1, y, x, c] - ctr) + (u[zp1, y, x, c] - ctr))
                    )
                    iso = lam0_t * ctr
                    if has_110:
                        iso += w110_t * (
                            (u[z, ym1, xm1, c] - ctr)
                            + (u[z, ym1, xp1, c] - ctr)
                            + (u[z, yp1, xm1, c] - ctr)
                            + (u[z, yp1, xp1, c] - ctr)
                        )
                    if has_101:
                        iso += w101_t * (
                            (u[zm1, y, xm1, c] - ctr)
                            + (u[zm1, y, xp1, c] - ctr)
                            + (u[zp1, y, xm1, c] - ctr)
                            + (u[zp1, y, xp1, c] - ctr)
                        )
                    if has_011:
                        iso += w011_t * (
                            (u[zm1, ym1, x, c] - ctr)
                            + (u[zm1, yp1, x, c] - ctr)
                            + (u[zp1, ym1, x, c] - ctr)
                            + (u[zp1, yp1, x, c] - ctr)
                        )
                    if has_200:
                        iso += w200_t * ((u[z, y, xm2, c] - ctr) + (u[z, y, xp2, c] - ctr))
                    if has_020:
                        iso += w020_t * ((u[z, ym2, x, c] - ctr) + (u[z, yp2, x, c] - ctr))
                    if has_002:
                        iso += w002_t * ((u[zm2, y, x, c] - ctr) + (u[zp2, y, x, c] - ctr))
                    g += iso * inv_v[c]

                    if has_w2:
                        cross = dt.type(0.0)
                        if c == 0:
                            # partner y (1): (x+1,y-1) - (x+1,y+1) + (x-1,y+1) - (x-1,y-1)
                            if hx_p and hy_m:
                                cross += u[z, y - 1, x + 1, 1]
                            if hx_p and hy_p:
                                cross -= u[z, y + 1, x + 1, 1]
                            if hx_m and hy_p:
                                cross += u[z, y + 1, x - 1, 1]
                            if hx_m and hy_m:
                                cross -= u[z, y - 1, x - 1, 1]
                            # partner z (2): (x+1,z-1) - (x+1,z+1) + (x-1,z+1) - (x-1,z-1)
                            if hx_p and hz_m:
                                cross += u[z - 1, y, x + 1, 2]
                            if hx_p and hz_p:
                                cross -= u[z + 1, y, x + 1, 2]
                            if hx_m and hz_p:
                                cross += u[z + 1, y, x - 1, 2]
                            if hx_m and hz_m:
                                cross -= u[z - 1, y, x - 1, 2]
                        elif c == 1:
                            # partner x (0): (y+1,x-1) - (y+1,x+1) + (y-1,x+1) - (y-1,x-1)
                            if hy_p and hx_m:
                                cross += u[z, y + 1, x - 1, 0]
                            if hy_p and hx_p:
                                cross -= u[z, y + 1, x + 1, 0]
                            if hy_m and hx_p:
                                cross += u[z, y - 1, x + 1, 0]
                            if hy_m and hx_m:
                                cross -= u[z, y - 1, x - 1, 0]
                            # partner z (2): (y+1,z-1) - (y+1,z+1) + (y-1,z+1) - (y-1,z-1)
                            if hy_p and hz_m:
                                cross += u[z - 1, y + 1, x, 2]
                            if hy_p and hz_p:
                                cross -= u[z + 1, y + 1, x, 2]
                            if hy_m and hz_p:
                                cross += u[z + 1, y - 1, x, 2]
                            if hy_m and hz_m:
                                cross -= u[z - 1, y - 1, x, 2]
                        else:
                            # partner x (0): (z+1,x-1) - (z+1,x+1) + (z-1,x+1) - (z-1,x-1)
                            if hz_p and hx_m:
                                cross += u[z + 1, y, x - 1, 0]
                            if hz_p and hx_p:
                                cross -= u[z + 1, y, x + 1, 0]
                            if hz_m and hx_p:
                                cross += u[z - 1, y, x + 1, 0]
                            if hz_m and hx_m:
                                cross -= u[z - 1, y, x - 1, 0]
                            # partner y (1): (z+1,y-1) - (z+1,y+1) + (z-1,y+1) - (z-1,y-1)
                            if hz_p and hy_m:
                                cross += u[z + 1, y - 1, x, 1]
                            if hz_p and hy_p:
                                cross -= u[z + 1, y + 1, x, 1]
                            if hz_m and hy_p:
                                cross += u[z - 1, y + 1, x, 1]
                            if hz_m and hy_m:
                                cross -= u[z - 1, y - 1, x, 1]
                        g += w2_t * cross
                    out[z, y, x, c] = g


def warp_prior_grad_cpu(field: Tensor, w: dict[str, float]) -> Tensor:
    """Fused single-pass CPU stencil for ``segment.warp_prior_grad`` (``spm_diffeo('vel2mom')``)."""
    u = np.ascontiguousarray(field.detach().numpy())
    out = np.empty_like(u)
    _with_threads(
        _spm_vel2mom_kernel,
        u,
        out,
        w["wx100"],
        w["wx010"],
        w["wx001"],
        w["wy100"],
        w["wy010"],
        w["wy001"],
        w["wz100"],
        w["wz010"],
        w["wz001"],
        w["lam0"],
        w["w110"],
        w["w101"],
        w["w011"],
        w["w200"],
        w["w020"],
        w["w002"],
        1.0 / w["v0"],
        1.0 / w["v1"],
        1.0 / w["v2"],
        w["w2"],
    )
    return torch.from_numpy(out)


@njit(parallel=True, cache=True)
def _bspline2_sample_and_grad_kernel(vol, x, y, z, out_val, out_gx, out_gy, out_gz):
    n_chan, nz, ny, nx = vol.shape
    n = x.shape[0]
    n_blk = (n + 4095) // 4096
    for b in prange(n_blk):  # ty: ignore[not-iterable]
        for m in range(b * 4096, min(n, (b + 1) * 4096)):
            tx = x[m]
            cx = int(math.floor(tx + 0.5))
            dx = tx - cx
            ix0 = min(nx - 1, max(0, cx - 1))
            ix1 = min(nx - 1, max(0, cx))
            ix2 = min(nx - 1, max(0, cx + 1))
            wx0 = 0.5 * (0.5 - dx) * (0.5 - dx)
            wx1 = 0.75 - dx * dx
            wx2 = 0.5 * (0.5 + dx) * (0.5 + dx)
            dwx0 = dx - 0.5
            dwx1 = -2.0 * dx
            dwx2 = dx + 0.5

            ty = y[m]
            cy = int(math.floor(ty + 0.5))
            dy = ty - cy
            iy0 = min(ny - 1, max(0, cy - 1))
            iy1 = min(ny - 1, max(0, cy))
            iy2 = min(ny - 1, max(0, cy + 1))
            wy0 = 0.5 * (0.5 - dy) * (0.5 - dy)
            wy1 = 0.75 - dy * dy
            wy2 = 0.5 * (0.5 + dy) * (0.5 + dy)
            dwy0 = dy - 0.5
            dwy1 = -2.0 * dy
            dwy2 = dy + 0.5

            tz = z[m]
            cz = int(math.floor(tz + 0.5))
            dz = tz - cz
            iz0 = min(nz - 1, max(0, cz - 1))
            iz1 = min(nz - 1, max(0, cz))
            iz2 = min(nz - 1, max(0, cz + 1))
            wz0 = 0.5 * (0.5 - dz) * (0.5 - dz)
            wz1 = 0.75 - dz * dz
            wz2 = 0.5 * (0.5 + dz) * (0.5 + dz)
            dwz0 = dz - 0.5
            dwz1 = -2.0 * dz
            dwz2 = dz + 0.5

            for c in range(n_chan):
                # Slice z0
                r00 = vol[c, iz0, iy0]
                sx00 = r00[ix0] * wx0 + r00[ix1] * wx1 + r00[ix2] * wx2
                dsx00 = r00[ix0] * dwx0 + r00[ix1] * dwx1 + r00[ix2] * dwx2
                r01 = vol[c, iz0, iy1]
                sx01 = r01[ix0] * wx0 + r01[ix1] * wx1 + r01[ix2] * wx2
                dsx01 = r01[ix0] * dwx0 + r01[ix1] * dwx1 + r01[ix2] * dwx2
                r02 = vol[c, iz0, iy2]
                sx02 = r02[ix0] * wx0 + r02[ix1] * wx1 + r02[ix2] * wx2
                dsx02 = r02[ix0] * dwx0 + r02[ix1] * dwx1 + r02[ix2] * dwx2
                v0 = wy0 * sx00 + wy1 * sx01 + wy2 * sx02
                gx0 = wy0 * dsx00 + wy1 * dsx01 + wy2 * dsx02
                gy0 = dwy0 * sx00 + dwy1 * sx01 + dwy2 * sx02

                # Slice z1
                r10 = vol[c, iz1, iy0]
                sx10 = r10[ix0] * wx0 + r10[ix1] * wx1 + r10[ix2] * wx2
                dsx10 = r10[ix0] * dwx0 + r10[ix1] * dwx1 + r10[ix2] * dwx2
                r11 = vol[c, iz1, iy1]
                sx11 = r11[ix0] * wx0 + r11[ix1] * wx1 + r11[ix2] * wx2
                dsx11 = r11[ix0] * dwx0 + r11[ix1] * dwx1 + r11[ix2] * dwx2
                r12 = vol[c, iz1, iy2]
                sx12 = r12[ix0] * wx0 + r12[ix1] * wx1 + r12[ix2] * wx2
                dsx12 = r12[ix0] * dwx0 + r12[ix1] * dwx1 + r12[ix2] * dwx2
                v1 = wy0 * sx10 + wy1 * sx11 + wy2 * sx12
                gx1 = wy0 * dsx10 + wy1 * dsx11 + wy2 * dsx12
                gy1 = dwy0 * sx10 + dwy1 * sx11 + dwy2 * sx12

                # Slice z2
                r20 = vol[c, iz2, iy0]
                sx20 = r20[ix0] * wx0 + r20[ix1] * wx1 + r20[ix2] * wx2
                dsx20 = r20[ix0] * dwx0 + r20[ix1] * dwx1 + r20[ix2] * dwx2
                r21 = vol[c, iz2, iy1]
                sx21 = r21[ix0] * wx0 + r21[ix1] * wx1 + r21[ix2] * wx2
                dsx21 = r21[ix0] * dwx0 + r21[ix1] * dwx1 + r21[ix2] * dwx2
                r22 = vol[c, iz2, iy2]
                sx22 = r22[ix0] * wx0 + r22[ix1] * wx1 + r22[ix2] * wx2
                dsx22 = r22[ix0] * dwx0 + r22[ix1] * dwx1 + r22[ix2] * dwx2
                v2 = wy0 * sx20 + wy1 * sx21 + wy2 * sx22
                gx2 = wy0 * dsx20 + wy1 * dsx21 + wy2 * dsx22
                gy2 = dwy0 * sx20 + dwy1 * sx21 + dwy2 * sx22

                out_val[m, c] = wz0 * v0 + wz1 * v1 + wz2 * v2
                out_gx[m, c] = wz0 * gx0 + wz1 * gx1 + wz2 * gx2
                out_gy[m, c] = wz0 * gy0 + wz1 * gy1 + wz2 * gy2
                out_gz[m, c] = dwz0 * v0 + dwz1 * v1 + dwz2 * v2


def bspline2_sample_and_grad_cpu(
    volume: Tensor, x: Tensor, y: Tensor, z: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Fused degree-2 B-spline value + coordinate gradients on CPU: four ``(N, C)`` tensors."""
    vol = np.ascontiguousarray(volume.detach().numpy())
    dt = vol.dtype
    xs, ys, zs = (np.ascontiguousarray(t.detach().to(volume.dtype).numpy()) for t in (x, y, z))
    n, n_chan = xs.shape[0], vol.shape[0]
    out_val = np.empty((n, n_chan), dtype=dt)
    out_gx = np.empty((n, n_chan), dtype=dt)
    out_gy = np.empty((n, n_chan), dtype=dt)
    out_gz = np.empty((n, n_chan), dtype=dt)
    with numba_threads():
        _bspline2_sample_and_grad_kernel(vol, xs, ys, zs, out_val, out_gx, out_gy, out_gz)
    return (
        torch.from_numpy(out_val),
        torch.from_numpy(out_gx),
        torch.from_numpy(out_gy),
        torch.from_numpy(out_gz),
    )


@njit(parallel=True, cache=True)
def _gmm_resp_1ch_kernel(y, prior, means, log_const, neg_half_inv_var, tissue_of, resp, loglik):
    n_vox = y.shape[0]
    n_tissue = prior.shape[1]
    n_gauss = means.shape[0]
    n_blk = (n_vox + 4095) // 4096
    for b in prange(n_blk):  # ty: ignore[not-iterable]
        lp = np.empty(n_tissue, np.float64)
        ld = np.empty(n_gauss, np.float64)
        for v in range(b * 4096, min(n_vox, (b + 1) * 4096)):
            yv = float(y[v])
            for t in range(n_tissue):
                pt = float(prior[v, t])
                if pt < 1e-40:
                    pt = 1e-40
                lp[t] = math.log(pt)
            mx = -1e300
            for k in range(n_gauss):
                d = yv - means[k]
                val = log_const[k] + neg_half_inv_var[k] * d * d + lp[tissue_of[k]]
                ld[k] = val
                if val > mx:
                    mx = val
            s = 0.0
            for k in range(n_gauss):
                e = math.exp(ld[k] - mx)
                ld[k] = e
                s += e
            loglik[v] = mx + math.log(s)
            inv_s = 1.0 / s
            for k in range(n_gauss):
                resp[v, k] = ld[k] * inv_s


def gmm_responsibilities_1ch_cpu(
    corrected: Tensor,
    prior: Tensor,
    means: Tensor,
    covs: Tensor,
    mix: Tensor,
    tissue_of: Tensor,
) -> tuple[Tensor, Tensor]:
    """Fused single-channel CPU E-step: ``(resp, loglik)`` in one pass with no intermediates."""
    dt = corrected.dtype
    y = np.ascontiguousarray(corrected.detach().reshape(-1).numpy())
    pr = np.ascontiguousarray(prior.detach().to(dt).numpy())
    var = covs[0, 0].detach().to(torch.float64).numpy()
    mu = np.ascontiguousarray(means[0].detach().to(torch.float64).numpy())
    mx = np.maximum(mix.detach().to(torch.float64).numpy(), 1e-40)
    log_const = np.ascontiguousarray(np.log(mx) - 0.5 * (math.log(2.0 * math.pi) + np.log(var)))
    neg_half_inv_var = np.ascontiguousarray(-0.5 / var)
    t_of = np.ascontiguousarray(tissue_of.detach().numpy(), dtype=np.int64)
    np_dt = y.dtype
    resp = np.empty((y.shape[0], mu.shape[0]), dtype=np_dt)
    loglik = np.empty((y.shape[0],), dtype=np_dt)
    _with_threads(
        _gmm_resp_1ch_kernel,
        y,
        pr,
        mu,
        log_const,
        neg_half_inv_var,
        t_of,
        resp,
        loglik,
    )
    return torch.from_numpy(resp), torch.from_numpy(loglik)


@njit(parallel=True, cache=True)
def _spm_vel2mom_apply_a_kernel(
    u,
    g_data,
    out,
    sk0,
    sk1,
    sk2,
    pe_axis,
    wx100,
    wx010,
    wx001,
    wy100,
    wy010,
    wy001,
    wz100,
    wz010,
    wz001,
    lam0,
    w110,
    w101,
    w011,
    w200,
    w020,
    w002,
    inv_v0,
    inv_v1,
    inv_v2,
    w2,
    slice_dots,
):
    gz, gy, gx, _ = u.shape
    dt = u.dtype
    inv_sk = (dt.type(1.0 / sk0), dt.type(1.0 / sk1), dt.type(1.0 / sk2))
    inv_sk2 = (
        dt.type(1.0 / (sk0 * sk0)),
        dt.type(1.0 / (sk1 * sk1)),
        dt.type(1.0 / (sk2 * sk2)),
    )
    k_x = (
        dt.type(wx100) * inv_sk2[0],
        dt.type(wy100) * inv_sk2[1],
        dt.type(wz100) * inv_sk2[2],
    )
    k_y = (
        dt.type(wx010) * inv_sk2[0],
        dt.type(wy010) * inv_sk2[1],
        dt.type(wz010) * inv_sk2[2],
    )
    k_z = (
        dt.type(wx001) * inv_sk2[0],
        dt.type(wy001) * inv_sk2[1],
        dt.type(wz001) * inv_sk2[2],
    )
    inv_v_sk2 = (
        dt.type(inv_v0) * inv_sk2[0],
        dt.type(inv_v1) * inv_sk2[1],
        dt.type(inv_v2) * inv_sk2[2],
    )
    lam0_t = dt.type(lam0)
    w110_t = dt.type(w110)
    w101_t = dt.type(w101)
    w011_t = dt.type(w011)
    w200_t = dt.type(w200)
    w020_t = dt.type(w020)
    w002_t = dt.type(w002)
    w2_t = dt.type(w2)
    has_110 = w110 != 0.0
    has_101 = w101 != 0.0
    has_011 = w011 != 0.0
    has_200 = w200 != 0.0
    has_020 = w020 != 0.0
    has_002 = w002 != 0.0
    has_w2 = w2 != 0.0
    w2_01 = w2_t * inv_sk[0] * inv_sk[1]
    w2_02 = w2_t * inv_sk[0] * inv_sk[2]
    w2_12 = w2_t * inv_sk[1] * inv_sk[2]

    for z in prange(gz):  # ty: ignore[not-iterable]
        zm1 = _sym_mirror(z - 1, gz)
        zp1 = _sym_mirror(z + 1, gz)
        zm2 = _sym_mirror(z - 2, gz)
        zp2 = _sym_mirror(z + 2, gz)
        hz_m = z > 0
        hz_p = z + 1 < gz
        z_dot = 0.0
        for y in range(gy):
            ym1 = _sym_mirror(y - 1, gy)
            yp1 = _sym_mirror(y + 1, gy)
            ym2 = _sym_mirror(y - 2, gy)
            yp2 = _sym_mirror(y + 2, gy)
            hy_m = y > 0
            hy_p = y + 1 < gy
            for x in range(gx):
                xm1 = _sym_mirror(x - 1, gx)
                xp1 = _sym_mirror(x + 1, gx)
                xm2 = _sym_mirror(x - 2, gx)
                xp2 = _sym_mirror(x + 2, gx)
                hx_m = x > 0
                hx_p = x + 1 < gx

                u0 = u[z, y, x, 0]
                u1 = u[z, y, x, 1]
                u2 = u[z, y, x, 2]
                g0 = g_data[z, y, x, 0]
                g1 = g_data[z, y, x, 1]
                g2 = g_data[z, y, x, 2]
                gp = g0 * u0 + g1 * u1 + g2 * u2

                for c in range(3):
                    if pe_axis >= 0 and c != pe_axis:
                        out[z, y, x, c] = dt.type(0.0)
                        continue
                    ctr = u[z, y, x, c]
                    g = (
                        k_x[c] * ((u[z, y, xm1, c] - ctr) + (u[z, y, xp1, c] - ctr))
                        + k_y[c] * ((u[z, ym1, x, c] - ctr) + (u[z, yp1, x, c] - ctr))
                        + k_z[c] * ((u[zm1, y, x, c] - ctr) + (u[zp1, y, x, c] - ctr))
                    )
                    iso = lam0_t * ctr
                    if has_110:
                        iso += w110_t * (
                            (u[z, ym1, xm1, c] - ctr)
                            + (u[z, ym1, xp1, c] - ctr)
                            + (u[z, yp1, xm1, c] - ctr)
                            + (u[z, yp1, xp1, c] - ctr)
                        )
                    if has_101:
                        iso += w101_t * (
                            (u[zm1, y, xm1, c] - ctr)
                            + (u[zm1, y, xp1, c] - ctr)
                            + (u[zp1, y, xm1, c] - ctr)
                            + (u[zp1, y, xp1, c] - ctr)
                        )
                    if has_011:
                        iso += w011_t * (
                            (u[zm1, ym1, x, c] - ctr)
                            + (u[zm1, yp1, x, c] - ctr)
                            + (u[zp1, ym1, x, c] - ctr)
                            + (u[zp1, yp1, x, c] - ctr)
                        )
                    if has_200:
                        iso += w200_t * ((u[z, y, xm2, c] - ctr) + (u[z, y, xp2, c] - ctr))
                    if has_020:
                        iso += w020_t * ((u[z, ym2, x, c] - ctr) + (u[z, yp2, x, c] - ctr))
                    if has_002:
                        iso += w002_t * ((u[zm2, y, x, c] - ctr) + (u[zp2, y, x, c] - ctr))
                    g += iso * inv_v_sk2[c]

                    if has_w2:
                        if c == 0:
                            c1 = dt.type(0.0)
                            if hx_p and hy_m:
                                c1 += u[z, y - 1, x + 1, 1]
                            if hx_p and hy_p:
                                c1 -= u[z, y + 1, x + 1, 1]
                            if hx_m and hy_p:
                                c1 += u[z, y + 1, x - 1, 1]
                            if hx_m and hy_m:
                                c1 -= u[z, y - 1, x - 1, 1]
                            c2 = dt.type(0.0)
                            if hx_p and hz_m:
                                c2 += u[z - 1, y, x + 1, 2]
                            if hx_p and hz_p:
                                c2 -= u[z + 1, y, x + 1, 2]
                            if hx_m and hz_p:
                                c2 += u[z + 1, y, x - 1, 2]
                            if hx_m and hz_m:
                                c2 -= u[z - 1, y, x - 1, 2]
                            g += w2_01 * c1 + w2_02 * c2
                        elif c == 1:
                            c0 = dt.type(0.0)
                            if hy_p and hx_m:
                                c0 += u[z, y + 1, x - 1, 0]
                            if hy_p and hx_p:
                                c0 -= u[z, y + 1, x + 1, 0]
                            if hy_m and hx_p:
                                c0 += u[z, y - 1, x + 1, 0]
                            if hy_m and hx_m:
                                c0 -= u[z, y - 1, x - 1, 0]
                            c2 = dt.type(0.0)
                            if hy_p and hz_m:
                                c2 += u[z - 1, y + 1, x, 2]
                            if hy_p and hz_p:
                                c2 -= u[z + 1, y + 1, x, 2]
                            if hy_m and hz_p:
                                c2 += u[z + 1, y - 1, x, 2]
                            if hy_m and hz_m:
                                c2 -= u[z - 1, y - 1, x, 2]
                            g += w2_01 * c0 + w2_12 * c2
                        else:
                            c0 = dt.type(0.0)
                            if hz_p and hx_m:
                                c0 += u[z + 1, y, x - 1, 0]
                            if hz_p and hx_p:
                                c0 -= u[z + 1, y, x + 1, 0]
                            if hz_m and hx_p:
                                c0 += u[z - 1, y, x + 1, 0]
                            if hz_m and hx_m:
                                c0 -= u[z - 1, y, x - 1, 0]
                            c1 = dt.type(0.0)
                            if hz_p and hy_m:
                                c1 += u[z + 1, y - 1, x, 1]
                            if hz_p and hy_p:
                                c1 -= u[z + 1, y + 1, x, 1]
                            if hz_m and hy_p:
                                c1 += u[z - 1, y + 1, x, 1]
                            if hz_m and hy_m:
                                c1 -= u[z - 1, y - 1, x, 1]
                            g += w2_02 * c0 + w2_12 * c1

                    gc = g0 if c == 0 else (g1 if c == 1 else g2)
                    val = gc * gp + g
                    out[z, y, x, c] = val
                    z_dot += float(ctr) * float(val)
        slice_dots[z] = z_dot


def segment_cg_apply_a_cpu(
    p: Tensor,
    g_data: Tensor,
    w: dict[str, float],
    sk: tuple[int, int, int],
    pe_axis: int | None,
    out: Tensor,
) -> float:
    """Fused CPU ``(g_data·g_dataᵀ + L_sk)·p`` + float64 dot product ``<p, Ap>``."""
    u = np.ascontiguousarray(p.detach().numpy())
    g = np.ascontiguousarray(g_data.detach().numpy())
    o = out.numpy()
    slice_dots = np.empty(u.shape[0], dtype=np.float64)
    _with_threads(
        _spm_vel2mom_apply_a_kernel,
        u,
        g,
        o,
        float(sk[0]),
        float(sk[1]),
        float(sk[2]),
        -1 if pe_axis is None else int(pe_axis),
        w["wx100"],
        w["wx010"],
        w["wx001"],
        w["wy100"],
        w["wy010"],
        w["wy001"],
        w["wz100"],
        w["wz010"],
        w["wz001"],
        w["lam0"],
        w["w110"],
        w["w101"],
        w["w011"],
        w["w200"],
        w["w020"],
        w["w002"],
        1.0 / w["v0"],
        1.0 / w["v1"],
        1.0 / w["v2"],
        w["w2"],
        slice_dots,
    )
    return float(slice_dots.sum())


@njit(parallel=True, cache=True)
def _cg_step_xr_kernel(x, r, p, ap, alpha):
    n = x.size
    a = x.dtype.type(alpha)
    n_blk = (n + 8191) // 8192
    for b in prange(n_blk):  # ty: ignore[not-iterable]
        for i in range(b * 8192, min(n, (b + 1) * 8192)):
            x[i] += a * p[i]
            r[i] -= a * ap[i]


@njit(parallel=True, cache=True)
def _cg_dot_kernel(a, b, blk_sums):
    n = a.size
    n_blk = blk_sums.size
    for blk in prange(n_blk):  # ty: ignore[not-iterable]
        s = 0.0
        for i in range(blk * 8192, min(n, (blk + 1) * 8192)):
            s += float(a[i]) * float(b[i])
        blk_sums[blk] = s


@njit(parallel=True, cache=True)
def _cg_update_p_kernel(p, z, beta):
    n = p.size
    b_t = p.dtype.type(beta)
    n_blk = (n + 8191) // 8192
    for blk in prange(n_blk):  # ty: ignore[not-iterable]
        for i in range(blk * 8192, min(n, (blk + 1) * 8192)):
            p[i] = z[i] + b_t * p[i]


def segment_cg_solve_cpu(
    beta: Tensor,
    g_data: Tensor,
    w: dict[str, float],
    sk: tuple[int, int, int],
    pe_axis: int | None,
    n_iter: int,
    precond_np,
) -> Tensor:
    """In-place fused CPU PCG solver for ``segment.py`` (zero intermediate allocations)."""
    x = torch.zeros_like(beta, memory_format=torch.contiguous_format)
    r = beta.detach().contiguous().clone()
    z = precond_np(r)
    p = z.clone()
    ap = torch.empty_like(beta, memory_format=torch.contiguous_format)
    x_flat = x.numpy().reshape(-1)
    r_flat = r.numpy().reshape(-1)
    p_flat = p.numpy().reshape(-1)
    ap_flat = ap.numpy().reshape(-1)
    n_blk = (x_flat.size + 8191) // 8192
    blk_sums = np.empty(n_blk, dtype=np.float64)
    _with_threads(_cg_dot_kernel, r_flat, z.numpy().reshape(-1), blk_sums)
    rz = float(blk_sums.sum())
    for _ in range(n_iter):
        pap = segment_cg_apply_a_cpu(p, g_data, w, sk, pe_axis, ap)
        alpha = rz / max(pap, 1e-30)
        _with_threads(_cg_step_xr_kernel, x_flat, r_flat, p_flat, ap_flat, alpha)
        z = precond_np(r)
        z_flat = z.numpy().reshape(-1)
        _with_threads(_cg_dot_kernel, r_flat, z_flat, blk_sums)
        rz_new = float(blk_sums.sum())
        beta_cg = rz_new / max(rz, 1e-30)
        _with_threads(_cg_update_p_kernel, p_flat, z_flat, beta_cg)
        rz = rz_new
    return x


@njit(parallel=True, cache=True)
def _box_dilate_1d_x(src, dst, r):
    nz, ny, nx = src.shape
    for z in prange(nz):  # ty: ignore[not-iterable]
        for y in range(ny):
            last = -r - 1
            for x in range(nx):
                if src[z, y, x]:
                    last = x
                dst[z, y, x] = 1 if (x - last) <= r else 0
            nxt = nx + r + 1
            for x in range(nx - 1, -1, -1):
                if src[z, y, x]:
                    nxt = x
                if (nxt - x) <= r:
                    dst[z, y, x] = 1


@njit(parallel=True, cache=True)
def _box_dilate_1d_y(src, dst, r):
    nz, ny, nx = src.shape
    for z in prange(nz):  # ty: ignore[not-iterable]
        for x in range(nx):
            last = -r - 1
            for y in range(ny):
                if src[z, y, x]:
                    last = y
                dst[z, y, x] = 1 if (y - last) <= r else 0
            nxt = ny + r + 1
            for y in range(ny - 1, -1, -1):
                if src[z, y, x]:
                    nxt = y
                if (nxt - y) <= r:
                    dst[z, y, x] = 1


@njit(parallel=True, cache=True)
def _box_dilate_1d_z(src, dst, r):
    nz, ny, nx = src.shape
    for y in prange(ny):  # ty: ignore[not-iterable]
        for x in range(nx):
            last = -r - 1
            for z in range(nz):
                if src[z, y, x]:
                    last = z
                dst[z, y, x] = 1 if (z - last) <= r else 0
            nxt = nz + r + 1
            for z in range(nz - 1, -1, -1):
                if src[z, y, x]:
                    nxt = z
                if (nxt - z) <= r:
                    dst[z, y, x] = 1


@njit(cache=True)
def _l1_dilate_3d(mask_u8, k6):
    """Exact 3-D L1 (6-connected) dilation by radius ``k6`` via 2-sweep Manhattan DT."""
    nz, ny, nx = mask_u8.shape
    inf = np.int32(k6 + 1)
    dist = np.empty((nz, ny, nx), dtype=np.int32)
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                if mask_u8[z, y, x]:
                    d = np.int32(0)
                else:
                    d = inf
                    if z > 0:
                        cand = dist[z - 1, y, x] + 1
                        if cand < d:
                            d = cand
                    if y > 0:
                        cand = dist[z, y - 1, x] + 1
                        if cand < d:
                            d = cand
                    if x > 0:
                        cand = dist[z, y, x - 1] + 1
                        if cand < d:
                            d = cand
                dist[z, y, x] = d
    out = np.empty((nz, ny, nx), dtype=np.bool_)
    for z in range(nz - 1, -1, -1):
        for y in range(ny - 1, -1, -1):
            for x in range(nx - 1, -1, -1):
                d = dist[z, y, x]
                if d > 0:
                    if z + 1 < nz:
                        cand = dist[z + 1, y, x] + 1
                        if cand < d:
                            d = cand
                    if y + 1 < ny:
                        cand = dist[z, y + 1, x] + 1
                        if cand < d:
                            d = cand
                    if x + 1 < nx:
                        cand = dist[z, y, x + 1] + 1
                        if cand < d:
                            d = cand
                    dist[z, y, x] = d
                out[z, y, x] = d <= k6
    return out


def dilate_octagonal_cpu(support: Tensor, radius: int) -> Tensor:
    """Bit-identical Minkowski factorization of alternating 6/26-connected dilation."""
    k26 = radius // 2
    k6 = (radius + 1) // 2
    cur = np.ascontiguousarray(support.detach().to(torch.uint8).numpy())
    if k26 > 0:
        tmp = np.empty_like(cur)
        _with_threads(_box_dilate_1d_x, cur, tmp, k26)
        _with_threads(_box_dilate_1d_y, tmp, cur, k26)
        _with_threads(_box_dilate_1d_z, cur, tmp, k26)
        cur = tmp
    if k6 > 0:
        out = _l1_dilate_3d(cur, k6)
        return torch.from_numpy(out)
    return torch.from_numpy(cur != 0)


@njit_aten(parallel=True, cache=True)
def _sample_grad_3ch_kernel(grad, ax, ay, az, bi, bj, bk, slo, sxhi, syhi, szhi, gout):
    nz, ny, nx = grad.shape[1], grad.shape[2], grad.shape[3]
    n = ax.shape[0]
    block = 4096
    for blk in prange((n + block - 1) // block):  # ty: ignore[not-iterable]
        for p in range(blk * block, min(n, (blk + 1) * block)):
            sx = min(max(ax[p] + bi[p], slo), sxhi)
            sy = min(max(ay[p] + bj[p], slo), syhi)
            sz = min(max(az[p] + bk[p], slo), szhi)
            i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse = _corner_weights(
                _border_index(sx, nx), _border_index(sy, ny), _border_index(sz, nz), nx, ny, nz
            )
            gout[0, p] = _sample_planar(
                grad, 0, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
            )
            gout[1, p] = _sample_planar(
                grad, 1, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
            )
            gout[2, p] = _sample_planar(
                grad, 2, i0, j0, k0, oi, oj, ok, tnw, tne, tsw, tse, bnw, bne, bsw, bse
            )


def sample_grad_3ch_cpu(
    grad_3ch: Tensor,
    ax: Tensor,
    ay: Tensor,
    az: Tensor,
    base_i: Tensor,
    base_j: Tensor,
    base_k: Tensor,
) -> Tensor:
    """Bit-identical grad-only companion to :func:`compose_and_sample_cpu`: returns ``(3, B, V)``."""
    b, v = ax.shape
    nz, ny, nx = grad_3ch.shape[1], grad_3ch.shape[2], grad_3ch.shape[3]
    gout = np.empty((3, b * v), dtype=np.float32)
    _with_threads(
        _sample_grad_3ch_kernel,
        grad_3ch.contiguous().numpy(),
        ax.detach().contiguous().reshape(-1).numpy(),
        ay.detach().contiguous().reshape(-1).numpy(),
        az.detach().contiguous().reshape(-1).numpy(),
        base_i.contiguous().reshape(-1).numpy(),
        base_j.contiguous().reshape(-1).numpy(),
        base_k.contiguous().reshape(-1).numpy(),
        np.float32(-0.499),
        np.float32(nx - 0.501),
        np.float32(ny - 0.501),
        np.float32(nz - 0.501),
        gout,
    )
    return torch.from_numpy(gout).reshape(3, b, v)


@njit(parallel=True, cache=True)
def _local_pearson_pairs_bins_kernel(
    warped_flat,
    pos_sorted,
    w_sorted,
    wx_sorted,
    bin_ptr,
    sw,
    sw_safe,
    swx,
    xv,
    valid_base,
    cmax,
    ppow,
    contrib_out,
    wcon_out,
):
    n_bins = sw.shape[0]
    for b in prange(n_bins):  # ty: ignore[not-iterable]
        if not valid_base[b]:
            contrib_out[b] = 0.0
            wcon_out[b] = 0.0
            continue
        start = bin_ptr[b]
        end = bin_ptr[b + 1]
        swy = 0.0
        swyy = 0.0
        swxy = 0.0
        for m in range(start, end):
            y = float(warped_flat[pos_sorted[m]])
            wy = float(w_sorted[m]) * y
            swy += wy
            swyy += wy * y
            swxy += float(wx_sorted[m]) * y
        sws = float(sw_safe[b])
        yv = swyy - swy * swy / sws
        if yv > 0.0:
            xy = swxy - float(swx[b]) * swy / sws
            denom = math.sqrt(max(float(xv[b]) * yv, 1e-24))
            pcor = xy / denom
            if pcor > cmax:
                pcor = cmax
            elif pcor < -cmax:
                pcor = -cmax
            p = math.log((1.0 + pcor) / (1.0 - pcor))
            ap = abs(p)
            pabs = ap if ppow == 1.0 else (ap**ppow)
            ws = float(sw[b])
            contrib_out[b] = ws * p * pabs
            wcon_out[b] = ws
        else:
            contrib_out[b] = 0.0
            wcon_out[b] = 0.0


@njit(parallel=True, cache=True)
def _local_pearson_pairs_reduce_kernel(contrib, wcon, patch_ptr, out):
    n_patch = out.shape[0]
    for p in prange(n_patch):  # ty: ignore[not-iterable]
        num = 0.0
        den = 0.0
        for b in range(patch_ptr[p], patch_ptr[p + 1]):
            num += contrib[b]
            den += wcon[b]
        out[p] = (0.25 * num / den) if den > 0.0 else 0.0


def local_pearson_pairs_cpu(
    warped: Tensor,
    pos_sorted: np.ndarray,
    w_sorted: np.ndarray,
    wx_sorted: np.ndarray,
    bin_ptr: np.ndarray,
    patch_ptr: np.ndarray,
    sw: np.ndarray,
    sw_safe: np.ndarray,
    swx: np.ndarray,
    xv: np.ndarray,
    valid_base: np.ndarray,
    cmax: float,
    ppow: float,
) -> Tensor:
    """Fused, deterministic CPU local-Pearson scorer for Qwarp patches (zero index_add)."""
    n_bins = sw.shape[0]
    n_patch = patch_ptr.shape[0] - 1
    w_flat = np.ascontiguousarray(warped.detach().reshape(-1).numpy())
    contrib = np.empty(n_bins, dtype=np.float64)
    wcon = np.empty(n_bins, dtype=np.float64)
    out = np.empty(n_patch, dtype=np.float32 if warped.dtype == torch.float32 else np.float64)
    _with_threads(
        _local_pearson_pairs_bins_kernel,
        w_flat,
        pos_sorted,
        w_sorted,
        wx_sorted,
        bin_ptr,
        sw,
        sw_safe,
        swx,
        xv,
        valid_base,
        float(cmax),
        float(ppow),
        contrib,
        wcon,
    )
    _with_threads(_local_pearson_pairs_reduce_kernel, contrib, wcon, patch_ptr, out)
    return torch.from_numpy(out).to(warped.dtype)


@njit(parallel=True, cache=True)
def _local_pearson_batched_kernel(
    warped_flat,
    gather_sorted,
    w_sorted,
    wb_sorted,
    bin_ptr,
    sw,
    sw_safe,
    swx,
    xv,
    valid_base,
    score_weight,
    n_populated,
    cmax,
    ppow,
    out,
):
    B = warped_flat.shape[0]
    n_bins = sw.shape[0]
    for b_idx in prange(B):  # ty: ignore[not-iterable]
        row = warped_flat[b_idx]
        num = 0.0
        den = 0.0
        n_ok = 0
        for k in range(n_bins):
            if not valid_base[k]:
                continue
            start = bin_ptr[k]
            end = bin_ptr[k + 1]
            swy = 0.0
            swyy = 0.0
            swxy = 0.0
            for m in range(start, end):
                y = float(row[gather_sorted[m]])
                wy = float(w_sorted[m]) * y
                swy += wy
                swyy += wy * y
                swxy += float(wb_sorted[m]) * y
            sws = float(sw_safe[k])
            yv = swyy - swy * swy / sws
            if yv > 0.0:
                xy = swxy - float(swx[k]) * swy / sws
                denom = math.sqrt(max(float(xv[k]) * yv, 1e-24))
                pcor = xy / denom
                if pcor > cmax:
                    pcor = cmax
                elif pcor < -cmax:
                    pcor = -cmax
                p = math.log((1.0 + pcor) / (1.0 - pcor))
                ap = abs(p)
                pabs = ap if ppow == 1.0 else (ap**ppow)
                ws = float(score_weight[k])
                num += ws * p * pabs
                den += ws
                n_ok += 1
        if den > 0.0:
            agg = 0.25 * num / den
            if n_populated > 0:
                frac = float(n_ok) / float(n_populated)
                if frac > 1.0:
                    frac = 1.0
                agg *= frac * frac
            out[b_idx] = agg
        else:
            out[b_idx] = 0.0


def local_pearson_batched_cpu(
    warped_batch: Tensor,
    gather_sorted: np.ndarray,
    w_sorted: np.ndarray,
    wb_sorted: np.ndarray,
    bin_ptr: np.ndarray,
    sw: np.ndarray,
    sw_safe: np.ndarray,
    swx: np.ndarray,
    xv: np.ndarray,
    valid_base: np.ndarray,
    score_weight: np.ndarray,
    n_populated: int,
    cmax: float,
    ppow: float,
) -> Tensor:
    """Fused deterministic CPU batched local-Pearson scorer (zero intermediates, zero index_add)."""
    B = warped_batch.shape[0]
    flat = np.ascontiguousarray(warped_batch.detach().reshape(B, -1).numpy())
    out = np.empty(B, dtype=np.float32 if warped_batch.dtype == torch.float32 else np.float64)
    _with_threads(
        _local_pearson_batched_kernel,
        flat,
        gather_sorted,
        w_sorted,
        wb_sorted,
        bin_ptr,
        sw,
        sw_safe,
        swx,
        xv,
        valid_base,
        score_weight,
        int(n_populated),
        float(cmax),
        float(ppow),
        out,
    )
    return torch.from_numpy(out).to(warped_batch.dtype)


@njit(inline="always")
def _affine_trilinear_oob0(src, nx, ny, nz, sx, sy, sz):
    """Exact match to ``affine._trilinear_points_batched`` with half-voxel OOB zero."""
    if sx < -0.5 or sx > nx - 0.5 or sy < -0.5 or sy > ny - 0.5 or sz < -0.5 or sz > nz - 0.5:
        return 0.0
    if sx < 0.0:
        sx = 0.0
    elif sx > nx - 1.0:
        sx = float(nx - 1)
    if sy < 0.0:
        sy = 0.0
    elif sy > ny - 1.0:
        sy = float(ny - 1)
    if sz < 0.0:
        sz = 0.0
    elif sz > nz - 1.0:
        sz = float(nz - 1)
    x0 = int(math.floor(sx))
    if x0 > nx - 2 and nx >= 2:
        x0 = nx - 2
    y0 = int(math.floor(sy))
    if y0 > ny - 2 and ny >= 2:
        y0 = ny - 2
    z0 = int(math.floor(sz))
    if z0 > nz - 2 and nz >= 2:
        z0 = nz - 2
    fx = sx - x0
    fy = sy - y0
    fz = sz - z0
    x1 = x0 + 1 if nx > 1 else x0
    y1 = y0 + 1 if ny > 1 else y0
    z1 = z0 + 1 if nz > 1 else z0
    omx = 1.0 - fx
    omy = 1.0 - fy
    c00 = src[z0, y0, x0] * omx + src[z0, y0, x1] * fx
    c01 = src[z0, y1, x0] * omx + src[z0, y1, x1] * fx
    c10 = src[z1, y0, x0] * omx + src[z1, y0, x1] * fx
    c11 = src[z1, y1, x0] * omx + src[z1, y1, x1] * fx
    c0 = c00 * omy + c01 * fy
    c1 = c10 * omy + c11 * fy
    return c0 * (1.0 - fz) + c1 * fz


# No inline="always" on a kernel with its own fastmath: numba would compile the body under
# the caller's flags. LLVM inlines the call and keeps them.
_SUM = {"reassoc", "contract", "nsz"}
_PTS = 256  # points per pass of _affine_blok_sums


@njit(fastmath=_SUM | {"nnan"})
def _affine_cells(dims, m, pts, start, n, pos, cell, frac):  # pragma: no cover - compiled
    """The source cell and the fractions inside it of ``n`` points taken through ``m``;
    ``frac[3]`` is 1 inside the field of view and 0 outside. Coordinates are finite, which
    the clamps need to be told before they vectorise."""
    nx, ny, nz = dims
    f0, f1, h = np.float32(0.0), np.float32(1.0), np.float32(0.5)
    for a in range(3):
        ma, mb, mc, md = m[a, 0], m[a, 1], m[a, 2], m[a, 3]
        for i in range(n):
            q = start + i
            pos[a, i] = ma * pts[0, q] + mb * pts[1, q] + mc * pts[2, q] + md
    for i in range(n):
        x, y, z = pos[0, i], pos[1, i], pos[2, i]
        inside = (x >= -h) & (x <= nx - h) & (y >= -h) & (y <= ny - h) & (z >= -h) & (z <= nz - h)
        x = min(max(x, f0), np.float32(nx - 1))
        y = min(max(y, f0), np.float32(ny - 1))
        z = min(max(z, f0), np.float32(nz - 1))
        ix = min(np.int32(x), np.int32(nx - 2))
        iy = min(np.int32(y), np.int32(ny - 2))
        iz = min(np.int32(z), np.int32(nz - 2))
        frac[0, i] = x - np.float32(ix)
        frac[1, i] = y - np.float32(iy)
        frac[2, i] = z - np.float32(iz)
        frac[3, i] = f1 if inside else f0
        cell[i] = (iz * np.int32(ny) + iy) * np.int32(nx) + ix


@njit(fastmath=_SUM)
def _affine_blok_sums(src, dims, m, pts, w, wb, start, end, pos, cell, frac):  # pragma: no cover
    """Sums of w*y, w*y*y and wb*y over points ``start:end``, y the source at ``m @ pt``:
    _affine_trilinear_oob0 split into passes without a branch, which vectorise.

    ``src`` flat (z, y, x), every axis at least 2 long; ``pts`` (3, M); all float32. ``pos``/``cell``/``frac``
    are scratch, (3 | 1 | 4, _PTS)."""
    nx, ny, _ = dims
    row, plane, one = np.uint64(nx), np.uint64(nx * ny), np.uint64(1)
    swy = swyy = swxy = 0.0
    while start < end:
        n = min(_PTS, end - start)
        _affine_cells(dims, m, pts, start, n, pos, cell, frac)
        for i in range(n):
            q = np.uint64(cell[i])
            fx, fy = frac[0, i], frac[1, i]
            c00 = src[q] + (src[q + one] - src[q]) * fx
            q1 = q + row
            c01 = src[q1] + (src[q1 + one] - src[q1]) * fx
            q2 = q + plane
            c10 = src[q2] + (src[q2 + one] - src[q2]) * fx
            q3 = q2 + row
            c11 = src[q3] + (src[q3 + one] - src[q3]) * fx
            c0 = c00 + (c01 - c00) * fy
            c1 = c10 + (c11 - c10) * fy
            frac[3, i] *= c0 + (c1 - c0) * frac[2, i]
        for i in range(n):
            y = float(frac[3, i])
            wy = float(w[start + i]) * y
            swy += wy
            swyy += wy * y
            swxy += float(wb[start + i]) * y
        start += n
    return swy, swyy, swxy


@njit(fastmath=_SUM)
def _affine_blok_pull(src, dims, m, pts, w, wb, start, end, pull, pos, cell, frac, slope, g):
    """Add to ``g`` (3, 4) the gradient over ``m`` of a function of :func:`_affine_blok_sums`'s
    three sums, ``pull`` its gradient over them. Clamped along an axis, a sample does not
    move with the point, so its slope there is 0. ``slope`` is (3, _PTS) scratch."""
    nx, ny, nz = dims
    row, plane, one = np.uint64(nx), np.uint64(nx * ny), np.uint64(1)
    f0, f1, f2 = np.float32(0.0), np.float32(1.0), np.float32(2.0)
    p0, p1, p2 = np.float32(pull[0]), np.float32(pull[1]), np.float32(pull[2])
    top = (np.float32(nx - 1), np.float32(ny - 1), np.float32(nz - 1))
    while start < end:
        n = min(_PTS, end - start)
        _affine_cells(dims, m, pts, start, n, pos, cell, frac)
        for i in range(n):
            q = np.uint64(cell[i])
            fx, fy, fz = frac[0, i], frac[1, i], frac[2, i]
            q1, q2 = q + row, q + plane
            q3 = q2 + row
            a, b, c, d = src[q], src[q1], src[q2], src[q3]
            ax, bx = src[q + one] - a, src[q1 + one] - b
            cx, ex = src[q2 + one] - c, src[q3 + one] - d
            a, b, c, d = a + ax * fx, b + bx * fx, c + cx * fx, d + ex * fx
            lo, hi = a + (b - a) * fy, c + (d - c) * fy
            lox, hix = ax + (bx - ax) * fy, cx + (ex - cx) * fy
            y = (lo + (hi - lo) * fz) * frac[3, i]
            t = (w[start + i] * (p0 + f2 * p1 * y) + wb[start + i] * p2) * frac[3, i]
            x_, y_, z_ = pos[0, i], pos[1, i], pos[2, i]
            slope[0, i] = t * (lox + (hix - lox) * fz) * (f1 if 0 <= x_ <= top[0] else f0)
            slope[1, i] = t * (b - a + (d - c - b + a) * fz) * (f1 if 0 <= y_ <= top[1] else f0)
            slope[2, i] = t * (hi - lo) * (f1 if 0 <= z_ <= top[2] else f0)
        for axis in range(3):
            g0 = g1 = g2 = g3 = 0.0
            for i in range(n):
                s = float(slope[axis, i])
                g0 += s * pts[0, start + i]
                g1 += s * pts[1, start + i]
                g2 += s * pts[2, start + i]
                g3 += s
            g[axis, 0] += g0
            g[axis, 1] += g1
            g[axis, 2] += g2
            g[axis, 3] += g3
        start += n


@njit(parallel=True, cache=True)
def _blok_sums_kernel(src, dims, mats, pts, w, wb, ptr, out):
    nblok = ptr.size - 1
    for k in prange(mats.shape[0] * nblok):
        t, b = k // nblok, k % nblok
        pos, cell = np.empty((3, _PTS), np.float32), np.empty(_PTS, np.int32)
        frac = np.empty((4, _PTS), np.float32)
        out[t, b, 0], out[t, b, 1], out[t, b, 2] = _affine_blok_sums(
            src, dims, mats[t], pts, w, wb, ptr[b], ptr[b + 1], pos, cell, frac
        )


@njit(parallel=True, cache=True)
def _blok_pull_kernel(src, dims, mats, pts, w, wb, ptr, pull, out):
    nblok = ptr.size - 1
    for k in prange(mats.shape[0] * nblok):
        t, b = k // nblok, k % nblok
        pos, cell = np.empty((3, _PTS), np.float32), np.empty(_PTS, np.int32)
        frac, slope = np.empty((4, _PTS), np.float32), np.empty((3, _PTS), np.float32)
        _affine_blok_pull(
            src, dims, mats[t], pts, w, wb, ptr[b], ptr[b + 1], pull[t, b],
            pos, cell, frac, slope, out[t, b],
        )  # fmt: skip


def _blok_args(source: Tensor, matrices: Tensor, points: np.ndarray, *rest):
    nz, ny, nx = source.shape
    flat = np.ascontiguousarray(source.detach().numpy()).reshape(-1)
    mats = np.ascontiguousarray(matrices.detach().numpy(), dtype=np.float32)
    return flat, (nx, ny, nz), mats, points, *rest


def blok_sums_cpu(source, matrices, points, w, wx, bin_ptr) -> Tensor:
    """:func:`.blok_triton.blok_sums_cuda` on the CPU, in float64 and not shifted. ``points``
    is (3, M); every axis of ``source`` at least 2 long."""
    out = np.empty((matrices.shape[0], bin_ptr.size - 1, 3))
    _with_threads(_blok_sums_kernel, *_blok_args(source, matrices, points, w, wx, bin_ptr), out)
    return torch.from_numpy(out)


def blok_pull_cpu(source, matrices, points, w, wx, bin_ptr, pull: Tensor) -> Tensor:
    """:func:`.blok_triton.blok_pull_cuda` on the CPU."""
    out = np.zeros((matrices.shape[0], bin_ptr.size - 1, 3, 4))
    p = pull.detach().contiguous().numpy()
    _with_threads(_blok_pull_kernel, *_blok_args(source, matrices, points, w, wx, bin_ptr), p, out)
    return torch.from_numpy(out.sum(axis=1))


@njit(parallel=True, cache=True)
def _affine_sample_local_pearson_batch_kernel(
    src,
    mats,
    pts_sorted,
    w_sorted,
    wb_sorted,
    bin_ptr,
    sw,
    sw_safe,
    swx,
    xv,
    valid_base,
    score_weight,
    n_populated,
    cmax,
    ppow,
    out,
):
    """Parallel over candidates B (used when B >= 8, e.g. coarse search & CMA-ES)."""
    nz, ny, nx = src.shape
    B = mats.shape[0]
    n_bins = sw.shape[0]
    flat = src.reshape(-1)
    fast = min(nz, ny, nx) >= 2 and src.itemsize == 4 and pts_sorted.itemsize == 4
    for b_idx in prange(B):  # ty: ignore[not-iterable]
        pos = np.empty((3, _PTS), np.float32)
        cell = np.empty(_PTS, np.int32)
        frac = np.empty((4, _PTS), np.float32)
        m00 = float(mats[b_idx, 0, 0])
        m01 = float(mats[b_idx, 0, 1])
        m02 = float(mats[b_idx, 0, 2])
        m03 = float(mats[b_idx, 0, 3])
        m10 = float(mats[b_idx, 1, 0])
        m11 = float(mats[b_idx, 1, 1])
        m12 = float(mats[b_idx, 1, 2])
        m13 = float(mats[b_idx, 1, 3])
        m20 = float(mats[b_idx, 2, 0])
        m21 = float(mats[b_idx, 2, 1])
        m22 = float(mats[b_idx, 2, 2])
        m23 = float(mats[b_idx, 2, 3])
        num = 0.0
        den = 0.0
        n_ok = 0
        for k in range(n_bins):
            if not valid_base[k]:
                continue
            start = bin_ptr[k]
            end = bin_ptr[k + 1]
            if fast:
                swy, swyy, swxy = _affine_blok_sums(
                    flat,
                    (nx, ny, nz),
                    mats[b_idx],
                    pts_sorted,
                    w_sorted,
                    wb_sorted,
                    start,
                    end,
                    pos,
                    cell,
                    frac,
                )
            else:
                swy = swyy = swxy = 0.0
                for m in range(start, end):
                    px = float(pts_sorted[0, m])
                    py = float(pts_sorted[1, m])
                    pz = float(pts_sorted[2, m])
                    sx = m00 * px + m01 * py + m02 * pz + m03
                    sy = m10 * px + m11 * py + m12 * pz + m13
                    sz = m20 * px + m21 * py + m22 * pz + m23
                    y = _affine_trilinear_oob0(src, nx, ny, nz, sx, sy, sz)
                    wy = float(w_sorted[m]) * y
                    swy += wy
                    swyy += wy * y
                    swxy += float(wb_sorted[m]) * y
            sws = float(sw_safe[k])
            yv = swyy - swy * swy / sws
            if yv > 0.0:
                xy = swxy - float(swx[k]) * swy / sws
                denom = math.sqrt(max(float(xv[k]) * yv, 1e-24))
                pcor = xy / denom
                if pcor > cmax:
                    pcor = cmax
                elif pcor < -cmax:
                    pcor = -cmax
                p = math.log((1.0 + pcor) / (1.0 - pcor))
                ap = abs(p)
                pabs = ap if ppow == 1.0 else (ap**ppow)
                ws = float(score_weight[k])
                num += ws * p * pabs
                den += ws
                n_ok += 1
        if den > 0.0:
            agg = 0.25 * num / den
            if n_populated > 0:
                frac = float(n_ok) / float(n_populated)
                if frac > 1.0:
                    frac = 1.0
                agg *= frac * frac
            out[b_idx] = agg
        else:
            out[b_idx] = 0.0


@njit(parallel=True, cache=True)
def _affine_sample_local_pearson_bins_kernel(
    src,
    mats,
    pts_sorted,
    w_sorted,
    wb_sorted,
    bin_ptr,
    sw,
    sw_safe,
    swx,
    xv,
    valid_base,
    score_weight,
    cmax,
    ppow,
    contrib_out,
    wcon_out,
    ok_out,
):
    """Parallel over (B * n_bins) for small candidate batches (e.g. Powell / small CMA)."""
    nz, ny, nx = src.shape
    B = mats.shape[0]
    n_bins = sw.shape[0]
    total = B * n_bins
    flat = src.reshape(-1)
    fast = min(nz, ny, nx) >= 2 and src.itemsize == 4 and pts_sorted.itemsize == 4
    for idx in prange(total):  # ty: ignore[not-iterable]
        b_idx = idx // n_bins
        k = idx - b_idx * n_bins
        if not valid_base[k]:
            contrib_out[b_idx, k] = 0.0
            wcon_out[b_idx, k] = 0.0
            ok_out[b_idx, k] = 0
            continue
        pos = np.empty((3, _PTS), np.float32)
        cell = np.empty(_PTS, np.int32)
        frac = np.empty((4, _PTS), np.float32)
        m00 = float(mats[b_idx, 0, 0])
        m01 = float(mats[b_idx, 0, 1])
        m02 = float(mats[b_idx, 0, 2])
        m03 = float(mats[b_idx, 0, 3])
        m10 = float(mats[b_idx, 1, 0])
        m11 = float(mats[b_idx, 1, 1])
        m12 = float(mats[b_idx, 1, 2])
        m13 = float(mats[b_idx, 1, 3])
        m20 = float(mats[b_idx, 2, 0])
        m21 = float(mats[b_idx, 2, 1])
        m22 = float(mats[b_idx, 2, 2])
        m23 = float(mats[b_idx, 2, 3])
        start = bin_ptr[k]
        end = bin_ptr[k + 1]
        if fast:
            swy, swyy, swxy = _affine_blok_sums(
                flat,
                (nx, ny, nz),
                mats[b_idx],
                pts_sorted,
                w_sorted,
                wb_sorted,
                start,
                end,
                pos,
                cell,
                frac,
            )
        else:
            swy = swyy = swxy = 0.0
            for m in range(start, end):
                px = float(pts_sorted[0, m])
                py = float(pts_sorted[1, m])
                pz = float(pts_sorted[2, m])
                sx = m00 * px + m01 * py + m02 * pz + m03
                sy = m10 * px + m11 * py + m12 * pz + m13
                sz = m20 * px + m21 * py + m22 * pz + m23
                y = _affine_trilinear_oob0(src, nx, ny, nz, sx, sy, sz)
                wy = float(w_sorted[m]) * y
                swy += wy
                swyy += wy * y
                swxy += float(wb_sorted[m]) * y
        sws = float(sw_safe[k])
        yv = swyy - swy * swy / sws
        if yv > 0.0:
            xy = swxy - float(swx[k]) * swy / sws
            denom = math.sqrt(max(float(xv[k]) * yv, 1e-24))
            pcor = xy / denom
            if pcor > cmax:
                pcor = cmax
            elif pcor < -cmax:
                pcor = -cmax
            p = math.log((1.0 + pcor) / (1.0 - pcor))
            ap = abs(p)
            pabs = ap if ppow == 1.0 else (ap**ppow)
            ws = float(score_weight[k])
            contrib_out[b_idx, k] = ws * p * pabs
            wcon_out[b_idx, k] = ws
            ok_out[b_idx, k] = 1
        else:
            contrib_out[b_idx, k] = 0.0
            wcon_out[b_idx, k] = 0.0
            ok_out[b_idx, k] = 0


def affine_sample_local_pearson_cpu(
    source: Tensor,
    matrices: Tensor,
    pts_sorted: np.ndarray,
    w_sorted: np.ndarray,
    wb_sorted: np.ndarray,
    bin_ptr: np.ndarray,
    sw: np.ndarray,
    sw_safe: np.ndarray,
    swx: np.ndarray,
    xv: np.ndarray,
    valid_base: np.ndarray,
    score_weight: np.ndarray,
    n_populated: int,
    cmax: float,
    ppow: float,
) -> Tensor:
    """Single-pass CPU affine trilinear sample + local Pearson (zero (B, M) buffers).
    ``pts_sorted`` is (3, M), a row per axis."""
    B = matrices.shape[0]
    src_np = np.ascontiguousarray(source.detach().numpy())
    mats_np = np.ascontiguousarray(matrices.detach().to(source.dtype).numpy())
    out_dt = np.float32 if source.dtype == torch.float32 else np.float64
    if B >= max(8, torch.get_num_threads()):
        out = np.empty(B, dtype=out_dt)
        _with_threads(
            _affine_sample_local_pearson_batch_kernel,
            src_np,
            mats_np,
            pts_sorted,
            w_sorted,
            wb_sorted,
            bin_ptr,
            sw,
            sw_safe,
            swx,
            xv,
            valid_base,
            score_weight,
            int(n_populated),
            float(cmax),
            float(ppow),
            out,
        )
        return torch.from_numpy(out).to(source.dtype)
    n_bins = sw.shape[0]
    contrib = np.empty((B, n_bins), dtype=np.float64)
    wcon = np.empty((B, n_bins), dtype=np.float64)
    ok = np.empty((B, n_bins), dtype=np.int32)
    _with_threads(
        _affine_sample_local_pearson_bins_kernel,
        src_np,
        mats_np,
        pts_sorted,
        w_sorted,
        wb_sorted,
        bin_ptr,
        sw,
        sw_safe,
        swx,
        xv,
        valid_base,
        score_weight,
        float(cmax),
        float(ppow),
        contrib,
        wcon,
        ok,
    )
    num = contrib.sum(axis=1)
    den = wcon.sum(axis=1)
    agg = np.where(den > 0.0, 0.25 * num / np.maximum(den, 1e-12), 0.0)
    if n_populated > 0:
        frac = np.minimum(ok.sum(axis=1) / float(n_populated), 1.0)
        agg = agg * (frac * frac)
    return torch.from_numpy(agg.astype(out_dt)).to(source.dtype)


@njit(parallel=True, cache=True)
def _affine_overlap_sum_batch_kernel(src, mats, pts, weights, out):
    nz, ny, nx = src.shape
    B = mats.shape[0]
    M = pts.shape[0]
    for b_idx in prange(B):  # ty: ignore[not-iterable]
        m00 = float(mats[b_idx, 0, 0])
        m01 = float(mats[b_idx, 0, 1])
        m02 = float(mats[b_idx, 0, 2])
        m03 = float(mats[b_idx, 0, 3])
        m10 = float(mats[b_idx, 1, 0])
        m11 = float(mats[b_idx, 1, 1])
        m12 = float(mats[b_idx, 1, 2])
        m13 = float(mats[b_idx, 1, 3])
        m20 = float(mats[b_idx, 2, 0])
        m21 = float(mats[b_idx, 2, 1])
        m22 = float(mats[b_idx, 2, 2])
        m23 = float(mats[b_idx, 2, 3])
        acc = 0.0
        for m in range(M):
            px = float(pts[m, 0])
            py = float(pts[m, 1])
            pz = float(pts[m, 2])
            sx = m00 * px + m01 * py + m02 * pz + m03
            sy = m10 * px + m11 * py + m12 * pz + m13
            sz = m20 * px + m21 * py + m22 * pz + m23
            acc += _affine_trilinear_oob0(src, nx, ny, nz, sx, sy, sz) * float(weights[m])
        out[b_idx] = acc


@njit(parallel=True, cache=True)
def _affine_overlap_sum_chunks_kernel(src, mats, pts, weights, n_chunks, partials):
    nz, ny, nx = src.shape
    B = mats.shape[0]
    M = pts.shape[0]
    chunk = (M + n_chunks - 1) // n_chunks
    total = B * n_chunks
    for idx in prange(total):  # ty: ignore[not-iterable]
        b_idx = idx // n_chunks
        c = idx - b_idx * n_chunks
        s = c * chunk
        e = s + chunk
        if e > M:
            e = M
        m00 = float(mats[b_idx, 0, 0])
        m01 = float(mats[b_idx, 0, 1])
        m02 = float(mats[b_idx, 0, 2])
        m03 = float(mats[b_idx, 0, 3])
        m10 = float(mats[b_idx, 1, 0])
        m11 = float(mats[b_idx, 1, 1])
        m12 = float(mats[b_idx, 1, 2])
        m13 = float(mats[b_idx, 1, 3])
        m20 = float(mats[b_idx, 2, 0])
        m21 = float(mats[b_idx, 2, 1])
        m22 = float(mats[b_idx, 2, 2])
        m23 = float(mats[b_idx, 2, 3])
        acc = 0.0
        for m in range(s, e):
            px = float(pts[m, 0])
            py = float(pts[m, 1])
            pz = float(pts[m, 2])
            sx = m00 * px + m01 * py + m02 * pz + m03
            sy = m10 * px + m11 * py + m12 * pz + m13
            sz = m20 * px + m21 * py + m22 * pz + m23
            acc += _affine_trilinear_oob0(src, nx, ny, nz, sx, sy, sz) * float(weights[m])
        partials[b_idx, c] = acc


def affine_overlap_sum_cpu(
    src_cov: Tensor,
    matrices: Tensor,
    pts_np: np.ndarray,
    weights_np: np.ndarray,
) -> Tensor:
    """Single-pass CPU ``(sample(src_cov, M, pts) * weights).sum(-1)`` with zero (B, M) buffer."""
    B = matrices.shape[0]
    src_np = np.ascontiguousarray(src_cov.detach().numpy())
    mats_np = np.ascontiguousarray(matrices.detach().to(src_cov.dtype).numpy())
    out_dt = np.float32 if src_cov.dtype == torch.float32 else np.float64
    n_thr = max(1, torch.get_num_threads())
    if B >= max(4, n_thr) or pts_np.shape[0] < 4096:
        out = np.empty(B, dtype=np.float64)
        _with_threads(_affine_overlap_sum_batch_kernel, src_np, mats_np, pts_np, weights_np, out)
        return torch.from_numpy(out.astype(out_dt)).to(src_cov.dtype)
    n_chunks = min(max(n_thr * 2, 4), 32)
    partials = np.empty((B, n_chunks), dtype=np.float64)
    _with_threads(
        _affine_overlap_sum_chunks_kernel,
        src_np,
        mats_np,
        pts_np,
        weights_np,
        n_chunks,
        partials,
    )
    return torch.from_numpy(partials.sum(axis=1).astype(out_dt)).to(src_cov.dtype)


@njit(inline="always")
def _deposit_bilinear_y(y, j, wx0, wx1, yb, yi, nbm_f, nbm_i, hist):
    yy = (y - yb) * yi
    if yy < 0.0:
        yy = 0.0
    elif yy > nbm_f:
        yy = nbm_f
    kk = int(math.floor(yy))
    if kk < 0:
        kk = 0
    elif kk > nbm_i - 1:
        kk = nbm_i - 1
    fy = yy - kk
    y1 = 1.0 - fy
    hist[j, kk] += wx0 * y1
    hist[j + 1, kk] += wx1 * y1
    hist[j, kk + 1] += wx0 * fy
    hist[j + 1, kk + 1] += wx1 * fy


@njit(parallel=True, cache=True)
def _joint_hist_batch_kernel(
    warped, jj, wx0, wx1, nbp, nww, has_clip, yb_clip, yt_clip, xyc_out, yc_out, live_out
):
    B, M = warped.shape
    nbm_i = nbp - 2
    nbm_f = float(nbm_i)
    inv_nww = 1.0 / nww
    for b in prange(B):  # ty: ignore[not-iterable]
        if has_clip:
            yb = yb_clip
            yt = yt_clip
        else:
            yb = float(warped[b, 0])
            yt = yb
            for m in range(1, M):
                v = float(warped[b, m])
                if v < yb:
                    yb = v
                if v > yt:
                    yt = v
        if yt <= yb:
            live_out[b] = 0.0
            for j in range(nbp):
                yc_out[b, j] = 0.0
                for k in range(nbp):
                    xyc_out[b, j, k] = 0.0
            continue
        live_out[b] = 1.0
        span = yt - yb
        if span < 1e-12:
            span = 1e-12
        yi = nbm_f / span
        hist = np.zeros((nbp, nbp), dtype=np.float64)
        for m in range(M):
            _deposit_bilinear_y(
                float(warped[b, m]),
                int(jj[m]),
                float(wx0[m]),
                float(wx1[m]),
                yb,
                yi,
                nbm_f,
                nbm_i,
                hist,
            )
        for k in range(nbp):
            s = 0.0
            for j in range(nbp):
                v = hist[j, k] * inv_nww
                xyc_out[b, j, k] = v
                s += v
            yc_out[b, k] = s


@njit(parallel=True, cache=True)
def _joint_hist_chunks_kernel(warped_row, jj, wx0, wx1, nbp, yb, yi, n_chunks, partials):
    M = warped_row.shape[0]
    nbm_i = nbp - 2
    nbm_f = float(nbm_i)
    chunk = (M + n_chunks - 1) // n_chunks
    for c in prange(n_chunks):  # ty: ignore[not-iterable]
        s = c * chunk
        e = s + chunk
        if e > M:
            e = M
        hist = partials[c]
        for j in range(nbp):
            for k in range(nbp):
                hist[j, k] = 0.0
        for m in range(s, e):
            _deposit_bilinear_y(
                float(warped_row[m]),
                int(jj[m]),
                float(wx0[m]),
                float(wx1[m]),
                yb,
                yi,
                nbm_f,
                nbm_i,
                hist,
            )


def build_joint_hist_cpu(
    warped_np: np.ndarray,
    jj_np: np.ndarray,
    wx0_np: np.ndarray,
    wx1_np: np.ndarray,
    nbp: int,
    nww: float,
    source_clip: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """L1-cache bilinear 2-D joint histogram deposition on CPU (zero index_add)."""
    B, M = warped_np.shape
    has_clip = source_clip is not None
    yb_c = float(source_clip[0]) if source_clip is not None else 0.0
    yt_c = float(source_clip[1]) if source_clip is not None else 0.0
    xyc = np.empty((B, nbp, nbp), dtype=np.float64)
    yc = np.empty((B, nbp), dtype=np.float64)
    live = np.empty(B, dtype=np.float64)
    if M == 0:
        xyc.fill(0.0)
        yc.fill(0.0)
        live.fill(0.0)
        return xyc, yc, live
    n_thr = max(1, torch.get_num_threads())
    if B >= max(2, n_thr) or M < 8192:
        _with_threads(
            _joint_hist_batch_kernel,
            warped_np,
            jj_np,
            wx0_np,
            wx1_np,
            nbp,
            float(nww),
            has_clip,
            yb_c,
            yt_c,
            xyc,
            yc,
            live,
        )
        return xyc, yc, live
    n_chunks = min(max(n_thr, 2), 16)
    partials = np.empty((n_chunks, nbp, nbp), dtype=np.float64)
    nbm_f = float(nbp - 2)
    inv_nww = 1.0 / float(nww)
    for b in range(B):
        row = warped_np[b]
        yb = yb_c if has_clip else float(row.min())
        yt = yt_c if has_clip else float(row.max())
        if yt <= yb:
            live[b] = 0.0
            xyc[b].fill(0.0)
            yc[b].fill(0.0)
            continue
        live[b] = 1.0
        yi = nbm_f / max(yt - yb, 1e-12)
        _with_threads(
            _joint_hist_chunks_kernel, row, jj_np, wx0_np, wx1_np, nbp, yb, yi, n_chunks, partials
        )
        h = partials.sum(axis=0) * inv_nww
        xyc[b] = h
        yc[b] = h.sum(axis=0)
    return xyc, yc, live


@njit(parallel=True, cache=True)
def _affine_sample_joint_hist_batch_kernel(
    src, mats, pts, jj, wx0, wx1, nbp, nww, has_clip, yb_clip, yt_clip, xyc_out, yc_out, live_out
):
    nz, ny, nx = src.shape
    B = mats.shape[0]
    M = pts.shape[0]
    nbm_i = nbp - 2
    nbm_f = float(nbm_i)
    inv_nww = 1.0 / nww
    for b in prange(B):  # ty: ignore[not-iterable]
        m00 = float(mats[b, 0, 0])
        m01 = float(mats[b, 0, 1])
        m02 = float(mats[b, 0, 2])
        m03 = float(mats[b, 0, 3])
        m10 = float(mats[b, 1, 0])
        m11 = float(mats[b, 1, 1])
        m12 = float(mats[b, 1, 2])
        m13 = float(mats[b, 1, 3])
        m20 = float(mats[b, 2, 0])
        m21 = float(mats[b, 2, 1])
        m22 = float(mats[b, 2, 2])
        m23 = float(mats[b, 2, 3])
        if has_clip:
            yb = yb_clip
            yt = yt_clip
            if yt <= yb:
                live_out[b] = 0.0
                for j in range(nbp):
                    yc_out[b, j] = 0.0
                    for k in range(nbp):
                        xyc_out[b, j, k] = 0.0
                continue
            live_out[b] = 1.0
            span = yt - yb
            if span < 1e-12:
                span = 1e-12
            yi = nbm_f / span
            hist = np.zeros((nbp, nbp), dtype=np.float64)
            for m in range(M):
                px = float(pts[m, 0])
                py = float(pts[m, 1])
                pz = float(pts[m, 2])
                sx = m00 * px + m01 * py + m02 * pz + m03
                sy = m10 * px + m11 * py + m12 * pz + m13
                sz = m20 * px + m21 * py + m22 * pz + m23
                y = _affine_trilinear_oob0(src, nx, ny, nz, sx, sy, sz)
                _deposit_bilinear_y(
                    y, int(jj[m]), float(wx0[m]), float(wx1[m]), yb, yi, nbm_f, nbm_i, hist
                )
        else:
            ybuf = np.empty(M, dtype=np.float64)
            yb = 1e300
            yt = -1e300
            for m in range(M):
                px = float(pts[m, 0])
                py = float(pts[m, 1])
                pz = float(pts[m, 2])
                sx = m00 * px + m01 * py + m02 * pz + m03
                sy = m10 * px + m11 * py + m12 * pz + m13
                sz = m20 * px + m21 * py + m22 * pz + m23
                y = _affine_trilinear_oob0(src, nx, ny, nz, sx, sy, sz)
                ybuf[m] = y
                if y < yb:
                    yb = y
                if y > yt:
                    yt = y
            if yt <= yb:
                live_out[b] = 0.0
                for j in range(nbp):
                    yc_out[b, j] = 0.0
                    for k in range(nbp):
                        xyc_out[b, j, k] = 0.0
                continue
            live_out[b] = 1.0
            span = yt - yb
            if span < 1e-12:
                span = 1e-12
            yi = nbm_f / span
            hist = np.zeros((nbp, nbp), dtype=np.float64)
            for m in range(M):
                _deposit_bilinear_y(
                    ybuf[m], int(jj[m]), float(wx0[m]), float(wx1[m]), yb, yi, nbm_f, nbm_i, hist
                )
        for k in range(nbp):
            s = 0.0
            for j in range(nbp):
                v = hist[j, k] * inv_nww
                xyc_out[b, j, k] = v
                s += v
            yc_out[b, k] = s


@njit(parallel=True, cache=True)
def _affine_sample_joint_hist_chunks_clipped_kernel(
    src, mat, pts, jj, wx0, wx1, nbp, yb, yi, n_chunks, partials
):
    nz, ny, nx = src.shape
    M = pts.shape[0]
    nbm_i = nbp - 2
    nbm_f = float(nbm_i)
    m00 = float(mat[0, 0])
    m01 = float(mat[0, 1])
    m02 = float(mat[0, 2])
    m03 = float(mat[0, 3])
    m10 = float(mat[1, 0])
    m11 = float(mat[1, 1])
    m12 = float(mat[1, 2])
    m13 = float(mat[1, 3])
    m20 = float(mat[2, 0])
    m21 = float(mat[2, 1])
    m22 = float(mat[2, 2])
    m23 = float(mat[2, 3])
    chunk = (M + n_chunks - 1) // n_chunks
    for c in prange(n_chunks):  # ty: ignore[not-iterable]
        s = c * chunk
        e = s + chunk
        if e > M:
            e = M
        hist = partials[c]
        for j in range(nbp):
            for k in range(nbp):
                hist[j, k] = 0.0
        for m in range(s, e):
            px = float(pts[m, 0])
            py = float(pts[m, 1])
            pz = float(pts[m, 2])
            sx = m00 * px + m01 * py + m02 * pz + m03
            sy = m10 * px + m11 * py + m12 * pz + m13
            sz = m20 * px + m21 * py + m22 * pz + m23
            y = _affine_trilinear_oob0(src, nx, ny, nz, sx, sy, sz)
            _deposit_bilinear_y(
                y, int(jj[m]), float(wx0[m]), float(wx1[m]), yb, yi, nbm_f, nbm_i, hist
            )


def affine_sample_joint_hist_cpu(
    source: Tensor,
    matrices: Tensor,
    pts_np: np.ndarray,
    jj_np: np.ndarray,
    wx0_np: np.ndarray,
    wx1_np: np.ndarray,
    nbp: int,
    nww: float,
    source_clip: tuple[float, float] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass CPU trilinear sample + L1-cache bilinear 2-D joint histogram."""
    B = matrices.shape[0]
    M = pts_np.shape[0]
    src_np = np.ascontiguousarray(source.detach().numpy())
    mats_np = np.ascontiguousarray(matrices.detach().to(source.dtype).numpy())
    has_clip = source_clip is not None
    yb_c = float(source_clip[0]) if source_clip is not None else 0.0
    yt_c = float(source_clip[1]) if source_clip is not None else 0.0
    xyc = np.empty((B, nbp, nbp), dtype=np.float64)
    yc = np.empty((B, nbp), dtype=np.float64)
    live = np.empty(B, dtype=np.float64)
    if M == 0:
        xyc.fill(0.0)
        yc.fill(0.0)
        live.fill(0.0)
        return xyc, yc, live
    n_thr = max(1, torch.get_num_threads())
    if B >= max(2, n_thr) or not has_clip or M < 8192:
        _with_threads(
            _affine_sample_joint_hist_batch_kernel,
            src_np,
            mats_np,
            pts_np,
            jj_np,
            wx0_np,
            wx1_np,
            nbp,
            float(nww),
            has_clip,
            yb_c,
            yt_c,
            xyc,
            yc,
            live,
        )
        return xyc, yc, live
    if yt_c <= yb_c:
        xyc.fill(0.0)
        yc.fill(0.0)
        live.fill(0.0)
        return xyc, yc, live
    n_chunks = min(max(n_thr, 2), 16)
    partials = np.empty((n_chunks, nbp, nbp), dtype=np.float64)
    nbm_f = float(nbp - 2)
    yi = nbm_f / max(yt_c - yb_c, 1e-12)
    inv_nww = 1.0 / float(nww)
    for b in range(B):
        live[b] = 1.0
        _with_threads(
            _affine_sample_joint_hist_chunks_clipped_kernel,
            src_np,
            mats_np[b],
            pts_np,
            jj_np,
            wx0_np,
            wx1_np,
            nbp,
            yb_c,
            yi,
            n_chunks,
            partials,
        )
        h = partials.sum(axis=0) * inv_nww
        xyc[b] = h
        yc[b] = h.sum(axis=0)
    return xyc, yc, live


# ---------------------------------------------------------------------------
# Formwarp & Optiwarp fused CPU kernels
# ---------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _box_sum_x_zero_pad(src, dst, r):
    c_n, nz, ny, nx = src.shape
    for idx in prange(c_n * nz):  # ty: ignore[not-iterable]
        c = idx // nz
        z = idx - c * nz
        for y in range(ny):
            acc = 0.0
            hi0 = min(r + 1, nx)
            for x in range(hi0):
                acc += float(src[c, z, y, x])
            for x in range(nx):
                dst[c, z, y, x] = acc
                add_i = x + r + 1
                if add_i < nx:
                    acc += float(src[c, z, y, add_i])
                sub_i = x - r
                if sub_i >= 0:
                    acc -= float(src[c, z, y, sub_i])


@njit(parallel=True, cache=True)
def _box_sum_y_zero_pad(src, dst, r):
    c_n, nz, ny, nx = src.shape
    for idx in prange(c_n * nz):  # ty: ignore[not-iterable]
        c = idx // nz
        z = idx - c * nz
        for x in range(nx):
            acc = 0.0
            hi0 = min(r + 1, ny)
            for y in range(hi0):
                acc += float(src[c, z, y, x])
            for y in range(ny):
                dst[c, z, y, x] = acc
                add_i = y + r + 1
                if add_i < ny:
                    acc += float(src[c, z, add_i, x])
                sub_i = y - r
                if sub_i >= 0:
                    acc -= float(src[c, z, sub_i, x])


@njit(parallel=True, cache=True)
def _box_sum_z_zero_pad(src, dst, r):
    c_n, nz, ny, nx = src.shape
    for idx in prange(c_n * ny):  # ty: ignore[not-iterable]
        c = idx // ny
        y = idx - c * ny
        for x in range(nx):
            acc = 0.0
            hi0 = min(r + 1, nz)
            for z in range(hi0):
                acc += float(src[c, z, y, x])
            for z in range(nz):
                dst[c, z, y, x] = acc
                add_i = z + r + 1
                if add_i < nz:
                    acc += float(src[c, add_i, y, x])
                sub_i = z - r
                if sub_i >= 0:
                    acc -= float(src[c, sub_i, y, x])


def box_sum_3d_cpu(vol_4d: Tensor, radius: int) -> Tensor:
    """Exact zero-padded 3-D box sum over ``(C, D, H, W)`` in O(1) ops/voxel (float64 accum)."""
    src = np.ascontiguousarray(vol_4d.detach().numpy())
    if radius <= 0:
        return torch.from_numpy(src.copy())
    tmp = np.empty_like(src)
    out = np.empty_like(src)
    _with_threads(_box_sum_x_zero_pad, src, tmp, radius)
    _with_threads(_box_sum_y_zero_pad, tmp, out, radius)
    _with_threads(_box_sum_z_zero_pad, out, tmp, radius)
    return torch.from_numpy(tmp)


@njit(parallel=True, cache=True)
def _local_cc_prepare_5ch_kernel(f, m, w, out5):
    nz, ny, nx = f.shape
    for z in prange(nz):  # ty: ignore[not-iterable]
        for y in range(ny):
            for x in range(nx):
                wv = w[z, y, x]
                fv = f[z, y, x]
                mv = m[z, y, x]
                wf = wv * fv
                wm = wv * mv
                out5[0, z, y, x] = wf
                out5[1, z, y, x] = wm
                out5[2, z, y, x] = wf * fv
                out5[3, z, y, x] = wm * mv
                out5[4, z, y, x] = wf * mv


@njit(parallel=True, cache=True)
def _local_cc_finish_kernel(
    f,
    m,
    w,
    n_box,
    sums5,
    thr,
    thr_r2,
    tiny_val,
    ufx,
    ufy,
    ufz,
    umx,
    umy,
    umz,
    slice_r2,
    slice_cnt,
):
    nz, ny, nx = f.shape
    dt = f.dtype
    for z in prange(nz):  # ty: ignore[not-iterable]
        z_r2 = 0.0
        z_cnt = np.int64(0)
        z_in = 0 < z < nz - 1
        for y in range(ny):
            y_in = 0 < y < ny - 1
            for x in range(nx):
                wv = float(w[z, y, x])
                nv = float(n_box[z, y, x])
                if wv <= 0.0 or nv <= 0.0:
                    ufx[z, y, x] = dt.type(0.0)
                    ufy[z, y, x] = dt.type(0.0)
                    ufz[z, y, x] = dt.type(0.0)
                    umx[z, y, x] = dt.type(0.0)
                    umy[z, y, x] = dt.type(0.0)
                    umz[z, y, x] = dt.type(0.0)
                    continue
                n_safe = nv if nv > 1e-10 else 1e-10
                sf = float(sums5[0, z, y, x])
                sm = float(sums5[1, z, y, x])
                sff = float(sums5[2, z, y, x])
                smm = float(sums5[3, z, y, x])
                sfm = float(sums5[4, z, y, x])
                mean_f = sf / n_safe
                mean_m = sm / n_safe
                vff = sff - sf * mean_f
                vmm = smm - sm * mean_m
                vfm = sfm - sf * mean_m
                raw_prod = vff * vmm
                prod = raw_prod if raw_prod > tiny_val else tiny_val
                if vff > 0.0 and vmm > 0.0 and raw_prod > thr_r2:
                    r2 = (vfm * vfm) / prod
                else:
                    r2 = 1.0
                z_r2 += r2
                z_cnt += 1
                if vff > thr and vmm > thr:
                    common = 2.0 * vfm / prod
                    fa = float(f[z, y, x]) - mean_f
                    ma = float(m[z, y, x]) - mean_m
                    vmm_c = vmm if vmm > thr else thr
                    vff_c = vff if vff > thr else thr
                    cm = common * (fa - (vfm / vmm_c) * ma)
                    cf = common * (ma - (vfm / vff_c) * fa)
                    x_in = 0 < x < nx - 1
                    gfx = 0.5 * (float(f[z, y, x + 1]) - float(f[z, y, x - 1])) if x_in else 0.0
                    gfy = 0.5 * (float(f[z, y + 1, x]) - float(f[z, y - 1, x])) if y_in else 0.0
                    gfz = 0.5 * (float(f[z + 1, y, x]) - float(f[z - 1, y, x])) if z_in else 0.0
                    gmx = 0.5 * (float(m[z, y, x + 1]) - float(m[z, y, x - 1])) if x_in else 0.0
                    gmy = 0.5 * (float(m[z, y + 1, x]) - float(m[z, y - 1, x])) if y_in else 0.0
                    gmz = 0.5 * (float(m[z + 1, y, x]) - float(m[z - 1, y, x])) if z_in else 0.0
                    ufx[z, y, x] = dt.type(cf * gfx)
                    ufy[z, y, x] = dt.type(cf * gfy)
                    ufz[z, y, x] = dt.type(cf * gfz)
                    umx[z, y, x] = dt.type(cm * gmx)
                    umy[z, y, x] = dt.type(cm * gmy)
                    umz[z, y, x] = dt.type(cm * gmz)
                else:
                    ufx[z, y, x] = dt.type(0.0)
                    ufy[z, y, x] = dt.type(0.0)
                    ufz[z, y, x] = dt.type(0.0)
                    umx[z, y, x] = dt.type(0.0)
                    umy[z, y, x] = dt.type(0.0)
                    umz[z, y, x] = dt.type(0.0)
        slice_r2[z] = z_r2
        slice_cnt[z] = z_cnt


def local_cc_update_cpu(
    f: Tensor, m: Tensor, weight: Tensor, radius: int, local_cc_eps: float, n_box: Tensor | None
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]:
    """Fused O(1)-sliding-window CPU implementation of ``formwarp._local_cc_update``."""
    f_np = np.ascontiguousarray(f.detach().numpy())
    m_np = np.ascontiguousarray(m.detach().numpy())
    w_np = np.ascontiguousarray(weight.detach().numpy())
    nz, ny, nx = f_np.shape
    np_dt = f_np.dtype
    if n_box is None:
        n_np = box_sum_3d_cpu(weight[None], radius)[0].numpy()
    else:
        n_np = np.ascontiguousarray(n_box.detach().numpy())

    ch5 = np.empty((5, nz, ny, nx), dtype=np_dt)
    _with_threads(_local_cc_prepare_5ch_kernel, f_np, m_np, w_np, ch5)
    if radius > 0:
        tmp = np.empty_like(ch5)
        _with_threads(_box_sum_x_zero_pad, ch5, tmp, radius)
        _with_threads(_box_sum_y_zero_pad, tmp, ch5, radius)
        _with_threads(_box_sum_z_zero_pad, ch5, tmp, radius)
        sums5 = tmp
    else:
        sums5 = ch5

    scale = max(float(np.abs(f_np).max()), float(np.abs(m_np).max()), 1e-10)
    thr = local_cc_eps * scale * scale
    thr_r2 = thr * scale * scale
    tiny_val = float(torch.finfo(f.dtype).tiny)

    ufx = np.empty_like(f_np)
    ufy = np.empty_like(f_np)
    ufz = np.empty_like(f_np)
    umx = np.empty_like(f_np)
    umy = np.empty_like(f_np)
    umz = np.empty_like(f_np)
    slice_r2 = np.empty(nz, dtype=np.float64)
    slice_cnt = np.empty(nz, dtype=np.int64)
    _with_threads(
        _local_cc_finish_kernel,
        f_np,
        m_np,
        w_np,
        n_np,
        sums5,
        thr,
        thr_r2,
        tiny_val,
        ufx,
        ufy,
        ufz,
        umx,
        umy,
        umz,
        slice_r2,
        slice_cnt,
    )
    cnt = max(int(slice_cnt.sum()), 1)
    cost = torch.tensor(-float(slice_r2.sum()) / float(cnt), dtype=f.dtype)
    return (
        cost,
        (torch.from_numpy(ufx), torch.from_numpy(ufy), torch.from_numpy(ufz)),
        (torch.from_numpy(umx), torch.from_numpy(umy), torch.from_numpy(umz)),
    )


@njit(inline="always")
def _trilinear_zeros_3ch(d, nx, ny, nz, x, y, z):
    """Exact match to ``F.grid_sample(d, ..., padding_mode='zeros', align_corners=True)``."""
    if nx == 1:
        x = 0.0
    if ny == 1:
        y = 0.0
    if nz == 1:
        z = 0.0
    if x <= -1.0 or x >= nx or y <= -1.0 or y >= ny or z <= -1.0 or z >= nz:
        return 0.0, 0.0, 0.0
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    z0 = int(math.floor(z))
    fx = x - x0
    fy = y - y0
    fz = z - z0
    omx = 1.0 - fx
    omy = 1.0 - fy
    omz = 1.0 - fz
    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1
    if x0 >= 0 and x1 < nx and y0 >= 0 and y1 < ny and z0 >= 0 and z1 < nz:
        w000 = omz * omy * omx
        w001 = omz * omy * fx
        w010 = omz * fy * omx
        w011 = omz * fy * fx
        w100 = fz * omy * omx
        w101 = fz * omy * fx
        w110 = fz * fy * omx
        w111 = fz * fy * fx
        s0 = (
            d[0, z0, y0, x0] * w000
            + d[0, z0, y0, x1] * w001
            + d[0, z0, y1, x0] * w010
            + d[0, z0, y1, x1] * w011
            + d[0, z1, y0, x0] * w100
            + d[0, z1, y0, x1] * w101
            + d[0, z1, y1, x0] * w110
            + d[0, z1, y1, x1] * w111
        )
        s1 = (
            d[1, z0, y0, x0] * w000
            + d[1, z0, y0, x1] * w001
            + d[1, z0, y1, x0] * w010
            + d[1, z0, y1, x1] * w011
            + d[1, z1, y0, x0] * w100
            + d[1, z1, y0, x1] * w101
            + d[1, z1, y1, x0] * w110
            + d[1, z1, y1, x1] * w111
        )
        s2 = (
            d[2, z0, y0, x0] * w000
            + d[2, z0, y0, x1] * w001
            + d[2, z0, y1, x0] * w010
            + d[2, z0, y1, x1] * w011
            + d[2, z1, y0, x0] * w100
            + d[2, z1, y0, x1] * w101
            + d[2, z1, y1, x0] * w110
            + d[2, z1, y1, x1] * w111
        )
        return s0, s1, s2
    # Boundary rim: zero outside [0, n-1].
    s0 = s1 = s2 = 0.0
    for kz in range(2):
        iz = z0 + kz
        if iz < 0 or iz >= nz:
            continue
        wz = omz if kz == 0 else fz
        for ky in range(2):
            iy = y0 + ky
            if iy < 0 or iy >= ny:
                continue
            wzy = wz * (omy if ky == 0 else fy)
            for kx in range(2):
                ix = x0 + kx
                if ix < 0 or ix >= nx:
                    continue
                wt = wzy * (omx if kx == 0 else fx)
                s0 += d[0, iz, iy, ix] * wt
                s1 += d[1, iz, iy, ix] * wt
                s2 += d[2, iz, iy, ix] * wt
    return s0, s1, s2


@njit(parallel=True, cache=True)
def _sample_field_zeros_kernel(d, ex, ey, ez, ox, oy, oz):
    _, nz, ny, nx = d.shape
    dt = ex.dtype
    for z in prange(nz):  # ty: ignore[not-iterable]
        fz = float(z)
        for y in range(ny):
            fy = float(y)
            for x in range(nx):
                s0, s1, s2 = _trilinear_zeros_3ch(
                    d,
                    nx,
                    ny,
                    nz,
                    float(x) + float(ex[z, y, x]),
                    fy + float(ey[z, y, x]),
                    fz + float(ez[z, y, x]),
                )
                ox[z, y, x] = dt.type(s0)
                oy[z, y, x] = dt.type(s1)
                oz[z, y, x] = dt.type(s2)


def sample_field_zeros_cpu(
    field: tuple[Tensor, Tensor, Tensor], xd: Tensor, yd: Tensor, zd: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused CPU ``formwarp._sample_field_zeros`` (zero meshgrid allocations)."""
    d = np.ascontiguousarray(torch.stack(field).detach().numpy())
    ex = np.ascontiguousarray(xd.detach().numpy())
    ey = np.ascontiguousarray(yd.detach().numpy())
    ez = np.ascontiguousarray(zd.detach().numpy())
    ox = np.empty_like(ex)
    oy = np.empty_like(ey)
    oz = np.empty_like(ez)
    _with_threads(_sample_field_zeros_kernel, d, ex, ey, ez, ox, oy, oz)
    return torch.from_numpy(ox), torch.from_numpy(oy), torch.from_numpy(oz)


@njit(parallel=True, cache=True)
def _invert_itk_residual_kernel(d, ex, ey, ez, cx, cy, cz, norms, slice_max, slice_sum):
    _, nz, ny, nx = d.shape
    dt = ex.dtype
    for z in prange(nz):  # ty: ignore[not-iterable]
        fz = float(z)
        z_max = 0.0
        z_sum = 0.0
        for y in range(ny):
            fy = float(y)
            for x in range(nx):
                vx = float(ex[z, y, x])
                vy = float(ey[z, y, x])
                vz = float(ez[z, y, x])
                s0, s1, s2 = _trilinear_zeros_3ch(d, nx, ny, nz, float(x) + vx, fy + vy, fz + vz)
                rx = vx + s0
                ry = vy + s1
                rz = vz + s2
                cx[z, y, x] = dt.type(rx)
                cy[z, y, x] = dt.type(ry)
                cz[z, y, x] = dt.type(rz)
                nrm = math.sqrt(rx * rx + ry * ry + rz * rz)
                norms[z, y, x] = dt.type(nrm)
                if nrm > z_max:
                    z_max = nrm
                z_sum += nrm
        slice_max[z] = z_max
        slice_sum[z] = z_sum


@njit(parallel=True, cache=True)
def _invert_itk_update_kernel(ex, ey, ez, cx, cy, cz, norms, eps, cap):
    nz, ny, nx = ex.shape
    dt = ex.dtype
    for z in prange(nz):  # ty: ignore[not-iterable]
        z_edge = z == 0 or z == nz - 1
        for y in range(ny):
            y_edge = y == 0 or y == ny - 1
            for x in range(nx):
                if z_edge or y_edge or x == 0 or x == nx - 1:
                    ex[z, y, x] = dt.type(0.0)
                    ey[z, y, x] = dt.type(0.0)
                    ez[z, y, x] = dt.type(0.0)
                    continue
                nrm = float(norms[z, y, x])
                scale = eps * (cap / max(nrm, 1e-30)) if nrm > cap else eps
                ex[z, y, x] = dt.type(float(ex[z, y, x]) - scale * float(cx[z, y, x]))
                ey[z, y, x] = dt.type(float(ey[z, y, x]) - scale * float(cy[z, y, x]))
                ez[z, y, x] = dt.type(float(ez[z, y, x]) - scale * float(cz[z, y, x]))


def invert_field_itk_cpu(
    d: tuple[Tensor, Tensor, Tensor],
    init: tuple[Tensor, Tensor, Tensor] | None,
    max_iter: int,
    mean_tol: float,
    max_tol: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused in-place CPU ``formwarp._invert_field_itk`` (zero meshgrids, zero clones)."""
    d_np = np.ascontiguousarray(torch.stack(d).detach().numpy())
    _, nz, ny, nx = d_np.shape
    np_dt = d_np.dtype
    if init is None:
        ex = np.zeros((nz, ny, nx), dtype=np_dt)
        ey = np.zeros((nz, ny, nx), dtype=np_dt)
        ez = np.zeros((nz, ny, nx), dtype=np_dt)
    else:
        ex = np.array(init[0].detach().numpy(), dtype=np_dt, copy=True, order="C")
        ey = np.array(init[1].detach().numpy(), dtype=np_dt, copy=True, order="C")
        ez = np.array(init[2].detach().numpy(), dtype=np_dt, copy=True, order="C")
    cx = np.empty_like(ex)
    cy = np.empty_like(ey)
    cz = np.empty_like(ez)
    norms = np.empty_like(ex)
    slice_max = np.empty(nz, dtype=np.float64)
    slice_sum = np.empty(nz, dtype=np.float64)
    inv_n = 1.0 / float(max(nz * ny * nx, 1))
    for it in range(max_iter):
        _with_threads(
            _invert_itk_residual_kernel, d_np, ex, ey, ez, cx, cy, cz, norms, slice_max, slice_sum
        )
        max_n = float(slice_max.max())
        mean_n = float(slice_sum.sum()) * inv_n
        eps = 0.75 if it == 0 else 0.5
        _with_threads(_invert_itk_update_kernel, ex, ey, ez, cx, cy, cz, norms, eps, eps * max_n)
        if max_n <= max_tol or mean_n <= mean_tol:
            break
    return torch.from_numpy(ex), torch.from_numpy(ey), torch.from_numpy(ez)


# Row helpers of _hs_sweep. They take whole arrays and indices, not row slices: numba counts
# references to a slice's parent atomically, and with every thread slicing the same volume
# those counters cost more than the arithmetic. One output per loop: LLVM vectorises only
# after checking that outputs and inputs do not overlap, and gives up past eight checks.
@njit(fastmath={"contract"})
def _hs_blend_z(dst, c, row, j, v, p, n, w):  # pragma: no cover - compiled
    """``dst[c, row]`` = the seven taps ``w`` along z at slice ``p`` of ``v[c, :, j]``."""
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    a, b, d = max(p - 3, 0), max(p - 2, 0), max(p - 1, 0)
    e, f, g = min(p + 1, n - 1), min(p + 2, n - 1), min(p + 3, n - 1)
    for i in range(dst.shape[2]):
        dst[c, row, i] = (
            w3 * v[c, p, j, i]
            + w2 * (v[c, d, j, i] + v[c, e, j, i])
            + w1 * (v[c, b, j, i] + v[c, f, j, i])
            + w0 * (v[c, a, j, i] + v[c, g, j, i])
        )


@njit(fastmath={"contract"})
def _hs_blend_y(buf, v, c, p, lo, hi, w):  # pragma: no cover - compiled
    """``buf[3:]`` = the taps along y at row ``p`` of ``v[c]``, whose rows run ``lo``..``hi``."""
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    a, b, d = max(p - 3, lo), max(p - 2, lo), max(p - 1, lo)
    e, f, g = min(p + 1, hi), min(p + 2, hi), min(p + 3, hi)
    for i in range(v.shape[2]):
        buf[i + 3] = (
            w3 * v[c, p, i]
            + w2 * (v[c, d, i] + v[c, e, i])
            + w1 * (v[c, b, i] + v[c, f, i])
            + w0 * (v[c, a, i] + v[c, g, i])
        )


@njit(fastmath={"contract"})
def _hs_blend_x(rows, c, buf, w):  # pragma: no cover - compiled
    """``rows[c]`` = the taps along ``buf``, whose first and last three samples are padding."""
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    n = rows.shape[1]
    buf[0] = buf[1] = buf[2] = buf[3]
    buf[n + 3] = buf[n + 4] = buf[n + 5] = buf[n + 2]
    for i in range(n):
        rows[c, i] = (
            w3 * buf[i + 3]
            + w2 * (buf[i + 2] + buf[i + 4])
            + w1 * (buf[i + 1] + buf[i + 5])
            + w0 * (buf[i] + buf[i + 6])
        )


@njit(fastmath={"contract"})
def _hs_residual(dst, rows, gx, gy, gz, e, q, k, j):  # pragma: no cover - compiled
    for i in range(dst.shape[0]):
        dst[i] = (
            gx[k, j, i] * rows[0, i] + gy[k, j, i] * rows[1, i] + gz[k, j, i] * rows[2, i]
            + e[k, j, i]
        ) * q[k, j, i]  # fmt: skip


@njit(fastmath={"contract"})
def _hs_relax(out, c, rows, g, resid, k, j):  # pragma: no cover - compiled
    for i in range(resid.shape[0]):
        out[c, k, j, i] = rows[c, i] - g[k, j, i] * resid[i]


@njit(parallel=True, cache=True)
def _hs_sweep(d, w, gx, gy, gz, diff, inv_denom, out):  # pragma: no cover - compiled
    """One Horn-Schunck Jacobi step from ``d`` into ``out``, (3, nz, ny, nx): the seven-tap
    symmetric Gaussian along z, y and x (edges replicated), then the update. Summed in the
    volume's own type, as on CUDA.

    In strips of rows: the z taps read seven slices, and whole slices of three components
    overflow a core's L2, which fetched every sample seven times."""
    _, nz, ny, nx = d.shape
    alone = np.zeros(7, d.dtype)  # an axis of one sample is left as it is
    alone[3] = 1
    wz, wy, wx = w if nz > 1 else alone, w if ny > 1 else alone, w if nx > 1 else alone
    strip = min(ny, max(8, 40_000 // (7 * nx)))
    depth = 32
    n_strip, n_block = -(-ny // strip), -(-nz // depth)
    for task in prange(n_strip * n_block):  # ty: ignore[not-iterable]  # numba prange
        j0, k0 = (task % n_strip) * strip, (task // n_strip) * depth
        j1, k1 = min(j0 + strip, ny), min(k0 + depth, nz)
        h0, h1 = max(j0 - 3, 0), min(j1 + 3, ny)  # with the rows the y taps reach
        flat = np.empty((3, h1 - h0, nx), d.dtype)
        rows = np.empty((3, nx), d.dtype)
        buf = np.empty(nx + 6, d.dtype)
        resid = np.empty(nx, d.dtype)
        for k in range(k0, k1):
            for c in range(3):
                for j in range(h0, h1):
                    _hs_blend_z(flat, c, j - h0, j, d, k, nz, wz)
            for j in range(j0, j1):
                for c in range(3):
                    _hs_blend_y(buf, flat, c, j - h0, 0, h1 - h0 - 1, wy)
                    _hs_blend_x(rows, c, buf, wx)
                _hs_residual(resid, rows, gx, gy, gz, diff, inv_denom, k, j)
                _hs_relax(out, 0, rows, gx, resid, k, j)
                _hs_relax(out, 1, rows, gy, resid, k, j)
                _hs_relax(out, 2, rows, gz, resid, k, j)


def flow_hs_cpu(
    warped: Tensor,
    fixed: Tensor,
    gx: Tensor,
    gy: Tensor,
    gz: Tensor,
    alpha: float,
    n_iter: int,
    kernel_1d: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """``optiwarp._flow_hs`` on the CPU, two buffers for all ``n_iter`` steps."""
    warped, fixed, gx, gy, gz = (t.detach().contiguous() for t in (warped, fixed, gx, gy, gz))
    if kernel_1d.shape[0] != 7:
        raise ValueError(f"flow_hs_cpu smooths with 7 taps, got {kernel_1d.shape[0]}")
    if n_iter < 1:
        return torch.zeros_like(gx), torch.zeros_like(gy), torch.zeros_like(gz)
    diff = warped - fixed
    inv = (alpha * alpha + gx * gx + gy * gy + gz * gz).clamp_(min=1e-10).reciprocal_()
    # The first step starts from no flow, whose neighbourhood average is zero.
    first = diff * inv
    d3 = torch.stack([g * first for g in (gx, gy, gz)]).neg_().numpy()
    nxt = np.empty_like(d3)
    coefs = [t.numpy() for t in (gx, gy, gz, diff, inv)]
    weights = kernel_1d.detach().to(diff.dtype).numpy()
    with numba_threads():
        for _ in range(n_iter - 1):
            _hs_sweep(d3, weights, *coefs, nxt)
            d3, nxt = nxt, d3
    return torch.from_numpy(d3[0]), torch.from_numpy(d3[1]), torch.from_numpy(d3[2])


# ---------------------------------------------------------------------------
# pRF: separable drives of interval apertures, CPU float64
# ---------------------------------------------------------------------------
# A binary bar clipped by a circle sets one contiguous run of equal pixels per frame
# row, so a row meets a voxel's column profile as a difference of two running sums:
# two lookups instead of the 100-column GEMM. The float64 polish exists for the
# Gaussian's far tail, so the difference is taken from whichever end has the smaller
# running |sum|: a tail segment then never subtracts two peak-sized numbers, and the
# error stays a few ULPs of the segment's own |terms| (as in the GEMM).


@njit(parallel=True, cache=True)
def _interval_drives_kernel(
    profiles, weights, weight_profile, frame_of, row_of, first, stop, vals, out
):
    # profiles (k, V, C); weights (n, V, rows); out (n, V, n_frames), zeroed
    k, n_voxels, n_columns = profiles.shape
    n_weights = weights.shape[0]
    n_lines = frame_of.shape[0]
    for v in prange(n_voxels):  # ty: ignore[not-iterable]
        left = np.empty((k, n_columns + 1))
        right = np.empty((k, n_columns + 1))
        left_mag = np.empty((k, n_columns + 1))
        right_mag = np.empty((k, n_columns + 1))
        for j in range(k):
            s = 0.0
            m = 0.0
            left[j, 0] = 0.0
            left_mag[j, 0] = 0.0
            for c in range(n_columns):
                p = profiles[j, v, c]
                s += p
                m += abs(p)
                left[j, c + 1] = s
                left_mag[j, c + 1] = m
            s = 0.0
            m = 0.0
            right[j, n_columns] = 0.0
            right_mag[j, n_columns] = 0.0
            for c in range(n_columns - 1, -1, -1):
                p = profiles[j, v, c]
                s += p
                m += abs(p)
                right[j, c] = s
                right_mag[j, c] = m
        segment = np.empty(k)
        for line in range(n_lines):
            a = first[line]
            b = stop[line]
            for j in range(k):
                if left_mag[j, b] <= right_mag[j, a]:
                    segment[j] = (left[j, b] - left[j, a]) * vals[line]
                else:
                    segment[j] = (right[j, a] - right[j, b]) * vals[line]
            f = frame_of[line]
            r = row_of[line]
            for i in range(n_weights):
                out[i, v, f] += weights[i, v, r] * segment[weight_profile[i]]


def interval_drives_cpu(
    plan: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    n_frames: int,
    column_profiles: Tensor,
    row_weights: list[tuple[Tensor, int]],
) -> list[Tensor]:
    """``(n_frames, voxels)`` drives per ``(row_weight, profile)`` pair, float64 CPU.

    ``plan`` is ``(frame, row, first column, stop column, value)`` per occupied line,
    each line one constant run (``prf._interval_line_plan``)."""
    frame_of, row_of, first, stop, vals = plan
    profiles = column_profiles.detach().contiguous().numpy()
    weights = np.stack([w.detach().contiguous().numpy() for w, _ in row_weights])
    weight_profile = np.array([j for _, j in row_weights], dtype=np.int64)
    out = np.zeros((len(row_weights), profiles.shape[1], n_frames))
    _with_threads(
        _interval_drives_kernel,
        profiles,
        weights,
        weight_profile,
        frame_of,
        row_of,
        first,
        stop,
        vals,
        out,
    )
    return [torch.from_numpy(np.ascontiguousarray(o.T)) for o in out]


@njit(parallel=True, cache=True)
def _diffuse_in_mask_kernel(x, mask, nrep, wx, wy, wz, out):
    """3dBlurInMask's diffusion, one volume per thread: ``x`` and ``out`` are
    ``(T, Z, Y, X)``, ``mask`` ``(Z, Y, X)``. Each volume runs all ``nrep`` steps in its
    own two buffers, so they stay in cache; a step gathers from in-mask neighbours
    (``w = 2 f`` per axis), the same exchange as AFNI's scatter."""
    nt, nz, ny, nx = x.shape
    for t in prange(nt):  # ty: ignore[not-iterable]
        a = np.empty((nz, ny, nx), np.float32)
        b = np.empty((nz, ny, nx), np.float32)
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    a[k, j, i] = x[t, k, j, i] if mask[k, j, i] else _F0
        for _ in range(nrep):
            for k in range(nz):
                for j in range(ny):
                    for i in range(nx):
                        if not mask[k, j, i]:
                            b[k, j, i] = _F0
                            continue
                        c = a[k, j, i]
                        s = c
                        if i > 0 and mask[k, j, i - 1]:
                            s += wx * (a[k, j, i - 1] - c)
                        if i + 1 < nx and mask[k, j, i + 1]:
                            s += wx * (a[k, j, i + 1] - c)
                        if j > 0 and mask[k, j - 1, i]:
                            s += wy * (a[k, j - 1, i] - c)
                        if j + 1 < ny and mask[k, j + 1, i]:
                            s += wy * (a[k, j + 1, i] - c)
                        if k > 0 and mask[k - 1, j, i]:
                            s += wz * (a[k - 1, j, i] - c)
                        if k + 1 < nz and mask[k + 1, j, i]:
                            s += wz * (a[k + 1, j, i] - c)
                        b[k, j, i] = s
            a, b = b, a
        out[t] = a


def diffuse_in_mask_cpu(
    data: np.ndarray,
    mask: np.ndarray,
    fwhm_xyz: tuple[float, float, float],
    voxel_mm: tuple[float, float, float],
) -> np.ndarray:
    """:func:`stats.smooth3d.diffuse_in_mask` for a host ``(X, Y, Z, T)`` series, fused:
    torch's version streams the whole block through memory a dozen times a step (27 s
    on a 7T run where this takes a few). Returns an F-ordered array, 0 outside."""
    from fastfuncstuff.stats.smooth3d import afni_diffusion_steps

    nrep, (fx, fy, fz) = afni_diffusion_steps(fwhm_xyz, voxel_mm)
    xt = np.ascontiguousarray(np.asarray(data, dtype=np.float32).T)  # (T, Z, Y, X); free if F
    out_t = np.empty_like(xt)
    with numba_threads():
        _diffuse_in_mask_kernel(xt, np.ascontiguousarray(mask.T).astype(np.bool_), nrep,
                                np.float32(2 * fx), np.float32(2 * fy), np.float32(2 * fz),
                                out_t)  # fmt: skip
    return out_t.T


@njit(parallel=True, cache=True)
def _diffuse_faces_step(a, f0, f1, f2, b):
    """One explicit diffusion step on ``a`` ``(T, A, B, C)`` into ``b``: each voxel
    gains ``f * (neighbour - itself)`` over its six faces, ``f0`` ``(A-1, B, C)``,
    ``f1`` ``(A, B-1, C)``, ``f2`` ``(A, B, C-1)`` the weights between neighbours along
    each axis (0 across a mask's edge, so nothing crosses it). Threads split
    (volume, slice) rows, so a single volume still uses every core."""
    nt, na, nb, nc = a.shape
    for row in prange(nt * na):  # ty: ignore[not-iterable]
        t = row // na
        p = row - t * na
        for q in range(nb):
            for r in range(nc):
                c = a[t, p, q, r]
                s = c
                if p > 0:
                    s += f0[p - 1, q, r] * (a[t, p - 1, q, r] - c)
                if p + 1 < na:
                    s += f0[p, q, r] * (a[t, p + 1, q, r] - c)
                if q > 0:
                    s += f1[p, q - 1, r] * (a[t, p, q - 1, r] - c)
                if q + 1 < nb:
                    s += f1[p, q, r] * (a[t, p, q + 1, r] - c)
                if r > 0:
                    s += f2[p, q, r - 1] * (a[t, p, q, r - 1] - c)
                if r + 1 < nc:
                    s += f2[p, q, r] * (a[t, p, q, r + 1] - c)
                b[t, p, q, r] = s


def diffuse_faces_cpu(x: np.ndarray, steps) -> np.ndarray:
    """Explicit diffusion of C-ordered ``x`` ``(T, A, B, C)`` through ``steps``, each a
    ``(f0, f1, f2)`` of face weights (see :func:`_diffuse_faces_step`), fused per step:
    torch streams the block through memory about a dozen times a step."""
    a = np.array(x, dtype=np.float32, order="C")
    b = np.empty_like(a)
    with numba_threads():
        for f0, f1, f2 in steps:
            _diffuse_faces_step(a, f0, f1, f2, b)
            a, b = b, a
    return a


@njit(parallel=True, cache=True)
def _neighbour_corr_kernel(u, mask, isd, c0, c1, c2):
    k, na, nb, nc = u.shape
    mean = np.empty((na, nb, nc), np.float64)
    for p in prange(na):  # ty: ignore[not-iterable]
        s = np.zeros((nb, nc), np.float64)
        for t in range(k):
            for q in range(nb):
                for r in range(nc):
                    s[q, r] += u[t, p, q, r]
        s /= k
        ss = np.zeros((nb, nc), np.float64)
        for t in range(k):
            for q in range(nb):
                for r in range(nc):
                    dv = u[t, p, q, r] - s[q, r]
                    ss[q, r] += dv * dv
        for q in range(nb):
            for r in range(nc):
                mean[p, q, r] = s[q, r]
                isd[p, q, r] = 1.0 / np.sqrt(ss[q, r]) if mask[p, q, r] and ss[q, r] > 0 else 0.0
    for p in prange(na):  # ty: ignore[not-iterable]
        a0 = np.zeros((nb, nc), np.float64)
        a1 = np.zeros((nb, nc), np.float64)
        a2 = np.zeros((nb, nc), np.float64)
        for t in range(k):
            for q in range(nb):
                for r in range(nc):
                    a = u[t, p, q, r] - mean[p, q, r]
                    if p + 1 < na:
                        a0[q, r] += a * (u[t, p + 1, q, r] - mean[p + 1, q, r])
                    if q + 1 < nb:
                        a1[q, r] += a * (u[t, p, q + 1, r] - mean[p, q + 1, r])
                    if r + 1 < nc:
                        a2[q, r] += a * (u[t, p, q, r + 1] - mean[p, q, r + 1])
        for q in range(nb):
            for r in range(nc):
                w = isd[p, q, r]
                if p + 1 < na:
                    c0[p, q, r] = a0[q, r] * w * isd[p + 1, q, r]
                if q + 1 < nb:
                    c1[p, q, r] = a1[q, r] * w * isd[p, q + 1, r]
                if r + 1 < nc:
                    c2[p, q, r] = a2[q, r] * w * isd[p, q, r + 1]


def neighbour_corr_cpu(u: np.ndarray, mask: np.ndarray):
    """Temporal correlation between each pair of in-mask neighbours of ``u``
    ``(k, A, B, C)``, in one pass for all three axes: ``(ok, (c0, c1, c2))``, ``ok`` the
    voxels in ``mask`` with nonzero variance and ``c_ax`` ``mask``-shaped minus one along
    ``ax`` (0 where either side is not ``ok``). Accumulated in double. The 3dFWHMx-style
    estimates in ``stats.blur_to`` spent ~1.4 s a call on torch passes over a 7T master."""
    u = np.ascontiguousarray(u, dtype=np.float32)
    na, nb, nc = u.shape[1:]
    isd = np.empty((na, nb, nc), np.float64)
    c0 = np.zeros((max(na - 1, 0), nb, nc), np.float64)
    c1 = np.zeros((na, max(nb - 1, 0), nc), np.float64)
    c2 = np.zeros((na, nb, max(nc - 1, 0)), np.float64)
    with numba_threads():
        _neighbour_corr_kernel(u, np.ascontiguousarray(mask, dtype=np.bool_), isd, c0, c1, c2)
    return isd > 0, (c0, c1, c2)
