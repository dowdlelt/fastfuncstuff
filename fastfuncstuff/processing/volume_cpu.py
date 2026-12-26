"""Whole-volume steps of the flow and SyN loops on the CPU, one pass through memory each.

Each does the arithmetic of the torch expression it stands in for, in the same order, so the
results are the same bytes; only the sums over a volume differ, being in double."""

from __future__ import annotations

import functools
import math

import numba
import numpy as np
import torch
from numba import prange
from torch import Tensor

from .numba_kernels import _with_threads

# No fastmath: the copy of a parallel kernel that numba caches is optimised once more than the
# one that runs right after compiling, and would round differently.
njit = functools.partial(numba.njit, cache=True, error_model="numpy")

_LANES = 16


def _arrays(*volumes: Tensor) -> tuple[np.ndarray, ...]:
    return tuple(v.detach().contiguous().numpy() for v in volumes)


# --- Separable smoothing ------------------------------------------------------------------
# Accumulated in double, in tap order, and rounded between the axes (z, y, x), as three calls
# of numba_kernels.correlate1d_cpu. Six taps a loop: one loads and stores the sum each time,
# more and LLVM stops checking that rows and sum do not overlap.


@njit(inline="always")
def _add_slices(acc, v, j, k, w, t, last):
    """``acc`` += the taps ``t`` .. of ``w`` over slices ``k`` .. of row ``j``."""
    a, b, c = min(max(k, 0), last), min(max(k + 1, 0), last), min(max(k + 2, 0), last)
    d, e, f = min(max(k + 3, 0), last), min(max(k + 4, 0), last), min(max(k + 5, 0), last)
    w0, w1, w2, w3, w4, w5 = w[t], w[t + 1], w[t + 2], w[t + 3], w[t + 4], w[t + 5]
    for i in range(acc.size):
        acc[i] = (
            acc[i] + w0 * v[a, j, i] + w1 * v[b, j, i] + w2 * v[c, j, i]
            + w3 * v[d, j, i] + w4 * v[e, j, i] + w5 * v[f, j, i]
        )  # fmt: skip


@njit(inline="always")
def _add_rows(acc, v, j, w, t):
    w0, w1, w2, w3, w4, w5 = w[t], w[t + 1], w[t + 2], w[t + 3], w[t + 4], w[t + 5]
    for i in range(acc.size):
        acc[i] = (
            acc[i] + w0 * v[j, i] + w1 * v[j + 1, i] + w2 * v[j + 2, i]
            + w3 * v[j + 3, i] + w4 * v[j + 4, i] + w5 * v[j + 5, i]
        )  # fmt: skip


@njit(inline="always")
def _add_shifts(acc, v, w, t):
    w0, w1, w2, w3, w4, w5 = w[t], w[t + 1], w[t + 2], w[t + 3], w[t + 4], w[t + 5]
    for i in range(acc.size):
        q = i + t
        acc[i] = (
            acc[i] + w0 * v[q] + w1 * v[q + 1] + w2 * v[q + 2]
            + w3 * v[q + 3] + w4 * v[q + 4] + w5 * v[q + 5]
        )  # fmt: skip


@njit(parallel=True)
def _smooth_z(src, w, out):
    """A thread walks each of its rows down all slices, so a sample is fetched once."""
    nz, ny, nx = src.shape
    n, r = w.size, w.size // 2
    for j in prange(ny):  # ty: ignore[not-iterable]  # numba prange
        acc = np.empty(nx, np.float64)
        for k in range(nz):
            for i in range(nx):
                acc[i] = 0
            t = 0
            while t + 6 <= n:
                _add_slices(acc, src, j, k + t - r, w, t, nz - 1)
                t += 6
            while t < n:
                q, wt = min(max(k + t - r, 0), nz - 1), w[t]
                for i in range(nx):
                    acc[i] = acc[i] + wt * src[q, j, i]
                t += 1
            for i in range(nx):
                out[k, j, i] = acc[i]


@njit(parallel=True)
def _smooth_yx(vol, wy, wx):
    """Along y, then x, in place: a slice and its padding fit a core's cache."""
    nz, ny, nx = vol.shape
    ry, rx = wy.size // 2, wx.size // 2
    for k0 in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        k = np.int64(k0)
        rows = np.empty((ny + 2 * ry, nx), np.float64)
        row = np.empty(nx + 2 * rx, np.float64)
        acc = np.empty(nx, np.float64)
        for j in range(ny + 2 * ry):
            q = min(max(j - ry, 0), ny - 1)
            for i in range(nx):
                rows[j, i] = vol[k, q, i]
        for j in range(ny):
            for i in range(nx):
                acc[i] = 0
            t = 0
            while t + 6 <= wy.size:
                _add_rows(acc, rows, j + t, wy, t)
                t += 6
            while t < wy.size:
                wt = wy[t]
                for i in range(nx):
                    acc[i] = acc[i] + wt * rows[j + t, i]
                t += 1
            for i in range(nx):
                row[i + rx] = vol.dtype.type(acc[i])
                acc[i] = 0
            for i in range(rx):
                row[i], row[nx + rx + i] = row[rx], row[nx + rx - 1]
            t = 0
            while t + 6 <= wx.size:
                _add_shifts(acc, row, wx, t)
                t += 6
            while t < wx.size:
                wt = wx[t]
                for i in range(nx):
                    acc[i] = acc[i] + wt * row[i + t]
                t += 1
            for i in range(nx):
                vol[k, j, i] = acc[i]


def smooth3d_cpu(volume: np.ndarray, kernels, out: np.ndarray | None = None) -> np.ndarray:
    """``volume`` (z, y, x) correlated with ``kernels``, one per axis (None leaves it), edges
    repeated."""
    wz, wy, wx = (np.ones(1) if k is None else np.ascontiguousarray(k, np.float64) for k in kernels)
    out = np.empty_like(volume) if out is None else out
    if wz.size == 1 and wz[0] == 1:
        np.copyto(out, volume)
    else:
        _with_threads(_smooth_z, volume, wz, out)
    if wy.size > 1 or wx.size > 1:
        _with_threads(_smooth_yx, out, wy, wx)
    return out


# --- Resampling between grids that line up -------------------------------------------------


@njit
def _linear_slice(v, at, share, k, out):
    """Slice ``k`` of the output: four rows of ``v`` make one, read twice a voxel."""
    (az, ay, ax), (sz, sy, sx) = at, share
    nz, ny, nx = v.shape
    row = np.empty(nx, np.float64)
    z0, z1, w = az[k], min(az[k] + 1, nz - 1), sz[k]
    for j in range(ay.size):
        y0, y1, u = ay[j], min(ay[j] + 1, ny - 1), sy[j]
        a, b, c, d = v[z0, y0], v[z0, y1], v[z1, y0], v[z1, y1]
        wa, wb, wc, wd = (1 - w) * (1 - u), (1 - w) * u, w * (1 - u), w * u
        for i in range(nx):
            row[i] = wa * a[i] + wb * b[i] + wc * c[i] + wd * d[i]
        for i in range(ax.size):
            q = ax[i]
            out[j, i] = row[q] + sx[i] * (row[min(q + 1, nx - 1)] - row[q])


@njit(parallel=True)
def _linear_slices(v, at, share, out):
    for k in prange(out.shape[0]):  # ty: ignore[not-iterable]  # numba prange
        _linear_slice(v, at, share, k, out[k])


def resample_linear_cpu(volume: np.ndarray, points) -> np.ndarray:
    """``volume`` (z, y, x) read linearly at every combination of three axes of ``points``
    (in voxels), its edge values repeated."""
    points = [np.clip(p, 0.0, n - 1.0) for p, n in zip(points, volume.shape, strict=True)]
    at = tuple(p.astype(np.int64) for p in points)
    share = tuple(p - a for p, a in zip(points, at, strict=True))
    out = np.empty(tuple(a.size for a in at), volume.dtype)
    _with_threads(_linear_slices, volume, at, share, out)
    return out


# --- Gradient and step size ---------------------------------------------------------------


@njit(inline="always")
def _difference(out, a, b, step, half):
    """Half the difference inside the axis, the whole of it at an end."""
    if step == 2:
        for i in range(out.size):
            out[i] = half * (a[i] - b[i])
    else:
        for i in range(out.size):
            out[i] = a[i] - b[i]


@njit(parallel=True)
def _grad3_kernel(v, gx, gy, gz):
    nz, ny, nx = v.shape
    half = v.dtype.type(0.5)
    for k0 in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        k = np.int64(k0)
        for j in range(ny):
            if nz > 2:
                a, b = min(k + 1, nz - 1), max(k - 1, 0)
                _difference(gz[k, j], v[a, j], v[b, j], a - b, half)
            else:
                gz[k, j] = 0
            if ny > 2:
                a, b = min(j + 1, ny - 1), max(j - 1, 0)
                _difference(gy[k, j], v[k, a], v[k, b], a - b, half)
            else:
                gy[k, j] = 0
            if nx > 2:
                _difference(gx[k, j, 1 : nx - 1], v[k, j, 2:], v[k, j, : nx - 2], 2, half)
                gx[k, j, 0] = v[k, j, 1] - v[k, j, 0]
                gx[k, j, nx - 1] = v[k, j, nx - 1] - v[k, j, nx - 2]
            else:
                gx[k, j] = 0


def grad3_cpu(volume: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``formwarp._grad3`` on the CPU."""
    (v,) = _arrays(volume)
    out = tuple(np.empty_like(v) for _ in range(3))
    _with_threads(_grad3_kernel, v, *out)
    return tuple(torch.from_numpy(g) for g in out)  # type: ignore[return-value]


@njit(parallel=True)
def _largest_square_kernel(x, y, z, per_slice):
    nz, ny, nx = x.shape
    whole = nx // _LANES * _LANES
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        best = np.zeros(_LANES, x.dtype)
        square = np.empty(nx, x.dtype)
        for j in range(ny):
            for i in range(nx):
                square[i] = x[k, j, i] * x[k, j, i] + y[k, j, i] * y[k, j, i] + z[k, j, i] * z[k, j, i]  # fmt: skip
            for i in range(0, whole, _LANES):
                for a in range(_LANES):
                    best[a] = square[i + a] if square[i + a] > best[a] else best[a]
            for i in range(whole, nx):
                best[0] = max(best[0], square[i])
        per_slice[k] = best.max()


def largest_norm_cpu(x: Tensor, y: Tensor, z: Tensor) -> float:
    """``(x**2 + y**2 + z**2).max().sqrt()``."""
    arrays = _arrays(x, y, z)
    per_slice = np.empty(arrays[0].shape[0], arrays[0].dtype)
    _with_threads(_largest_square_kernel, *arrays, per_slice)
    return float(np.sqrt(per_slice.max()))


@njit(parallel=True)
def _demons_kernel(warped, fixed, gx, gy, gz, noise2, floor, dx, dy, dz):
    nz, ny, nx = warped.shape
    real = warped.dtype.type
    noise2, floor = real(noise2), real(floor)
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        scale = np.empty(nx, warped.dtype)
        for j in range(ny):
            for i in range(nx):
                diff = warped[k, j, i] - fixed[k, j, i]
                x, y, z = gx[k, j, i], gy[k, j, i], gz[k, j, i]
                denom = x * x + y * y + z * z + (diff * diff) / noise2
                scale[i] = -diff / (denom if denom > floor else floor)
            for i in range(nx):
                dx[k, j, i] = scale[i] * gx[k, j, i]
                dy[k, j, i] = scale[i] * gy[k, j, i]
                dz[k, j, i] = scale[i] * gz[k, j, i]


def demons_cpu(warped: Tensor, fixed: Tensor, grad, noise: float, eps: float):
    """``optiwarp._flow_demons`` on the CPU."""
    arrays = _arrays(warped, fixed, *grad)
    out = tuple(np.empty_like(arrays[0]) for _ in range(3))
    _with_threads(_demons_kernel, *arrays, noise * noise, eps, *out)
    return tuple(torch.from_numpy(d) for d in out)


# --- Local correlation of a moving image with a fixed one ----------------------------------


@njit(parallel=True)
def _moving_moments_kernel(moving, fixed, weight, out):
    nz, ny, nx = moving.shape
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        for j in range(ny):
            for i in range(nx):
                wm = weight[k, j, i] * moving[k, j, i]
                out[0, k, j, i] = wm
                out[1, k, j, i] = wm * moving[k, j, i]
                out[2, k, j, i] = wm * fixed[k, j, i]


def moving_moments_cpu(moving: Tensor, fixed: Tensor, weight: Tensor) -> Tensor:
    """``w m, w m m, w m f`` as one (3, z, y, x) volume."""
    arrays = _arrays(moving, fixed, weight)
    out = np.empty((3, *arrays[0].shape), arrays[0].dtype)
    _with_threads(_moving_moments_kernel, *arrays, out)
    return torch.from_numpy(out)


@njit(parallel=True)
def _local_square_kernel(sw, sx, sy, sxx, syy, sxy, weight, floor, total, wsum):
    nz, ny, nx = sw.shape
    eps = sw.dtype.type(floor)
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        r2 = np.empty(nx, sw.dtype)
        tot = wt = 0.0
        for j in range(ny):
            for i in range(nx):
                w = sw[k, j, i] if sw[k, j, i] > eps else eps
                mx, my = sx[k, j, i] / w, sy[k, j, i] / w
                c = sxy[k, j, i] / w - mx * my
                vx, vy = sxx[k, j, i] / w - mx * mx, syy[k, j, i] / w - my * my
                vx, vy = vx if vx > eps else eps, vy if vy > eps else eps
                r2[i] = c * c / (vx * vy)
            for i in range(nx):
                tot += weight[k, j, i] * r2[i]
                wt += weight[k, j, i]
        total[k], wsum[k] = tot, wt


def local_square_cpu(moments: tuple[Tensor, ...], weight: Tensor, eps: float) -> float:
    """Weighted mean of the squared local correlation, its denominators at least ``eps``."""
    arrays = _arrays(*moments, weight)
    total, wsum = np.zeros(arrays[0].shape[0]), np.zeros(arrays[0].shape[0])
    _with_threads(_local_square_kernel, *arrays, eps, total, wsum)
    return math.fsum(total) / max(math.fsum(wsum), eps)


@njit(parallel=True)
def _local_pearson_kernel(sw, sx, sy, sxx, syy, sxy, weight, signed, total, wsum):
    nz, ny, nx = sw.shape
    real = sw.dtype.type
    eps, one, cap = real(1e-10), real(1), real(0.99)
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        r = np.empty(nx, sw.dtype)
        tot = wt = 0.0
        for j in range(ny):
            for i in range(nx):
                w = sw[k, j, i] if sw[k, j, i] > eps else eps
                mx, my = sx[k, j, i] / w, sy[k, j, i] / w
                vx, vy = sxx[k, j, i] / w - mx * mx, syy[k, j, i] / w - my * my
                vx, vy = vx if vx > eps else eps, vy if vy > eps else eps
                r[i] = (sxy[k, j, i] / w - mx * my) / np.sqrt(vx * vy)
            if signed:
                for i in range(nx):
                    c = min(max(r[i], -cap), cap)
                    z = real(0.5) * np.log((one + c) / (one - c))
                    tot += weight[k, j, i] * (z * abs(z))
            else:
                for i in range(nx):
                    tot += weight[k, j, i] * abs(r[i])
            for i in range(nx):
                wt += weight[k, j, i]
        total[k], wsum[k] = tot, wt


def local_pearson_cpu(moments: tuple[Tensor, ...], weight: Tensor, signed: bool) -> float:
    """``cost._lpa_from_moments``, or with ``signed`` ``cost._lpc_from_moments``."""
    arrays = _arrays(*moments, weight)
    total, wsum = np.zeros(arrays[0].shape[0]), np.zeros(arrays[0].shape[0])
    _with_threads(_local_pearson_kernel, *arrays, signed, total, wsum)
    value = math.fsum(total) / max(math.fsum(wsum), 1e-10)
    return -value if signed else value


# --- Median over a ball -------------------------------------------------------------------


@functools.cache
def _median_network(n: int) -> tuple[np.ndarray, int]:
    """``(pairs, middle)``: compare-and-swap pairs that leave the lower median of ``n`` values
    at ``middle``. Batcher's odd-even merge sort, without the pairs the median never meets."""
    pairs = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        pairs.append((i + j, i + j + k))
            k //= 2
        p *= 2
    middle = (n - 1) // 2
    needed, kept = {middle}, []
    for i, j in reversed(pairs):
        if i in needed or j in needed:
            needed.update((i, j))
            kept.append((i, j))
    return np.array(kept[::-1], np.int64).reshape(-1, 2), middle


@njit(parallel=True)
def _median_ball_kernel(vol, offs, pairs, middle, out):
    """A strip of a row at a time: its neighbours side by side in cache, sorted as vectors."""
    nz, ny, nx = vol.shape
    n = offs.shape[0]
    for zy in prange(nz * ny):  # ty: ignore[not-iterable]  # numba prange
        z, y = zy // ny, zy % ny
        v = np.empty((n, _STRIP), vol.dtype)
        for x0 in range(0, nx, _STRIP):
            m = min(_STRIP, nx - x0)
            for t in range(n):
                row = vol[min(max(z + offs[t, 0], 0), nz - 1), min(max(y + offs[t, 1], 0), ny - 1)]
                x = x0 + offs[t, 2]
                if x >= 0 and x + m <= nx:
                    for i in range(m):
                        v[t, i] = row[x + i]
                else:
                    for i in range(m):
                        v[t, i] = row[min(max(x + i, 0), nx - 1)]
            for c in range(pairs.shape[0]):
                a, b = v[pairs[c, 0]], v[pairs[c, 1]]
                for i in range(_STRIP):
                    p, q = a[i], b[i]
                    a[i] = p if p < q else q
                    b[i] = q if p < q else p
            for i in range(m):
                out[z, y, x0 + i] = v[middle, i]


_STRIP = 64  # voxels: 57 neighbours of each are 15 kB


def median_ball_cpu(volume: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Lower median of the voxels ``offsets`` (n, 3) zyx away from each voxel of ``volume``
    (z, y, x), edges repeated. No NaN."""
    out = np.empty_like(volume)
    _with_threads(_median_ball_kernel, volume, offsets, *_median_network(len(offsets)), out)
    return out
