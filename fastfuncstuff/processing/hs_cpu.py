"""Horn-Schunck flow on the CPU: Jacobi sweeps that read each slice from memory once."""

from __future__ import annotations

import contextlib
import functools
import math

import numba
import numpy as np
import torch
from numba import prange
from torch import Tensor

from .numba_kernels import numba_threads

# No fastmath: the copy of a parallel kernel that numba caches is optimised once more than the
# one that runs right after compiling, and would round differently.
njit = functools.partial(numba.njit, cache=True, error_model="numpy")

_ROWS = 32  # rows a tile at most: its ring of seven slices stays inside a 1 MB L2


@njit(inline="always")
def _taps(a, b, c, d, e, f, g, w):
    """Seven symmetric taps; ``w`` runs from the far one to the centre."""
    return w[3] * d + w[2] * (c + e) + w[1] * (b + f) + w[0] * (a + g)


@njit(inline="always")
def _around(p, last, wrap):
    """The seven rows or slices centred on ``p``, edges repeated, in a ring of ``wrap``."""
    return (
        max(p - 3, 0) % wrap,
        max(p - 2, 0) % wrap,
        max(p - 1, 0) % wrap,
        p % wrap,
        min(p + 1, last) % wrap,
        min(p + 2, last) % wrap,
        min(p + 3, last) % wrap,
    )


@njit(inline="always")
def _smooth_row(dst, pad, src, w):
    n = dst.size
    for i in range(n):
        pad[i + 3] = src[i]
    pad[0] = pad[1] = pad[2] = pad[3]
    pad[n + 3] = pad[n + 4] = pad[n + 5] = pad[n + 2]
    for i in range(n):
        dst[i] = _taps(pad[i], pad[i + 1], pad[i + 2], pad[i + 3], pad[i + 4], pad[i + 5], pad[i + 6], w)  # fmt: skip


@njit(inline="always")
def _blend_rows(dst, v, c, r, w):
    """``dst`` = the taps over rows ``r`` of component ``c`` of ``v``, (rows, 3, nx)."""
    r0, r1, r2, r3, r4, r5, r6 = r
    for i in range(dst.size):
        dst[i] = _taps(
            v[r0, c, i], v[r1, c, i], v[r2, c, i], v[r3, c, i],
            v[r4, c, i], v[r5, c, i], v[r6, c, i], w,
        )  # fmt: skip


@njit(parallel=True)
def _sweep(d, taps, coef, out, n_strip, n_block):
    """One Jacobi step from ``d`` into ``out``, both (nz, ny, 3, nx).

    ``coef`` (nz, ny, 5, nx) is the gradient, the residual and 1 / (alpha^2 + |g|^2). Each
    slice is smoothed along x and y as it arrives and joins a ring of seven, which the z taps
    read from the core's own cache."""
    nz, ny, _, nx = d.shape
    alone = np.zeros(7, d.dtype)  # an axis of one sample is left as it is
    alone[3] = 1
    wz, wy, wx = taps if nz > 1 else alone, taps if ny > 1 else alone, taps if nx > 1 else alone
    wz, wy, wx = (wz[0], wz[1], wz[2], wz[3]), (wy[0], wy[1], wy[2], wy[3]), (wx[0], wx[1], wx[2], wx[3])  # fmt: skip
    for task in prange(n_strip * n_block):  # ty: ignore[not-iterable]  # numba prange
        t = np.int64(task)
        s, b = t % n_strip, t // n_strip
        j0, j1 = s * ny // n_strip, (s + 1) * ny // n_strip
        k0, k1 = b * nz // n_block, (b + 1) * nz // n_block
        h0, h1 = max(j0 - 3, 0), min(j1 + 3, ny)  # with the rows the y taps reach
        rows = j1 - j0
        flat = np.empty((h1 - h0, 3, nx), d.dtype)
        ring = np.empty((7 * rows, 3, nx), d.dtype)
        pad = np.empty(nx + 6, d.dtype)
        mean = np.empty((3, nx), d.dtype)
        resid = np.empty(nx, d.dtype)
        first, last = max(k0 - 3, 0), min(k1 + 3, nz)
        for p in range(first, k1 + 3):
            if p < last:
                for j in range(h0, h1):
                    for c in range(3):
                        _smooth_row(flat[j - h0, c], pad, d[p, j, c], wx)
                for j in range(rows):
                    r = _around(j0 + j - h0, h1 - h0 - 1, ny + 7)
                    for c in range(3):
                        _blend_rows(ring[(p % 7) * rows + j, c], flat, c, r, wy)
            k = p - 3
            if k < k0:
                continue
            z = _around(k, nz - 1, 7)
            for j in range(rows):
                r = (z[0] * rows + j, z[1] * rows + j, z[2] * rows + j, z[3] * rows + j,
                     z[4] * rows + j, z[5] * rows + j, z[6] * rows + j)  # fmt: skip
                for c in range(3):
                    _blend_rows(mean[c], ring, c, r, wz)
                g = coef[k, j0 + j]
                for i in range(nx):
                    resid[i] = (
                        g[0, i] * mean[0, i] + g[1, i] * mean[1, i] + g[2, i] * mean[2, i] + g[3, i]
                    ) * g[4, i]
                for c in range(3):
                    row = out[k, j0 + j, c]
                    for i in range(nx):
                        row[i] = mean[c, i] - g[c, i] * resid[i]


@njit(parallel=True)
def _first_step(warped, fixed, gx, gy, gz, alpha2, coef, flow):
    """``coef`` for :func:`_sweep`, and the step from no flow, whose average is zero."""
    nz, ny, nx = warped.shape
    tiny = warped.dtype.type(1e-10)
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        for j in range(ny):
            c, f = coef[k, j], flow[k, j]
            for i in range(nx):
                c[0, i], c[1, i], c[2, i] = gx[k, j, i], gy[k, j, i], gz[k, j, i]
                c[3, i] = warped[k, j, i] - fixed[k, j, i]
            for i in range(nx):
                q = alpha2 + c[0, i] * c[0, i] + c[1, i] * c[1, i] + c[2, i] * c[2, i]
                c[4, i] = warped.dtype.type(1) / (q if q > tiny else tiny)
            for a in range(3):
                for i in range(nx):
                    f[a, i] = -(c[a, i] * (c[3, i] * c[4, i]))


@njit(parallel=True)
def _by_component(flow, out):
    nz, ny, _, nx = flow.shape
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        for a in range(3):
            for j in range(ny):
                for i in range(nx):
                    out[a, k, j, i] = flow[k, j, a, i]


@contextlib.contextmanager
def _denormals_as_zero():
    """Floats below 1.2e-38 count as zero in the compiled kernels called inside.

    A flow smoothed again and again fades through them into the empty background, and Intel
    cores spend ~150 cycles on each: 0.6% of the values doubled the time of a solve. Never for
    a whole process: ``clamp_min(1e-40)``, a guard ``ffs_segment`` relies on, becomes 0."""
    already = np.float32(1e-39) == 0
    torch.set_flush_denormal(True)
    try:
        yield
    finally:
        torch.set_flush_denormal(bool(already))


@functools.lru_cache(maxsize=64)
def _tiles(nz: int, ny: int, threads: int) -> tuple[int, int]:
    """(strips of rows, blocks of slices) with the least work on the busiest thread. The
    sweep gives the same bytes however it is cut."""
    fewest = -(-ny // _ROWS)
    cuts = [(s, b) for s in range(fewest, 3 * fewest + 1) for b in range(1, nz // 8 + 2)]
    # A tile smooths 6 rows and 6 slices beyond its own, which costs about two thirds of a full row.
    work = lambda s, b: math.ceil(s * b / threads) * (ny / s + 2) * (nz / b + 4)  # noqa: E731
    return min((c for c in cuts if c[0] <= ny and c[1] <= nz), key=lambda c: work(*c))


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
    """``optiwarp._flow_hs`` on the CPU."""
    if kernel_1d.shape[0] != 7:
        raise ValueError(f"flow_hs_cpu smooths with 7 taps, got {kernel_1d.shape[0]}")
    if n_iter < 1:
        return torch.zeros_like(gx), torch.zeros_like(gy), torch.zeros_like(gz)
    volumes = [v.detach().contiguous().numpy() for v in (warped, fixed, gx, gy, gz)]
    nz, ny, nx = warped.shape
    dtype = volumes[0].dtype
    coef = np.empty((nz, ny, 5, nx), dtype)
    flow, other = np.empty((nz, ny, 3, nx), dtype), np.empty((nz, ny, 3, nx), dtype)
    taps = kernel_1d.detach().to(warped.dtype).numpy()
    with numba_threads(), _denormals_as_zero():
        _first_step(*volumes, dtype.type(alpha * alpha), coef, flow)
        cut = _tiles(nz, ny, numba.get_num_threads())
        for _ in range(n_iter - 1):
            _sweep(flow, taps, coef, other, *cut)
            flow, other = other, flow
        out = np.empty((3, nz, ny, nx), dtype)
        _by_component(flow, out)
    x, y, z = torch.from_numpy(out)
    return x, y, z
