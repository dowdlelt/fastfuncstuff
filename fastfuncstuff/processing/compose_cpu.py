"""Linear sampling through a displacement field on the CPU, one row at a time: warping an
image, and composing two fields.

``grid_sample`` walks the volume point by point and needs the coordinates, the stacked field
and the samples as whole volumes; here only the result leaves the cache.
"""

from __future__ import annotations

import functools

import numba
import numpy as np
import torch
from numba import prange
from torch import Tensor

# NumPy division rules and no inline="always": see "CPU performance traps" in the wiki.
njit = functools.partial(numba.njit, cache=True, error_model="numpy")
_SUM = {"reassoc", "contract", "nsz"}


@njit(fastmath=_SUM | {"nnan"})
def _row_cells(ax, ay, az, j, k, nx, ny, nz, cell, frac):  # pragma: no cover - compiled
    """Cell and fractions of row (k, j) displaced by ``a``, clamped to the grid."""
    f0 = np.float32(0.0)
    hx, hy, hz = np.float32(nx - 1), np.float32(ny - 1), np.float32(nz - 1)
    fj, fk = np.float32(j), np.float32(k)
    for i in range(ax.shape[0]):
        x = min(max(np.float32(i) + ax[i], f0), hx)
        y = min(max(fj + ay[i], f0), hy)
        z = min(max(fk + az[i], f0), hz)
        ix = min(np.int32(x), np.int32(nx - 2))
        iy = min(np.int32(y), np.int32(ny - 2))
        iz = min(np.int32(z), np.int32(nz - 2))
        frac[0, i] = x - np.float32(ix)
        frac[1, i] = y - np.float32(iy)
        frac[2, i] = z - np.float32(iz)
        cell[i] = (iz * np.int32(ny) + iy) * np.int32(nx) + ix


@njit(fastmath=_SUM)
def _row_add_sample(b, cell, frac, row, plane, add, out):  # pragma: no cover - compiled
    one = np.uint64(1)
    for i in range(out.shape[0]):
        q0 = np.uint64(cell[i])
        q1, q2 = q0 + row, q0 + plane
        q3 = q2 + row
        fx, fy = frac[0, i], frac[1, i]
        c00 = b[q0] + (b[q0 + one] - b[q0]) * fx
        c01 = b[q1] + (b[q1 + one] - b[q1]) * fx
        c10 = b[q2] + (b[q2 + one] - b[q2]) * fx
        c11 = b[q3] + (b[q3 + one] - b[q3]) * fx
        c0 = c00 + (c01 - c00) * fy
        c1 = c10 + (c11 - c10) * fy
        out[i] = add[i] + (c0 + (c1 - c0) * frac[2, i])


@njit(parallel=True)
def _compose_kernel(ax, ay, az, bx, by, bz, ox, oy, oz):  # pragma: no cover - compiled
    nz, ny, nx = ax.shape
    row, plane = np.uint64(nx), np.uint64(nx * ny)
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        cell = np.empty(nx, np.int32)
        frac = np.empty((3, nx), np.float32)
        for j in range(ny):
            _row_cells(ax[k, j], ay[k, j], az[k, j], j, k, nx, ny, nz, cell, frac)
            _row_add_sample(bx, cell, frac, row, plane, ax[k, j], ox[k, j])
            _row_add_sample(by, cell, frac, row, plane, ay[k, j], oy[k, j])
            _row_add_sample(bz, cell, frac, row, plane, az[k, j], oz[k, j])


@njit(fastmath=_SUM | {"nnan"})
def _row_inside(ax, ay, az, j, k, nx, ny, nz, keep):  # pragma: no cover - compiled
    """1 where the displaced point lies within half a voxel of the grid, else 0."""
    h, f0, f1 = np.float32(0.5), np.float32(0.0), np.float32(1.0)
    hx, hy, hz = np.float32(nx) - h, np.float32(ny) - h, np.float32(nz) - h
    fj, fk = np.float32(j), np.float32(k)
    for i in range(ax.shape[0]):
        x, y, z = np.float32(i) + ax[i], fj + ay[i], fk + az[i]
        inside = (x >= -h) & (x <= hx) & (y >= -h) & (y <= hy) & (z >= -h) & (z <= hz)
        keep[i] = f1 if inside else f0


@njit(parallel=True)
def _warp_kernel(src, dims, ax, ay, az, out):  # pragma: no cover - compiled
    nz, ny, nx = dims
    row, plane = np.uint64(nx), np.uint64(nx * ny)
    n = ax.shape[2]
    for k in prange(ax.shape[0]):  # ty: ignore[not-iterable]  # numba prange
        cell = np.empty(n, np.int32)
        frac = np.empty((3, n), np.float32)
        keep = np.empty(n, np.float32)
        zero = np.zeros(n, np.float32)
        for j in range(ax.shape[1]):
            _row_cells(ax[k, j], ay[k, j], az[k, j], j, k, nx, ny, nz, cell, frac)
            _row_inside(ax[k, j], ay[k, j], az[k, j], j, k, nx, ny, nz, keep)
            _row_add_sample(src, cell, frac, row, plane, zero, out[k, j])
            for i in range(n):
                out[k, j, i] *= keep[i]


@njit(parallel=True, fastmath=_SUM)
def _matrix_kernel(dx, dy, dz, m, own, out):  # pragma: no cover - compiled
    nz, ny, nx = dx.shape
    for k in prange(nz):  # ty: ignore[not-iterable]  # numba prange
        for a in range(3):  # one output at a time: a store stream each, and it vectorises
            sx = np.float32(m[a, 0] - (own if a == 0 else 0.0))
            mx, my, mz = np.float32(m[a, 0]), np.float32(m[a, 1]), np.float32(m[a, 2])
            jj = m[a, 1] - (own if a == 1 else 0.0)
            kk = m[a, 2] - (own if a == 2 else 0.0)
            for j in range(ny):
                start = np.float32(jj * j + kk * k + m[a, 3])
                x, y, z, o = dx[k, j], dy[k, j], dz[k, j], out[a, k, j]
                for i in range(nx):
                    o[i] = start + sx * np.float32(i) + mx * x[i] + my * y[i] + mz * z[i]


def _plain_float32(*fields: Tensor) -> bool:
    return not (
        any(f.device.type != "cpu" or f.dtype != torch.float32 for f in fields)
        or (torch.is_grad_enabled() and any(f.requires_grad for f in fields))
        or torch.compiler.is_compiling()
    )


def warp_linear(source: Tensor, xd: Tensor, yd: Tensor, zd: Tensor) -> Tensor | None:
    """``source(p + d(p))``, zero past half a voxel outside. None when the inputs are not
    float32 CPU volumes without autograd."""
    if not _plain_float32(source, xd, yd, zd) or min(source.shape) < 2:
        return None
    from .numba_kernels import numba_threads

    out = np.empty(xd.shape, np.float32)
    with numba_threads():
        _warp_kernel(
            source.detach().contiguous().numpy().reshape(-1), tuple(source.shape),
            *(f.detach().contiguous().numpy() for f in (xd, yd, zd)), out,
        )  # fmt: skip
    return torch.from_numpy(out)


def compose_linear(a: tuple[Tensor, ...], b: tuple[Tensor, ...]) -> tuple[Tensor, ...] | None:
    """``a(p) + b(p + a(p))`` for (x, y, z) voxel displacements on one grid, ``b`` clamped at
    its border. None when the fields are not float32 CPU volumes without autograd."""
    fields = (*a, *b)
    if (
        not _plain_float32(*fields)
        or any(f.shape != a[0].shape for f in fields)
        or min(a[0].shape) < 2
    ):
        return None
    from .numba_kernels import numba_threads

    av = [f.detach().contiguous().numpy() for f in a]
    bv = [f.detach().contiguous().numpy().reshape(-1) for f in b]
    out = [np.empty(a[0].shape, np.float32) for _ in range(3)]
    with numba_threads():
        _compose_kernel(*av, *bv, *out)
    return tuple(torch.from_numpy(o) for o in out)


def matrix_of_displaced(
    fields: tuple[Tensor, ...], matrix: Tensor, displacement: bool
) -> tuple[Tensor, ...] | None:
    """``M (p + d(p))`` at every voxel ``p`` of the (x, y, z) fields' grid, less ``p`` itself
    when ``displacement``. None when the fields are not float32 CPU volumes without autograd."""
    if not _plain_float32(*fields) or matrix.requires_grad:
        return None
    from .numba_kernels import numba_threads

    out = np.empty((3, *fields[0].shape), np.float32)
    with numba_threads():
        _matrix_kernel(
            *(f.detach().contiguous().numpy() for f in fields),
            matrix.detach().cpu().double().numpy(), float(displacement), out,
        )  # fmt: skip
    return torch.from_numpy(out).unbind(0)
