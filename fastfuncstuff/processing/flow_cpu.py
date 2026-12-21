"""Lucas-Kanade flow on the CPU: ``optiwarp._flow_lk`` in blocks that stay in cache.

The torch version forms nine whole-volume moments, box-smooths each along three axes and
solves from the result. Here a block forms its moments, smooths and solves them, and writes
only the flow.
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
_FAST = {"contract", "reassoc", "nsz"}
# The nine moments as products of a channel's fields: gradient x, y, z and residual (3).
_FACTORS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))


@njit(fastmath=_FAST)
def _add_product(m, c, kk, jj, v, q, a, b, w, f, k, j):  # pragma: no cover - compiled
    """``m[c, kk, jj] += f * w * v[q, a] * v[q, b]`` for row (k, j)."""
    for i in range(m.shape[3]):
        m[c, kk, jj, i] += f * w[k, j, i] * v[q, a, k, j, i] * v[q, b, k, j, i]


@njit(fastmath=_FAST)
def _box_z(dst, c, row, m, jj, k, r, lo, n, f):  # pragma: no cover - compiled
    """``dst[c, row]`` = box mean over slices ``k - r .. k + r`` (clamped to 0..n-1) of ``m``,
    whose first slice is ``lo``."""
    kk = k - lo
    for i in range(dst.shape[2]):
        dst[c, row, i] = f * m[c, kk, jj, i]
    for t in range(1, r + 1):
        up, dn = min(k + t, n - 1) - lo, max(k - t, 0) - lo
        for i in range(dst.shape[2]):
            dst[c, row, i] += f * (m[c, up, jj, i] + m[c, dn, jj, i])


@njit(fastmath=_FAST)
def _box_y(buf, src, c, j, r, lo, n, f):  # pragma: no cover - compiled
    """``buf[r:-r]`` = box mean over rows of ``src[c]``, whose first row is ``lo``."""
    nx, jj = src.shape[2], j - lo
    for i in range(nx):
        buf[i + r] = f * src[c, jj, i]
    for t in range(1, r + 1):
        up, dn = min(j + t, n - 1) - lo, max(j - t, 0) - lo
        for i in range(nx):
            buf[i + r] += f * (src[c, up, i] + src[c, dn, i])
    for t in range(r):
        buf[t] = buf[r]
        buf[nx + r + t] = buf[nx + r - 1]


@njit(fastmath=_FAST)
def _box_x(dst, c, buf, r, f):  # pragma: no cover - compiled
    for i in range(dst.shape[1]):
        dst[c, i] = f * buf[i + r]
    for t in range(1, r + 1):
        for i in range(dst.shape[1]):
            dst[c, i] += f * (buf[i + r - t] + buf[i + r + t])


@njit(fastmath=_FAST)
def _solve_row(m, lam, tiny, u):  # pragma: no cover - compiled
    """The ridged 3x3 systems of a row by cofactors, scaled to unit trace first."""
    one = np.float32(1.0)
    for i in range(m.shape[1]):
        a11, a22, a33 = m[0, i] + lam, m[1, i] + lam, m[2, i] + lam
        s = one / max(a11 + a22 + a33, tiny)
        a11, a22, a33 = a11 * s, a22 * s, a33 * s
        a12, a13, a23 = m[3, i] * s, m[4, i] * s, m[5, i] * s
        b1, b2, b3 = m[6, i] * s, m[7, i] * s, m[8, i] * s
        c11 = a22 * a33 - a23 * a23
        c12 = a13 * a23 - a12 * a33
        c13 = a12 * a23 - a13 * a22
        c22 = a11 * a33 - a13 * a13
        c23 = a12 * a13 - a11 * a23
        c33 = a11 * a22 - a12 * a12
        inv = -one / max(a11 * c11 + a12 * c12 + a13 * c13, tiny)
        u[0, i] = (c11 * b1 + c12 * b2 + c13 * b3) * inv
        u[1, i] = (c12 * b1 + c22 * b2 + c23 * b3) * inv
        u[2, i] = (c13 * b1 + c23 * b2 + c33 * b3) * inv


@njit(parallel=True)
def _lk_kernel(fields, gains, w, r, lam, tiny, out, lanes):  # pragma: no cover - compiled
    """``fields`` (channel, 4, nz, ny, nx): gradient x, y, z and residual."""
    nz, ny, nx = w.shape
    f = np.float32(1.0 / (2 * r + 1))
    dj, dk = 12, 16
    n_strip = -(-ny // dj)
    n_task = n_strip * -(-nz // dk)
    # A lane of tasks per thread, for its scratch: allocated per task, the page faults of the
    # moment block cost more than the arithmetic.
    for lane in prange(lanes):  # ty: ignore[not-iterable]  # numba prange
        m = np.empty((9, dk + 2 * r, dj + 2 * r, nx), np.float32)
        plane = np.empty((9, dj + 2 * r, nx), np.float32)
        buf = np.empty(nx + 2 * r, np.float32)
        line = np.empty((9, nx), np.float32)
        u = np.empty((3, nx), np.float32)
        for task in range(lane, n_task, lanes):
            j0, k0 = (task % n_strip) * dj, (task // n_strip) * dk
            j1, k1 = min(j0 + dj, ny), min(k0 + dk, nz)
            h0, h1 = max(j0 - r, 0), min(j1 + r, ny)
            g0, g1 = max(k0 - r, 0), min(k1 + r, nz)
            m[:, : g1 - g0, : h1 - h0] = 0
            for q in range(fields.shape[0]):
                for k in range(g0, g1):
                    for j in range(h0, h1):
                        for c in range(9):
                            a, b = _FACTORS[c]
                            _add_product(m, c, k - g0, j - h0, fields, q, a, b, w, gains[q], k, j)
            for k in range(k0, k1):
                for c in range(9):
                    for j in range(h1 - h0):
                        _box_z(plane, c, j, m, j, k, r, g0, nz, f)
                for j in range(j0, j1):
                    for c in range(9):
                        _box_y(buf, plane, c, j, r, h0, ny, f)
                        _box_x(line, c, buf, r, f)
                    _solve_row(line, lam, tiny, u)
                    for a in range(3):
                        for i in range(nx):
                            out[a, k, j, i] = u[a, i]


@njit(parallel=True, fastmath=_FAST)
def _trace_sum(fields, gains, w, cz, cy, cx):  # pragma: no cover - compiled
    """Sum over the volume of the smoothed weighted squared gradients, without smoothing: each
    sample counts by its coverage, one factor per axis."""
    total = 0.0
    for k in prange(w.shape[0]):  # ty: ignore[not-iterable]  # numba prange
        for q in range(fields.shape[0]):
            for j in range(w.shape[1]):
                acc = np.float32(0.0)
                for i in range(w.shape[2]):
                    x, y, z = fields[q, 0, k, j, i], fields[q, 1, k, j, i], fields[q, 2, k, j, i]
                    acc += cx[i] * w[k, j, i] * (x * x + y * y + z * z)
                total += float(gains[q]) * cz[k] * cy[j] * acc
    return total


def _coverage(n: int, r: int) -> np.ndarray:
    """How much each sample counts in the sum of a clamped, normalised box filter's output."""
    idx = (torch.arange(n)[:, None] + torch.arange(-r, r + 1)).clamp(0, n - 1)
    return torch.bincount(idx.reshape(-1), minlength=n).to(torch.float32).numpy() / (2 * r + 1)


def flow_lk_cpu(
    channels: list[tuple[Tensor, tuple[Tensor, Tensor, Tensor], float]],
    weight: Tensor | None,
    radius: int,
    reg: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted Lucas-Kanade over a (2 radius + 1)**3 box. Each channel is a residual, its
    (x, y, z) gradient and its gain in the least squares. float32 CPU volumes."""
    from .numba_kernels import numba_threads

    shape = channels[0][0].shape
    if weight is None:
        weight = torch.ones(shape)
    fields = torch.stack([torch.stack((*grad, e)) for e, grad, _ in channels]).numpy()
    gains = np.array([c[2] for c in channels], np.float32)
    w = weight.contiguous().numpy()
    tiny = float(np.finfo(np.float32).tiny)
    out = np.empty((3, *shape), np.float32)
    with numba_threads():
        # reg is relative to the mean smoothed trace.
        trace = _trace_sum(fields, gains, w, *(_coverage(n, radius) for n in shape))
        lam = reg * max(trace / w.size / 3.0, tiny)
        _lk_kernel(
            fields,
            gains,
            w,
            radius,
            np.float32(lam),
            np.float32(tiny),
            out,
            numba.get_num_threads(),
        )
    return torch.from_numpy(out[0]), torch.from_numpy(out[1]), torch.from_numpy(out[2])
