"""One-pass CUDA kernel for the sampled local-Pearson cost: sample, then sum per blok.

The torch route stores every candidate's samples ``(B, M)``, reorders them by blok, and
reads them again for each of three segment sums. Here one program takes one (blok,
candidate), samples the blok's points and keeps the three sums in registers. The Metal and
Numba twins are ``metal_kernels.blok_sums_metal`` and
``numba_kernels.affine_sample_local_pearson_cpu``. Interpolation is in software: the
texture unit's fraction has 8 bits.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from fastfuncstuff.triton_key import install_triton_key_cache

install_triton_key_cache()


@triton.jit
def _axis(s, n):
    """In-bounds flag, lower cell and fraction of coordinate ``s`` on an ``n``-long axis:
    clamped to the grid, valid to half a voxel past it (affine._trilinear_points_batched)."""
    inside = (s >= -0.5) & (s <= n - 0.5)
    s = tl.minimum(tl.maximum(s, 0.0), n - 1.0)
    cell = tl.maximum(tl.minimum(s.to(tl.int32), n - 2), 0)
    return inside, cell, s - cell


@triton.jit
def _corners(src, m, pts, at, some, nx, ny, nz):
    """Points ``at`` through the 4x4 at ``m``: whether each is read (0 outside), its place,
    its fractions, and the source's differences along x on the cell's four edges."""
    px = tl.load(pts + 3 * at, mask=some, other=0.0)
    py = tl.load(pts + 3 * at + 1, mask=some, other=0.0)
    pz = tl.load(pts + 3 * at + 2, mask=some, other=0.0)
    sx = tl.load(m) * px + tl.load(m + 1) * py + tl.load(m + 2) * pz + tl.load(m + 3)
    sy = tl.load(m + 4) * px + tl.load(m + 5) * py + tl.load(m + 6) * pz + tl.load(m + 7)
    sz = tl.load(m + 8) * px + tl.load(m + 9) * py + tl.load(m + 10) * pz + tl.load(m + 11)
    ix, x, fx = _axis(sx, nx)
    iy, y, fy = _axis(sy, ny)
    iz, z, fz = _axis(sz, nz)
    some = some & ix & iy & iz
    dx = tl.minimum(nx - 1, 1)
    dy = nx * tl.minimum(ny - 1, 1)
    dz = nx * ny * tl.minimum(nz - 1, 1)
    q = src + x + nx * (y + ny * z)
    a = tl.load(q, mask=some, other=0.0)
    b = tl.load(q + dy, mask=some, other=0.0)
    c = tl.load(q + dz, mask=some, other=0.0)
    d = tl.load(q + dz + dy, mask=some, other=0.0)
    ax = tl.load(q + dx, mask=some, other=0.0) - a
    bx = tl.load(q + dy + dx, mask=some, other=0.0) - b
    cx = tl.load(q + dz + dx, mask=some, other=0.0) - c
    ex = tl.load(q + dz + dy + dx, mask=some, other=0.0) - d
    return some, px, py, pz, sx, sy, sz, fx, fy, fz, a, b, c, d, ax, bx, cx, ex


@triton.jit
def _sample(src, m, pts, at, some, nx, ny, nz):
    """The source at points ``at`` through the 4x4 at ``m``; 0 where not ``some``."""
    some, _, _, _, _, _, _, fx, fy, fz, a, b, c, d, ax, bx, cx, ex = _corners(
        src, m, pts, at, some, nx, ny, nz
    )
    a, b, c, d = a + ax * fx, b + bx * fx, c + cx * fx, d + ex * fx
    a, c = a + (b - a) * fy, c + (d - c) * fy
    return tl.where(some, a + (c - a) * fz, 0.0)


@triton.jit
def _blok_sums_kernel(src, mats, pts, w, wx, ptr, out, nx, ny, nz, nblok, BLOCK: tl.constexpr):
    blok, cand = tl.program_id(0), tl.program_id(1)
    start, stop = tl.load(ptr + blok), tl.load(ptr + blok + 1)
    m = mats + 16 * cand
    # Measured from the blok's first sample: variance and covariance are unchanged, and
    # float32 does not cancel where a blok's mean is large against its spread.
    first = start + tl.arange(0, 1)
    y0 = tl.sum(_sample(src, m, pts, first, first < stop, nx, ny, nz), axis=0)
    swy, swyy, swxy = 0.0, 0.0, 0.0
    for i in tl.range(start, stop, BLOCK):
        at = i + tl.arange(0, BLOCK)
        some = at < stop
        y = _sample(src, m, pts, at, some, nx, ny, nz) - y0
        wy = tl.load(w + at, mask=some, other=0.0) * y
        swy += tl.sum(wy, axis=0)
        swyy += tl.sum(wy * y, axis=0)
        swxy += tl.sum(tl.load(wx + at, mask=some, other=0.0) * y, axis=0)
    row = out + 3 * (cand * nblok + blok)
    tl.store(row, swy)
    tl.store(row + 1, swyy)
    tl.store(row + 2, swxy)


def blok_sums_cuda(
    source: Tensor, matrices: Tensor, points: Tensor, w: Tensor, wx: Tensor, bin_ptr: Tensor
) -> Tensor:
    """``(B, nblok, 3)`` sums of ``w y``, ``w y^2`` and ``w x y`` over each blok, as
    :func:`metal_kernels.blok_sums_metal`: ``y`` is ``source`` ``(nz, ny, nx)`` at
    ``points`` ``(M, 3)`` xyz (sorted by blok, ``bin_ptr`` where each starts) under each
    of ``matrices`` ``(B, 4, 4)``, from the blok's first sample."""
    nz, ny, nx = source.shape
    nblok, b = bin_ptr.numel() - 1, matrices.shape[0]
    out = torch.empty(b, nblok, 3, dtype=torch.float32, device=source.device)
    if nblok and b:
        # The one block size that fits all: a blok holds some tens to some hundreds of points.
        _blok_sums_kernel[(nblok, b)](
            source.contiguous(), matrices.to(torch.float32).contiguous(), points, w, wx,
            bin_ptr, out, nx, ny, nz, nblok, BLOCK=128,
        )  # fmt: skip
    return out


@triton.jit
def _blok_pull_kernel(
    src, mats, pts, w, wx, ptr, pull, out, nx, ny, nz, nblok, BLOCK: tl.constexpr
):
    """d(score)/d(matrix) from one blok: its points' share ``pull`` . d(sums)/dy, times the
    source's slope at the point, times the point. Along an axis where the point is clamped
    to the edge the sample does not move, so the slope is 0 there."""
    blok, cand = tl.program_id(0), tl.program_id(1)
    start, stop = tl.load(ptr + blok), tl.load(ptr + blok + 1)
    m = mats + 16 * cand
    first = start + tl.arange(0, 1)
    y0 = tl.sum(_sample(src, m, pts, first, first < stop, nx, ny, nz), axis=0)
    p = pull + 3 * (cand * nblok + blok)
    py_, pyy, pxy = tl.load(p), tl.load(p + 1), tl.load(p + 2)
    g00, g01, g02, g03 = 0.0, 0.0, 0.0, 0.0
    g10, g11, g12, g13 = 0.0, 0.0, 0.0, 0.0
    g20, g21, g22, g23 = 0.0, 0.0, 0.0, 0.0
    for i in tl.range(start, stop, BLOCK):
        at = i + tl.arange(0, BLOCK)
        some, px, py, pz, sx, sy, sz, fx, fy, fz, a, b, c, d, ax, bx, cx, ex = _corners(
            src, m, pts, at, at < stop, nx, ny, nz
        )
        a, b, c, d = a + ax * fx, b + bx * fx, c + cx * fx, d + ex * fx
        lo, hi = a + (b - a) * fy, c + (d - c) * fy
        y = tl.where(some, lo + (hi - lo) * fz, 0.0) - y0
        lox, hix = ax + (bx - ax) * fy, cx + (ex - cx) * fy
        wy = tl.load(w + at, mask=some, other=0.0)
        t = wy * (py_ + 2.0 * pyy * y) + tl.load(wx + at, mask=some, other=0.0) * pxy
        dx = tl.where(some & (sx >= 0.0) & (sx <= nx - 1.0), t * (lox + (hix - lox) * fz), 0.0)
        dy = tl.where(
            some & (sy >= 0.0) & (sy <= ny - 1.0), t * (b - a + (d - c - b + a) * fz), 0.0
        )
        dz = tl.where(some & (sz >= 0.0) & (sz <= nz - 1.0), t * (hi - lo), 0.0)
        g00 += tl.sum(dx * px, axis=0)
        g01 += tl.sum(dx * py, axis=0)
        g02 += tl.sum(dx * pz, axis=0)
        g03 += tl.sum(dx, axis=0)
        g10 += tl.sum(dy * px, axis=0)
        g11 += tl.sum(dy * py, axis=0)
        g12 += tl.sum(dy * pz, axis=0)
        g13 += tl.sum(dy, axis=0)
        g20 += tl.sum(dz * px, axis=0)
        g21 += tl.sum(dz * py, axis=0)
        g22 += tl.sum(dz * pz, axis=0)
        g23 += tl.sum(dz, axis=0)
    row = out + 12 * (cand * nblok + blok)
    tl.store(row, g00)
    tl.store(row + 1, g01)
    tl.store(row + 2, g02)
    tl.store(row + 3, g03)
    tl.store(row + 4, g10)
    tl.store(row + 5, g11)
    tl.store(row + 6, g12)
    tl.store(row + 7, g13)
    tl.store(row + 8, g20)
    tl.store(row + 9, g21)
    tl.store(row + 10, g22)
    tl.store(row + 11, g23)


def blok_pull_cuda(
    source: Tensor,
    matrices: Tensor,
    points: Tensor,
    w: Tensor,
    wx: Tensor,
    bin_ptr: Tensor,
    pull: Tensor,
) -> Tensor:
    """``(B, 3, 4)`` gradient over each matrix's rows of a function of :func:`blok_sums_cuda`'s
    sums, given its gradient ``pull`` ``(B, nblok, 3)`` over them. The function must not
    change when a blok's samples all shift together (a correlation does not)."""
    nz, ny, nx = source.shape
    nblok, b = bin_ptr.numel() - 1, matrices.shape[0]
    out = torch.zeros(b, nblok, 12, dtype=torch.float32, device=source.device)
    if nblok and b:
        _blok_pull_kernel[(nblok, b)](
            source.contiguous(), matrices.to(torch.float32).contiguous(), points, w, wx,
            bin_ptr, pull.to(torch.float32).contiguous(), out, nx, ny, nz, nblok, BLOCK=128,
        )  # fmt: skip
    return out.sum(dim=1).reshape(b, 3, 4)
