"""Compiled blok assignment (:func:`.cost_blok.assign_bloks`): the nearest lattice centre
whose polyhedron holds each point, then blok numbers in lattice order.

The tensor form tried each of the 8 candidate centres over the whole grid and sorted 20
million keys to number a few thousand bloks. Same float64 arithmetic, a row at a time.
"""

from __future__ import annotations

import functools

import numba
import numpy as np
from numba import prange

njit = functools.partial(numba.njit, cache=True, error_model="numpy")

_ROW = 512  # points per pass
_TIE = 1e-9  # of the blok radius
SHAPES = {"cube": 0, "rhdd": 1, "tohd": 2}


@njit(inline="always")
def _nearest(x, y, z, n, lat, inv, shape, siz, cell, best, found, low):
    """Lattice triple of ``n`` points into ``cell`` (3, n). Only floor and floor + 1 can hold
    a point along each lattice axis. On a regular grid many voxels lie exactly between two
    bloks: within ``_TIE`` a point counts as inside, and the first of equals in (p, q, r)
    order wins, so neither rounding nor the device decides."""
    for a in range(3):
        for i in range(n):
            v = x[i] * inv[a, 0] + y[i] * inv[a, 1] + z[i] * inv[a, 2]
            low[a, i] = np.floor(v)
            cell[a, i] = np.floor(v + 0.499)  # an unassigned point keeps the rounded triple
    for i in range(n):
        best[i], found[i] = np.inf, False
    tie = _TIE * siz * siz
    siz = siz * (1.0 + _TIE)
    s15 = 1.5 * siz
    for c in range(8):
        dp, dq, dr = float(c >> 2), float((c >> 1) & 1), float(c & 1)
        for i in range(n):
            p, q, r = low[0, i] + dp, low[1, i] + dq, low[2, i] + dr
            u = x[i] - (p * lat[0, 0] + q * lat[0, 1] + r * lat[0, 2])
            v = y[i] - (p * lat[1, 0] + q * lat[1, 1] + r * lat[1, 2])
            w = z[i] - (p * lat[2, 0] + q * lat[2, 1] + r * lat[2, 2])
            if shape == 1:
                inside = (
                    (abs(u + v) <= siz) & (abs(u - v) <= siz) & (abs(u + w) <= siz)
                    & (abs(u - w) <= siz) & (abs(v + w) <= siz) & (abs(v - w) <= siz)
                )  # fmt: skip
            else:
                inside = (abs(u) <= siz) & (abs(v) <= siz) & (abs(w) <= siz)
                if shape == 2:
                    inside &= (
                        (abs(u + v + w) <= s15) & (abs(u - v + w) <= s15)
                        & (abs(u + v - w) <= s15) & (abs(u - v - w) <= s15)
                    )  # fmt: skip
            d = u * u + v * v + w * w
            take = inside & (d < best[i] - tie)
            best[i] = d if take else best[i]
            cell[0, i] = p if take else cell[0, i]
            cell[1, i] = q if take else cell[1, i]
            cell[2, i] = r if take else cell[2, i]
            found[i] |= inside


@njit(parallel=True)
def _triples(xyz, grid, step, lat, inv, shape, siz, out, held):
    """Lattice triples of the points ``xyz`` (N, 3), or of a (nz, ny, nx) ``grid`` of voxels
    ``step`` (dx, dy, dz) apart when ``xyz`` is empty."""
    n = out.shape[0]
    nx, ny = grid[2], grid[1]
    for b in prange((n + _ROW - 1) // _ROW):
        lo, m = b * _ROW, min(_ROW, n - b * _ROW)
        pos, low, cell = np.empty((3, _ROW)), np.empty((3, _ROW)), np.empty((3, _ROW))
        best, found = np.empty(_ROW), np.empty(_ROW, np.bool_)
        for i in range(m):
            if xyz.shape[0]:
                pos[0, i], pos[1, i], pos[2, i] = xyz[lo + i, 0], xyz[lo + i, 1], xyz[lo + i, 2]
            else:
                k = lo + i
                pos[0, i] = (k % nx) * step[0]
                pos[1, i] = (k // nx % ny) * step[1]
                pos[2, i] = (k // (nx * ny)) * step[2]
        _nearest(pos[0], pos[1], pos[2], m, lat, inv, shape, siz, cell, best, found, low)
        for i in range(m):
            held[lo + i] = found[i]
            for a in range(3):
                out[lo + i, a] = int(cell[a, i])


@njit
def _number(tri, held, keep, least, share):
    """Blok number of each point, -1 outside every blok, where not ``keep``, or in a blok of
    under ``share`` x the largest count (AFNI's minel). Numbers run in (p, q, r) order over
    every triple present."""
    n = tri.shape[0]
    lo, hi = tri[0].copy(), tri[0].copy()
    for i in range(n):
        for a in range(3):
            lo[a], hi[a] = min(lo[a], tri[i, a]), max(hi[a], tri[i, a])
    nq, nr = hi[1] - lo[1] + 1, hi[2] - lo[2] + 1
    table = np.full((hi[0] - lo[0] + 1) * nq * nr, -1, np.int64)
    index = np.empty(n, np.int64)
    for i in range(n):
        key = ((tri[i, 0] - lo[0]) * nq + tri[i, 1] - lo[1]) * nr + tri[i, 2] - lo[2]
        index[i], table[key] = key, 0
    nblok = 0
    for k in range(table.size):
        if table[k] == 0:
            table[k] = nblok
            nblok += 1
    count = np.zeros(nblok, np.int64)
    for i in range(n):
        ok = held[i] and (keep.size == 0 or keep[i])
        index[i] = table[index[i]] if ok else -1
        if ok:
            count[index[i]] += 1
    floor = max(int(share * count.max()) + 1, least)
    for i in range(n):
        if index[i] >= 0 and count[index[i]] < floor:
            index[i] = -1
    return index, nblok, (count >= floor).sum()


def assign(
    xyz, grid, step, lat, inv, bloktype, siz, keep, least, share=0.456
) -> tuple[np.ndarray, int, int]:
    """``(index, nblok, n_populated)`` for points ``xyz`` (N, 3) mm, or for a voxel ``grid``
    when it is None. ``keep`` (N,) excludes points, or None."""
    from .numba_kernels import numba_threads

    n = int(np.prod(grid)) if xyz is None else xyz.shape[0]
    if n == 0:
        return np.empty(0, np.int64), 0, 0
    pts = np.empty((0, 3)) if xyz is None else np.ascontiguousarray(xyz, np.float64)
    tri, held = np.empty((n, 3), np.int32), np.empty(n, np.bool_)
    shape, dims = SHAPES[bloktype], tuple(int(v) for v in (grid or (1, 1, 1)))
    with numba_threads():
        _triples(pts, dims, tuple(float(v) for v in step), lat, inv, shape, float(siz), tri, held)
    mask = np.empty(0, np.bool_) if keep is None else np.ascontiguousarray(keep)
    index, nblok, populated = _number(tri, held, mask, least, share)
    return index, int(nblok), int(populated)
