"""Compiled passes for the brain mask (:mod:`.mask`), on uint8 volumes in (z, y, x).

Each replaces a general tool doing something simple to every voxel: a float convolution
to count neighbours, a full labelling to find one cluster, a boolean gather per
histogram. Same voxels, one sweep of byte rows that the compiler can vectorise.
"""

from __future__ import annotations

import functools

import numba
import numpy as np
from numba import prange

njit = functools.partial(numba.njit, cache=True, error_model="numpy")


def _run(kernel, *args):
    # On torch's thread count, and with it put back: numba shares its OpenMP pool.
    from .numba_kernels import numba_threads

    with numba_threads():
        return kernel(*args)


# --- 18-neighbour counts ---------------------------------------------------------------


@njit(inline="always")
def _count18_row(m, z, y, side, cnt):
    """Set voxels among the 18 face and edge neighbours of row (z, y), a missing neighbour
    replaced by the voxel at the face, as AFNI clamps its index."""
    nz, ny, nx = m.shape
    zm, zp = max(z - 1, 0), min(z + 1, nz - 1)
    ym, yp = max(y - 1, 0), min(y + 1, ny - 1)
    here, up, dn, fr, bk = m[z, y], m[zm, y], m[zp, y], m[z, ym], m[z, yp]
    a, b, c, d = m[zm, ym], m[zm, yp], m[zp, ym], m[zp, yp]
    for x in range(nx):
        face = up[x] + dn[x] + fr[x] + bk[x]
        side[x] = here[x] + face  # what each voxel lends its two neighbours along x
        cnt[x] = face + a[x] + b[x] + c[x] + d[x]
    cnt[0] += side[0]
    cnt[nx - 1] += side[nx - 1]
    for x in range(1, nx):
        cnt[x] += side[x - 1]
    for x in range(nx - 1):
        cnt[x] += side[x + 1]


@njit(parallel=True)
def _peel(m, thr, layer, mark, out):
    """``out`` = ``m`` without the voxels that have under ``thr`` neighbours; ``layer`` gets
    ``mark`` where one was removed."""
    nz, ny, nx = m.shape
    for z in prange(nz):
        side, cnt = np.empty(nx, np.uint8), np.empty(nx, np.uint8)
        for y in range(ny):
            _count18_row(m, z, y, side, cnt)
            for x in range(nx):
                gone = m[z, y, x] & (cnt[x] < thr)
                out[z, y, x] = m[z, y, x] ^ gone
                layer[z, y, x] |= mark * gone


@njit(parallel=True)
def _regrow(m, layer, mark, above, out):
    """``out`` = ``m`` plus the removed voxels of ``layer`` >= ``mark`` with over ``above``
    neighbours."""
    nz, ny, nx = m.shape
    for z in prange(nz):
        side, cnt = np.empty(nx, np.uint8), np.empty(nx, np.uint8)
        for y in range(ny):
            _count18_row(m, z, y, side, cnt)
            for x in range(nx):
                back = (layer[z, y, x] >= mark) & (cnt[x] > above)
                out[z, y, x] = m[z, y, x] | back


def erode_many(mask: np.ndarray, npeel: int, thr: int) -> np.ndarray:
    m = np.ascontiguousarray(mask).view(np.uint8)
    layer, out = np.zeros_like(m), np.empty_like(m)
    for k in range(1, npeel + 1):
        _run(_peel, m, np.uint8(thr), layer, np.uint8(k), out)
        m, out = out, (np.empty_like(m) if k == 1 else m)  # never write the caller's mask
    for k in range(npeel, 0, -1):
        # The innermost layer only needs one surviving neighbour; outer layers need two, so
        # the mask cannot regrow along a single-voxel filament.
        _run(_regrow, m, layer, np.uint8(k), np.uint8(0 if k == npeel else 1), out)
        m, out = out, m
    return m.view(np.bool_)


def dilate18(mask: np.ndarray, least: int) -> np.ndarray:
    """``mask`` plus every voxel with at least ``least`` of its 18 neighbours set."""
    m = np.ascontiguousarray(mask).view(np.uint8)
    out = np.empty_like(m)
    _run(_regrow, m, np.ones_like(m), np.uint8(1), np.uint8(least - 1), out)
    return out.view(np.bool_)


# --- largest face-connected cluster ----------------------------------------------------


@njit(parallel=True)
def _runs_per_row(m, first):
    nz, ny, nx = m.shape
    for z in prange(nz):
        for y in range(ny):
            row, n = m[z, y], int(m[z, y, 0])
            for x in range(1, nx):
                n += row[x] & (row[x - 1] ^ 1)
            first[z * ny + y + 1] = n


@njit(parallel=True)
def _list_runs(m, first, lo, hi):
    nz, ny, nx = m.shape
    for z in prange(nz):
        for y in range(ny):
            k, end, x, row = first[z * ny + y], first[z * ny + y + 1], 0, m[z, y]
            while k < end:
                while row[x] == 0:
                    x += 1
                lo[k] = x
                while x < nx and row[x] != 0:
                    x += 1
                hi[k] = x  # one past the run
                k += 1


@njit
def _join_runs(first, lo, hi, ny, parent):
    """Union of runs that touch across y or z, rooted at the smallest run number, which is
    the cluster's first voxel in raster order. Returns the root of the largest cluster
    (the first of equals, as an argmax over raster-ordered labels gives)."""

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for r in range(first.size - 1):
        for across_z in (False, True):
            q = r - ny if across_z else r - 1
            if q < 0 or (not across_z and r % ny == 0):
                continue
            i, j = first[r], first[q]
            while i < first[r + 1] and j < first[q + 1]:
                if lo[i] < hi[j] and lo[j] < hi[i]:
                    a, b = find(i), find(j)
                    if a < b:
                        parent[b] = a
                    elif b < a:
                        parent[a] = b
                if hi[i] < hi[j]:
                    i += 1
                else:
                    j += 1
    size = np.zeros(parent.size, np.int64)
    for i in range(parent.size):
        parent[i] = find(i)
        size[parent[i]] += hi[i] - lo[i]
    return np.argmax(size)


@njit(parallel=True)
def _paint_cluster(first, lo, hi, parent, root, out):
    nz, ny, nx = out.shape
    for z in prange(nz):
        for y in range(ny):
            out[z, y] = 0
            for k in range(first[z * ny + y], first[z * ny + y + 1]):
                if parent[k] == root:
                    out[z, y, lo[k] : hi[k]] = 1


def largest_cluster(mask: np.ndarray) -> np.ndarray:
    m = np.ascontiguousarray(mask).view(np.uint8)
    first = np.zeros(m.shape[0] * m.shape[1] + 1, np.int64)
    _run(_runs_per_row, m, first)
    np.cumsum(first, out=first)
    if first[-1] == 0:
        return mask
    lo, hi = np.empty(first[-1], np.int32), np.empty(first[-1], np.int32)
    _run(_list_runs, m, first, lo, hi)
    parent = np.arange(first[-1])
    root = _join_runs(first, lo, hi, m.shape[1], parent)
    out = np.empty_like(m)
    _run(_paint_cluster, first, lo, hi, parent, root, out)
    return out.view(np.bool_)


# --- clip levels -----------------------------------------------------------------------


@njit(parallel=True)
def _finite_max(im):
    """Largest voxel, or NaN if any is not finite."""
    nz = im.shape[0]
    top = np.empty(nz, np.float32)
    for z in prange(nz):
        best, bad = np.float32(-np.inf), np.float32(0.0)
        for y in range(im.shape[1]):
            for x in range(im.shape[2]):
                v = im[z, y, x]
                bad += v - v  # 0, or NaN from a NaN or infinite voxel
                best = v if v > best else best
        top[z] = np.nan if np.isnan(bad) else best
    out = top[0]
    for v in top:
        if np.isnan(v):
            return v
        out = max(out, v)
    return out


@njit(parallel=True)
def _clip_histogram(im, sfac, nhist, nlane):
    """THD_cliplevel's histogram of the positive voxels, and the sum of the squared bins."""
    nz, ny, nx = im.shape
    hist, sq = np.zeros((nlane, nhist + 1), np.int64), np.zeros(nlane, np.int64)
    for t in prange(nlane):
        h, s = np.zeros(nhist + 1, np.int64), 0
        for z in range(t * nz // nlane, (t + 1) * nz // nlane):
            for y in range(ny):
                for x in range(nx):
                    v = im[z, y, x]
                    if v > 0:
                        k = int(sfac * np.float64(v) + 0.499)
                        if k <= nhist:
                            h[k] += 1
                            s += k * k
        hist[t], sq[t] = h, s
    for t in range(1, nlane):
        hist[0] += hist[t]
        sq[0] += sq[t]
    return hist[0], sq[0]


@njit
def settle_cut(hist, nhist, mfrac, upper, start):
    """THD_cliplevel's cut: from the bin holding the ``upper`` brightest voxels (not below
    ``start``), ``mfrac`` x the median of everything above it, to a fixed point."""
    i, acc = nhist - 1, 0
    while i >= start and acc < upper:
        acc += hist[i]
        i -= 1
    cut = i
    for _ in range(66):
        half = hist[cut:nhist].sum() // 2 if cut < nhist else 0
        i, acc = cut, 0
        while i < nhist and acc < half:
            acc += hist[i]
            i += 1
        old, cut = cut, int(mfrac * i)
        if cut == old:
            break
    return cut


def finite_max(im: np.ndarray) -> float:
    """Largest voxel of a float32 volume, NaN if any is NaN or infinite."""
    return float(_run(_finite_max, im))


def clip_histogram(im: np.ndarray, nhist: int) -> tuple[np.ndarray, int, float]:
    """``(histogram, sum of squared bins, bins per unit)`` of a float32 volume;
    NaN and infinite voxels count as empty."""
    top = finite_max(im)
    if not np.isfinite(top):
        im = np.nan_to_num(im, nan=0.0, posinf=0.0, neginf=0.0)
        top = finite_max(im)
    if top < 1.0e-100:
        return np.zeros(nhist + 1, np.int64), 0, 0.0
    sfac = nhist / top
    hist, sq = _run(_clip_histogram, im, sfac, nhist, min(im.shape[0], numba.get_num_threads()))
    return hist, int(sq), sfac


@njit(parallel=True)
def _mass_along(im, mz, my, mx):
    nz, ny, nx = im.shape
    py, px = np.zeros((nz, ny)), np.zeros((nz, nx))
    for z in prange(nz):
        for y in range(ny):
            s = 0.0
            for x in range(nx):
                w = np.float64(abs(im[z, y, x]))
                px[z, x] += w
                s += w
            py[z, y] = s
    for z in range(nz):
        mz[z] = py[z].sum()
        my += py[z]
        mx += px[z]


def centre_of_mass(im: np.ndarray) -> tuple[float, float, float]:
    """(z, y, x) of the absolute values."""
    sums = [np.zeros(n) for n in im.shape]
    _run(_mass_along, im, *sums)
    total = sums[0].sum()
    z, y, x = (float((s * np.arange(s.size)).sum() / total) for s in sums)
    return z, y, x


@njit(parallel=True)
def _above_blend(im, clip, fz, fy, fx, out):
    """``im >=`` the eight ``clip`` levels blended by ``fz, fy, fx`` (2, n): the threshold is
    summed octant by octant in float64 and rounded once, in the order the array form uses."""
    nz, ny, nx = im.shape
    for z in prange(nz):
        level = np.empty(nx)
        for y in range(ny):
            level[:] = 0.0
            for a in range(2):
                for b in range(2):
                    for c in range(2):
                        zy = clip[a, b, c] * fz[a, z] * fy[b, y]
                        for x in range(nx):
                            level[x] += zy * fx[c, x]
            for x in range(nx):
                out[z, y, x] = im[z, y, x] >= np.float32(level[x])


def above_blend(im, clip, fz, fy, fx) -> np.ndarray:
    out = np.empty(im.shape, np.uint8)
    _run(_above_blend, im, clip, fz, fy, fx, out)
    return out.view(np.bool_)


# --- filling between set voxels --------------------------------------------------------


@njit(inline="always")
def _gather(m, z, y, dz, dy, reach, both):
    """``both`` |= set within ``reach`` steps of (dz, dy) on one side AND on the other."""
    nx = both.size
    ahead, behind = np.zeros(nx, np.uint8), np.zeros(nx, np.uint8)
    for d in range(1, reach + 1):
        p, q = m[z + d * dz, y + d * dy], m[z - d * dz, y - d * dy]
        for x in range(nx):
            ahead[x] |= p[x]
            behind[x] |= q[x]
    for x in range(nx):
        both[x] |= ahead[x] & behind[x]


@njit(parallel=True)
def _fill_between(m, sz, sy, sx, changed, fill):
    """One simultaneous sweep, in place. ``changed`` flags the rows the last sweep filled:
    a voxel can only have become fillable if one of its three lines crosses such a row."""
    nz, ny, nx = m.shape
    added = np.zeros((nz, ny), np.int64)
    for z in prange(sz, nz - sz):
        for y in range(sy, ny - sy):
            if not (changed[z - sz : z + sz + 1, y].any() or changed[z, y - sy : y + sy + 1].any()):
                continue
            row, both = m[z, y], fill[z, y]
            both[:] = 0
            _gather(m, z, y, 1, 0, sz, both)
            _gather(m, z, y, 0, 1, sy, both)
            ahead, behind = np.zeros(nx, np.uint8), np.zeros(nx, np.uint8)
            for d in range(1, sx + 1):
                for x in range(nx - d):
                    ahead[x] |= row[x + d]
                    behind[x + d] |= row[x]
            n = 0
            for x in range(sx, nx - sx):
                n += (both[x] | (ahead[x] & behind[x])) & (row[x] ^ 1)
            if n:
                for x in range(nx):
                    inside = (x >= sx) & (x < nx - sx)
                    both[x] = (both[x] | (ahead[x] & behind[x])) & inside
            added[z, y] = n
    for z in prange(nz):
        for y in range(ny):
            changed[z, y] = added[z, y] > 0
            if changed[z, y]:
                for x in range(nx):
                    m[z, y, x] |= fill[z, y, x]
    return added.sum()


def fill_between(mask: np.ndarray, nside: int, repeat: bool = False) -> tuple[np.ndarray, int]:
    """``THD_mask_fillin_once``: an unset voxel with a set one within 1..``nside`` on BOTH
    sides along some axis is filled, all at once; none within ``nside`` of a face.
    ``repeat`` sweeps until nothing fills. Returns the mask and the voxels filled."""
    ns = [min((n - 1) // 2, nside) for n in mask.shape]
    if not any(ns):
        return mask, 0
    m = np.array(mask, order="C").view(np.uint8)
    fill, changed = np.empty_like(m), np.ones(m.shape[:2], np.uint8)
    total = n = int(_run(_fill_between, m, *ns, changed, fill))
    while n and repeat:
        n = int(_run(_fill_between, m, *ns, changed, fill))
        total += n
    return m.view(np.bool_), total
