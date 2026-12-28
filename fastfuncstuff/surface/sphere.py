"""A closed surface laid out on a sphere, with little distortion and no folds.

The mesh is thinned to four vertices by merging one vertex into a neighbour at a time,
the four are put on the sphere, and the vertices come back in reverse order, each inside
the hole it left (Praun & Hoppe 2003). A triangle never turns over on the way, so there
are no folds to undo. After every level the vertices move to lower the symmetric
Dirichlet energy, the squared stretch of each triangle plus that of its inverse, which
weighs stretching, squeezing and shearing alike.

Lengths on the thinned meshes are measured along the surface, by flattening the ring
around a vertex before it goes, not through the air: a thinned cortex would otherwise
lose the area in its folds, and the coarse levels would make room for the wrong parts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from fastfuncstuff.surface.handles import edge_table, euler_number
from fastfuncstuff.surface.retriangulate import _add, _drop, _joined, _tables

_RING = 12  # neighbours a vertex may have when it is taken out
FULL = 0.25  # area over longest side squared: half a square; 0.43 for equal sides


@dataclass
class SphereMap:
    vertices: np.ndarray  #: on the sphere, same order as the input
    folded: int  #: triangles facing inwards
    levels: int


@njit(cache=True)
def _ring(faces, vf, count, v, ring, fan):
    """Neighbours of ``v`` in order; ``fan[i]`` is the triangle (v, ring[i], ring[i+1])."""
    n = count[v]
    f = vf[v, 0]
    for i in range(n):
        k = 0
        while faces[f, k] != v:
            k += 1
        ring[i], fan[i] = faces[f, (k + 1) % 3], f
        after = faces[f, (k + 2) % 3]
        for j in range(n):
            g = vf[v, j]
            m = 0
            while faces[g, m] != v:
                m += 1
            if faces[g, (m + 1) % 3] == after:
                f = g
                break
    return n


@njit(cache=True)
def _side(faces, lengths, f, a, b):
    """Length of the edge a-b of triangle f; ``lengths[f, k]`` is opposite corner k."""
    for k in range(3):
        if faces[f, k] != a and faces[f, k] != b:
            return lengths[f, k]
    return 0.0


@njit(cache=True)
def _thin(
    faces, lengths, vf, count, alive, start_n, stop, luck, log_v, log_f, log_old, log_len, ends
):
    """Take vertices out, level by level, until ``stop`` are left or nothing can go.

    Every level's vertices have no neighbour in common use: once one goes, its ring stays.
    Those with the least surface around them go first, and few at a time towards the end:
    the last vertices must lie far apart. Left to chance they can end up together on one
    speck, which then takes a large share of the sphere for good. ``luck``, a factor per
    vertex, changes the order.
    """
    n_v = len(count)
    ring, fan = np.empty(_RING, np.int64), np.empty(_RING, np.int64)
    px, py, reach = np.empty(_RING), np.empty(_RING), np.empty(_RING)
    locked = np.zeros(n_v, np.bool_)
    left, done, levels, any_shape = start_n, 0, 0, False
    while left > stop and levels < len(ends):
        before = done
        locked[:] = False
        ids = np.nonzero(alive)[0]
        few = left < 1000
        around = np.empty(len(ids))
        for i in range(len(ids)):
            around[i] = 0.0
            for j in range(count[ids[i]]):
                around[i] += _measure(lengths, vf[ids[i], j], FULL)
            around[i] *= luck[ids[i]]
        order = ids[np.argsort(around)]
        for most in (4, 6, _RING):
            if few and most < _RING:
                continue
            if most == _RING and done - before > 0.1 * left:
                break
            for v in order:
                if left <= stop or (few and done - before > 0.1 * left):
                    break
                if not alive[v] or locked[v] or count[v] > most:
                    continue
                n = _ring(faces, vf, count, v, ring, fan)
                total = 0.0
                for i in range(n):
                    r = _side(faces, lengths, fan[i], v, ring[i])
                    s = _side(faces, lengths, fan[i], v, ring[(i + 1) % n])
                    o = _side(faces, lengths, fan[i], ring[i], ring[(i + 1) % n])
                    reach[i] = r
                    px[i] = total
                    total += np.arccos(max(-1.0, min(1.0, (r * r + s * s - o * o) / (2 * r * s))))
                for i in range(n):
                    a = px[i] * 2 * np.pi / max(total, 1e-9)
                    px[i], py[i] = reach[i] * np.cos(a), reach[i] * np.sin(a)
                best, at = -1e9 if any_shape else 0.02, -1
                for i in range(n):
                    u = ring[i]
                    if count[u] + n - 4 > 24:
                        continue
                    worst = 1e9
                    for j in range(1, n - 1):
                        p, q = (i + j) % n, (i + j + 1) % n
                        if j > 1 and _joined(faces, vf, count, u, ring[p]):
                            worst = -1e18
                            break
                        ax, ay = px[p] - px[i], py[p] - py[i]
                        bx, by = px[q] - px[i], py[q] - py[i]
                        size = ax * ax + ay * ay + bx * bx + by * by
                        size += (ax - bx) ** 2 + (ay - by) ** 2
                        worst = min(worst, 2 * np.sqrt(3) * (ax * by - ay * bx) / max(size, 1e-30))
                    if worst > best:
                        best, at = worst, i
                if at < 0:
                    continue
                u = ring[at]
                log_v[done, 0], log_v[done, 1], log_v[done, 2] = v, u, n
                for i in range(n):
                    f = fan[i]
                    log_f[done, i] = f
                    for k in range(3):
                        log_old[done, i, k] = faces[f, k]
                        log_len[done, i, k] = lengths[f, k]
                for i in range(n):
                    f, p, q = fan[i], ring[i], ring[(i + 1) % n]
                    if p == u or q == u:
                        _drop(vf, count, p, f)
                        _drop(vf, count, q, f)
                        faces[f, 0] = -1
                        continue
                    j = (i + 1) % n
                    across = _side(faces, lengths, f, p, q)
                    faces[f, 0], faces[f, 1], faces[f, 2] = u, p, q
                    # The two edges at the hole's rim keep their length.
                    to_p, to_q = (
                        np.hypot(px[i] - px[at], py[i] - py[at]),
                        np.hypot(px[j] - px[at], py[j] - py[at]),
                    )
                    if i == (at + 1) % n:
                        to_p = _logged_side(log_old, log_len, done, at, u, p)
                    if j == (at - 1) % n:
                        to_q = _logged_side(log_old, log_len, done, (at - 1) % n, u, q)
                    shortest = 1e-3 * across  # nothing may shrink to a point
                    lengths[f, 0] = across
                    lengths[f, 1], lengths[f, 2] = max(to_q, shortest), max(to_p, shortest)
                    _add(vf, count, u, f)
                alive[v] = False
                count[v] = 0
                for i in range(n):
                    locked[ring[i]] = True
                done += 1
                left -= 1
        if done == before:
            if any_shape:
                break
            any_shape = True
            continue
        any_shape = done - before < 0.03 * left
        ends[levels] = done
        levels += 1
    return done, levels, left


@njit(cache=True)
def _logged_side(log_old, log_len, row, i, a, b):
    for k in range(3):
        if log_old[row, i, k] != a and log_old[row, i, k] != b:
            return log_len[row, i, k]
    return 0.0


@njit(cache=True)
def _facing(p, q, r):
    """Six times the volume towards the centre: positive when the triangle faces out."""
    # From differences: the plain determinant loses thin triangles in rounding.
    a0, a1, a2 = q[0] - p[0], q[1] - p[1], q[2] - p[2]
    b0, b1, b2 = r[0] - p[0], r[1] - p[1], r[2] - p[2]
    return p[0] * (a1 * b2 - a2 * b1) + p[1] * (a2 * b0 - a0 * b2) + p[2] * (a0 * b1 - a1 * b0)


@njit(cache=True)
def _measure(lengths, f, fullest=0.01):
    """Area of a triangle from its sides, at least ``fullest`` of the longest one squared.

    Thinning leaves slivers, some with sides that cannot close. Taken as they are, each
    counts many times its share in the energy, and a few hold the whole layout in a bad
    shape, with a region blown up fourfold. Hence ``FULL`` until every vertex is back.
    """
    a, b, c = lengths[f, 0], lengths[f, 1], lengths[f, 2]
    s = (a + b + c) / 2
    area = np.sqrt(max(s * (s - a) * (s - b) * (s - c), 0.0))
    return max(area, fullest * max(a, b, c) ** 2)


@njit(cache=True)
def _energy(p, v, faces, vf, count, lengths, pos, slope, scale2, fullest):
    """Energy of the triangles at v were it at p; ``slope`` gets gradient and curvature."""
    total = 0.0
    slope[:] = 0
    for i in range(count[v]):
        f = vf[v, i]
        k = 0
        while faces[f, k] != v:
            k += 1
        q, r = pos[faces[f, (k + 1) % 3]], pos[faces[f, (k + 2) % 3]]
        seen = _facing(p, q, r)
        if seen <= 1e-17:
            return np.inf
        ref = _measure(lengths, f, fullest) * scale2
        a2 = lengths[f, k] ** 2 * scale2
        b2 = lengths[f, (k + 1) % 3] ** 2 * scale2  # v-r, opposite q
        c2 = lengths[f, (k + 2) % 3] ** 2 * scale2  # v-q, opposite r
        cot_v, cot_q, cot_r = (
            (b2 + c2 - a2) / (4 * ref),
            (a2 + c2 - b2) / (4 * ref),
            (a2 + b2 - c2) / (4 * ref),
        )
        e0, e1, e2 = r[0] - q[0], r[1] - q[1], r[2] - q[2]
        s0, s1, s2 = p[0] - q[0], p[1] - q[1], p[2] - q[2]
        t0, t1, t2 = p[0] - r[0], p[1] - r[1], p[2] - r[2]
        stretch = 0.5 * (
            cot_v * (e0 * e0 + e1 * e1 + e2 * e2)
            + cot_r * (s0 * s0 + s1 * s1 + s2 * s2)
            + cot_q * (t0 * t0 + t1 * t1 + t2 * t2)
        )
        # Area as seen from the centre. The flat area stays large when a big triangle tips
        # towards the centre, and would let it turn over without a rise in energy.
        area = seen / 2
        inverse = (ref / area) ** 2
        total += stretch * (1 + inverse)
        g0, g1, g2 = (
            (q[1] * r[2] - q[2] * r[1]) / 2,
            (q[2] * r[0] - q[0] * r[2]) / 2,
            (q[0] * r[1] - q[1] * r[0]) / 2,
        )
        push = -2 * stretch * inverse / area
        slope[0] += (1 + inverse) * (cot_r * s0 + cot_q * t0) + push * g0
        slope[1] += (1 + inverse) * (cot_r * s1 + cot_q * t1) + push * g1
        slope[2] += (1 + inverse) * (cot_r * s2 + cot_q * t2) + push * g2
        slope[3] += (1 + inverse) * max(cot_r + cot_q, 0.05)
        w = 6 * stretch * inverse / (area * area)
        slope[4] += w * g0 * g0
        slope[5] += w * g1 * g1
        slope[6] += w * g2 * g2
        slope[7] += w * g0 * g1
        slope[8] += w * g0 * g2
        slope[9] += w * g1 * g2
    return total


@njit(cache=True)
def _relax(faces, vf, count, lengths, pos, alive, scale2, sweeps, fullest):
    """Move one vertex at a time downhill, never past a point where a triangle would turn."""
    slope, other, new = np.empty(10), np.empty(10), np.empty(3)
    there = np.nonzero(alive)[0]
    for _ in range(sweeps):
        for v in there:
            p = pos[v]
            now = _energy(p, v, faces, vf, count, lengths, pos, slope, scale2, fullest)
            # Two directions along the sphere at p.
            if abs(p[0]) < 0.6:
                a0, a1, a2 = 0.0, p[2], -p[1]
            else:
                a0, a1, a2 = -p[2], 0.0, p[0]
            s = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2)
            a0, a1, a2 = a0 / s, a1 / s, a2 / s
            b0, b1, b2 = p[1] * a2 - p[2] * a1, p[2] * a0 - p[0] * a2, p[0] * a1 - p[1] * a0
            ga = slope[0] * a0 + slope[1] * a1 + slope[2] * a2
            gb = slope[0] * b0 + slope[1] * b1 + slope[2] * b2
            x0 = slope[4] * a0 + slope[7] * a1 + slope[8] * a2
            x1 = slope[7] * a0 + slope[5] * a1 + slope[9] * a2
            x2 = slope[8] * a0 + slope[9] * a1 + slope[6] * a2
            haa = slope[3] + x0 * a0 + x1 * a1 + x2 * a2
            hab = x0 * b0 + x1 * b1 + x2 * b2
            x0 = slope[4] * b0 + slope[7] * b1 + slope[8] * b2
            x1 = slope[7] * b0 + slope[5] * b1 + slope[9] * b2
            x2 = slope[8] * b0 + slope[9] * b1 + slope[6] * b2
            hbb = slope[3] + x0 * b0 + x1 * b1 + x2 * b2
            det = haa * hbb - hab * hab
            if not det > 0:
                continue
            da, db = -(hbb * ga - hab * gb) / det, -(haa * gb - hab * ga) / det
            # Past the best spot for this vertex alone: broad shifts settle in fewer passes.
            step = 1.7
            for _t in range(8):
                new[0] = p[0] + step * (da * a0 + db * b0)
                new[1] = p[1] + step * (da * a1 + db * b1)
                new[2] = p[2] + step * (da * a2 + db * b2)
                new /= np.sqrt(new[0] ** 2 + new[1] ** 2 + new[2] ** 2)
                if _energy(new, v, faces, vf, count, lengths, pos, other, scale2, fullest) < now:
                    pos[v] = new
                    break
                step *= 0.5


@njit(cache=True)
def _inwards(p, q, out):
    """Add the unit direction square to the edge p-q, on the side its triangle lies."""
    x, y, z = p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]
    s = max(np.sqrt(x * x + y * y + z * z), 1e-300)
    out[0] += x / s
    out[1] += y / s
    out[2] += z / s


@njit(cache=True)
def _put_back(faces, lengths, vf, count, alive, pos, log_v, log_f, log_old, log_len, lo, hi):
    """Return vertices hi-1 .. lo, each at the spot in its hole with the most room."""
    ring, fan = np.empty(_RING, np.int64), np.empty(_RING, np.int64)
    c, new, best = np.empty(3), np.empty(3), np.empty(3)
    failed = 0
    for row in range(hi - 1, lo - 1, -1):
        v, u, n = log_v[row]
        for i in range(n):
            f = log_f[row, i]
            if faces[f, 0] >= 0:
                _drop(vf, count, u, f)
            else:
                for k in range(3):
                    if log_old[row, i, k] != v:
                        _add(vf, count, log_old[row, i, k], f)
            for k in range(3):
                faces[f, k] = log_old[row, i, k]
                lengths[f, k] = log_len[row, i, k]
            _add(vf, count, v, f)
        alive[v] = True
        _ring(faces, vf, count, v, ring, fan)
        # u sees the whole hole, so a short enough step from u into it always works if it
        # goes between the hole's two edges at u. The middle of the ring is usually better.
        at = 0
        while ring[at] != u:
            at += 1
        room = 0.0
        for way in range(2):
            c[:] = 0
            if way == 0:
                for i in range(n):
                    c += pos[ring[i]]
            else:
                _inwards(pos[u], pos[ring[(at + 1) % n]], c)
                _inwards(pos[ring[(at - 1) % n]], pos[u], c)
            size = np.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)
            if size < 1e-9:  # a ring all around the sphere has no middle
                continue
            c /= size
            step = 1.0
            for _ in range(60):
                for x in range(3):
                    new[x] = pos[u, x] + step * (c[x] - (1 - way) * pos[u, x])
                new /= np.sqrt(new[0] ** 2 + new[1] ** 2 + new[2] ** 2)
                least = 1e9
                for i in range(n):
                    least = min(least, _facing(new, pos[ring[i]], pos[ring[(i + 1) % n]]))
                if least > room:
                    room = least
                    best[:] = new
                step *= 0.6
        if not room > 0:
            failed += 1
            best[:] = pos[u]
        pos[v] = best
    return failed


@njit(cache=True)
def _area(faces, lengths, fullest):
    total = 0.0
    for f in range(len(faces)):
        if faces[f, 0] >= 0:
            total += _measure(lengths, f, fullest)
    return total


def match_density(
    sphere: np.ndarray,
    area: np.ndarray,
    like: np.ndarray,
    like_area: np.ndarray,
    most: float = 0.1,
    degree: int = 6,
) -> np.ndarray:
    """``sphere`` with its crowded regions flown into empty ones, as crowded as on ``like``.

    A layout now and then blows up a whole region, by chance, and neither moving one vertex
    at a time nor a warp led by folds brings that back. ``area``, ``like_area``: the surface
    each vertex of either sphere stands for. Only the broad pattern counts, spherical
    harmonics up to ``degree``: the flow is the gradient of the potential whose Laplacian is
    the excess density (as in density-equalising maps, Gastner & Newman 2004). It ends once
    the densities differ by ``most`` (SD, of a mean of 1).
    """
    import torch
    from numpy.polynomial import legendre

    from fastfuncstuff.surface.icosphere import icosphere

    grid = icosphere(4)
    nodes = grid.vertices
    n = np.arange(1, degree + 1)
    weight = (2 * n + 1) * np.exp(-n * (n + 1) / (degree * (degree + 1.0)))
    cos = np.clip(nodes @ nodes.T, -1, 1)
    density_of = legendre.legval(cos, np.r_[1, weight])
    slope_of = legendre.legval(cos, legendre.legder(np.r_[0, -weight / (n * (n + 1))]))

    def masses(at, share):
        point = torch.as_tensor(at)
        face = grid.locate(point)
        corners = grid.faces[4][face.numpy()]
        part = grid.barycentric(point, face).numpy()
        mass = np.bincount(corners.ravel(), (share[:, None] * part).ravel(), len(nodes))
        return mass / share.sum(), corners, part

    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    size = float(np.linalg.norm(sphere, axis=1).mean())
    pos = unit(np.asarray(sphere, np.float64))
    wanted = masses(unit(np.asarray(like, np.float64)), np.asarray(like_area, float))[0]
    for _ in range(60):
        mass, corners, part = masses(pos, np.asarray(area, float))
        density = density_of @ mass
        if (density - density_of @ wanted).std() <= most:
            break
        flow = (slope_of * (mass - wanted)) @ nodes
        flow -= (flow * nodes).sum(1, keepdims=True) * nodes
        flow /= np.maximum(density, 0.3)[:, None]
        pace = min(0.25, 0.05 / np.linalg.norm(flow, axis=1).max())
        pos = unit(pos + pace * (flow[corners] * part[..., None]).sum(1))
    return size * pos


@njit(cache=True)
def _spread(faces, lengths, pos):
    """How unevenly triangles grew or shrank: SD of the log2 area ratio, weighted by area."""
    total = first = second = 0.0
    for f in range(len(faces)):
        a, b, c = faces[f]
        if a < 0:
            continue
        p, q = pos[b] - pos[a], pos[c] - pos[a]
        x = p[1] * q[2] - p[2] * q[1]
        y = p[2] * q[0] - p[0] * q[2]
        z = p[0] * q[1] - p[1] * q[0]
        true = _measure(lengths, f, FULL)
        ratio = np.log2(max(np.sqrt(x * x + y * y + z * z), 1e-12) / true)
        total += true
        first += true * ratio
        second += true * ratio * ratio
    return np.sqrt(max(second / total - (first / total) ** 2, 0.0))


def _log(n: int) -> tuple:
    return (
        np.empty((n, 3), np.int64),
        np.empty((n, _RING), np.int64),
        np.empty((n, _RING, 3), np.int64),
        np.empty((n, _RING, 3)),
        np.zeros(400, np.int64),
    )


def _bring_back(f, lengths, vf, count, alive, pos, log, levels: int, sweeps: int) -> None:
    """Return the vertices of ``log``, last ones first, settling after every level."""
    *rows, ends = log
    whole = (lengths[:, 0] > 0).sum() // 2 + 2  # vertices of the mesh before any went
    for level in range(levels, 0, -1):
        lo = ends[level - 2] if level > 1 else 0
        if _put_back(f, lengths, vf, count, alive, pos, *rows, lo, ends[level - 1]):
            raise RuntimeError("no room for a vertex on the sphere")
        # Large shifts are settled while there are few vertices, where passes cost little.
        there = alive.sum()
        passes = sweeps * (10 if there < 3000 else 1)
        fullest = 0.01 if there == whole else FULL
        scale2 = 4 * np.pi / _area(f, lengths, fullest)
        _relax(f, vf, count, lengths, pos, alive, scale2, passes, fullest)


def _lay_out(state, n: int, tries: int, sweeps: int) -> tuple[np.ndarray, int]:
    """The best of several layouts of a mesh of few vertices, and how many levels it took.

    Which vertices are the last four, and where the next ones settle, is chance, and a layout
    keeps its large-scale faults from a few hundred vertices on. How unevenly the areas are
    spread tells them: 0.49-0.54 for sound layouts of one difficult cortex, 0.61-0.70 for poor
    ones. The energy does not: thinning leaves triangles with one side longer than the other
    two together, and theirs falls below zero as they are crushed, so that one of the worst
    came out as the best.
    """
    rng = np.random.default_rng(0)
    best, least, took = None, np.inf, 0
    for k in range(tries):
        f, lengths, vf, count, alive = (x.copy() for x in state)
        luck = np.exp(rng.normal(0, 0.3, len(count))) if k else np.ones(len(count))
        log = _log(n)
        _, levels, left = _thin(f, lengths, vf, count, alive, n, 4, luck, *log)
        if left != 4:
            continue
        pos = np.zeros((len(count), 3))
        a, b, c = f[f[:, 0] >= 0][0]
        d = next(i for i in np.nonzero(alive)[0] if i not in (a, b, c))
        corners = np.array([[1, 1, 1], [-1, 1, -1], [1, -1, -1], [-1, -1, 1]]) / np.sqrt(3)
        pos[[a, b, c, d]] = corners
        if _facing(pos[a], pos[b], pos[c]) < 0:
            pos[[a, b]] = pos[[b, a]]
        _bring_back(f, lengths, vf, count, alive, pos, log, levels, sweeps)
        spread = _spread(f, lengths, pos)
        if best is None or spread < least:
            best, least, took = pos, spread, levels
    if best is None:
        raise RuntimeError("the surface could not be thinned to four vertices")
    return best, took


def to_sphere(
    vertices: np.ndarray, faces: np.ndarray, radius: float = 100.0, sweeps: int = 4, tries: int = 8
) -> SphereMap:
    """Lay a closed surface without handles out on a sphere.

    ``sweeps`` is the number of passes over the vertices per level; on cortex
    50 lower the typical area error by only about 0.01 (log2) more than 4 do.
    ``tries``: layouts made of the mesh thinned to 1000 vertices, of which the one with the
    most even areas is kept.
    """
    v = np.asarray(vertices, np.float64)
    f = np.array(faces, np.int64)
    edge_table(f, len(v))  # raises unless closed
    if euler_number(f, len(v)) != 2:
        raise ValueError("the surface must be one closed piece without handles")
    t = v[f]
    lengths = np.stack(
        [np.linalg.norm(t[:, (k + 1) % 3] - t[:, (k + 2) % 3], axis=1) for k in range(3)], 1
    )
    lengths = np.maximum(lengths, 1e-6)
    vf, count, fits = _tables(f, len(v))
    if not fits:
        raise ValueError("a vertex has too many triangles")
    alive = count > 0
    n = int(alive.sum())
    log = _log(n)
    _, levels, left = _thin(f, lengths, vf, count, alive, n, min(n, 1000), np.ones(len(v)), *log)
    pos, first = _lay_out((f, lengths, vf, count, alive), left, tries, sweeps)
    _bring_back(f, lengths, vf, count, alive, pos, log, levels, sweeps)
    p, q, r = pos[f].transpose(1, 0, 2)
    folded = int((~(np.einsum("ij,ij->i", p, np.cross(q - p, r - p)) > 0)).sum())
    return SphereMap(radius * pos, folded, levels + first)


@njit(cache=True)
def _lack(p, v, faces, vf, count, pos, want):
    """How much the triangles at v fall short of ``want`` volume, were v at p."""
    total = 0.0
    for i in range(count[v]):
        f = vf[v, i]
        k = 0
        while faces[f, k] != v:
            k += 1
        total += max(want - _facing(p, pos[faces[f, (k + 1) % 3]], pos[faces[f, (k + 2) % 3]]), 0)
    return total


@njit(cache=True)
def _untangle(faces, vf, count, pos, want, sweeps):
    """Move corners of too small or folded triangles, only where that shrinks the shortfall."""
    way, new = np.empty((2, 3)), np.empty(3)
    for _ in range(sweeps):
        moved = 0
        for v in range(len(pos)):
            now = _lack(pos[v], v, faces, vf, count, pos, want)
            if now <= 0:
                continue
            way[:] = 0
            for i in range(count[v]):
                f = vf[v, i]
                k = 0
                while faces[f, k] != v:
                    k += 1
                q, r = pos[faces[f, (k + 1) % 3]], pos[faces[f, (k + 2) % 3]]
                for x in range(3):
                    way[0, x] += q[x] / count[v]
                if _facing(pos[v], q, r) < want:  # up its slope: straight away from the far edge
                    way[1, 0] += q[1] * r[2] - q[2] * r[1]
                    way[1, 1] += q[2] * r[0] - q[0] * r[2]
                    way[1, 2] += q[0] * r[1] - q[1] * r[0]
            way[0] -= pos[v]
            reach = np.sqrt((way[0] ** 2).sum()) + np.sqrt(want)
            way[1] -= (way[1] * pos[v]).sum() * pos[v]
            way[1] *= 2 * reach / max(np.sqrt((way[1] ** 2).sum()), 1e-30)
            best, at = now * (1 - 1e-6), pos[v].copy()
            for w in range(2):
                step = 1.0
                for _t in range(10):
                    new[:] = pos[v] + step * way[w]
                    new /= np.sqrt((new**2).sum())
                    lack = _lack(new, v, faces, vf, count, pos, want)
                    if lack < best:
                        best = lack
                        at[:] = new
                    step *= 0.5
            if best < now * (1 - 1e-6):
                pos[v] = at
                moved += 1
        if not moved:
            break


def unfold(sphere: np.ndarray, faces: np.ndarray, sweeps: int = 200) -> tuple[np.ndarray, int]:
    """Turn over folded triangles of a spherical mesh; returns it and how many are left.

    For the few small triangles a warp on a coarser grid folds. A vertex moves only where
    that brings its triangles nearer to a small wanted size, so nothing can get worse, and
    vertices without folded or tiny triangles stay where they are.
    """
    pos = np.array(sphere, np.float64)
    size = float(np.linalg.norm(pos, axis=1).mean())
    pos /= np.linalg.norm(pos, axis=1, keepdims=True)
    f = np.asarray(faces, np.int64)
    vf, count, fits = _tables(f, len(pos))
    if not fits:
        raise ValueError("a vertex has too many triangles")
    want = 0.02 * 8 * np.pi / len(f)  # of the volume a triangle of even size has
    _untangle(f, vf, count, pos, want, sweeps)
    a, b, c = pos[f].transpose(1, 0, 2)
    left = int((~(np.einsum("ij,ij->i", a, np.cross(b - a, c - a)) > 0)).sum())
    return size * pos, left
