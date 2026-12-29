"""Even triangles for a closed mesh, on the same surface.

A mesh made from voxel faces keeps their pattern: vertices with four or eight
neighbours, and after smoothing triangles of very different sizes. Here edges are
driven to one length (Botsch & Kobbelt 2004): long ones are split, short ones merged,
edges flipped where that brings vertices nearer to six neighbours, and vertices slid
along the surface towards the middle of their neighbours and put back on it.

The number of handles cannot change, since a merge is refused where the two ends share
more than two neighbours. Vertices are new; ``Retriangulated.source`` places each one in
a triangle of the input, which carries per-vertex data and labels over.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from fastfuncstuff.surface.crossing import crossing_faces, uncross
from fastfuncstuff.surface.remesh import SphereLookup
from fastfuncstuff.surface.voxelize import MeshDistance

_CAP = 48  # triangles a vertex can hold; merges and splits that need more are refused
_MAX_MERGED = 9  # neighbours a merged vertex may have


@dataclass
class Retriangulated:
    vertices: np.ndarray
    faces: np.ndarray
    source: SphereLookup  #: ``interpolate`` or ``nearest`` input values at the new vertices
    crossings: int  #: triangles crossed by another that could not be freed


@njit(cache=True)
def _drop(vf, count, v, f):
    for i in range(count[v]):
        if vf[v, i] == f:
            count[v] -= 1
            vf[v, i] = vf[v, count[v]]
            return


@njit(cache=True)
def _add(vf, count, v, f):
    vf[v, count[v]] = f
    count[v] += 1


@njit(cache=True)
def _third(faces, f, a, b):
    for k in range(3):
        if faces[f, k] != a and faces[f, k] != b:
            return faces[f, k]
    return -1


@njit(cache=True)
def _sides(faces, vf, count, a, b):
    """The triangle holding a -> b, the one holding b -> a, and their third corners."""
    left = right = -1
    for i in range(count[a]):
        f = vf[a, i]
        for k in range(3):
            if faces[f, k] == a:
                if faces[f, (k + 1) % 3] == b:
                    left = f
                elif faces[f, (k + 2) % 3] == b:
                    right = f
    return left, right, _third(faces, left, a, b), _third(faces, right, a, b)


@njit(cache=True)
def _joined(faces, vf, count, a, b):
    for i in range(count[a]):
        for k in range(3):
            if faces[vf[a, i], k] == b:
                return True
    return False


@njit(cache=True)
def _length2(p, a, b):
    return (p[a, 0] - p[b, 0]) ** 2 + (p[a, 1] - p[b, 1]) ** 2 + (p[a, 2] - p[b, 2]) ** 2


@njit(cache=True)
def _normal(a, b, c):
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    x, y, z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    s = max(np.sqrt(x * x + y * y + z * z), 1e-12)
    return x / s, y / s, z / s


@njit(cache=True)
def _dot(p, q):
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]


@njit(cache=True)
def _split(pos, faces, vf, count, nv, nf, longest):
    limit = longest * longest
    for f in range(nf):
        if faces[f, 0] < 0:
            continue
        # The longest edge of the triangle; its other triangle need not agree.
        best, at = limit, -1
        for k in range(3):
            d = _length2(pos, faces[f, k], faces[f, (k + 1) % 3])
            if d > best:
                best, at = d, k
        if at < 0 or nv >= len(pos) or nf + 2 > len(faces):
            continue
        a, b = faces[f, at], faces[f, (at + 1) % 3]
        left, right, c, d = _sides(faces, vf, count, a, b)
        if count[c] >= _CAP or count[d] >= _CAP:
            continue
        m = nv
        nv += 1
        for x in range(3):
            pos[m, x] = 0.5 * (pos[a, x] + pos[b, x])
        count[m] = 0
        # b's halves are new triangles, a's keep their number.
        for old, one, two, tip in ((left, m, b, c), (right, b, m, d)):
            for k in range(3):
                if faces[old, k] == b:
                    faces[old, k] = m
            faces[nf, 0], faces[nf, 1], faces[nf, 2] = one, two, tip
            _drop(vf, count, b, old)
            _add(vf, count, m, old)
            _add(vf, count, m, nf)
            _add(vf, count, b, nf)
            _add(vf, count, tip, nf)
            nf += 1
    return nv, nf


@njit(cache=True)
def _merge(pos, faces, vf, count, nf, shortest, longest):
    lo, hi = shortest * shortest, longest * longest
    mid = np.empty(3)
    for f in range(nf):
        for k in range(3):
            if faces[f, 0] < 0:
                break
            a, b = faces[f, k], faces[f, (k + 1) % 3]
            if _length2(pos, a, b) >= lo:
                continue
            left, right, c, d = _sides(faces, vf, count, a, b)
            if count[a] + count[b] - 4 > _MAX_MERGED or count[c] <= 3 or count[d] <= 3:
                continue
            for x in range(3):
                mid[x] = 0.5 * (pos[a, x] + pos[b, x])
            fine, shared = True, 0
            for v, other in ((a, b), (b, a)):
                for i in range(count[v]):
                    g = vf[v, i]
                    if g == left or g == right:
                        continue
                    j = 0
                    while faces[g, j] != v:
                        j += 1
                    p, q = faces[g, (j + 1) % 3], faces[g, (j + 2) % 3]
                    # Every neighbour is the first corner of exactly one of v's triangles,
                    # except where that triangle is one of the two that go.
                    if p != c and p != d and _joined(faces, vf, count, other, p):
                        shared += 1
                    far = 0.0
                    for u in (p, q):
                        far = max(
                            far,
                            (mid[0] - pos[u, 0]) ** 2
                            + (mid[1] - pos[u, 1]) ** 2
                            + (mid[2] - pos[u, 2]) ** 2,
                        )
                    turn = _dot(_normal(pos[v], pos[p], pos[q]), _normal(mid, pos[p], pos[q]))
                    if far > hi or turn < 0.7:
                        fine = False
                        break
                if not fine:
                    break
            if not fine or shared:
                continue
            pos[a] = mid
            for g in (left, right):
                for j in range(3):
                    _drop(vf, count, faces[g, j], g)
                faces[g, 0] = faces[g, 1] = faces[g, 2] = -1
            for i in range(count[b]):
                g = vf[b, i]
                for j in range(3):
                    if faces[g, j] == b:
                        faces[g, j] = a
                _add(vf, count, a, g)
            count[b] = 0


@njit(cache=True)
def _flip(pos, faces, vf, count, nf):
    for f in range(nf):
        for k in range(3):
            if faces[f, 0] < 0:
                break
            a, b = faces[f, k], faces[f, (k + 1) % 3]
            left, right, c, d = _sides(faces, vf, count, a, b)
            if count[a] <= 3 or count[b] <= 3 or count[c] >= _CAP or count[d] >= _CAP:
                continue
            now = abs(count[a] - 6) + abs(count[b] - 6) + abs(count[c] - 6) + abs(count[d] - 6)
            then = abs(count[a] - 7) + abs(count[b] - 7) + abs(count[c] - 5) + abs(count[d] - 5)
            if then >= now or _joined(faces, vf, count, c, d):
                continue
            n1, n2 = _normal(pos[a], pos[b], pos[c]), _normal(pos[b], pos[a], pos[d])
            m1, m2 = _normal(pos[a], pos[d], pos[c]), _normal(pos[d], pos[b], pos[c])
            # Only where the two are nearly flat, so that the surface stays where it is.
            if min(_dot(n1, n2), _dot(m1, m2), _dot(n1, m1), _dot(n2, m2)) < 0.85:
                continue
            faces[left, 0], faces[left, 1], faces[left, 2] = a, d, c
            faces[right, 0], faces[right, 1], faces[right, 2] = d, b, c
            _drop(vf, count, b, left)
            _drop(vf, count, a, right)
            _add(vf, count, d, left)
            _add(vf, count, c, right)


@njit(cache=True)
def _slide(pos, faces, vf, count, nv, sweeps):
    """Halfway to the neighbours' mean, within the tangent plane."""
    new = pos[:nv].copy()
    for _ in range(sweeps):
        for v in range(nv):
            if count[v] == 0:
                continue
            m0 = m1 = m2 = n0 = n1 = n2 = 0.0
            for i in range(count[v]):
                f = vf[v, i]
                k = 0
                while faces[f, k] != v:
                    k += 1
                p, q = pos[faces[f, (k + 1) % 3]], pos[faces[f, (k + 2) % 3]]
                m0 += p[0]
                m1 += p[1]
                m2 += p[2]
                x = _normal(pos[v], p, q)
                n0 += x[0]
                n1 += x[1]
                n2 += x[2]
            c = count[v]
            d0, d1, d2 = m0 / c - pos[v, 0], m1 / c - pos[v, 1], m2 / c - pos[v, 2]
            out = (d0 * n0 + d1 * n1 + d2 * n2) / max(n0 * n0 + n1 * n1 + n2 * n2, 1e-12)
            new[v, 0] = pos[v, 0] + 0.5 * (d0 - out * n0)
            new[v, 1] = pos[v, 1] + 0.5 * (d1 - out * n1)
            new[v, 2] = pos[v, 2] + 0.5 * (d2 - out * n2)
        pos[:nv] = new


@njit(cache=True)
def _tables(faces, n_cap):
    vf = np.empty((n_cap, _CAP), np.int32)
    count = np.zeros(n_cap, np.int32)
    for f in range(len(faces)):
        for k in range(3):
            v = faces[f, k]
            if count[v] >= _CAP:
                return vf, count, False
            _add(vf, count, v, f)
    return vf, count, True


@njit(cache=True)
def _pocket(faces, vf, count, start, ring, seen, stamp, found):
    """Triangles reached from ``start`` without crossing the ring, into ``found``; 0: too many."""
    found[0], n, at = start, 1, 0
    seen[start] = stamp
    while at < n:
        f = found[at]
        at += 1
        for k in range(3):
            a, b = faces[f, k], faces[f, (k + 1) % 3]
            on_a = a == ring[0] or a == ring[1] or a == ring[2]
            if on_a and (b == ring[0] or b == ring[1] or b == ring[2]):
                continue
            for i in range(count[a]):
                g = vf[a, i]
                if seen[g] == stamp:
                    continue
                if faces[g, 0] == b or faces[g, 1] == b or faces[g, 2] == b:
                    if n == len(found):
                        return 0
                    seen[g] = stamp
                    found[n] = g
                    n += 1
    return n


@njit(cache=True)
def _cut_pockets(pos, faces, vf, count, shortest, largest):
    seen = np.zeros(len(faces), np.int64)
    one, two = np.empty(largest, np.int64), np.empty(largest, np.int64)
    ring = np.empty(3, np.int64)
    stamp = 0
    for f in range(len(faces)):
        for k in range(3):
            if faces[f, 0] < 0:
                break
            a, b = faces[f, k], faces[f, (k + 1) % 3]
            if a > b or _length2(pos, a, b) >= shortest * shortest:
                continue
            left, right, c, d = _sides(faces, vf, count, a, b)
            ring[0], ring[1] = a, b
            cut = False
            for i in range(count[a]):
                for j in range(3):
                    x = faces[vf[a, i], j]
                    if x in (a, b, c, d) or not _joined(faces, vf, count, b, x):
                        continue
                    ring[2] = x
                    n1 = _pocket(faces, vf, count, left, ring, seen, stamp + 1, one)
                    n2 = _pocket(faces, vf, count, right, ring, seen, stamp + 2, two)
                    stamp += 2
                    if n1 == 0 and n2 == 0:
                        continue
                    on_left = n2 == 0 or 0 < n1 <= n2
                    gone, n, old = (one, n1, left) if on_left else (two, n2, right)
                    for g in gone[:n]:
                        for y in range(3):
                            _drop(vf, count, faces[g, y], g)
                        faces[g, 0] = faces[g, 1] = faces[g, 2] = -1
                    # The new triangle runs along a-b as the one it replaces.
                    faces[old, 0], faces[old, 1] = (a, b) if on_left else (b, a)
                    faces[old, 2] = x
                    for y in range(3):
                        _add(vf, count, faces[old, y], old)
                    cut = True
                    break
                if cut:
                    break
            if cut:
                break


def _cut_bubbles(pos, faces, shortest: float, largest: int = 60) -> np.ndarray:
    """``faces`` without the tiny pockets that hang on a ring of three edges.

    Two corners of such a ring cannot be merged, as that would pinch the surface, so its
    short edges stayed for good and drew together until triangles had no area. The side with
    at most ``largest`` triangles goes and one triangle closes the ring.
    """
    vf, count, fits = _tables(faces, len(pos))
    if not fits:
        raise ValueError(f"a vertex has more than {_CAP} triangles")
    faces = np.array(faces)
    _cut_pockets(pos, faces, vf, count, shortest, largest)
    return faces[faces[:, 0] >= 0]


def even_triangles(
    vertices: np.ndarray, faces: np.ndarray, edge_mm: float | None = None, rounds: int = 5
) -> Retriangulated:
    """The surface of a closed mesh with triangles of nearly one size.

    ``edge_mm`` is the wanted edge length; by default the one that keeps the number of
    triangles. A smaller one gives a denser mesh of the same surface.
    """
    start = np.asarray(vertices, np.float64)
    old_faces = np.asarray(faces, np.int64)
    t = start[old_faces]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    if edge_mm is None:
        edge_mm = float(np.sqrt(4 / np.sqrt(3) * area / len(old_faces)))
    shortest, longest = 0.8 * edge_mm, 4 / 3 * edge_mm
    surface = MeshDistance(start, old_faces)

    pos, f = start, old_faces
    for done in range(1, rounds + 4):
        f = _cut_bubbles(pos, f, 0.5 * shortest)
        # Splitting halves edges, so a coarse mesh needs several goes to get there.
        while True:
            # Room for twice the triangles that edges of the shortest kept length would make.
            n_f = max(2 * len(f), int(8 * area / (np.sqrt(3) * shortest**2)))
            n_v = len(pos) + n_f // 2
            p = np.empty((n_v, 3))
            p[: len(pos)] = pos
            g = np.full((n_f, 3), -1, np.int64)
            g[: len(f)] = f
            vf, count, fits = _tables(f, n_v)
            if not fits:
                raise ValueError(f"a vertex has more than {_CAP} triangles")
            nv, nf = _split(p, g, vf, count, len(pos), len(f), longest)
            if nv < 1.5 * len(pos):
                break
            pos, f = p[:nv], g[:nf]
        _merge(p, g, vf, count, nf, shortest, longest)
        _flip(p, g, vf, count, nf)
        _slide(p, g, vf, count, nv, 3)
        used = np.nonzero(count[:nv])[0]
        index = np.full(nv, -1)
        index[used] = np.arange(len(used))
        f = index[g[:nf][g[:nf, 0] >= 0]]
        at = surface(p[used])
        pos = (start[old_faces[at.face]] * np.asarray(at.bary, np.float64)[..., None]).sum(1)
        if done < rounds:
            continue
        crossed = crossing_faces(pos, f)
        if not crossed.any():
            break
        loose = np.asarray(uncross(pos, f, np.ones(len(pos), bool)), np.float64)
        crossed = crossing_faces(loose, f)
        # A knot that does not come loose needs other triangles: up to three more rounds.
        if not crossed.any() or done == rounds + 3:
            pos, at = loose, surface(loose)
            break

    source = SphereLookup(old_faces, np.asarray(at.face), np.asarray(at.bary, np.float64))
    return Retriangulated(pos, f, source, int(crossed.sum()))
