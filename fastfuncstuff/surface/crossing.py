"""Self-intersection of a triangle mesh: which triangles cross, and moves that keep it at none.

Dale, Fischl & Sereno 1999 (section 2.7) keep a deforming surface from crossing itself with
a coarse spatial table of faces, a triangle-triangle test for the faces sharing a cell, and
a movement cropped to where the crossing no longer happens. The same three pieces are here,
arranged to run in parallel: every vertex proposes its move at once, the whole mesh is
tested, and the vertices of any crossing triangles have their move shortened, until none
cross. The starting mesh has no crossings, so shortening every move to nothing is always a
way out and the loop ends.

Two triangles that do not share a plane cross exactly when an edge of one passes through
the other, so the pair test is six segment-triangle tests. Triangles with a shared corner
can only cross further along the line that leaves it, which ends on the edge opposite the
corner in one of the two: two tests. Triangles with a shared edge are left to
:func:`folded_faces`: they can only overlap by folding flat.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

__all__ = [
    "CrossingGuard",
    "crossing_faces",
    "crossing_pairs",
    "folded_faces",
    "gap_ahead",
    "move_without_crossing",
    "uncross",
]

#: Cell of the face table, mm. About one triangle across: larger cells list more faces that
#: are nowhere near each other, smaller ones list each face more often.
CELL_MM = 1.5


@njit(cache=True, inline="always")
def _segment_hits(t, i, a, b, u, j, n, dp, dq):
    """Whether the edge a-b of face i passes through face j (coplanar counts as a miss).

    ``t`` holds each face as nine numbers, ``u`` and ``n`` face j's edges and normal, and
    ``dp``/``dq`` the heights of a and b over face j's plane.
    """
    if (dp > 0) == (dq > 0):
        return False
    r = dp / (dp - dq)
    x = t[i, a] + r * (t[i, b] - t[i, a]) - t[j, 0]
    y = t[i, a + 1] + r * (t[i, b + 1] - t[i, a + 1]) - t[j, 1]
    z = t[i, a + 2] + r * (t[i, b + 2] - t[i, a + 2]) - t[j, 2]
    # Barycentric coordinates of the hit, scaled by |n|^2.
    p = (u[1] * z - u[2] * y) * n[0] + (u[2] * x - u[0] * z) * n[1] + (u[0] * y - u[1] * x) * n[2]
    q = (y * u[5] - z * u[4]) * n[0] + (z * u[3] - x * u[5]) * n[1] + (x * u[4] - y * u[3]) * n[2]
    return p >= 0 and q >= 0 and p + q <= n[0] * n[0] + n[1] * n[1] + n[2] * n[2]


@njit(cache=True, inline="always")
def _plane(t, j):
    """Edges from the first corner of face j, its normal."""
    u = (
        t[j, 3] - t[j, 0], t[j, 4] - t[j, 1], t[j, 5] - t[j, 2],
        t[j, 6] - t[j, 0], t[j, 7] - t[j, 1], t[j, 8] - t[j, 2],
    )  # fmt: skip
    n = (u[1] * u[5] - u[2] * u[4], u[2] * u[3] - u[0] * u[5], u[0] * u[4] - u[1] * u[3])
    return u, n


@njit(cache=True, inline="always")
def _height(t, i, a, j, n):
    return (
        n[0] * (t[i, a] - t[j, 0]) + n[1] * (t[i, a + 1] - t[j, 1]) + n[2] * (t[i, a + 2] - t[j, 2])
    )


@njit(cache=True)
def _faces_cross(t, f, i, j):
    shared = 0
    si = sj = -1
    for a in range(3):
        for b in range(3):
            if f[i, a] == f[j, b]:
                shared += 1
                si, sj = a, b
    if shared >= 2:
        return False
    uj, nj = _plane(t, j)
    a0, a1, a2 = _height(t, i, 0, j, nj), _height(t, i, 3, j, nj), _height(t, i, 6, j, nj)
    # A shared corner lies in both planes; rounding must not put it on a side.
    if shared == 1:
        a0, a1, a2 = (0.0 if si == 0 else a0), (0.0 if si == 1 else a1), (0.0 if si == 2 else a2)
    if (a0 >= 0 and a1 >= 0 and a2 >= 0) or (a0 <= 0 and a1 <= 0 and a2 <= 0):
        return False
    ui, ni = _plane(t, i)
    b0, b1, b2 = _height(t, j, 0, i, ni), _height(t, j, 3, i, ni), _height(t, j, 6, i, ni)
    if shared == 1:
        b0, b1, b2 = (0.0 if sj == 0 else b0), (0.0 if sj == 1 else b1), (0.0 if sj == 2 else b2)
    if (b0 >= 0 and b1 >= 0 and b2 >= 0) or (b0 <= 0 and b1 <= 0 and b2 <= 0):
        return False
    ha, hb = (a0, a1, a2), (b0, b1, b2)
    if shared == 1:
        p, q = (si + 1) % 3, (si + 2) % 3
        r, s = (sj + 1) % 3, (sj + 2) % 3
        return _segment_hits(t, i, 3 * p, 3 * q, uj, j, nj, ha[p], ha[q]) or _segment_hits(
            t, j, 3 * r, 3 * s, ui, i, ni, hb[r], hb[s]
        )
    for a in range(3):
        b = (a + 1) % 3
        if _segment_hits(t, i, 3 * a, 3 * b, uj, j, nj, ha[a], ha[b]):
            return True
        if _segment_hits(t, j, 3 * a, 3 * b, ui, i, ni, hb[a], hb[b]):
            return True
    return False


@njit(cache=True)
def _face_table(v, f, cell, w=None):
    """Faces listed per cell: (lo, hi) of every face's box, grid shape, start, items.

    With ``w``, a box covers its face at both positions, and so on any straight way between.
    """
    nf = len(f)
    lo = np.empty((nf, 3))
    hi = np.empty((nf, 3))
    for i in range(nf):
        for c in range(3):
            a, b, d = v[f[i, 0], c], v[f[i, 1], c], v[f[i, 2], c]
            lo[i, c] = min(a, b, d)
            hi[i, c] = max(a, b, d)
            if w is not None:
                a, b, d = w[f[i, 0], c], w[f[i, 1], c], w[f[i, 2], c]
                lo[i, c] = min(lo[i, c], a, b, d)
                hi[i, c] = max(hi[i, c], a, b, d)
    origin = np.array([lo[:, 0].min(), lo[:, 1].min(), lo[:, 2].min()])
    dims = np.empty(3, np.int64)
    for c in range(3):
        dims[c] = int((hi[:, c].max() - origin[c]) / cell) + 1
    clo = np.empty((nf, 3), np.int32)
    chi = np.empty((nf, 3), np.int32)
    start = np.zeros(dims[0] * dims[1] * dims[2] + 1, np.int64)
    for i in range(nf):
        for c in range(3):
            clo[i, c] = int((lo[i, c] - origin[c]) / cell)
            chi[i, c] = int((hi[i, c] - origin[c]) / cell)
        for x in range(clo[i, 0], chi[i, 0] + 1):
            for y in range(clo[i, 1], chi[i, 1] + 1):
                for z in range(clo[i, 2], chi[i, 2] + 1):
                    start[(x * dims[1] + y) * dims[2] + z + 1] += 1
    start = np.cumsum(start)
    fill = start[:-1].copy()
    items = np.empty(start[-1], np.int32)
    for i in range(nf):
        for x in range(clo[i, 0], chi[i, 0] + 1):
            for y in range(clo[i, 1], chi[i, 1] + 1):
                for z in range(clo[i, 2], chi[i, 2] + 1):
                    k = (x * dims[1] + y) * dims[2] + z
                    items[fill[k]] = i
                    fill[k] += 1
    return lo, hi, clo, chi, dims, start, items


@njit(cache=True, parallel=True)
def _corners(v, f):
    """Each face's corners as nine numbers in a row."""
    t = np.empty((len(f), 9))
    for i in prange(len(f)):  # ty: ignore[not-iterable]  # numba prange
        for a in range(3):
            for c in range(3):
                t[i, 3 * a + c] = v[f[i, a], c]
    return t


@njit(cache=True, parallel=True)
def _boxes(t, faces, lo, hi):
    """Bring the boxes of ``faces`` up to date with their corners."""
    for m in prange(len(faces)):  # ty: ignore[not-iterable]  # numba prange
        i = faces[m]
        for c in range(3):
            lo[i, c] = min(t[i, c], t[i, 3 + c], t[i, 6 + c])
            hi[i, c] = max(t[i, c], t[i, 3 + c], t[i, 6 + c])


@njit(cache=True, parallel=True)
def _mark_crossing(t, f, lo, hi, clo, chi, dims, start, items, todo, fresh, hit):
    """Set ``hit`` on the corners of every crossing pair with a face in ``todo``.

    ``clo``/``chi`` and the table are those of the whole move; ``lo``/``hi`` are the boxes
    as the faces stand now.
    """
    for m in prange(len(todo)):  # ty: ignore[not-iterable]  # numba prange
        i = todo[m]
        for x in range(clo[i, 0], chi[i, 0] + 1):
            for y in range(clo[i, 1], chi[i, 1] + 1):
                for z in range(clo[i, 2], chi[i, 2] + 1):
                    k = (x * dims[1] + y) * dims[2] + z
                    for n in range(start[k], start[k + 1]):
                        j = items[n]
                        if fresh[j] and j <= i:  # itself, or tested from j's side
                            continue
                        if (
                            lo[i, 0] > hi[j, 0]
                            or lo[j, 0] > hi[i, 0]
                            or lo[i, 1] > hi[j, 1]
                            or lo[j, 1] > hi[i, 1]
                            or lo[i, 2] > hi[j, 2]
                            or lo[j, 2] > hi[i, 2]
                        ):
                            continue
                        # A pair sharing several cells is taken in the first one only.
                        if (
                            x != max(clo[i, 0], clo[j, 0])
                            or y != max(clo[i, 1], clo[j, 1])
                            or z != max(clo[i, 2], clo[j, 2])
                        ):
                            continue
                        if _faces_cross(t, f, i, j):
                            for a in range(3):  # several threads may write the same 1
                                hit[f[i, a]] = 1
                                hit[f[j, a]] = 1


@njit(cache=True)
def _shorten_hit(v, w, out, hit, count, halvings, faces_at, face_list, f, t, fresh):
    """Shorten the steps of the hit vertices in place; the faces that moved."""
    fresh[:] = False
    todo = []
    for i in np.flatnonzero(hit):
        if count[i] > halvings:
            continue
        if v[i, 0] == w[i, 0] and v[i, 1] == w[i, 1] and v[i, 2] == w[i, 2]:
            continue
        count[i] += 1
        scale = 0.0 if count[i] > halvings else 0.5 ** count[i]
        for c in range(3):
            out[i, c] = np.float32(v[i, c] + scale * (w[i, c] - v[i, c]))
        for n in range(faces_at[i], faces_at[i + 1]):
            k = face_list[n]
            if not fresh[k]:
                fresh[k] = True
                todo.append(k)
    changed = np.empty(len(todo), np.int64)
    for m in range(len(todo)):
        i = changed[m] = todo[m]
        for a in range(3):
            for c in range(3):
                t[i, 3 * a + c] = out[f[i, a], c]
    return changed


@njit(cache=True, parallel=True)
def _first_partner(v, f, cell, test):
    """For each face to test, one face it crosses, or -1."""
    lo, hi, clo, chi, dims, start, items = _face_table(v, f, cell)
    t = _corners(v, f)
    out = np.full(len(f), -1, np.int32)
    for i in prange(len(f)):  # ty: ignore[not-iterable]  # numba prange
        if not test[i]:
            continue
        for x in range(clo[i, 0], chi[i, 0] + 1):
            for y in range(clo[i, 1], chi[i, 1] + 1):
                for z in range(clo[i, 2], chi[i, 2] + 1):
                    k = (x * dims[1] + y) * dims[2] + z
                    for n in range(start[k], start[k + 1]):
                        j = items[n]
                        if j == i or out[i] >= 0:
                            continue
                        if (
                            lo[i, 0] > hi[j, 0]
                            or lo[j, 0] > hi[i, 0]
                            or lo[i, 1] > hi[j, 1]
                            or lo[j, 1] > hi[i, 1]
                            or lo[i, 2] > hi[j, 2]
                            or lo[j, 2] > hi[i, 2]
                        ):
                            continue
                        if _faces_cross(t, f, i, j):
                            out[i] = j
    return out


@njit(cache=True, parallel=True)
def _gap(v, f, normals, reach, cell):
    lo, hi, clo, chi, dims, start, items = _face_table(v, f, cell)
    ox, oy, oz = lo[:, 0].min(), lo[:, 1].min(), lo[:, 2].min()
    out = np.full(len(v), reach, np.float32)
    steps = int(np.ceil(2 * reach / cell)) + 1
    for i in prange(len(v)):  # ty: ignore[not-iterable]  # numba prange
        px, py, pz = v[i, 0], v[i, 1], v[i, 2]
        nx, ny, nz = normals[i, 0], normals[i, 1], normals[i, 2]
        best = reach
        last = -1
        for s in range(steps):
            d = s * cell / 2
            if d > best + cell:
                break
            x = int(np.floor((px + d * nx - ox) / cell))
            y = int(np.floor((py + d * ny - oy) / cell))
            z = int(np.floor((pz + d * nz - oz) / cell))
            if x < 0 or y < 0 or z < 0 or x >= dims[0] or y >= dims[1] or z >= dims[2]:
                continue
            k = (x * dims[1] + y) * dims[2] + z
            if k == last:
                continue
            last = k
            for m in range(start[k], start[k + 1]):
                j = items[m]
                a, b, c = f[j, 0], f[j, 1], f[j, 2]
                if a == i or b == i or c == i:
                    continue
                ux, uy, uz = v[b, 0] - v[a, 0], v[b, 1] - v[a, 1], v[b, 2] - v[a, 2]
                wx, wy, wz = v[c, 0] - v[a, 0], v[c, 1] - v[a, 1], v[c, 2] - v[a, 2]
                gx, gy, gz = uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx
                den = gx * nx + gy * ny + gz * nz
                if den >= 0:  # leaving, not arriving at, the far bank
                    continue
                qx, qy, qz = px - v[a, 0], py - v[a, 1], pz - v[a, 2]
                t = -(gx * qx + gy * qy + gz * qz) / den
                if t <= 0 or t >= best:
                    continue
                qx, qy, qz = qx + t * nx, qy + t * ny, qz + t * nz
                p = (uy * qz - uz * qy) * gx + (uz * qx - ux * qz) * gy + (ux * qy - uy * qx) * gz
                q = (qy * wz - qz * wy) * gx + (qz * wx - qx * wz) * gy + (qx * wy - qy * wx) * gz
                if p >= 0 and q >= 0 and p + q <= gx * gx + gy * gy + gz * gz:
                    best = t
        out[i] = best
    return out


def _partners(vertices: np.ndarray, faces: np.ndarray, test: np.ndarray | None) -> np.ndarray:
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int32)
    if not np.isfinite(v).all():
        raise ValueError("the mesh has a vertex that is not a finite number")
    t = np.ones(len(f), bool) if test is None else np.asarray(test, bool)
    return _first_partner(v, f, CELL_MM, t)


def crossing_faces(
    vertices: np.ndarray, faces: np.ndarray, test: np.ndarray | None = None
) -> np.ndarray:
    """(F,) bool: faces that another face passes through, among those in ``test`` (all)."""
    return _partners(vertices, faces, test) >= 0


def crossing_pairs(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(N, 2): every crossing face with one of the faces it crosses, each pair once."""
    p = _partners(vertices, faces, None)
    i = np.flatnonzero(p >= 0)
    pairs = np.sort(np.stack([i, p[i]], axis=1), axis=1)
    return np.unique(pairs, axis=0)


def gap_ahead(
    vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, reach: float
) -> np.ndarray:
    """(V,) mm along each normal to the first face that looks back, or ``reach`` if none.

    For a cortical surface that is the far bank of the sulcus. The walk visits a cell every
    half cell, so a face touching only the corner of a cell can be missed: good enough to
    share out the space between two banks, not a proof that a move is free.
    """
    return _gap(
        np.asarray(vertices, np.float64),
        np.asarray(faces, np.int32),
        np.asarray(normals, np.float64),
        float(reach),
        CELL_MM,
    )


def folded_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(F,) bool: faces turned against the mean direction of the faces around them.

    "Around" is every face touching one of the three corners, the face itself left out, so
    one flipped triangle does not hide in an average it dominates.
    """
    from fastfuncstuff.surface.mesh import face_normals

    n = face_normals(np.asarray(vertices, np.float64), faces)
    unit = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    nv = len(vertices)
    flat = np.asarray(faces).ravel()
    around = np.stack(
        [np.bincount(flat, np.repeat(unit[:, c], 3), minlength=nv) for c in range(3)], axis=1
    )
    others = around[faces].sum(axis=1) - 3 * unit
    return (others * unit).sum(axis=1) < 0


class CrossingGuard:
    """Moves a mesh step by step without ever letting two faces cross.

    ``free`` marks the vertices that may move; faces that all hold still are not tested
    against each other.
    """

    def __init__(self, faces: np.ndarray, free: np.ndarray):
        self.faces = np.asarray(faces, np.int32)
        self.free = np.asarray(free, bool)
        self._free_faces = self.free[self.faces].any(axis=1)
        flat = self.faces.ravel()
        self._face_list = np.argsort(flat, kind="stable") // 3
        self._faces_at = np.r_[0, np.cumsum(np.bincount(flat, minlength=len(self.free)))]

    def move(
        self, vertices: np.ndarray, step: np.ndarray, halvings: int = 3
    ) -> tuple[np.ndarray, int]:
        """``vertices + step``, with steps shortened wherever they would make faces cross.

        Returns the new positions and how many vertices had their step shortened. A vertex
        whose faces cross has its step halved up to ``halvings`` times, then dropped. Faces
        that already cross in ``vertices`` cannot be fixed here.
        """
        v = np.array(vertices, np.float64, order="C")
        # Surface files hold float32, and rounding a finished surface to it can make faces
        # that only just missed each other cross. So every position is a float32 one.
        w = (v + np.where(self.free[:, None], step, 0.0)).astype(np.float32).astype(np.float64)
        if not np.isfinite(w).all():
            raise ValueError("a move is not a finite number")
        f, out = self.faces, w.copy()
        # Every shortened position lies inside the boxes of the whole move, so one table
        # serves all the retests.
        lo, hi, clo, chi, dims, start, items = _face_table(v, f, CELL_MM, w)
        count = np.zeros(len(v), np.int32)
        corners = _corners(out, f)
        _boxes(corners, np.arange(len(f)), lo, hi)
        fresh = self._free_faces.copy()  # faces moved since they were last tested
        todo = np.flatnonzero(fresh)
        # The loop is plain Python: numba 0.65 crashed with it inside one parallel function
        # that rebound `todo`.
        while len(todo):
            hit = np.zeros(len(v), np.uint8)
            _mark_crossing(corners, f, lo, hi, clo, chi, dims, start, items, todo, fresh, hit)
            todo = _shorten_hit(
                v, w, out, hit, count, halvings, self._faces_at, self._face_list, f, corners, fresh
            )
            _boxes(corners, todo, lo, hi)
        return out, int((count > 0).sum())


def move_without_crossing(
    vertices: np.ndarray, faces: np.ndarray, step: np.ndarray, halvings: int = 3
) -> tuple[np.ndarray, int]:
    """One :meth:`CrossingGuard.move` of a whole mesh."""
    return CrossingGuard(faces, np.asarray(step).any(axis=1)).move(vertices, step, halvings)


def uncross(
    vertices: np.ndarray, faces: np.ndarray, free: np.ndarray | None = None, rings: int = 4
) -> np.ndarray:
    """Undo crossings already in a mesh, one knot of crossing faces at a time.

    The knot, with up to ``rings`` rings around it, is replaced by the smoothest sheet
    through its rim (every vertex at the mean of its neighbours), and the smallest disc that
    leaves fewer crossing faces is kept. Two strands that truly pass through each other stay
    as they are: that is a fault of the mesh's making, not of its placing. Only ``free``
    vertices move, and a mesh without crossings comes back unchanged.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve

    from fastfuncstuff.surface.mesh import MeshTopology

    v = np.array(vertices, np.float64)
    f = np.asarray(faces, np.int32)
    free = np.ones(len(v), bool) if free is None else np.asarray(free, bool)
    pairs = crossing_pairs(v, f)
    if len(pairs) == 0:
        return v
    adj = MeshTopology.from_faces(f, len(v)).adjacency().astype(np.float64).tocsr()
    adj.data[:] = 1
    laplacian = (sp.diags(np.asarray(adj.sum(1)).ravel()) - adj).tocsr()
    # Faces crossing each other, or sharing a corner while crossing, make one knot.
    corners = f[pairs].reshape(len(pairs), 6)
    links = sp.csr_matrix(
        (np.ones(5 * len(pairs)), (np.repeat(corners[:, 0], 5), corners[:, 1:].ravel())),
        shape=(len(v), len(v)),
    )
    _, knot = connected_components(links, directed=False)
    for k in np.unique(knot[corners[:, 0]]):
        near = np.zeros(len(v), bool)
        near[corners[knot[corners] == k]] = True
        before = int(crossing_faces(v, f).sum())
        for _ in range(rings + 1):
            inside = np.flatnonzero(near & free)
            if len(inside) == 0:
                break
            rows = laplacian[inside]
            rim = np.ones(len(v), bool)
            rim[inside] = False
            x = v.copy()
            x[inside] = spsolve(rows[:, inside].tocsc(), -(rows[:, rim] @ v[rim]))
            if np.isfinite(x).all() and crossing_faces(x, f).sum() < before:
                v = x
                break
            near |= (adj @ near.astype(np.float64)) > 0
    return v
