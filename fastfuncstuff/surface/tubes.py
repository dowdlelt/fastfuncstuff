"""Take attached arteries and optic nerves off a sphere-like cortical mesh.

They are as bright as white matter in many T1 scans, so a white matter mesh runs out
along them. On the mesh each is a tube with a narrow neck: a short loop with a lot of
surface behind it. So every short loop near them is weighed by what it would take off,
and the best is cut and sealed (:func:`handles.cut_and_seal`).

Shape alone cannot tell a tube from the tip of a thin gyrus. A segmentation can: a loop
gains by the surface behind it that lies outside the brain, and loses by brain.

It may miss a vessel deep in a fold, and call the thread that follows it gray matter. With
``white`` given, very long pieces on a very short loop go as well, unless they are white.

What lies behind a loop is known without walking over it. On a sphere-like mesh, send
each triangle's area along a tree of triangles to one drain; the area behind any loop is
the flow across it, a sum over the loop's edges alone.

Optional, and after :func:`handles.remove_handles`: it takes vertices away, so other
files of the same run no longer fit unless they are carried over by ``TubeResult.kept``.
"""

from __future__ import annotations

import heapq
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from fastfuncstuff.surface.handles import (
    HandleOptions,
    _dijkstra,
    _mesh,
    _relax_near,
    _spaced,
    _uncross,
    _vertex_normals,
    cut_and_seal,
    euler_number,
)

# aseg labels a white matter surface should not contain: nothing, CSF, vessels, chiasm.
NOT_BRAIN = (0, 24, 30, 62, 85)


@dataclass
class TubeOptions:
    """Lengths in mm. Reasons and measurements: SOURCES.md."""

    max_loop_mm: float = 25.0  #: longest loop considered for a cut
    root_spacing_mm: float = 1.5  #: spacing of the vertices whose loops are weighed
    inside_mm: float = 0.5  #: the label is read this far inside the surface
    brain_weight: float = 2.0  #: cost of taking off brain, against the gain of the rest
    neck: float = 2.0  #: surface behind a loop, in disks of the loop's length, to be a tube
    min_gain_mm2: float = 10.0  #: smaller stubs stay
    max_rounds: int = 10
    thread_loop_mm: float = 8.0  #: longest loop round a thread that the labels call gray
    thread_neck: float = 64.0  #: ``neck`` for such a thread


@dataclass
class Tube:
    """One piece taken off."""

    centre: np.ndarray  #: of the piece
    neck: np.ndarray  #: centre of the loop
    loop_mm: float
    area_mm2: float
    brain_mm2: float  #: part of the area the segmentation calls brain


@dataclass
class TubeResult:
    vertices: np.ndarray
    faces: np.ndarray
    tubes: list[Tube]
    kept: np.ndarray  #: per vertex: its index in the input, or -1 where it is new
    repaired: np.ndarray  #: per vertex: moved, or new
    crossings: int  #: triangles still crossed by another near a cut


@njit(cache=True, nogil=True)
def _flows(faces, face_edges, edge_faces, edges, area, drain):
    """Per edge, low to high index: area flowing across it from left to right.

    ``area`` is (F, 2); summed along a loop this is the area on its left, or minus that
    on its right, whichever side has no ``drain``.
    """
    nf = len(faces)
    order = np.empty(nf, np.int64)
    via = np.full(nf, -1)
    seen = np.zeros(nf, np.bool_)
    order[0] = drain
    seen[drain] = True
    n = 1
    for i in range(nf):
        f = order[i]
        for k in range(3):
            e = face_edges[f, k]
            g = edge_faces[e, 0] + edge_faces[e, 1] - f
            if not seen[g]:
                seen[g] = True
                via[g] = e
                order[n] = g
                n += 1
    total = area.copy()
    flow = np.zeros((len(edges), 2))
    for i in range(nf - 1, 0, -1):
        f = order[i]
        e = via[f]
        parent = edge_faces[e, 0] + edge_faces[e, 1] - f
        total[parent] += total[f]
        # A triangle is on the left of its own edges.
        for k in range(3):
            if faces[f, k] == edges[e, 0] and faces[f, (k + 1) % 3] == edges[e, 1]:
                flow[e] = total[f]
                break
        else:
            flow[e] = -total[f]
    return flow


@njit(cache=True, nogil=True)
def _best_loops(roots, ptr, nbr, eid, edges, length, flow, total, max_len, brain_weight, neck, out):
    """For each root the loop with the largest gain: (gain, edge) into ``out``.

    What it takes off is the smaller side, as the drain itself may sit behind a neck.
    """
    n = len(ptr) - 1
    whole = total[0] + total[1]
    dist = np.full(n, np.inf)
    done = np.zeros(n, np.bool_)
    parent = np.full(n, -1)
    pot = np.zeros((n, 2))  # flow across the path from the root
    disk = neck / (4 * np.pi)
    for r in range(len(roots)):
        dist[roots[r]] = 0.0
        heap = [(0.0, roots[r])]
        touched = [roots[r]]
        out[r, 0] = -np.inf
        while heap:
            d, v = heapq.heappop(heap)
            if done[v]:
                continue
            done[v] = True
            for k in range(ptr[v], ptr[v + 1]):
                u, e = nbr[k], eid[k]
                sign = 1.0 if v < u else -1.0
                nd = d + length[e]
                if done[u]:
                    if parent[v] != u and nd + dist[u] <= max_len:
                        a0 = pot[v, 0] + sign * flow[e, 0] - pot[u, 0]
                        a1 = pot[v, 1] + sign * flow[e, 1] - pot[u, 1]
                        if a0 + a1 < 0:
                            a0, a1 = -a0, -a1
                        if a0 + a1 > whole / 2:
                            a0, a1 = total[0] - a0, total[1] - a1
                        gain = a0 - brain_weight * a1 - disk * (nd + dist[u]) ** 2
                        if gain > out[r, 0]:
                            out[r, 0] = gain
                            out[r, 1] = e
                elif nd < dist[u] and nd <= max_len / 2:
                    if not np.isfinite(dist[u]):
                        touched.append(u)
                    dist[u] = nd
                    parent[u] = v
                    pot[u, 0] = pot[v, 0] + sign * flow[e, 0]
                    pot[u, 1] = pot[v, 1] + sign * flow[e, 1]
                    heapq.heappush(heap, (nd, u))
        for v in touched:
            dist[v] = np.inf
            done[v] = False
            parent[v] = -1
            pot[v] = 0.0


def _loop(mesh, root: int, edge: int, limit: float) -> np.ndarray:
    """Vertices of the loop that ``edge`` closes in the tree of shortest paths from ``root``."""
    n = len(mesh.pos)
    dist, parent, via = np.empty(n), np.empty(n, np.int64), np.empty(n, np.int64)
    _dijkstra(*mesh.csr, mesh.length, np.array([root]), limit, dist, parent, via)
    a, b = ([int(v)] for v in mesh.tab.edges[edge])
    for path in (a, b):
        while parent[path[-1]] >= 0:
            path.append(int(parent[path[-1]]))
    while len(a) > 1 and len(b) > 1 and a[-2] == b[-2]:
        a.pop()
        b.pop()
    return np.array(a + b[-2::-1])


@njit(cache=True, nogil=True)
def _behind(ptr, nbr, loop, drain):
    """Mask of the vertices that ``loop`` cuts off from vertex ``drain``, without the loop."""
    away = np.ones(len(ptr) - 1, np.bool_)
    away[loop] = False
    away[drain] = False
    todo = [drain]
    while todo:
        v = todo.pop()
        for k in range(ptr[v], ptr[v + 1]):
            u = nbr[k]
            if away[u]:
                away[u] = False
                todo.append(u)
    return away


def _label_under(pos, faces, labels, to_voxel, inside) -> np.ndarray:
    """Label just inside each vertex, -1 beyond the image."""
    p = pos - inside * _vertex_normals(pos, faces)
    q = np.rint(p @ to_voxel[:3, :3].T + to_voxel[:3, 3]).astype(np.int64)
    ok = ((q >= 0) & (q < labels.shape)).all(1)
    q = np.where(ok[:, None], q, 0)
    return np.where(ok, labels[q[:, 0], q[:, 1], q[:, 2]].astype(np.int64), -1)


def remove_tubes(
    vertices: np.ndarray,
    faces: np.ndarray,
    labels: np.ndarray,
    to_voxel: np.ndarray,
    options: TubeOptions | None = None,
    threads: int = 1,
    not_brain: tuple[int, ...] = NOT_BRAIN,
    white: tuple[int, ...] = (),
) -> TubeResult:
    """Cut off what runs out of the brain through a narrow neck.

    The mesh must be closed and without handles. ``labels`` is a segmentation such as
    FreeSurfer's aseg and ``to_voxel`` the 4x4 affine from vertex coordinates to its voxels.
    ``white``: its labels of white matter; threads outside them go too.
    """
    opt = options or TubeOptions()
    pos, faces = vertices.astype(np.float64), faces.astype(np.int64)
    if euler_number(faces, len(pos)) != 2:
        raise ValueError("the mesh has handles or several pieces; run remove_handles first")
    labels = np.asarray(labels)
    kept = np.arange(len(pos))
    new = np.zeros(len(pos), bool)  # on or inside a seal
    tubes: list[Tube] = []
    again = None  # where the round before found something
    pool = ThreadPoolExecutor(max(1, threads))  # the kernels release the GIL
    reach = opt.max_loop_mm / 2  # as far as a loop gets from its root
    for _ in range(opt.max_rounds):
        mesh = _mesh(pos, faces)
        under = _label_under(pos, faces, labels, to_voxel, opt.inside_mm)
        brain = (under >= 0) & ~np.isin(under, not_brain)
        solid = np.isin(under, white)
        at = np.nonzero(~brain if not brain.all() else ~solid)[0]
        if not len(at) or not brain.any() or (brain.all() and not solid.any()):
            break
        n = len(pos)
        dist, parent, via = np.empty(n), np.empty(n, np.int64), np.empty(n, np.int64)
        _dijkstra(*mesh.csr, mesh.length, at, np.inf, dist, parent, via)
        near = np.nonzero(dist < 2 * opt.root_spacing_mm)[0]  # a neck may lie in brain
        drain = int(np.argmax(dist[faces].min(1)))  # the triangle deepest in brain
        kinds = [] if brain.all() else [(near, brain, opt.max_loop_mm, opt.neck)]
        if solid.any():
            kinds.append((np.arange(n), solid, opt.thread_loop_mm, opt.thread_neck))

        a, b, c = pos[faces].transpose(1, 0, 2)
        size = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        found = []
        for where, keep, longest, neck in kinds:
            roots = where[_spaced(pos[where], opt.root_spacing_mm)]
            if again is not None:  # a cut changes nothing for loops far from it
                roots = roots[np.isfinite(again.query(pos[roots], distance_upper_bound=reach)[0])]
            part = keep[faces].mean(1)
            area = np.stack([size * (1 - part), size * part], 1)
            tab = mesh.tab
            flow = _flows(faces, tab.face_edges, tab.edge_faces, tab.edges, area, drain)
            best = np.empty((len(roots), 2))

            def weigh(
                part,
                roots=roots,
                flow=flow,
                total=area.sum(0),
                best=best,
                longest=longest,
                neck=neck,
                mesh=mesh,
            ):
                if len(part):
                    at = slice(part[0], part[-1] + 1)
                    _best_loops(
                        roots[at],
                        *mesh.csr,
                        mesh.tab.edges,
                        mesh.length,
                        flow,
                        total,
                        longest,
                        opt.brain_weight,
                        neck,
                        best[at],
                    )

            list(pool.map(weigh, np.array_split(np.arange(len(roots)), 32)))
            found.append(np.column_stack([roots, best]))
        roots = np.concatenate([x[:, 0] for x in found]).astype(np.int64)
        best = np.concatenate([x[:, 1:] for x in found])
        in_brain = size * brain[faces].mean(1)

        # Best first; a loop on or behind one already taken waits for the next round.
        loops, used = [], np.zeros(n, bool)
        for i in np.argsort(-best[:, 0], kind="stable"):
            if best[i, 0] < opt.min_gain_mm2:
                break
            if used[roots[i]]:
                continue
            loop = _loop(mesh, int(roots[i]), int(best[i, 1]), opt.max_loop_mm / 2 + 1)
            if len(loop) < 3 or used[loop].any():
                continue
            behind = _behind(*mesh.csr[:2], loop, faces[drain, 0])
            if 2 * behind.sum() > n:
                behind = ~behind
                behind[loop] = False
            if used[behind].any():  # it holds a smaller piece that was worth more
                continue
            used[behind] = used[loop] = True
            used[np.unique(faces[used[faces].any(1)])] = True
            loops.append(loop)
        if not loops:
            break
        worth = best[:, 0] >= opt.min_gain_mm2
        again = KDTree(np.concatenate([pos[roots[worth]], *(pos[x] for x in loops)]))

        n_faces = len(faces)
        pos, faces, touched = cut_and_seal(pos, faces, loops)
        piece = connected_components(
            sparse.coo_matrix(
                (np.ones(2 * len(faces)), (faces[:, [0, 1]].ravel(), faces[:, [1, 2]].ravel())),
                shape=(len(pos),) * 2,
            ),
            directed=False,
        )[1]
        main = np.bincount(piece).argmax()
        for loop, seal in zip(loops, touched, strict=True):
            side = piece[seal]
            off = side[side != main][0]
            f = np.nonzero(piece[faces[:n_faces, 0]] == off)[0]
            tubes.append(
                Tube(
                    pos[piece == off].mean(0),
                    pos[loop].mean(0),
                    float(np.linalg.norm(pos[loop] - pos[np.roll(loop, 1)], axis=1).sum()),
                    float(size[f].sum()),
                    float(in_brain[f].sum()),
                )
            )
        stay = np.nonzero(piece == main)[0]
        index = np.full(len(pos), -1)
        index[stay] = np.arange(len(stay))
        added = len(pos) - n
        kept = np.concatenate([kept, np.full(added, -1)])[stay]
        seals = np.concatenate(touched)
        new = np.concatenate([new, np.zeros(added, bool)])
        new[seals] = True
        new = new[stay]
        pos, faces = pos[stay], index[faces[piece[faces[:, 0]] == main]]
        near_cut = index[seals]
        _relax_near(pos, faces, [near_cut[near_cut >= 0]], HandleOptions())
    pool.shutdown()

    crossings = _uncross(pos, faces, [np.nonzero(new)[0]], HandleOptions()) if tubes else 0
    repaired = kept < 0
    old = ~repaired
    repaired[old] = (pos[old] != vertices[kept[old]].astype(np.float64)).any(1)
    return TubeResult(pos, faces, tubes, kept, repaired, crossings)
