"""Remove the handles of a closed cortical mesh, leaving one sphere-like surface.

A white matter segmentation with a few wrong voxels gives a mesh with handles: a
bridge across a sulcus, or a hole through a thin blade. Each is removed by cutting
the mesh along a loop that does not separate it and sealing both sides (Guskov &
Wood 2001; Segonne et al. 2007). Which loop decides everything: around a bridge it
cuts the bridge, around the rim of a hole it fills the hole.

Three choices make this quick, where a search over whole candidate surfaces is slow:

* **All loops come from trees.** A shortest-path tree and a spanning tree of the dual
  graph that avoids it leave two edges per handle; each closes a short loop, and none
  of these separates the surface (Erickson & Whittlesey 2005). It is integer work on
  the graph: no spherical map, no overlapping triangles to detect.
* **A loop is scored without doing the surgery**: by the tissue on the disk that would
  seal it. Cutting relabels that disk from white to not-white and filling does the
  reverse, so the cost is the area whose intensity disagrees with the new label.
* **Everything is local.** Trees are regrown only around the handles, and only vertices
  near a cut move. Original vertices keep their index; new ones are appended.
"""

from __future__ import annotations

import heapq
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy import sparse
from scipy.spatial import KDTree

CUT, FILL = 0, 1


@dataclass
class HandleOptions:
    """Lengths in mm. Sources and measurements: SOURCES.md."""

    region_mm: float = 8.0  #: surface this close to a handle does not define the tissue
    search_mm: float = 4.0  #: roots this close to a first choice look for a better one
    max_loop_mm: float = 60.0  #: longest loop considered for a cut
    root_spacing_mm: float = 1.5  #: spacing of the tree roots
    loops_per_root: int = 24  #: shortest loops kept per root
    area_weight: float = 0.1  #: cost per mm2 of a seal that agrees with the scan
    relax_mm: float = 2.0  #: vertices this far from a cut may move
    relax_iterations: int = 30
    tissue_mm: float = 1.0  #: step from the surface to sample white and grey
    max_rounds: int = 12


@dataclass
class Repair:
    """One handle removed."""

    kind: int  #: CUT or FILL
    cost: float
    length: float
    centre: np.ndarray
    loop: np.ndarray  #: vertex indices when it was cut


@dataclass
class HandleResult:
    vertices: np.ndarray
    faces: np.ndarray
    repairs: list[Repair]
    moved: np.ndarray  #: original vertices whose position changed
    crossings: int  #: pairs of triangles that still cross near a repair
    timing: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- mesh tables


@dataclass
class EdgeTable:
    edges: np.ndarray  # (E, 2), low index first
    edge_faces: np.ndarray  # (E, 2)
    face_edges: np.ndarray  # (F, 3): edge opposite nothing in particular, (01, 12, 20)


def edge_table(faces: np.ndarray, n_vertices: int) -> EdgeTable:
    """Edges and their two triangles; raises unless the mesh is closed."""
    f = faces.astype(np.int64)
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    key = np.minimum(a, b) * n_vertices + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    k = key[order]
    if len(k) % 2 or (k[0::2] != k[1::2]).any() or (k[2::2] == k[1:-1:2]).any():
        raise ValueError("the mesh is not closed: some edge does not have exactly two triangles")
    n_edges = len(k) // 2
    edges = np.stack([k[0::2] // n_vertices, k[0::2] % n_vertices], 1)
    ids = np.empty(len(k), np.int64)
    ids[order] = np.repeat(np.arange(n_edges), 2)
    nf = len(f)
    return EdgeTable(edges, (order % nf).reshape(-1, 2), ids.reshape(3, nf).T)


def euler_number(faces: np.ndarray, n_vertices: int) -> int:
    return n_vertices - len(faces) * 3 // 2 + len(faces)


def _csr(edges: np.ndarray, n: int):
    """Adjacency as (indptr, neighbour, edge id)."""
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    eid = np.tile(np.arange(len(edges)), 2)
    order = np.argsort(src, kind="stable")
    ptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(src, minlength=n), out=ptr[1:])
    return ptr, dst[order], eid[order]


# ------------------------------------------------------------------------------- kernels


@njit(cache=True, nogil=True)
def _dijkstra(ptr, nbr, eid, length, sources, limit, dist, parent, parent_edge):
    """Shortest paths from ``sources`` with a binary heap; arrays are filled in place."""
    cap = len(nbr) + len(sources) + 1
    heap_d = np.empty(cap)
    heap_v = np.empty(cap, np.int64)
    n = 0
    dist[:] = np.inf
    parent[:] = -1
    parent_edge[:] = -1
    for s in sources:
        dist[s] = 0.0
        heap_d[n] = 0.0
        heap_v[n] = s
        n += 1
    while n:
        d, v = heap_d[0], heap_v[0]
        n -= 1
        ld, lv = heap_d[n], heap_v[n]
        i = 0
        while True:
            c = 2 * i + 1
            if c >= n:
                break
            if c + 1 < n and heap_d[c + 1] < heap_d[c]:
                c += 1
            if heap_d[c] >= ld:
                break
            heap_d[i], heap_v[i] = heap_d[c], heap_v[c]
            i = c
        heap_d[i], heap_v[i] = ld, lv
        if d > dist[v]:
            continue
        for k in range(ptr[v], ptr[v + 1]):
            w = nbr[k]
            nd = d + length[eid[k]]
            if nd < dist[w] and nd <= limit:
                dist[w] = nd
                parent[w] = v
                parent_edge[w] = eid[k]
                i = n
                n += 1
                while i:
                    p = (i - 1) // 2
                    if heap_d[p] <= nd:
                        break
                    heap_d[i], heap_v[i] = heap_d[p], heap_v[p]
                    i = p
                heap_d[i], heap_v[i] = nd, w


@njit(cache=True, nogil=True)
def _find(uf, a):
    while uf[a] != a:
        uf[a] = uf[uf[a]]
        a = uf[a]
    return a


@njit(cache=True, nogil=True)
def _signatures(ptr, nbr, eid, edges, dual, n_faces, length, root):
    """Bits per edge that name the homology class of any loop: XOR them along it.

    A tree at ``root`` and a spanning tree of the dual that avoids it leave two edges
    per handle. Each closes a cycle in the dual, and bit i of an edge says whether
    dual cycle i crosses it. A loop separates the surface exactly when its bits
    cancel. Also returns the left-over edges and the tree's parents.
    """
    n, ne = len(ptr) - 1, len(edges)
    dist = np.empty(n)
    parent = np.empty(n, np.int64)
    pe = np.empty(n, np.int64)
    src = np.empty(1, np.int64)
    src[0] = root
    _dijkstra(ptr, nbr, eid, length, src, np.inf, dist, parent, pe)
    in_tree = np.zeros(ne, np.bool_)
    for v in range(n):
        if pe[v] >= 0:
            in_tree[pe[v]] = True
    key = np.empty(ne)
    for e in range(ne):
        key[e] = -(dist[edges[e, 0]] + dist[edges[e, 1]] + length[e])
    uf = np.arange(n_faces)
    in_dual = np.zeros(ne, np.bool_)
    left = []
    # Far edges join the dual first, so those left over close short loops.
    for e in np.argsort(key):
        if in_tree[e]:
            continue
        a, b = _find(uf, dual[e, 0]), _find(uf, dual[e, 1])
        if a != b:
            uf[a] = b
            in_dual[e] = True
        else:
            left.append(e)
    # Root the dual tree by a breadth-first walk over the triangles.
    fptr = np.zeros(n_faces + 1, np.int64)
    for e in range(ne):
        if in_dual[e]:
            fptr[dual[e, 0] + 1] += 1
            fptr[dual[e, 1] + 1] += 1
    fptr = np.cumsum(fptr)
    fill = fptr.copy()
    fedge = np.empty(fptr[-1], np.int64)
    for e in range(ne):
        if in_dual[e]:
            for k in range(2):
                fedge[fill[dual[e, k]]] = e
                fill[dual[e, k]] += 1
    up = np.full(n_faces, -1)
    up_e = np.full(n_faces, -1)
    depth = np.zeros(n_faces, np.int64)
    queue = np.empty(n_faces, np.int64)
    queue[0] = 0
    head, tail = 0, 1
    while head < tail:
        f = queue[head]
        head += 1
        for k in range(fptr[f], fptr[f + 1]):
            e = fedge[k]
            if e == up_e[f]:
                continue
            g = dual[e, 0] + dual[e, 1] - f
            up[g], up_e[g], depth[g] = f, e, depth[f] + 1
            queue[tail] = g
            tail += 1
    words = max(1, (len(left) + 63) // 64)
    sig = np.zeros((ne, words), np.uint64)
    for i, e in enumerate(left):
        bit = np.uint64(1) << np.uint64(i % 64)
        sig[e, i // 64] ^= bit
        a, b = dual[e, 0], dual[e, 1]
        while a != b:
            if depth[a] < depth[b]:
                a, b = b, a
            sig[up_e[a], i // 64] ^= bit
            a = up[a]
    return sig, np.array(left, dtype=np.int64), dist, parent


@njit(cache=True, nogil=True)
def _loops_at(roots, ptr, nbr, eid, edges, length, sig, max_len, per_root, out_v, out_ptr, src):
    """For each root, the shortest loop of each class that separates nothing.

    Only a ball of half ``max_len`` is searched. Keeps the ``per_root`` shortest, each
    trimmed to where its two paths meet. Returns the number of loops written.
    """
    n, words = len(ptr) - 1, sig.shape[1]
    dist = np.full(n, np.inf)
    parent = np.full(n, -1)
    psig = np.zeros((n, words), np.uint64)
    mark = np.zeros(n, np.int64)
    done = np.zeros(n, np.bool_)
    ball = np.empty(n, np.int64)
    x = np.empty(words, np.uint64)
    n_loops = stamp = 0
    for ri in range(len(roots)):
        root = roots[ri]
        heap = [(0.0, root)]
        dist[root] = 0.0
        psig[root] = 0
        ball[0] = root
        nb = 1
        found = 0
        c_len = np.empty(256)
        c_edge = np.empty(256, np.int64)
        c_u = np.empty(256, np.int64)
        c_sig = np.empty((256, words), np.uint64)
        while heap:
            d, v = heapq.heappop(heap)
            if done[v]:
                continue
            done[v] = True
            for k in range(ptr[v], ptr[v + 1]):
                w, e = nbr[k], eid[k]
                nd = d + length[e]
                if done[w]:
                    if parent[v] == w or parent[w] == v:
                        continue
                    total = nd + dist[w]
                    if total > max_len:
                        continue
                    nonzero = False
                    for q in range(words):
                        x[q] = psig[v, q] ^ psig[w, q] ^ sig[e, q]
                        nonzero |= x[q] != 0
                    if not nonzero:
                        continue
                    at = found
                    for c in range(found):
                        same = True
                        for q in range(words):
                            if c_sig[c, q] != x[q]:
                                same = False
                                break
                        if same:
                            at = c
                            break
                    if at == 256:
                        continue
                    if at == found:
                        found += 1
                    elif c_len[at] <= total:
                        continue
                    c_len[at], c_edge[at], c_u[at] = total, e, v
                    for q in range(words):
                        c_sig[at, q] = x[q]
                elif nd < dist[w] and nd <= 0.5 * max_len:
                    if dist[w] == np.inf:
                        ball[nb] = w
                        nb += 1
                    dist[w] = nd
                    parent[w] = v
                    for q in range(words):
                        psig[w, q] = psig[v, q] ^ sig[e, q]
                    heapq.heappush(heap, (nd, w))
        order = np.argsort(c_len[:found])
        for c in order[:per_root]:
            u, e = c_u[c], c_edge[c]
            w = edges[e, 0] + edges[e, 1] - u
            stamp += 1
            y = u
            while y >= 0:
                mark[y] = stamp
                y = parent[y]
            top = w
            nw = 0
            while mark[top] != stamp:
                top = parent[top]
                nw += 1
            k = out_ptr[n_loops]
            y = u
            nu = 0
            while y != top:
                y = parent[y]
                nu += 1
            m = nu + nw + 1
            if n_loops + 1 >= len(out_ptr) or k + m > len(out_v):
                return n_loops
            y = u
            while y != top:
                out_v[k] = y
                k += 1
                y = parent[y]
            out_v[k] = top
            k = out_ptr[n_loops] + m - 1
            y = w
            while y != top:
                out_v[k] = y
                k -= 1
                y = parent[y]
            src[n_loops] = ri
            n_loops += 1
            out_ptr[n_loops] = out_ptr[n_loops - 1] + m
        for i in range(nb):
            v = ball[i]
            dist[v] = np.inf
            parent[v] = -1
            done[v] = False
    return n_loops


@njit(cache=True, nogil=True)
def _trilinear(vol, x, y, z):
    nx, ny, nz = vol.shape
    x = min(max(x, 0.0), nx - 1.001)
    y = min(max(y, 0.0), ny - 1.001)
    z = min(max(z, 0.0), nz - 1.001)
    i, j, k = int(x), int(y), int(z)
    fx, fy, fz = x - i, y - j, z - k
    s = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                w = (fx if a else 1 - fx) * (fy if b else 1 - fy) * (fz if c else 1 - fz)
                s += w * vol[i + a, j + b, k + c]
    return s


@njit(cache=True, nogil=True)
def _score_loops(loop_v, loop_ptr, n_loops, pos, normal, vol, to_vox, tissue, area_weight):
    """Cost and kind of each loop, from the tissue on the fan that would seal it."""
    cost = np.empty(n_loops)
    kind = np.empty(n_loops, np.int64)
    for q in range(n_loops):
        white, grey = tissue[q, 0], tissue[q, 1]
        span = max(white - grey, 1e-6)
        a, b = loop_ptr[q], loop_ptr[q + 1]
        c = np.zeros(3)
        for i in range(a, b):
            c += pos[loop_v[i]]
        c /= b - a
        side = 0.0
        as_cut = 0.0
        as_fill = 0.0
        for i in range(a, b):
            p = pos[loop_v[i]]
            r = pos[loop_v[i + 1 if i + 1 < b else a]]
            d = c - p
            rad = np.sqrt((d * d).sum())
            side += (d * normal[loop_v[i]]).sum() / max(rad, 1e-6)
            e = r - p
            cx = e[1] * d[2] - e[2] * d[1]
            cy = e[2] * d[0] - e[0] * d[2]
            cz = e[0] * d[1] - e[1] * d[0]
            area = 0.5 * np.sqrt(cx * cx + cy * cy + cz * cz)
            m = p + 0.5 * e
            ns = max(2, int(np.ceil(rad / 0.5)))
            for s in range(ns):
                t = (s + 0.5) / ns  # 0 at the centre
                x = c + t * (m - c)
                w = area * 2 * t / ns
                val = _trilinear(
                    vol,
                    to_vox[0, 0] * x[0] + to_vox[0, 1] * x[1] + to_vox[0, 2] * x[2] + to_vox[0, 3],
                    to_vox[1, 0] * x[0] + to_vox[1, 1] * x[1] + to_vox[1, 2] * x[2] + to_vox[1, 3],
                    to_vox[2, 0] * x[0] + to_vox[2, 1] * x[1] + to_vox[2, 2] * x[2] + to_vox[2, 3],
                )
                wm = min(max((val - grey) / span, 0.0), 1.0)
                as_cut += w * (wm + area_weight)
                as_fill += w * (1.0 - wm + area_weight)
        side /= b - a
        # Neither inside nor outside: a disk that wanders through the surface.
        if abs(side) < 0.1:
            kind[q] = CUT if side < 0 else FILL
            cost[q] = max(as_cut, as_fill)
        elif side < 0:
            kind[q], cost[q] = CUT, as_cut
        else:
            kind[q], cost[q] = FILL, as_fill
    return cost, kind


@njit(cache=True, nogil=True)
def _pick_loops(order, loop_v, loop_ptr, ptr, nbr, eid, sig, genus):
    """Cheapest first, loops that share no vertex and together do not separate the mesh.

    Disjoint loops separate the surface only if some of them sum to nothing in
    homology, so the test is linear independence of their bits.
    """
    words = sig.shape[1]
    used = np.zeros(len(ptr) - 1, np.bool_)
    basis = np.zeros((genus, words), np.uint64)
    pivot = np.empty(genus, np.int64)
    picks = []
    one = np.uint64(1)
    x = np.empty(words, np.uint64)
    for q in order:
        a, b = loop_ptr[q], loop_ptr[q + 1]
        clash = False
        for i in range(a, b):
            clash |= used[loop_v[i]]
        if clash:
            continue
        x[:] = 0
        for i in range(a, b):
            v, w = loop_v[i], loop_v[i + 1 if i + 1 < b else a]
            for k in range(ptr[v], ptr[v + 1]):
                if nbr[k] == w:
                    x ^= sig[eid[k]]
                    break
        for r in range(len(picks)):
            if x[pivot[r] // 64] >> np.uint64(pivot[r] % 64) & one:
                x ^= basis[r]
        lead = -1
        for i in range(64 * words):
            if x[i // 64] >> np.uint64(i % 64) & one:
                lead = i
                break
        if lead < 0:
            continue
        r = len(picks)
        basis[r] = x
        pivot[r] = lead
        for i in range(a, b):
            used[loop_v[i]] = True
        picks.append(q)
        if len(picks) == genus:
            break
    return np.array(picks, dtype=np.int64)


@njit(cache=True, nogil=True)
def _relax(pos, free, weight, ptr, nbr, iterations):
    """Move ``free`` vertices towards the mean of their neighbours, by ``weight``."""
    new = np.empty((len(free), 3))
    for _ in range(iterations):
        for i in range(len(free)):
            v = free[i]
            s0 = s1 = s2 = 0.0
            for k in range(ptr[v], ptr[v + 1]):
                s0 += pos[nbr[k], 0]
                s1 += pos[nbr[k], 1]
                s2 += pos[nbr[k], 2]
            n = ptr[v + 1] - ptr[v]
            w = weight[i]
            new[i, 0] = pos[v, 0] + w * (s0 / n - pos[v, 0])
            new[i, 1] = pos[v, 1] + w * (s1 / n - pos[v, 1])
            new[i, 2] = pos[v, 2] + w * (s2 / n - pos[v, 2])
        for i in range(len(free)):
            pos[free[i]] = new[i]


# ---------------------------------------------------------------------------- crossings


@njit(cache=True, nogil=True)
def _orient(a, b, c, d):
    u0, u1, u2 = a[0] - d[0], a[1] - d[1], a[2] - d[2]
    v0, v1, v2 = b[0] - d[0], b[1] - d[1], b[2] - d[2]
    w0, w1, w2 = c[0] - d[0], c[1] - d[1], c[2] - d[2]
    return u0 * (v1 * w2 - v2 * w1) - u1 * (v0 * w2 - v2 * w0) + u2 * (v0 * w1 - v1 * w0)


@njit(cache=True, nogil=True)
def _segment_hits(p, q, a, b, c):
    """Whether segment pq passes strictly through triangle abc (touching does not count)."""
    eps = 1e-9
    s, t = _orient(a, b, c, p), _orient(a, b, c, q)
    if not ((s > eps and t < -eps) or (s < -eps and t > eps)):
        return False
    x, y, z = _orient(p, q, a, b), _orient(p, q, b, c), _orient(p, q, c, a)
    return (x > eps and y > eps and z > eps) or (x < -eps and y < -eps and z < -eps)


@njit(cache=True, nogil=True)
def _crossing_pairs(pos, faces, subject, cell, limit):
    """Pairs (i, j) of crossing triangles with i in ``subject``, by a hashed grid."""
    nf = len(faces)
    lo = np.empty((nf, 3), np.int64)
    hi = np.empty((nf, 3), np.int64)
    origin = np.array([pos[:, 0].min(), pos[:, 1].min(), pos[:, 2].min()])
    want = np.zeros(nf, np.bool_)
    for i in subject:
        want[i] = True
    blo = np.full(3, np.iinfo(np.int64).max)
    bhi = np.full(3, -1)
    for i in range(nf):
        for k in range(3):
            a, b, c = pos[faces[i, 0], k], pos[faces[i, 1], k], pos[faces[i, 2], k]
            lo[i, k] = int((min(a, b, c) - origin[k]) / cell)
            hi[i, k] = int((max(a, b, c) - origin[k]) / cell)
            if want[i]:
                blo[k] = min(blo[k], lo[i, k])
                bhi[k] = max(bhi[k], hi[i, k])
    dim = bhi - blo + 1
    count = np.zeros(dim[0] * dim[1] * dim[2] + 1, np.int64)
    for step in range(2):
        if step:
            total = 0
            for i in range(len(count)):
                c = count[i]
                count[i] = total
                total += c
            items = np.empty(total, np.int64)
            fill = count.copy()
        for i in range(nf):
            for x in range(max(lo[i, 0], blo[0]), min(hi[i, 0], bhi[0]) + 1):
                for y in range(max(lo[i, 1], blo[1]), min(hi[i, 1], bhi[1]) + 1):
                    for z in range(max(lo[i, 2], blo[2]), min(hi[i, 2], bhi[2]) + 1):
                        g = ((x - blo[0]) * dim[1] + y - blo[1]) * dim[2] + z - blo[2]
                        if step:
                            items[fill[g]] = i
                            fill[g] += 1
                        else:
                            count[g] += 1
    seen = np.full(nf, -1)
    out = np.empty((limit, 2), np.int64)
    n = 0
    for i in subject:
        fi = faces[i]
        for x in range(lo[i, 0], hi[i, 0] + 1):
            for y in range(lo[i, 1], hi[i, 1] + 1):
                for z in range(lo[i, 2], hi[i, 2] + 1):
                    g = ((x - blo[0]) * dim[1] + y - blo[1]) * dim[2] + z - blo[2]
                    for k in range(count[g], count[g + 1]):
                        j = items[k]
                        if j == i or seen[j] == i or (want[j] and j < i):
                            continue
                        seen[j] = i
                        fj = faces[j]
                        shared = 0
                        for p in fi:
                            for q in fj:
                                shared += p == q
                        if shared > 1:
                            continue
                        hit = False
                        for s in range(3):
                            p, q = fi[s], fi[(s + 1) % 3]
                            if _segment_hits(pos[p], pos[q], pos[fj[0]], pos[fj[1]], pos[fj[2]]):
                                hit = True
                                break
                            p, q = fj[s], fj[(s + 1) % 3]
                            if _segment_hits(pos[p], pos[q], pos[fi[0]], pos[fi[1]], pos[fi[2]]):
                                hit = True
                                break
                        if hit and n < limit:
                            out[n, 0], out[n, 1] = i, j
                            n += 1
    return out[:n]


def crossing_triangles(
    vertices: np.ndarray, faces: np.ndarray, subject: np.ndarray | None = None
) -> np.ndarray:
    """(N, 2) pairs of triangles that pass through each other.

    ``subject`` limits the check to pairs with at least one triangle in it.
    """
    subject = np.arange(len(faces)) if subject is None else np.asarray(subject, np.int64)
    if not len(subject):
        return np.empty((0, 2), np.int64)
    pos = vertices.astype(np.float64)
    cell = float(np.linalg.norm(pos[faces[:, 0]] - pos[faces[:, 1]], axis=1).mean()) * 1.5
    return _crossing_pairs(pos, faces.astype(np.int64), subject, cell, 1_000_000)


# ------------------------------------------------------------------------------ surgery


def _seal_rings(ring_pos: np.ndarray, spacing: float):
    """A disk inside a ring: new points, and triangles over (ring, then new points).

    Concentric rings with ever fewer points down to a centre, so the triangles stay
    near ``spacing`` whatever the loop's size. No triangle joins two ring points
    except along the ring, so sealing can never create a duplicate edge.
    """
    n = len(ring_pos)
    centre = ring_pos.mean(0)
    radius = np.linalg.norm(ring_pos - centre, axis=1).mean()
    n_rings = max(0, int(round(radius / spacing)) - 1)
    points: list[np.ndarray] = []
    tris: list[tuple[int, int, int]] = []
    outer = list(range(n))
    count = n
    for k in range(n_rings):
        frac = 1 - (k + 1) / (n_rings + 1)
        m = max(4, int(round(n * frac)))
        at = np.arange(m) * n / m
        i0 = at.astype(int)
        t = (at - i0)[:, None]
        on_ring = (1 - t) * ring_pos[i0 % n] + t * ring_pos[(i0 + 1) % n]
        points.append(centre + frac * (on_ring - centre))
        inner = list(range(count, count + m))
        count += m
        i = j = 0
        no, ni = len(outer), m
        while i < no or j < ni:
            if j >= ni or (i < no and (i + 0.5) * ni <= (j + 0.5) * no):
                tris.append((outer[i % no], outer[(i + 1) % no], inner[j % ni]))
                i += 1
            else:
                tris.append((outer[i % no], inner[(j + 1) % ni], inner[j % ni]))
                j += 1
        outer = inner
    points.append(centre[None])
    tris += [(outer[i], outer[(i + 1) % len(outer)], count) for i in range(len(outer))]
    return np.concatenate(points), np.array(tris, np.int64)


def cut_and_seal(
    vertices: np.ndarray, faces: np.ndarray, loops: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Cut the mesh along vertex-disjoint loops and seal both sides of each.

    Returns the mesh and, per loop, the vertices on and inside its two seals.
    """
    faces = faces.copy()
    v2f = _faces_of(faces, np.concatenate(loops))
    spacing = float(np.linalg.norm(vertices[faces[:, 0]] - vertices[faces[:, 1]], axis=1).mean())
    new_v, new_f, touched = [vertices], [faces], []
    n = len(vertices)
    for loop in loops:
        m = len(loop)
        copy = np.arange(n, n + m)
        for i, v in enumerate(loop):
            before, after = loop[i - 1], loop[(i + 1) % m]
            # Turn about v from the triangle holding v -> after to the one at before.
            step = {}
            for t in v2f[int(v)]:
                f = v2f["corners"][t]
                k = f.index(int(v))
                step[f[(k + 1) % 3]] = (f[(k + 2) % 3], t)
            at = int(after)
            while at != int(before):
                at, t = step[at]
                faces[t][faces[t] == v] = copy[i]
        ring_pos = vertices[loop]
        points, tris = _seal_rings(ring_pos, spacing)
        base_a = n + m
        base_b = base_a + len(points)
        lut_a = np.concatenate([loop, np.arange(base_a, base_a + len(points))])
        lut_b = np.concatenate([copy, np.arange(base_b, base_b + len(points))])
        # The turned side held after <- v, so the side left behind lacks v -> after.
        new_f += [lut_a[tris], lut_b[tris[:, ::-1]]]
        new_v += [ring_pos, points, points]
        touched.append(np.concatenate([lut_a, lut_b]))
        n = base_b + len(points)
    return np.concatenate(new_v), np.concatenate(new_f), touched


def _faces_of(faces: np.ndarray, verts: np.ndarray) -> dict:
    """Triangles at each of ``verts``, with their corners before any cut."""
    want = np.zeros(int(faces.max()) + 1, bool)
    want[verts] = True
    t, k = np.nonzero(want[faces])
    out: dict = {int(v): [] for v in verts}
    corners = {}
    for ti, ki in zip(t.tolist(), k.tolist(), strict=True):
        out[int(faces[ti, ki])].append(ti)
        if ti not in corners:
            corners[ti] = faces[ti].tolist()
    out["corners"] = corners
    return out


# ------------------------------------------------------------------------------- driver


def _vertex_normals(pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
    out = np.stack(
        [np.bincount(faces.ravel(), np.repeat(n[:, k], 3), minlength=len(pos)) for k in range(3)],
        1,
    )
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _smooth_all(pos, tab, passes):
    n = len(pos)
    e = tab.edges
    a = sparse.csr_matrix(
        (np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)
    )
    inv = 1.0 / np.asarray(a.sum(1)).ravel()[:, None]
    for _ in range(passes):
        pos = 0.5 * pos + 0.5 * (a @ pos) * inv
    return pos


@dataclass
class _Mesh:
    pos: np.ndarray
    faces: np.ndarray
    tab: EdgeTable
    csr: tuple
    length: np.ndarray


def _mesh(pos, faces) -> _Mesh:
    tab = edge_table(faces, len(pos))
    length = np.linalg.norm(pos[tab.edges[:, 0]] - pos[tab.edges[:, 1]], axis=1)
    return _Mesh(pos, faces, tab, _csr(tab.edges, len(pos)), length)


def _spaced(points: np.ndarray, spacing: float) -> np.ndarray:
    """One point per occupied cube of side ``spacing``."""
    key = np.floor(points / spacing).astype(np.int64)
    return np.unique(key, axis=0, return_index=True)[1]


def _first_loops(edges, left, dist, parent) -> np.ndarray:
    """Vertices on the shorter loops the first tree leaves: at least one per handle."""
    out = []
    for e in left:
        paths = []
        for v in edges[e]:
            path = [int(v)]
            while parent[path[-1]] >= 0:
                path.append(int(parent[path[-1]]))
            paths.append(path[::-1])
        a, b = paths
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        out.append(np.array(a[k - 1 :] + b[k:][::-1]))
    out.sort(key=len)
    # Two loops per handle, and the shorter of the two is the one that hugs it.
    return np.concatenate(out[: max(1, 3 * len(out) // 4)])


def _loops(mesh: _Mesh, sig, roots, max_len, per_root, pool):
    """Distinct loops through ``roots``: (vertices, offsets, root of each)."""
    # A fixed split, so that ties between loops break the same way on any thread count.
    parts = [roots[i::32] for i in range(32)]

    def work(part):
        ptr = np.zeros(per_root * len(part) + 2, np.int64)
        out = np.empty(max(1, len(part)) * per_root * 60, np.int64)
        src = np.empty(len(ptr), np.int64)
        k = _loops_at(
            part, *mesh.csr, mesh.tab.edges, mesh.length, sig, max_len, per_root, out, ptr, src
        )
        return [(out[ptr[i] : ptr[i + 1]], part[src[i]]) for i in range(k)]

    seen: dict = {}
    for found in pool.map(work, [p for p in parts if len(p)]):
        for loop, root in found:
            seen.setdefault(np.sort(loop).tobytes(), (loop, root))
    loops = [x[0] for x in seen.values()]
    ptr = np.zeros(len(loops) + 1, np.int64)
    np.cumsum([len(x) for x in loops], out=ptr[1:])
    flat = np.concatenate(loops) if loops else np.empty(0, np.int64)
    return flat, ptr, np.array([x[1] for x in seen.values()], np.int64)


def _tissue_at(points, smooth, normal, clean, vol, to_vox, step):
    """White and grey intensity around each point, from the intact surface nearby."""
    cells, inv = np.unique(np.floor(points / 10.0).astype(np.int64), axis=0, return_inverse=True)
    idx = KDTree(smooth[clean]).query((cells + 0.5) * 10.0, k=min(3000, len(clean)))[1]
    out = np.empty((len(cells), 2))
    top = np.array(vol.shape) - 1
    for side, sign in enumerate((-1.0, 1.0)):
        x = smooth[clean] + sign * step * normal[clean]
        ijk = np.clip(np.rint(x @ to_vox[:3, :3].T + to_vox[:3, 3]).astype(int), 0, top)
        out[:, side] = np.median(vol[tuple(ijk.T)][idx], axis=1)
    return out[inv.ravel()]


def remove_handles(
    vertices: np.ndarray,
    faces: np.ndarray,
    volume: np.ndarray,
    to_voxel: np.ndarray,
    options: HandleOptions | None = None,
    threads: int = 1,
) -> HandleResult:
    """Cut or fill every handle of a closed mesh, choosing by the scan's intensities.

    ``volume`` is a T1-like image (white brighter than grey) and ``to_voxel`` the 4x4
    affine from vertex coordinates to its voxel indices.
    """
    from time import perf_counter

    opt = options or HandleOptions()
    vol = np.ascontiguousarray(volume, dtype=np.float32)
    to_vox = np.ascontiguousarray(to_voxel, dtype=np.float64)
    pos = vertices.astype(np.float64)
    faces = faces.astype(np.int64)
    n_orig = len(pos)
    timing = {"find": 0.0, "choose": 0.0, "repair": 0.0, "crossings": 0.0}
    repairs: list[Repair] = []
    sealed: list[np.ndarray] = []

    pool = ThreadPoolExecutor(max(1, threads))  # numba kernels release the GIL
    for _ in range(opt.max_rounds):
        t0 = perf_counter()
        genus = (2 - euler_number(faces, len(pos))) // 2
        if genus == 0:
            break
        mesh = _mesh(pos, faces)
        sig, left, dist, parent = _signatures(
            *mesh.csr, mesh.tab.edges, mesh.tab.edge_faces, len(faces), mesh.length, 0
        )
        on = np.unique(_first_loops(mesh.tab.edges, left, dist, parent))
        smooth = _smooth_all(pos, mesh.tab, 3)
        normal = _vertex_normals(smooth, faces)
        far = KDTree(pos[on]).query(pos, distance_upper_bound=opt.region_mm)[0]
        clean = np.nonzero(~np.isfinite(far))[0]
        if len(clean) < 100:  # a mesh that is all handle
            clean = np.arange(len(pos))
        t1 = perf_counter()
        timing["find"] += t1 - t0

        def choose(
            roots,
            mesh=mesh,
            sig=sig,
            pos=pos,
            smooth=smooth,
            normal=normal,
            clean=clean,
            genus=genus,
        ):
            flat, ptr, root = _loops(mesh, sig, roots, opt.max_loop_mm, opt.loops_per_root, pool)
            tissue = _tissue_at(pos[root], smooth, normal, clean, vol, to_vox, opt.tissue_mm)
            cost, kind = _score_loops(
                flat, ptr, len(root), pos, normal, vol, to_vox, tissue, opt.area_weight
            )
            picks = _pick_loops(np.argsort(cost, kind="stable"), flat, ptr, *mesh.csr, sig, genus)
            return [(float(cost[q]), int(kind[q]), flat[ptr[q] : ptr[q + 1]]) for q in picks]

        # Coarse roots say where the handles are, dense ones there find the best loop.
        found = choose(on[_spaced(pos[on], 2 * opt.root_spacing_mm)])
        if found:
            at = np.concatenate([c[2] for c in found])
            near = KDTree(pos[at]).query(pos, distance_upper_bound=opt.search_mm)[0]
            near = np.nonzero(np.isfinite(near))[0]
            found = choose(near[_spaced(pos[near], opt.root_spacing_mm)])
        t2 = perf_counter()
        timing["choose"] += t2 - t1
        if not found:
            raise RuntimeError(f"{genus} handles left and no loop to cut them")

        pos, faces, touched = cut_and_seal(pos, faces, [c[2] for c in found])
        sealed += touched
        repairs += [
            Repair(
                kind,
                cost,
                float(np.linalg.norm(pos[loop] - pos[np.roll(loop, 1)], axis=1).sum()),
                pos[loop].mean(0),
                loop,
            )
            for cost, kind, loop in found
        ]
        _relax_near(pos, faces, touched, opt)
        timing["repair"] += perf_counter() - t2
    else:
        raise RuntimeError("handles left after the last round")

    pool.shutdown()
    t3 = perf_counter()
    crossings = _uncross(pos, faces, sealed, opt) if sealed else 0
    timing["crossings"] = perf_counter() - t3
    moved = np.nonzero((pos[:n_orig] != vertices.astype(np.float64)).any(1))[0]
    return HandleResult(pos, faces, repairs, moved, crossings, timing)


def _relax_near(pos, faces, touched, opt):
    mesh = _mesh(pos, faces)
    n = len(pos)
    dist, par, pe = np.empty(n), np.empty(n, np.int64), np.empty(n, np.int64)
    _dijkstra(*mesh.csr, mesh.length, np.concatenate(touched), opt.relax_mm, dist, par, pe)
    free = np.nonzero(dist < opt.relax_mm)[0]
    weight = 0.5 * np.minimum(1.0, 1.5 * (1 - dist[free] / opt.relax_mm))
    _relax(pos, free, weight, mesh.csr[0], mesh.csr[1], opt.relax_iterations)


def _uncross(pos, faces, sealed, opt) -> int:
    """Smooth where triangles near a repair still cross, over a growing neighbourhood."""
    mesh = _mesh(pos, faces)
    n = len(pos)
    dist, par, pe = np.empty(n), np.empty(n, np.int64), np.empty(n, np.int64)
    _dijkstra(*mesh.csr, mesh.length, np.concatenate(sealed), 3 * opt.relax_mm, dist, par, pe)
    subject = np.nonzero(np.isfinite(dist)[faces].any(1))[0]
    pairs = np.empty((0, 2), np.int64)
    for attempt in range(10):
        pairs = crossing_triangles(pos, faces, subject)
        if not len(pairs):
            break
        reach = 1.0 + 0.5 * attempt
        src = np.unique(faces[pairs.ravel()])
        _dijkstra(*mesh.csr, mesh.length, src, reach, dist, par, pe)
        free = np.nonzero(np.isfinite(dist))[0]
        _relax(pos, free, 0.5 * (1 - dist[free] / (reach + 0.5)), mesh.csr[0], mesh.csr[1], 10)
    return len(pairs)
