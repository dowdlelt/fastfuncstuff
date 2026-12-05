"""Geodesic distances between the vertices of a surface region, along the mesh.

Plain edge-path Dijkstra overestimates true geodesic distance by the zig-zag of a
path forced through vertices (~5-8% on a FreeSurfer mesh, and direction-dependent).
Adding one shortcut per interior edge -- the straight line between the two vertices
opposite it, measured with its two triangles unfolded into a plane -- removes most
of that: the shortcut is the exact geodesic across the pair of triangles whenever
it crosses their shared edge, and it is only added when it does.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from fastfuncstuff.surface import diskcache


def unfolded_edges(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(pairs, lengths)``: mesh edges plus one unfolded shortcut per interior edge."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    nv = len(v)
    # Every (edge, opposite vertex) a face contributes, keyed by the sorted edge.
    a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    c = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * nv + hi
    order = np.argsort(key, kind="stable")
    key, lo, hi, c = key[order], lo[order], hi[order], c[order]
    first = np.r_[True, key[1:] != key[:-1]]
    edge_lo, edge_hi = lo[first], hi[first]
    edge_len = np.linalg.norm(v[edge_hi] - v[edge_lo], axis=1)

    # Interior edges appear exactly twice in a manifold mesh: the two faces' opposite
    # vertices are c[i] and c[i + 1] for each i that starts a pair.
    pair = np.flatnonzero(key[:-1] == key[1:])
    p, q = lo[pair], hi[pair]
    cp, cq = c[pair], c[pair + 1]
    u = v[q] - v[p]
    length = np.linalg.norm(u, axis=1)
    ok = length > 0
    u = u / np.where(ok, length, 1.0)[:, None]
    rc, rd = v[cp] - v[p], v[cq] - v[p]
    xc, xd = (rc * u).sum(1), (rd * u).sum(1)
    hc = np.linalg.norm(rc - xc[:, None] * u, axis=1)
    hd = np.linalg.norm(rd - xd[:, None] * u, axis=1)
    h = hc + hd
    # Where the unfolded straight line crosses the shared edge; outside [0, length]
    # the geodesic bends around a vertex, which the plain edges already cover.
    cross = xc + (xd - xc) * hc / np.where(h > 0, h, 1.0)
    valid = ok & (h > 0) & (cross >= 0) & (cross <= length) & (cp != cq)
    short_len = np.sqrt((xc - xd) ** 2 + h**2)[valid]
    pairs = np.concatenate(
        [np.stack([edge_lo, edge_hi], 1), np.stack([cp[valid], cq[valid]], 1)], axis=0
    )
    return pairs, np.concatenate([edge_len, short_len])


def _graph(vertices, faces, keep: np.ndarray | None = None) -> tuple[sp.csr_matrix, np.ndarray]:
    """Symmetric distance graph on the vertices in ``keep`` (all when None), and their ids."""
    pairs, w = unfolded_edges(vertices, faces)
    n = len(vertices)
    if keep is None:
        keep = np.arange(n)
    local = np.full(n, -1, np.int64)
    local[keep] = np.arange(len(keep))
    i, j = local[pairs[:, 0]], local[pairs[:, 1]]
    inside = (i >= 0) & (j >= 0)
    i, j, w = i[inside], j[inside], w[inside]
    # csr_matrix sums duplicate entries; a shortcut that coincides with another
    # (or with an edge) must keep the shorter length instead.
    a, b = np.minimum(i, j), np.maximum(i, j)
    order = np.lexsort((w, b, a))
    a, b, w = a[order], b[order], w[order]
    first = np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])]
    a, b, w = a[first], b[first], w[first]
    g = sp.csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(len(keep), len(keep)))
    return g, keep


def roi_distances(
    vertices: np.ndarray,
    faces: np.ndarray,
    roi: np.ndarray,
    limit: float = np.inf,
    chunk: int = 256,
    cache: bool = True,
) -> np.ndarray:
    """``(n_roi, n_roi)`` float32 geodesic distances between the vertices ``roi``, mm.

    Paths may leave the region -- a region with a concave border is crossed the
    short way, as the cortex itself would be -- but only within ``limit`` of it, and
    pairs further apart than ``limit`` are ``inf``. Vertices in different connected
    components (two hemispheres on one merged mesh) are ``inf`` apart.
    """
    v = np.asarray(vertices, np.float64)
    roi = np.asarray(roi, np.int64)
    key = None
    if cache:
        key = diskcache.content_key(
            "roi_distances.v1", v.astype(np.float32), np.asarray(faces, np.int32), roi, float(limit)
        )
        found = diskcache.load("geodesic", key)
        if found is not None:
            return found["d"]
    # Only vertices within ``limit`` (in a straight line, a lower bound) of the region
    # can lie on a path that short: search that box, not the whole mesh.
    if np.isfinite(limit):
        lo = v[roi].min(0) - limit
        hi = v[roi].max(0) + limit
        keep = np.flatnonzero(((v >= lo) & (v <= hi)).all(1))
    else:
        keep = None
    g, keep = _graph(v, faces, keep)
    local = np.full(len(v), -1, np.int64)
    local[keep] = np.arange(len(keep))
    targets = local[roi]
    out = np.empty((len(roi), len(roi)), np.float32)
    for start in range(0, len(roi), chunk):
        d = dijkstra(g, indices=targets[start : start + chunk], limit=float(limit))
        out[start : start + chunk] = d[:, targets]
    # Dijkstra from each end can differ in the last bit; the matrix is a distance.
    np.minimum(out, out.T, out=out)
    if key is not None:
        diskcache.save("geodesic", key, d=out)
    return out
