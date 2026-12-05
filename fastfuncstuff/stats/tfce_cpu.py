"""TFCE on the CPU in one union-find pass per map, independent of the step count.

The GPU path relabels the map at every step, which suits a batch of thousands but
costs ``n_steps`` labellings per map. Here voxels join a union-find from the top
level down. A component's extent is constant between the events that change it
(a voxel joins, two merge), so each stretch of levels contributes
``extent^E * (S[since] - S[k])`` with ``S`` the prefix sum of ``h^H dh``. That
amount is added to the component's root and reaches every member through the
offsets the union-find keeps. Level membership follows the GPU test (a voxel is
in level ``k`` when its value is at least ``float32(k dh)``), so both paths
integrate on the same grid.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, boundscheck=False, inline="always")
def _find(v, parent, acc, path):
    """Root of ``v``; compresses the path, folding each node's offset onto the root's."""
    n = 0
    r = v
    while parent[r] != r:
        path[n] = r
        n += 1
        r = parent[r]
    # Nodes nearest the root first, so a node's parent already points at the root.
    for i in range(n - 1, -1, -1):
        u = path[i]
        p = parent[u]
        if p != r:
            acc[u] += acc[p]
            parent[u] = r
    return r


@njit(cache=True, boundscheck=False)
def _tfce_tail(values, nbr, weight, dh, E, H, out):
    n_vox = values.shape[0]
    level = np.zeros(n_vox, np.int64)
    top = 0
    for v in range(n_vox):
        x = values[v]
        if not x >= np.float32(dh):
            continue
        k = int(x / dh)
        while np.float32((k + 1) * dh) <= x:
            k += 1
        while k > 0 and np.float32(k * dh) > x:
            k -= 1
        level[v] = k
        if k > top:
            top = k
    if top == 0:
        return
    s = np.zeros(top + 1)
    for j in range(1, top + 1):
        s[j] = s[j - 1] + (j * dh) ** H * dh

    # Counting sort by level, highest first.
    count = np.zeros(top + 2, np.int64)
    for v in range(n_vox):
        if level[v] > 0:
            count[level[v]] += 1
    start = np.zeros(top + 2, np.int64)
    for k in range(top - 1, 0, -1):
        start[k] = start[k + 1] + count[k + 1]
    order = np.empty(start[1] + count[1], np.int64)
    fill = start.copy()
    for v in range(n_vox):
        k = level[v]
        if k > 0:
            order[fill[k]] = v
            fill[k] += 1

    parent = np.full(n_vox, -1, np.int64)
    size = np.zeros(n_vox)
    since = np.zeros(n_vox, np.int64)
    acc = np.zeros(n_vox)
    path = np.empty(n_vox, np.int64)
    n_nb = nbr.shape[1]
    i = 0
    for k in range(top, 0, -1):
        while i < order.shape[0] and level[order[i]] == k:
            v = order[i]
            i += 1
            parent[v] = v
            size[v] = weight[v]
            since[v] = k
            for j in range(n_nb):
                u = nbr[v, j]
                if u < 0 or parent[u] < 0:
                    continue
                ru = _find(u, parent, acc, path)
                rv = _find(v, parent, acc, path)
                if ru == rv:
                    continue
                # Both states ended at level k+1; settle them before the merge.
                acc[ru] += size[ru] ** E * (s[since[ru]] - s[k])
                acc[rv] += size[rv] ** E * (s[since[rv]] - s[k])
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                acc[rv] -= acc[ru]
                parent[rv] = ru
                size[ru] += size[rv]
                since[ru] = k
    for v in range(n_vox):
        if parent[v] == v:
            acc[v] += size[v] ** E * s[since[v]]
    for v in range(n_vox):
        if parent[v] >= 0:
            r = _find(v, parent, acc, path)
            out[v] = acc[v] + (acc[r] if r != v else 0.0)


@njit(parallel=True, cache=True, boundscheck=False)
def _tfce_rows(fields, nbr, weight, dh, E, H, two_sided):
    n_batch, n_vox = fields.shape
    out = np.zeros((n_batch, n_vox), np.float32)
    for b in prange(n_batch):  # ty: ignore[not-iterable]
        pos = np.zeros(n_vox)
        _tfce_tail(fields[b], nbr, weight, dh, E, H, pos)
        if two_sided:
            neg = np.zeros(n_vox)
            _tfce_tail(-fields[b], nbr, weight, dh, E, H, neg)
            for v in range(n_vox):
                pos[v] -= neg[v]
        for v in range(n_vox):
            out[b, v] = pos[v]
    return out


def tfce_rows_cpu(fields, nbr, *, dh, E, H, two_sided, weight=None) -> np.ndarray:
    """``[B, V]`` TFCE of ``[B, V]`` float32 maps; ``nbr`` an int ``[V, K]`` table."""
    from fastfuncstuff.processing.numba_kernels import numba_threads

    fields = np.ascontiguousarray(fields, np.float32)
    w = np.ones(fields.shape[1]) if weight is None else np.asarray(weight, np.float64)
    with numba_threads():
        return _tfce_rows(fields, np.ascontiguousarray(nbr, np.int64), w, float(dh), float(E),
                          float(H), bool(two_sided))  # fmt: skip
