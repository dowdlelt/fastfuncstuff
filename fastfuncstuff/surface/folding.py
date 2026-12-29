"""The inflated surface, folding measures, and a first turn of its sphere onto a template's.

What :mod:`surface.spherewarp` needs to line a new sphere up with fsaverage: how deep in
a sulcus each vertex lies, how sharply the surface bends there, and a rough start.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import KDTree

from fastfuncstuff.surface.reel import Watch


def _normals(x: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Normals weighted by area, facing out when the triangles do."""
    t = x[faces]
    c = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n = np.stack(
        [np.bincount(faces.ravel(), np.repeat(c[:, k], 3), len(x)) for k in range(3)], axis=1
    )
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _area(x: np.ndarray, faces: np.ndarray) -> float:
    t = x[faces]
    return 0.5 * float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


def _neighbour_mean(faces: np.ndarray, n: int) -> csr_matrix:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a = csr_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=(n, n))
    count = np.maximum(np.asarray(a.sum(1)).ravel(), 1)
    return csr_matrix((a.data / np.repeat(count, np.diff(a.indptr)), a.indices, a.indptr), a.shape)


def inflate(
    vertices: np.ndarray, faces: np.ndarray, steps: int = 400, watch: Watch | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The inflated surface, and how deep in a sulcus each vertex lay, in mm.

    Every step moves each vertex to the mean of its neighbours. Depth is the distance
    travelled along the normal on the way (Fischl, Sereno & Dale 1999, eq. 9): positive in
    sulci, which move out, negative on gyri, mean zero. The inflated surface is scaled
    back to the area of the original, centred on zero, and has the same vertices.
    ``watch`` is shown every step, which shrinks until then.
    """
    x = np.asarray(vertices, np.float32)
    x = x - x.mean(0)
    f = np.asarray(faces, np.int64)
    mean = _neighbour_mean(f, len(x))
    area = _area(x, f)
    depth = np.zeros(len(x))
    normal = _normals(x, f)
    for i in range(steps):
        new = np.asarray(mean @ x)
        depth += ((new - x) * normal).sum(1)
        x = new
        if watch is not None:
            watch(x)
        if i % 5 == 4:
            normal = _normals(x, f)
    # Scaled at the end only: growing on the way moves every vertex out along its normal,
    # by far more than the folds do, and the depth was then unrelated to the sulci.
    x = (x - x.mean(0)) * np.float32(np.sqrt(area / _area(x, f)))
    return x, (depth - depth.mean()).astype(np.float32)


def mean_curvature(vertices: np.ndarray, faces: np.ndarray, smooth: int = 5) -> np.ndarray:
    """Mean curvature in 1/mm from the cotangent formula, positive in sulci.

    ``smooth`` averagings over the neighbours take out the noise of single triangles.
    """
    x = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    pull = np.zeros_like(x)
    area = np.zeros(len(x))
    for k in range(3):
        o, a, b = f[:, k], f[:, (k + 1) % 3], f[:, (k + 2) % 3]
        u, w = x[a] - x[o], x[b] - x[o]
        double = np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-9)
        cot = (u * w).sum(1) / double
        d = cot[:, None] * (x[b] - x[a])
        for c in range(3):
            pull[:, c] += np.bincount(a, d[:, c], len(x)) - np.bincount(b, d[:, c], len(x))
        area += np.bincount(o, double / 6, len(x))
    h = (pull * _normals(x, f)).sum(1) / (4 * np.maximum(area, 1e-3))
    mean = _neighbour_mean(f, len(x))
    for _ in range(smooth):
        h = mean @ h
    return np.asarray(h, np.float32)


def turn_onto(
    vertices: np.ndarray,
    sphere: np.ndarray,
    template_vertices: np.ndarray,
    template_sphere: np.ndarray,
) -> np.ndarray:
    """The rotation ``(3, 3)`` with ``sphere @ rotation.T`` near the template's sphere.

    Both brains are centred and scaled to one size, each vertex is paired with the nearest
    template vertex, and the rotation that best joins the pairs on the sphere is returned.
    Both brains must be in the usual scanner axes; it is a start within some degrees.
    """
    v, t = np.asarray(vertices, np.float64), np.asarray(template_vertices, np.float64)
    v, t = (v - v.mean(0)) / v.std(0), (t - t.mean(0)) / t.std(0)
    near = KDTree(t).query(v[::7])[1]
    a = np.asarray(sphere, np.float64)[::7]
    b = np.asarray(template_sphere, np.float64)[near]
    u, _, vt = np.linalg.svd(b.T @ a)
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
