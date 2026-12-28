"""How good a placed surface is: its faults, its distance to another one, its thickness."""

from __future__ import annotations

import numpy as np

from fastfuncstuff.surface.crossing import crossing_faces, folded_faces
from fastfuncstuff.surface.mesh import MeshTopology, vertex_normals
from fastfuncstuff.surface.voxelize import MeshDistance

__all__ = ["compare_surfaces", "gray_volume", "surface_faults", "thickness"]


def surface_faults(vertices: np.ndarray, faces: np.ndarray) -> dict[str, int]:
    """Counts of faces that cross another face and of faces folded over."""
    return {
        "crossing": int(crossing_faces(vertices, faces).sum()),
        "folded": int(folded_faces(vertices, faces).sum()),
    }


def _to_surface(points: np.ndarray, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    d = MeshDistance(np.asarray(vertices, np.float64), faces)
    return np.asarray(d(np.asarray(points, np.float64)).distance)


def compare_surfaces(
    vertices: np.ndarray, reference: np.ndarray, faces: np.ndarray, keep: np.ndarray | None = None
) -> dict[str, float]:
    """Distance (mm) from each vertex to the other surface, both ways, over ``keep``.

    ``same_*`` is the distance between vertices of the same number: larger, since a vertex
    may sit elsewhere on the same surface.
    """
    keep = np.ones(len(vertices), bool) if keep is None else np.asarray(keep, bool)
    there = _to_surface(vertices[keep], reference, faces)
    back = _to_surface(reference[keep], vertices, faces)
    same = np.linalg.norm(np.asarray(vertices, float) - reference, axis=1)[keep]
    out = {}
    for name, d in (("", np.concatenate([there, back])), ("same_", same)):
        for label, q in (("median", 50), ("p90", 90), ("p99", 99)):
            out[name + label] = float(np.percentile(d, q))
    return out


def thickness(white: np.ndarray, pial: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(V,) mm: distance to the closest vertex of the other surface, averaged both ways.

    Fischl & Dale 2000. Only vertices that face the same way count: across a thin gyrus or a
    narrow sulcus the closest one belongs to another piece of cortex.
    """
    topo = MeshTopology.from_faces(faces, len(white))
    white, pial = np.asarray(white, np.float64), np.asarray(pial, np.float64)
    nw, np_ = vertex_normals(white, topo), vertex_normals(pial, topo)
    return 0.5 * (_to_facing(white, nw, pial, np_) + _to_facing(pial, np_, white, nw))


def _to_facing(points, normals, others, other_normals) -> np.ndarray:
    """Distance from each point to the closest of ``others`` with a normal within 90 degrees."""
    from scipy.spatial import KDTree

    tree = KDTree(others)
    out = np.full(len(points), np.nan)
    left = np.arange(len(points))
    for k in (8, 64, 512):
        k = min(k, len(others))
        d, i = tree.query(points[left], k=k)
        same = np.einsum("vkj,vj->vk", other_normals[i], normals[left]) > 0
        got = same.any(axis=1)
        out[left[got]] = d[got, same[got].argmax(axis=1)]
        left = left[~got]
        if not len(left):
            return out
    out[left] = tree.query(points[left])[0]  # nothing around faces that way: a knot
    return out


def gray_volume(white: np.ndarray, pial: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """(V,) mm^3 of gray matter at each vertex, a third of each wedge around it.

    The wedge between a white triangle and its pial one is cut into three tetrahedra, whose
    volumes count without their sign (Winkler et al. 2018).
    """
    a, b, c = np.moveaxis(np.asarray(white, np.float64)[faces], 1, 0)
    p, q, r = np.moveaxis(np.asarray(pial, np.float64)[faces], 1, 0)

    def tetra(o, x, y, z):
        return np.abs(np.einsum("ij,ij->i", np.cross(x - o, y - o), z - o)) / 6.0

    wedge = tetra(p, a, b, c) + tetra(p, q, r, b) + tetra(p, r, b, c)
    return np.bincount(np.asarray(faces).ravel(), np.repeat(wedge / 3.0, 3), len(white))
