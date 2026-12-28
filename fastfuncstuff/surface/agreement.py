"""How good a placed surface is: its faults, its distance to another one, its thickness."""

from __future__ import annotations

import numpy as np

from fastfuncstuff.surface.crossing import crossing_faces, folded_faces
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
    """(V,) mm: mean of white-to-pial and pial-to-white closest distances (Fischl & Dale 2000)."""
    return 0.5 * (_to_surface(white, pial, faces) + _to_surface(pial, white, faces))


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
