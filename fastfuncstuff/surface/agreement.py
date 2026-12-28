"""How good a placed surface is: its faults, its distance to another one, its thickness."""

from __future__ import annotations

import numpy as np

from fastfuncstuff.surface.crossing import crossing_faces, folded_faces
from fastfuncstuff.surface.voxelize import MeshDistance

__all__ = ["compare_surfaces", "surface_faults", "thickness"]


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
