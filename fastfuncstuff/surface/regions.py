"""Region labels carried over from a template on the sphere, and what each region measures."""

from __future__ import annotations

import numpy as np

__all__ = ["carry_labels", "region_table"]


def carry_labels(
    sphere: np.ndarray, template_sphere: np.ndarray, template_labels: np.ndarray
) -> np.ndarray:
    """(V,) label of the template vertex nearest to each vertex, on aligned spheres.

    Both are ``?h.sphere.reg`` surfaces, of any radius.
    """
    from scipy.spatial import KDTree

    if len(template_sphere) != len(template_labels):
        raise ValueError(
            f"{len(template_labels)} labels for a template of {len(template_sphere)} vertices"
        )

    def unit(x):
        x = np.asarray(x, np.float64)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    return np.asarray(template_labels)[KDTree(unit(template_sphere)).query(unit(sphere))[1]]


def region_table(
    labels: np.ndarray, area: np.ndarray, volume: np.ndarray, thickness: np.ndarray
) -> dict[int, dict[str, float]]:
    """Per label: vertices, white area (mm^2), gray volume (mm^3), thickness mean and SD (mm).

    Thickness counts every vertex alike. Negative labels are left out.
    """
    labels = np.asarray(labels)
    out = {}
    for label in np.unique(labels[labels >= 0]):
        at = labels == label
        out[int(label)] = {
            "vertices": int(at.sum()),
            "area": float(area[at].sum()),
            "volume": float(volume[at].sum()),
            "thickness": float(thickness[at].mean()),
            "thickness_sd": float(thickness[at].std()),
        }
    return out
