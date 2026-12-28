"""Region labels carried over from a template on the sphere, and what each region measures."""

from __future__ import annotations

import numpy as np

from fastfuncstuff.io.freesurfer import NOT_A_REGION

__all__ = ["carry_labels", "region_table", "write_region_stats"]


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


def write_region_stats(
    path, table: dict[int, dict[str, float]], names: list[str], hemi: str, atlas: str
) -> None:
    """Save ``region_table`` in the layout of ``?h.<atlas>.stats``, for programs that read those.

    ``names`` are indexed by label. The curvature columns of FreeSurfer's own file are not
    measured here and are left out.
    """
    table = {k: row for k, row in table.items() if names[k] not in NOT_A_REGION}
    total = [sum(row[k] for row in table.values()) for k in ("vertices", "area")]
    mean = sum(row["thickness"] * row["vertices"] for row in table.values()) / max(total[0], 1)
    columns = ("StructName", "NumVert", "SurfArea", "GrayVol", "ThickAvg", "ThickStd")
    lines = [
        "# Table of cortical region statistics, written by fastfuncstuff",
        f"# hemi {hemi}",
        f"# AnnotationFile ../label/{hemi}.{atlas}.annot",
        f"# Measure Cortex, NumVert, Number of Vertices, {total[0]}, unitless",
        f"# Measure Cortex, WhiteSurfArea, White Surface Total Area, {total[1]:.1f}, mm^2",
        f"# Measure Cortex, MeanThickness, Mean Thickness, {mean:.5f}, mm",
        f"# NTableCols {len(columns)}",
        "# ColHeaders " + " ".join(columns),
    ]
    for label, row in table.items():
        lines.append(
            f"{names[label]:<40}{row['vertices']:>6}{row['area']:>7.0f}{row['volume']:>7.0f}"
            f"{row['thickness']:>7.3f}{row['thickness_sd']:>6.3f}"
        )
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
