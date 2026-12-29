"""The places a finder lists, put back on the brain: each slice clean, and again with the surfaces."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from fastfuncstuff.surface.mesh import MeshTopology, vertex_normals

_HALF_MM = 10.0
_PIXELS = 400  # sharp voxels are drawn by repeating them, so only the edges between them need this
_SEEN_FROM = ("the side", "the front", "above")
WHITE, BEFORE, AFTER = "#ffd92e", "#00c8ff", "#3dff5c"


@dataclass
class Place:
    title: str
    vertex: int
    white: np.ndarray
    pial: np.ndarray
    topo: MeshTopology
    mended: np.ndarray | None = None


def cut(vertices: np.ndarray, faces: np.ndarray, axis: int, at: float) -> np.ndarray:
    """Where a mesh meets the plane ``axis = at``: ``(segments, 2, 3)``."""
    # A hair to one side, so that no vertex lies in the plane itself.
    d = vertices[:, axis] - at - 1e-6
    side = d[faces] < 0
    crossed = faces[side.any(1) & ~side.all(1)]
    ends = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = crossed[:, i], crossed[:, j]
        through = (d[a] < 0) != (d[b] < 0)
        share = np.where(through, d[a] / np.where(through, d[a] - d[b], 1), np.nan)[:, None]
        ends.append(vertices[a] + share * (vertices[b] - vertices[a]))
    ends = np.stack(ends, 1)
    # Every triangle a plane passes through is entered by one edge and left by another.
    return ends[~np.isnan(ends[..., 0])].reshape(-1, 2, 3)


def draw_places(
    places: Sequence[Place], scan: np.ndarray, affine: np.ndarray, path: str | Path
) -> None:
    """One row a place, two slices square to the surface there, each clean and with its lines."""
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    high = 4.4 * len(places) + 0.5
    fig = Figure(figsize=(16.6, high), facecolor="#111")
    rows = fig.subplots(len(places), 4, squeeze=False)
    inv = np.linalg.inv(affine)
    grid = np.linspace(-_HALF_MM, _HALF_MM, _PIXELS)
    for row, p in zip(rows, places, strict=True):
        middle = p.pial[p.vertex]
        out = vertex_normals(p.pial, p.topo)
        near = np.linalg.norm(p.pial - middle, axis=1) < _HALF_MM * 1.5
        # White matter just under the surface is as bright as a slice needs to show.
        inside = (p.white - out)[near] @ inv[:3, :3].T + inv[:3, 3]
        top = float(np.median(ndimage.map_coordinates(scan, inside.T, order=1)))
        about = out[np.linalg.norm(p.pial - middle, axis=1) < 5].mean(0)
        for m, axis in enumerate(np.argsort(np.abs(about))[:2]):
            x, y = (k for k in range(3) if k != axis)
            at = np.empty((_PIXELS, _PIXELS, 3))
            at[..., axis] = middle[axis]
            at[..., x], at[..., y] = np.meshgrid(middle[x] + grid, middle[y] + grid)
            voxels = np.moveaxis(at @ inv[:3, :3].T + inv[:3, 3], -1, 0)
            picture = ndimage.map_coordinates(scan, voxels, order=0)
            extent = tuple(middle[k] + s * _HALF_MM for k in (x, y) for s in (-1, 1))
            for lined in (False, True):
                a = row[2 * m + lined]
                a.imshow(
                    picture, cmap="gray", vmin=0, vmax=max(top, 1e-3), origin="lower",
                    extent=extent, interpolation="nearest",
                )  # fmt: skip
                a.axis("off")
                if not lined:
                    a.set_title(
                        f"{p.title}, from {_SEEN_FROM[axis]}", color="w", loc="left", fontsize=11
                    )
                    continue
                for v, colour in ((p.white, WHITE), (p.pial, BEFORE), (p.mended, AFTER)):
                    if v is not None:
                        lines = cut(v, p.topo.faces, int(axis), middle[axis])[:, :, (x, y)]
                        a.add_collection(LineCollection(list(lines), colors=colour, linewidths=1.6))
                a.set_xlim(extent[:2])
                a.set_ylim(extent[2:])
    key = "yellow: white surface    blue: pial as it was"
    if any(p.mended is not None for p in places):
        key += "    green: pial mended"
    fig.text(0.004, 1 - 0.27 / high, key, color="w", fontsize=12)
    fig.subplots_adjust(
        left=0.003, right=0.997, top=1 - 0.62 / high, bottom=0.03 / high, wspace=0.015, hspace=0.075
    )
    fig.savefig(path, dpi=70, facecolor="#111")


__all__ = ["Place", "cut", "draw_places"]
