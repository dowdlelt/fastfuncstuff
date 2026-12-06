"""CIFTI-2 grayordinate files (.dtseries.nii, .dscalar.nii, .dlabel.nii) via nibabel.

A CIFTI file is a NIfTI-2 matrix whose XML header says what each row is: a vertex
of a named surface (cortex left/right, usually the 32k fsLR mesh with the medial
wall left out) or a voxel of a named subcortical structure. The surfaces
themselves are not in the file -- they are separate .surf.gii meshes.

Here a file is held grayordinates-first, ``(n_grayordinates, n_maps)``, the same
orientation as every surface and voxel array in fastfuncstuff, and the cortex can
be scattered onto the full meshes for the surface tools.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

_HEMI = {"CIFTI_STRUCTURE_CORTEX_LEFT": "lh", "CIFTI_STRUCTURE_CORTEX_RIGHT": "rh"}


def is_cifti(path: str | os.PathLike) -> bool:
    name = os.fspath(path).lower()
    return any(
        name.endswith(f".{kind}.nii")
        for kind in ("dtseries", "dscalar", "dlabel", "ptseries", "pscalar", "dconn")
    )


@dataclass
class SurfacePart:
    hemi: str  # "lh" / "rh"
    rows: slice  # the grayordinate rows holding this surface
    vertices: np.ndarray  # which mesh vertex each of those rows is
    n_vertices: int  # the full mesh, medial wall included


@dataclass
class CiftiData:
    data: np.ndarray  # (n_grayordinates, n_maps) float32
    brain_models: object  # nibabel BrainModelAxis: what each row is
    map_axis: object  # SeriesAxis (time), ScalarAxis (named maps) or LabelAxis

    @property
    def n_grayordinates(self) -> int:
        return self.data.shape[0]

    @property
    def tr(self) -> float | None:
        import nibabel as nib

        axis = self.map_axis
        if isinstance(axis, nib.cifti2.cifti2_axes.SeriesAxis) and axis.unit == "SECOND":
            return float(axis.step)
        return None

    def surfaces(self) -> list[SurfacePart]:
        parts = []
        for name, rows, model in self.brain_models.iter_structures():  # ty: ignore[missing-attribute]
            if name in _HEMI:
                parts.append(
                    SurfacePart(
                        _HEMI[name],
                        rows,
                        np.asarray(model.vertex, np.int64),
                        int(model.nvertices[name]),
                    )
                )
        return parts

    def volume_rows(self) -> np.ndarray:
        """Rows that are subcortical voxels (everything that is not a surface vertex)."""
        return np.flatnonzero(self.brain_models.volume_mask)  # ty: ignore[missing-attribute]

    def cortex_on_meshes(self, fill: float = 0.0) -> tuple[np.ndarray, list[dict], np.ndarray]:
        """``(values, bounds, mask)``: the cortex scattered onto the full meshes, one merged array.

        ``bounds`` are per-hemisphere ``{"hemi", "start", "stop"}`` vertex ranges, the
        layout of a merged ffs surface dataset; ``mask`` is True where the file had a
        row (the medial wall is not). Vertices without a row get ``fill``.
        """
        parts = self.surfaces()
        total = sum(p.n_vertices for p in parts)
        out = np.full((total, self.data.shape[1]), fill, np.float32)
        mask = np.zeros(total, bool)
        bounds, at = [], 0
        for p in parts:
            out[at + p.vertices] = self.data[p.rows]
            mask[at + p.vertices] = True
            bounds.append({"hemi": p.hemi, "start": at, "stop": at + p.n_vertices})
            at += p.n_vertices
        return out, bounds, mask

    def rows_from_meshes(self, values: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`cortex_on_meshes` for the surface rows: merged mesh -> rows."""
        values = np.asarray(values)
        out = np.zeros((self.n_grayordinates, *values.shape[1:]), values.dtype)
        at = 0
        for p in self.surfaces():
            out[p.rows] = values[at + p.vertices]
            at += p.n_vertices
        return out


def load_cifti(path: str | os.PathLike) -> CiftiData:
    """Read a dense CIFTI file grayordinates-first, as float32."""
    import nibabel as nib

    img = nib.load(os.fspath(path))
    if not isinstance(img, nib.cifti2.Cifti2Image):
        raise ValueError(f"{path} is not a CIFTI-2 file")
    rows = img.header.get_axis(1)
    if not isinstance(rows, nib.cifti2.cifti2_axes.BrainModelAxis):
        raise ValueError(f"{path}: only dense (grayordinate) CIFTI is supported, not parcellated")
    data = np.asarray(img.get_fdata(dtype=np.float32)).T
    return CiftiData(np.ascontiguousarray(data), rows, img.header.get_axis(0))


def save_cifti_scalars(
    path: str | os.PathLike, data: np.ndarray, like: CiftiData, names: list[str] | None = None
) -> None:
    """Write ``(n_grayordinates[, k])`` maps as a .dscalar.nii on ``like``'s grayordinates."""
    import nibabel as nib

    d = np.asarray(data, np.float32)
    d = d[:, None] if d.ndim == 1 else d
    if d.shape[0] != like.n_grayordinates:
        raise ValueError(f"{d.shape[0]} rows, but the template has {like.n_grayordinates}")
    names = names or [f"map_{i}" for i in range(d.shape[1])]
    axis = nib.cifti2.cifti2_axes.ScalarAxis(names)
    img = nib.cifti2.Cifti2Image(d.T, header=(axis, like.brain_models))
    nib.save(img, os.fspath(path))


def save_cifti_series(
    path: str | os.PathLike, data: np.ndarray, like: CiftiData, tr: float, start: float = 0.0
) -> None:
    """Write ``(n_grayordinates, T)`` as a .dtseries.nii on ``like``'s grayordinates."""
    import nibabel as nib

    d = np.asarray(data, np.float32)
    axis = nib.cifti2.cifti2_axes.SeriesAxis(start, tr, d.shape[1], unit="SECOND")
    img = nib.cifti2.Cifti2Image(d.T, header=(axis, like.brain_models))
    nib.save(img, os.fspath(path))
