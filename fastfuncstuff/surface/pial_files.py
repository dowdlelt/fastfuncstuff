"""The files of a finished FreeSurfer subject that come from its pial surface, after a mend.

Each takes over only the change: what the old and the new pial surface differ by is measured the
same way on both, and added to what the file says. So every vertex and voxel away from a mended
patch keeps FreeSurfer's own number, and no step of FreeSurfer has to run again.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.freesurfer import read_geometry, read_label, read_morph_data, write_morph_data
from scipy import sparse

from fastfuncstuff.io.freesurfer import write_surface_like
from fastfuncstuff.surface.mesh import MeshTopology, vertex_areas, vertex_normals
from fastfuncstuff.surface.voxelize import winding_number

#: Surfaces halfway between white and pial, by the names other tools give them (``fiducial`` is
#: pycortex's and autoflatten's, the other two are deepRetinotopy's).
HALFWAY = ("fiducial", "midthickness", "graymid")
_RIBBON = {"lh": 3, "rh": 42}
_WHITE = (2, 41)
#: Label volumes in which cortex is named by its hemisphere alone or by region.
_LABELS = ("aseg", "aparc+aseg", "aparc.a2009s+aseg", "aparc.DKTatlas+aseg", "wmparc")
_REGIONS = ((1000, 3000), (11100, 13100))
_AVERAGES = 10  # rounds over the neighbours that FreeSurfer's curvature maps have had


def vertex_volumes(white: np.ndarray, pial: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Cortex per vertex, mm3: a third of every wedge between its white and its pial triangles.

    A wedge is cut into three tetrahedra, which is exact, where area times thickness is not
    (Winkler et al. 2018, Cerebral Cortex).
    """
    (a, b, c), (x, y, z) = (np.moveaxis(v[faces].astype(np.float64), 1, 0) for v in (white, pial))
    wedge = np.zeros(len(faces))
    for p, q, r, s in ((a, b, c, x), (x, y, z, b), (x, z, c, b)):
        wedge += np.abs(np.einsum("ij,ij->i", np.cross(q - p, r - p), s - p)) / 6
    return np.bincount(faces.ravel(), np.repeat(wedge / 3, 3), minlength=len(white))


def mean_curvature(v: np.ndarray, topo: MeshTopology) -> np.ndarray:
    """Mean curvature per vertex, 1/mm, positive in a sulcus, averaged over near neighbours.

    From a quadric fitted to the neighbours and theirs in the tangent plane. Edge angles over
    vertex area would be simpler, but blow up on the tiny triangles deep in a pial sulcus.
    """
    near = (topo.adjacency() > 0).astype(np.float64)
    around = (near + near @ near).tocoo()
    apart = around.row != around.col
    i, j = around.row[apart], around.col[apart]
    n = vertex_normals(v, topo)
    first = np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    first /= np.maximum(np.linalg.norm(first, axis=1), 1e-12)[:, None]
    way = v[j].astype(np.float64) - v[i]
    x, y, z = (np.einsum("ij,ij->i", way, k[i]) for k in (first, np.cross(n, first), n))
    terms = np.stack([x * x / 2, x * y, y * y / 2])
    size = len(v)
    lhs, rhs = np.empty((size, 3, 3)), np.empty((size, 3))
    for a in range(3):
        rhs[:, a] = np.bincount(i, terms[a] * z, minlength=size)
        for b in range(3):
            lhs[:, a, b] = np.bincount(i, terms[a] * terms[b], minlength=size)
    fit = np.linalg.solve(lhs + 1e-9 * np.eye(3), rhs[..., None])[..., 0]
    h = (fit[:, 0] + fit[:, 2]) / 2
    near = near + sparse.identity(size)
    near = sparse.diags(1 / np.asarray(near.sum(1)).ravel()) @ near
    for _ in range(_AVERAGES):
        h = near @ h
    return h


def update_maps(
    subject: Path, hemi: str, white: np.ndarray, old: np.ndarray, new: np.ndarray, topo
) -> list[str]:
    """Bring the per-vertex files of ``subject`` along; surfaces in the frame of its files."""
    surf, faces = subject / "surf", topo.faces
    wide = vertex_areas(new, faces) - vertex_areas(old, faces)
    change = {
        "area.pial": lambda: wide,
        "area.mid": lambda: wide / 2,
        "volume": lambda: vertex_volumes(white, new, faces) - vertex_volumes(white, old, faces),
        "curv.pial": lambda: mean_curvature(new, topo) - mean_curvature(old, topo),
    }
    done = []
    for name, by in change.items():
        path = surf / f"{hemi}.{name}"
        if not path.exists():
            continue
        was, by = read_morph_data(path), by()
        if name == "volume":  # FreeSurfer keeps it 0 outside cortex
            held = np.zeros(len(was), bool)
            held[read_label(subject / "label" / f"{hemi}.cortex.label")] = True
            by = np.where(held, by, 0)
        if name != "curv.pial":
            by = np.maximum(by, -was)
        _replace(path, lambda p, x=was + by: write_morph_data(p, x, len(faces)))
        done.append(path.name)
    for name in HALFWAY:
        path = surf / f"{hemi}.{name}"
        if path.exists() and len(was := read_geometry(path)[0]) == len(new):
            _replace(path, lambda p, x=was + (new - old) / 2, q=path: write_surface_like(p, q, x))
            done.append(path.name)
    return done


def update_volumes(
    subject: Path, sides: Sequence[tuple[str, np.ndarray, np.ndarray, np.ndarray]]
) -> list[str]:
    """Take what a mended pial surface no longer holds out of the ribbon and the label volumes.

    ``sides`` are ``(hemi, old pial, new pial, faces)`` in scanner mm. Cerebellum that a pial
    surface had run into gets its label back from ``aseg.presurf.mgz``, as FreeSurfer would do.
    """
    mri = subject / "mri"
    ribbon = mri / "ribbon.mgz"
    if not ribbon.exists():
        return []
    image = nib.load(ribbon)
    was = np.asarray(image.dataobj)
    gone = {}
    for hemi, old, new, faces in sides:
        inside = [winding_number(v, faces, image.affine, was.shape) > 0 for v in (old, new)]
        gone[hemi] = inside[0] & ~inside[1] & (was == _RIBBON[hemi])
    left = np.any(list(gone.values()), axis=0)
    early = np.zeros(int(left.sum()), np.int64)
    if (path := mri / "aseg.presurf.mgz").exists():
        labels = np.asarray(nib.load(path).dataobj)
        if labels.shape == was.shape:
            early = labels[left].astype(np.int64)
            early[np.isin(early, (*_RIBBON.values(), *_WHITE))] = 0
    done = []
    for name in ("ribbon", *_LABELS):
        path = mri / f"{name}.mgz"
        if not path.exists():
            continue
        image = nib.load(path)
        labels = np.asarray(image.dataobj).copy()
        if labels.shape != was.shape:
            continue
        # Of either hemisphere: where the two pial surfaces overlapped, ribbon and labels may differ.
        at = labels[left].astype(np.int64)
        cortex = np.isin(at, list(_RIBBON.values()))
        for low, high in _REGIONS:
            cortex |= (at >= low) & (at < high)
        labels[left] = np.where(cortex, 0 if name == "ribbon" else early, at)
        _save_like(path, image, labels)
        done.append(path.name)
    for hemi, g in gone.items():
        path = mri / f"{hemi}.ribbon.mgz"
        if path.exists():
            image = nib.load(path)
            _save_like(path, image, np.where(g, 0, np.asarray(image.dataobj)))
            done.append(path.name)
    return done


def _save_like(path: Path, image, data: np.ndarray) -> None:
    new = nib.MGHImage(data.astype(image.get_data_dtype()), image.affine, image.header)
    _replace(path, lambda p: nib.save(new, p))


def _replace(path: Path, write) -> None:
    """Write beside ``path`` and swap: a link in the copy may point into the original subject."""
    fresh = path.with_name(f"new.{path.name}")
    write(fresh)
    fresh.replace(path)


__all__ = ["HALFWAY", "mean_curvature", "update_maps", "update_volumes", "vertex_volumes"]
