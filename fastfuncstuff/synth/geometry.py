"""Grids and rigid maps for synthetic perturbations, in float64 world millimetres.

Kept free of ffs registration code on purpose: the truth a tool is scored against must
not share an implementation (or a convention bug) with the tool, or the error cancels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class Grid:
    """A voxel grid: ``affine`` maps (i, j, k) with i fastest (NIfTI) to world mm;
    ``shape`` is the tensor's (nz, ny, nx)."""

    affine: np.ndarray
    shape: tuple[int, int, int]

    @property
    def spacing(self) -> np.ndarray:
        """Voxel size in mm along i, j, k."""
        return np.linalg.norm(np.asarray(self.affine, dtype=np.float64)[:3, :3], axis=0)

    @property
    def nxyz(self) -> np.ndarray:
        return np.array(self.shape[::-1], dtype=np.float64)

    def world(self, ijk: np.ndarray) -> np.ndarray:
        a = np.asarray(self.affine, dtype=np.float64)
        return ijk @ a[:3, :3].T + a[:3, 3]

    @property
    def centre(self) -> np.ndarray:
        return self.world((self.nxyz - 1) / 2)

    def resized(self, voxel_mm) -> Grid:
        """Same orientation, centre and (to the nearest voxel) field of view at a new voxel size."""
        a = np.asarray(self.affine, dtype=np.float64)
        sp = self.spacing
        new = np.broadcast_to(np.asarray(voxel_mm, dtype=np.float64), (3,)).copy()
        n = np.maximum(1, np.round(self.nxyz * sp / new)).astype(int)
        lin = a[:3, :3] / sp * new
        origin = self.centre - lin @ ((n - 1) / 2)
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = lin, origin
        return Grid(out, (int(n[2]), int(n[1]), int(n[0])))

    def slab(self, axis: int, keep: float, offset: float = 0.0) -> Grid:
        """Keep a fraction ``keep`` of voxel axis ``axis`` (0=i, 1=j, 2=k), its centre moved
        by ``offset`` of the full extent: a partial-coverage acquisition."""
        n = self.nxyz.astype(int)
        m = max(1, int(round(n[axis] * keep)))
        start = int(round((n[axis] - m) / 2 + offset * n[axis]))
        start = min(max(start, 0), n[axis] - m)
        a = np.asarray(self.affine, dtype=np.float64).copy()
        a[:3, 3] = a[:3, 3] + a[:3, axis] * start
        n[axis] = m
        return Grid(a, (int(n[2]), int(n[1]), int(n[0])))

    def tilted(self, pitch_deg: float, roll_deg: float, centre_mm) -> Grid:
        """The grid turned about world x (pitch) then world y (roll) through ``centre_mm``:
        a double-oblique acquisition, whose header says so."""
        r = rotation_matrix([0.0, roll_deg, 0.0]) @ rotation_matrix([pitch_deg, 0.0, 0.0])
        a = np.asarray(self.affine, dtype=np.float64).copy()
        c = np.asarray(centre_mm, dtype=np.float64)
        out = np.eye(4)
        out[:3, :3] = r @ a[:3, :3]
        out[:3, 3] = r @ (a[:3, 3] - c) + c
        return Grid(out, self.shape)

    def plane_axis(self, plane: str) -> int:
        """The voxel axis (0=i, 1=j, 2=k) a slab of ``plane`` is thin along: the one most
        nearly along world z (axial), y (coronal) or x (sagittal), whatever the orientation."""
        world = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
        a = np.asarray(self.affine, dtype=np.float64)[:3, :3] / self.spacing
        return int(np.argmax(np.abs(a[world])))

    def section(self, planes: str, keep: float, offset: float = 0.0) -> Grid:
        """Slabs of ``keep`` in each of ``planes`` (``axial``, ``coronal``, ``sagittal``,
        joined by ``+``): a partial-coverage acquisition, or a corner block of several."""
        g = self
        for plane in planes.split("+"):
            g = g.slab(self.plane_axis(plane.strip()), keep, offset)
        return g

    def ijk(self, z0: int, z1: int, device: torch.device, dtype=torch.float32) -> Tensor:
        """(z1 - z0, ny, nx, 3) voxel coordinates (i, j, k) of slices z0:z1."""
        nz, ny, nx = self.shape
        k = torch.arange(z0, z1, device=device, dtype=dtype)
        j = torch.arange(ny, device=device, dtype=dtype)
        i = torch.arange(nx, device=device, dtype=dtype)
        kk, jj, ii = torch.meshgrid(k, j, i, indexing="ij")
        return torch.stack((ii, jj, kk), dim=-1)

    def header(self, affine: np.ndarray | None = None) -> dict:
        """A ``load_image``-style header dict, optionally claiming a different affine
        (a header-only perturbation: the data stay put, the header lies)."""
        import nibabel as nib

        # As a NIfTI file stores it: 3e-6 mm of rounding turned a 1.6 mm fit into a 9 mm one
        # (a 25% slab), so a case in memory and its -save_cases files were different cases.
        aff = np.asarray(self.affine if affine is None else affine, dtype=np.float32)
        aff = aff.astype(np.float64)
        hdr = nib.Nifti1Header()
        hdr.set_data_shape(self.shape[::-1])
        hdr.set_data_dtype(np.float32)
        hdr.set_sform(aff, code=1)
        hdr.set_qform(aff, code=1)
        hdr.set_xyzt_units("mm", "sec")
        return {"affine": aff.copy(), "header": hdr}


def rotation_matrix(rotvec_deg: np.ndarray) -> np.ndarray:
    """Rodrigues: rotation by |v| degrees about v."""
    v = np.radians(np.asarray(rotvec_deg, dtype=np.float64))
    th = float(np.linalg.norm(v))
    if th == 0.0:
        return np.eye(3)
    k = v / th
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * kx @ kx


def rigid(rotvec_deg, shift_mm, centre_mm) -> np.ndarray:
    """4x4 world map p -> R (p - c) + c + t."""
    r = rotation_matrix(rotvec_deg)
    c = np.asarray(centre_mm, dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = c - r @ c + np.asarray(shift_mm, dtype=np.float64)
    return m


def random_direction(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(3)
    return v / np.linalg.norm(v)


def random_rigid(
    rng: np.random.Generator, rot_deg: float, shift_mm: float, centre_mm
) -> np.ndarray:
    """A rigid move of exactly ``rot_deg`` about a random axis through ``centre_mm`` and a
    ``shift_mm`` translation in a random direction: magnitudes are what a sweep controls."""
    return rigid(rot_deg * random_direction(rng), shift_mm * random_direction(rng), centre_mm)
