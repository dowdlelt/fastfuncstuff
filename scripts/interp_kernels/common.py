"""Resampling arms shared by the scripts here: the prototype kernels plus two controls."""

import numpy as np
import torch

from fastfuncstuff.processing import prefiltered_interp as P
from fastfuncstuff.processing.interp import trilinear_interpolate
from fastfuncstuff.processing.shear import shear_resample

CANDIDATES = ("wsinc5", "heptic", "lanczos5", "omoms3", "omoms5", "kb6")
ARMS = (*CANDIDATES, "fourier", "linear")


def grid(shape):
    """Voxel coordinates ``(4, nz*ny*nx)``, rows x, y, z, 1, float64."""
    k, j, i = np.meshgrid(*(np.arange(n, dtype=np.float64) for n in shape), indexing="ij")
    return np.stack([i.ravel(), j.ravel(), k.ravel(), np.ones(i.size)])


def pull(volume, matrix, arm, points, flat_index=None):
    """``volume`` (nz, ny, nx) sampled where ``matrix`` (output voxel -> source voxel) sends
    ``points``. Fourier runs as shears on the whole grid, so it needs ``flat_index`` instead."""
    if arm == "fourier":
        out = volume
        if not np.allclose(matrix, np.eye(4), atol=1e-6):
            out = shear_resample(volume, torch.as_tensor(matrix), tuple(volume.shape), "fourier")
            assert out is not None, "no shear plan"
        out = out.reshape(-1).to(torch.float32)
        return out if flat_index is None else out[flat_index]
    x, y, z = (torch.as_tensor(c, dtype=torch.float32) for c in (matrix @ points)[:3])
    if arm == "linear":
        return trilinear_interpolate(volume, x, y, z)
    return P.interpolate(volume, x, y, z, arm)
