"""Parents: real images whose geometry is the truth every synthetic pair is built from."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .geometry import Grid


@dataclass
class Parent:
    name: str
    image: Tensor  # (nz, ny, nx) float32, CPU, scaled so the brain's 99th percentile is 1
    grid: Grid
    mask: Tensor  # (nz, ny, nx) bool brain
    sha: str  # first 16 hex of the image file's sha256: a recipe names its exact parent

    @property
    def centre(self) -> np.ndarray:
        """World centroid of the brain: rotations are about it, as a head turns."""
        kji = torch.nonzero(self.mask).double().mean(0).numpy()
        return self.grid.world(kji[::-1])


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _sibling_mask(path: Path) -> Path | None:
    stem = path.name.removesuffix(".gz").removesuffix(".nii")
    # Not _seg: a segmentation can be a label map of part of the brain (NIREP16's _seg is
    # its cortical labels, ~half the brain), and as a "brain mask" it inverted contrast in
    # the cortex alone and scored warps over grey matter only.
    for suffix in ("_brainmask", "_mask"):
        cand = path.with_name(f"{stem}{suffix}.nii.gz")
        if cand.exists():
            return cand
    return None


def load_parent(
    path: str | Path, mask: str | Path | None = None, name: str | None = None
) -> Parent:
    """Load a 3-D image (a 4-D one is averaged) and its brain mask.

    The mask is, in order: ``mask``; a sibling ``<stem>_brainmask``/``_mask`` (> 0); the
    nonzero voxels of an already stripped image; else ffs's automask."""
    from ..processing.io import load_image

    path = Path(path)
    img, hdr = load_image(path, device=torch.device("cpu"))
    if img.ndim == 4:
        img = img.mean(0)
    img = img.float().nan_to_num_().clamp_min_(0)
    grid = Grid(np.asarray(hdr["affine"], dtype=np.float64), tuple(img.shape))
    mpath = Path(mask) if mask is not None else _sibling_mask(path)
    if mpath is not None:
        m, _ = load_image(mpath, device=torch.device("cpu"))
        brain = m > 0
    elif (img == 0).float().mean() > 0.3:
        brain = img > 0
    else:
        from ..processing.mask import automask

        brain = automask(img, device=torch.device("cpu")).bool()
    v = img[brain]
    scale = float(v.kthvalue(max(1, int(0.99 * v.numel()))).values) if v.numel() else 1.0
    return Parent(
        name=name or path.name.removesuffix(".gz").removesuffix(".nii"),
        image=img / max(scale, 1e-12),
        grid=grid,
        mask=brain.cpu(),
        sha=_sha(path),
    )
