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
    classes: Tensor | None = None
    """(6, nz, ny, nx) tissue posteriors in SPM's order (GM, WM, CSF, bone, soft tissue,
    air) for an unstripped head; None for a stripped brain."""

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


def _sibling_classes(path: Path) -> list[Path] | None:
    """``<stem>_c1`` .. ``_c6``: ffs_segment's (and SPM's) tissue maps of an unstripped head."""
    stem = path.name.removesuffix(".gz").removesuffix(".nii")
    paths = [path.with_name(f"{stem}_c{k}.nii.gz") for k in range(1, 7)]
    return paths if all(c.exists() for c in paths) else None


def _brain_from_classes(classes: Tensor) -> Tensor:
    """GM + WM + CSF > 0.5, its largest component, holes filled."""
    from scipy import ndimage as ndi

    b = (classes[:3].sum(0) > 0.5).numpy()
    lab, n = ndi.label(b)
    if n > 1:
        b = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    return torch.from_numpy(ndi.binary_fill_holes(b))


def load_parent(
    path: str | Path, mask: str | Path | None = None, name: str | None = None
) -> Parent:
    """Load a 3-D image (a 4-D one is averaged) and its brain mask.

    The mask is, in order: ``mask``; a sibling ``<stem>_brainmask``/``_mask`` (> 0); the
    brain of sibling tissue maps ``<stem>_c1..c6`` (which also make the parent a head:
    see :class:`Parent`); the nonzero voxels of an already stripped image; else ffs's
    automask."""
    from ..processing.io import load_image

    path = Path(path)
    img, hdr = load_image(path, device=torch.device("cpu"))
    if img.ndim == 4:
        img = img.mean(0)
    img = img.float().nan_to_num_().clamp_min_(0)
    grid = Grid(np.asarray(hdr["affine"], dtype=np.float64), tuple(img.shape))
    cpaths = _sibling_classes(path)
    classes = None
    if cpaths is not None:
        classes = torch.stack(
            [load_image(c, device=torch.device("cpu"))[0].float() for c in cpaths]
        )
        if tuple(classes.shape[1:]) != tuple(img.shape):
            raise ValueError(f"{cpaths[0].name} is not on the grid of {path.name}")
    mpath = Path(mask) if mask is not None else _sibling_mask(path)
    if mpath is not None:
        m, _ = load_image(mpath, device=torch.device("cpu"))
        brain = m > 0
    elif classes is not None:
        brain = _brain_from_classes(classes)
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
        classes=classes,
    )
