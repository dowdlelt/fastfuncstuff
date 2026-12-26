"""Spatial blurring of a 4-D series: whole-volume, or confined to a mask (ffs_util_blur).

Three blurs, chosen by whether there is a mask and how it should be respected:

* no mask -- a separable Gaussian over the whole grid (:func:`utils.gaussian_blur_3d`);
  ``kernel="afni"`` is 3dmerge -1blur_fwhm to float rounding.
* ``inmask="diffuse"`` -- 3dBlurInMask: explicit diffusion between in-mask neighbours
  (:func:`stats.smooth3d.diffuse_in_mask`). Signal never crosses the mask's edge, so a
  thin or folded mask (a cortical ribbon) blurs along its shape.
* ``inmask="gauss"`` -- the Gaussian of the masked data divided by the Gaussian of the
  mask: an average of in-mask voxels only, weighted by distance in a straight line.
  Exactly the requested Gaussian deep inside the mask, but it reaches across a gap
  in the mask (from one bank of a sulcus to the other) that diffusion would go round.
"""

from __future__ import annotations

import numpy as np
import torch
from tqdm.auto import tqdm

from ..memory import get_available_memory
from ..stats.smooth3d import diffuse_in_mask
from ..utils import cpu_if_mps, gaussian_blur_3d


def blur_4d(
    data: np.ndarray,
    voxel_mm: tuple[float, float, float],
    fwhm_xyz: tuple[float, float, float],
    *,
    mask: np.ndarray | None = None,
    inmask: str = "diffuse",
    kernel: str = "afni",
    preserve: bool = False,
    device: torch.device,
    verbose: bool = False,
) -> np.ndarray:
    """``data`` ``(X, Y, Z, T)`` float32 blurred to ``fwhm_xyz`` mm along the grid's axes.

    With a mask, voxels outside it come out 0, or as they went in with ``preserve``
    (3dBlurInMask -preserve). Returns a new float32 array.
    """
    if inmask not in ("diffuse", "gauss"):
        raise ValueError(f"inmask must be 'diffuse' or 'gauss', got {inmask!r}")
    if data.ndim != 4:
        raise ValueError(f"expected (X, Y, Z, T), got shape {data.shape}")
    if mask is not None and mask.shape != data.shape[:3]:
        raise ValueError(f"mask {mask.shape} does not match the data's grid {data.shape[:3]}")
    data = np.asarray(data, dtype=np.float32)
    if mask is None:
        return gaussian_blur_3d(data, fwhm_xyz, voxel_mm, device=device, verbose=False,
                                kernel=kernel)  # fmt: skip
    m = mask.astype(bool)
    if inmask == "gauss":
        num = gaussian_blur_3d(data * m[..., None], fwhm_xyz, voxel_mm, device=device,
                               verbose=False, kernel=kernel)  # fmt: skip
        den = gaussian_blur_3d(m[..., None].astype(np.float32), fwhm_xyz, voxel_mm,
                               device=device, verbose=False, kernel=kernel)[..., 0]  # fmt: skip
        out = np.divide(num, np.maximum(den, 1e-6)[..., None], out=num)
        # broadcast, not out[~m]: boolean indexing a 4-D array took seconds on a 7T run
        if preserve:
            np.copyto(out, data, where=~m[..., None])
        else:
            out *= m[..., None]
        return out
    return _diffuse_series(data, m, fwhm_xyz, voxel_mm, preserve, device, verbose)


def _diffuse_on(device, data, m, fwhm_xyz, voxel_mm) -> np.ndarray:
    """The compiled one-pass kernels: 0 outside the mask."""
    if device.type == "mps":
        from ..metal_kernels import diffuse_in_mask_metal

        return diffuse_in_mask_metal(data, m, fwhm_xyz, voxel_mm)
    from .numba_kernels import diffuse_in_mask_cpu

    return diffuse_in_mask_cpu(data, m, fwhm_xyz, voxel_mm)


def _diffuse_series(data, m, fwhm_xyz, voxel_mm, preserve, device, verbose) -> np.ndarray:
    device = cpu_if_mps(device, "masked_blur", m.size)
    if device.type in ("cpu", "mps"):
        out = _diffuse_on(device, data, m, fwhm_xyz, voxel_mm)
        if preserve:
            np.copyto(out, data, where=~m[..., None])
        return out
    nt = data.shape[3]
    out = np.empty_like(data, order="F" if data.flags.f_contiguous else "C")
    vol_bytes = int(np.prod(data.shape[:3])) * 4
    # the slab, the step's copy, one axis's flux and the pair weights, with room to spare
    chunk = int(max(1, min(nt, get_available_memory(device) // max(6 * vol_bytes, 1))))
    mask_t = torch.from_numpy(m).to(device)
    starts = range(0, nt, chunk)
    for t0 in tqdm(starts, desc="  Diffusing", unit="block", leave=True,
                   disable=not verbose or len(starts) < 2):  # fmt: skip
        t1 = min(t0 + chunk, nt)
        blk = data[..., t0:t1]
        if not blk.flags.writeable:  # torch will not wrap read-only memory (a memmap)
            blk = blk.copy(order="K")
        x = torch.from_numpy(blk).to(device)
        y = diffuse_in_mask(x, mask_t, fwhm_xyz, voxel_mm)  # 0 outside the mask
        if preserve:
            y = torch.where(mask_t[..., None], y, x)
        dest = torch.from_numpy(out[..., t0:t1])
        if y.stride() != dest.stride():  # transpose on the device, not in the download
            y = torch.empty_strided(dest.shape, dest.stride(), dtype=y.dtype,
                                    device=y.device).copy_(y)  # fmt: skip
        dest.copy_(y)
    return out
