"""Acquire a parent image onto a target grid through a known transform, then degrade it.

Both images of a pair are *acquired* the same way: each target voxel averages an
n x n x n lattice of samples of the parent across the voxel's own extent (a box point
spread, at least 2 per axis), through the transform. Two consequences, both deliberate:

- No side is an untouched copy of the parent. A base taken straight off the parent grid
  next to a resampled source is the asymmetry that made a source blur look like
  deformation (qwarp, 12-13).
- The generator's kernel is not a registration tool's kernel. moco truth built its
  motion from FFT shears and a Fourier resampler then looked best for matching the
  generator, not the data; a voxel-box integral of a finer parent is an acquisition,
  and no ffs interpolator is one.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from .. import memory
from .geometry import Grid


def _lattice(target: Grid, parent: Grid, sub: int | None, device) -> Tensor:
    """Sub-voxel offsets (in target voxels, centred) of the box point spread."""
    if sub is None:
        ratio = target.spacing / parent.spacing
        n = [max(2, min(5, math.ceil(r))) for r in ratio]
    else:
        n = [max(1, int(sub))] * 3
    axes = [(torch.arange(m, dtype=torch.float32, device=device) + 0.5) / m - 0.5 for m in n]
    ox, oy, oz = torch.meshgrid(*axes, indexing="ij")
    return torch.stack((ox, oy, oz), -1).reshape(-1, 3)


def acquire(
    parent: Tensor,
    parent_grid: Grid,
    target: Grid,
    transform=None,
    *,
    sub: int | None = None,
    device: torch.device | None = None,
) -> Tensor:
    """The parent seen on ``target`` through ``transform`` (source world -> parent world).

    Returns a float32 (nz, ny, nx) tensor on ``device``. Outside the parent's field of
    view the image is zero, as an acquisition past the object would be."""
    device = device or parent.device
    vol = parent.to(device=device, dtype=torch.float32)[None, None]
    offs = _lattice(target, parent_grid, sub, device)
    n_sub = offs.shape[0]
    a_t = torch.as_tensor(target.affine, dtype=torch.float32, device=device)
    inv_p = torch.as_tensor(np.linalg.inv(parent_grid.affine), dtype=torch.float32, device=device)
    span = torch.as_tensor(parent_grid.nxyz - 1, dtype=torch.float32, device=device).clamp_min(1)
    nz, ny, nx = target.shape
    per_slice = ny * nx
    slices = memory.synth_acquire_slice_chunk(per_slice, n_sub, nz, device)
    out = torch.empty(target.shape, dtype=torch.float32, device=device)
    for z0 in range(0, nz, slices):
        z1 = min(nz, z0 + slices)
        ijk = target.ijk(z0, z1, device)[None] + offs[:, None, None, None, :]  # (S, z, y, x, 3)
        world = ijk @ a_t[:3, :3].T + a_t[:3, 3]
        if transform is not None:
            world = transform.forward(world)
        pijk = world @ inv_p[:3, :3].T + inv_p[:3, 3]
        g = (pijk / span * 2 - 1).reshape(1, n_sub * (z1 - z0), ny, nx, 3)
        s = torch.nn.functional.grid_sample(
            vol, g, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        out[z0:z1] = s.reshape(n_sub, z1 - z0, ny, nx).mean(0)
    return out


def robust_scale(img: Tensor, mask: Tensor) -> float:
    """The 99th percentile inside the mask: noise and contrast are stated relative to it."""
    v = img[mask.to(img.device)].float()
    if v.numel() == 0:
        return float(img.abs().max())
    k = max(1, int(0.99 * v.numel()))
    return float(v.kthvalue(k).values)


def add_noise(img: Tensor, sd: float, scale: float, seed: int, kind: str = "gaussian") -> Tensor:
    """Independent noise of SD ``sd * scale``. ``rician``: the magnitude of a complex
    signal with Gaussian noise in each channel, which biases low signal upward."""
    if sd <= 0:
        return img
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    shape = (2, *img.shape) if kind == "rician" else tuple(img.shape)
    n = (torch.randn(shape, generator=g) * (sd * scale)).to(img.device)
    if kind == "rician":
        return torch.sqrt((img + n[0]) ** 2 + n[1] ** 2)
    if kind != "gaussian":
        raise ValueError(f"unknown noise kind {kind!r}")
    return img + n


def bias_field(grid: Grid, strength: float, seed: int, device) -> Tensor:
    """A smooth multiplicative gain exp(b), b a random quadratic in the grid's normalised
    coordinates scaled so max |b| = log(1 + strength): 0.3 is a 30% swing each way."""
    nz, ny, nx = grid.shape
    if strength <= 0:
        return torch.ones(grid.shape, device=device)
    rng = np.random.default_rng(seed)
    ax = [torch.linspace(-1, 1, n, device=device) for n in (nz, ny, nx)]
    z, y, x = torch.meshgrid(*ax, indexing="ij")
    terms = [x, y, z, x * y, y * z, x * z, x * x - 1 / 3, y * y - 1 / 3, z * z - 1 / 3]
    b = torch.zeros_like(x)
    for c, t in zip(rng.standard_normal(len(terms)), terms, strict=True):
        b = b + float(c) * t
    b = b / b.abs().max().clamp_min(1e-12) * math.log1p(strength)
    return torch.exp(b)


def recontrast(img: Tensor, mask: Tensor, kind: str, scale: float) -> Tensor:
    """Change the contrast inside the mask, keeping the anatomy where it is.

    ``invert``: bright becomes dark (a T1 turned T2-like; lpc's territory, not lpa's).
    ``gamma``: a monotone but nonlinear intensity map (x ** 0.5).
    ``flat``: compress the upper half of the range, so GM and WM nearly merge."""
    if kind in ("", "none"):
        return img
    m = mask.to(img.device).float()
    u = (img / scale).clamp(0, 1.5)
    if kind == "invert":
        new = (1.2 - u).clamp_min(0) * m + u * (1 - m)
    elif kind == "gamma":
        new = u.sqrt()
    elif kind == "flat":
        new = torch.where(u > 0.5, 0.5 + 0.25 * (u - 0.5), u)
    else:
        raise ValueError(f"unknown contrast {kind!r}")
    return new * scale
