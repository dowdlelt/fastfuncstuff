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
    pe_shift: Tensor | None = None,
    pe_axis: int = 1,
) -> Tensor:
    """The parent seen on ``target`` through ``transform`` (source world -> parent world).

    Returns a float32 (nz, ny, nx) tensor on ``device``. Outside the parent's field of
    view the image is zero, as an acquisition past the object would be.

    ``pe_shift``: a (nz, ny, nx) displacement in voxels along voxel axis ``pe_axis``
    (0=i, 1=j, 2=k), as off-resonance shifts an EPI along its phase-encode direction:
    voxel u shows the tissue at u + d(u). The image is then multiplied by the Jacobian
    1 + dd/du_pe (signal piles up where the shift compresses, thins where it stretches)."""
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
        if pe_shift is not None:
            d = pe_shift[z0:z1].to(device=device, dtype=torch.float32)[None]
            ijk = ijk.clone()
            ijk[..., pe_axis] = ijk[..., pe_axis] + d
        world = ijk @ a_t[:3, :3].T + a_t[:3, 3]
        if transform is not None:
            world = transform.forward(world)
        pijk = world @ inv_p[:3, :3].T + inv_p[:3, 3]
        g = (pijk / span * 2 - 1).reshape(1, n_sub * (z1 - z0), ny, nx, 3)
        s = torch.nn.functional.grid_sample(
            vol, g, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        out[z0:z1] = s.reshape(n_sub, z1 - z0, ny, nx).mean(0)
    if pe_shift is not None:
        dim = 2 - pe_axis  # voxel axis i is the tensor's last
        jac = 1 + torch.gradient(pe_shift.to(device=device, dtype=torch.float32), dim=dim)[0]
        out = out * jac.clamp_min(0)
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


# Defaults for the parameterised kinds: ``clip`` alone means ``clip:0.7``.
CONTRAST_DEFAULTS = {"gamma": 0.5, "flat": 0.5, "clip": 0.7, "floor": 0.3, "window": 0.2,
                     "shift": 0.3, "gain": 2.0, "quant": 8.0, "epi": 0.0}  # fmt: skip
# Tissue contrast is a property of the object (applied before bias and noise); the rest
# happen to the measured signal (after noise), as scanner saturation and quantisation do.
TISSUE_KINDS = {"invert", "gamma", "flat", "equalize", "epi"}
MEASURED_KINDS = {"clip", "floor", "window", "shift", "gain", "quant"}


def parse_contrast(spec: str) -> list[tuple[str, float]]:
    """``kind[:param]`` terms joined by ``+``: ``clip:0.6+shift:0.2``."""
    out = []
    for term in str(spec).split("+"):
        kind, _, val = term.strip().partition(":")
        if kind in ("", "none"):
            continue
        if kind not in TISSUE_KINDS | MEASURED_KINDS:
            raise ValueError(f"unknown contrast {kind!r}")
        out.append((kind, float(val) if val else CONTRAST_DEFAULTS.get(kind, 0.0)))
    return out


def recontrast(img: Tensor, mask: Tensor, spec: str, scale: float, stage: str = "tissue") -> Tensor:
    """Change the intensity histogram, keeping the anatomy where it is. Intensities are in
    units of ``scale`` (the base brain's 99th percentile); ``stage`` picks which terms of
    ``spec`` apply now (``tissue`` before noise, ``measured`` after).

    Tissue: ``invert`` (inside the brain: a T1 turned T2-like, lpc's territory);
    ``epi`` (T2*-like: CSF > GM > WM, as an EPI mean against its T1);
    ``gamma:g`` (u ** g); ``flat:k`` (above 0.5, slope k: GM and WM nearly merge);
    ``equalize`` (histogram equalisation inside the brain: monotone, every level used).
    Measured: ``shift:c`` (add c everywhere, background included: zero is no longer
    "outside"); ``gain:a``; ``clip:t`` (saturate above t); ``floor:t`` (zero below t);
    ``window:w`` (clip to [w, 1 - w], then stretch); ``quant:n`` (n levels across [0, 1])."""
    terms = [(k, v) for k, v in parse_contrast(spec) if (k in TISSUE_KINDS) == (stage == "tissue")]
    if not terms:
        return img
    m = mask.to(img.device).float()
    u = img / scale
    for kind, v in terms:
        if kind == "invert":
            u = (1.2 - u).clamp_min(0) * m + u * (1 - m)
        elif kind == "epi":
            # T2*-like from T1: WM ~1 -> 0.6, GM ~0.6 -> 0.8, CSF ~0.2 -> 1.0. Not a
            # mirror image: the order of the three tissues changes, not just its sign.
            u = (1.1 - 0.5 * u).clamp_min(0) * m + u * (1 - m)
        elif kind == "gamma":
            u = u.clamp_min(0) ** v
        elif kind == "flat":
            u = torch.where(u > 0.5, 0.5 + v * (u - 0.5), u)
        elif kind == "equalize":
            inside = u[m > 0]
            ranks = torch.searchsorted(inside.sort().values, u.contiguous()).float() / max(
                1, inside.numel()
            )
            u = ranks * m + u * (1 - m)
        elif kind == "shift":
            u = u + v
        elif kind == "gain":
            u = u * v
        elif kind == "clip":
            u = u.clamp(max=v)
        elif kind == "floor":
            u = torch.where(u < v, torch.zeros_like(u), u)
        elif kind == "window":
            u = (u.clamp(v, 1 - v) - v) / max(1e-6, 1 - 2 * v)
        elif kind == "quant":
            n = max(2.0, v)
            u = torch.round(u.clamp(0, 1) * (n - 1)) / (n - 1)
    return u * scale


def susceptibility(points: Tensor, box_lo, box_hi) -> Tensor:
    """Where off-resonance lives, in [0, 1] at world points (RAS, as NIfTI's world is):
    an orbitofrontal blob above the sinuses and two inferior temporal ones by the ear
    canals, placed by fractions of the brain's bounding box. Attached to the anatomy, so
    a moved head carries its dropout and distortion with it."""
    lo = torch.as_tensor(np.asarray(box_lo), dtype=points.dtype, device=points.device)
    ext = torch.as_tensor(
        np.asarray(box_hi) - np.asarray(box_lo), dtype=points.dtype, device=points.device
    )
    f = (points - lo) / ext  # 0..1 across the brain: x left->right, y post->ant, z inf->sup
    blobs = [((0.5, 0.88, 0.22), (0.16, 0.10, 0.09), 1.0),
             ((0.12, 0.55, 0.18), (0.07, 0.12, 0.08), 0.8),
             ((0.88, 0.55, 0.18), (0.07, 0.12, 0.08), 0.8)]  # fmt: skip
    out = torch.zeros(points.shape[:-1], dtype=points.dtype, device=points.device)
    for c, sd, w in blobs:
        cc = torch.as_tensor(c, dtype=points.dtype, device=points.device)
        ss = torch.as_tensor(sd, dtype=points.dtype, device=points.device)
        out = out + w * torch.exp(-0.5 * (((f - cc) / ss) ** 2).sum(-1))
    return out.clamp(0, 1)
