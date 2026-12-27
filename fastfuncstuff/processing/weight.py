"""Weight image computation for registration (AFNI mri_weightize).

Builds a weight image from the base by: abs → zero a fade margin on each face →
clip super-large values → (optional) median pre-filter → Gaussian smooth →
(optional) bottom-clip + keep largest cluster + erode → normalise to [0,1].

The median + cluster steps and the histogram clip level (``THD_cliplevel``) are
AFNI's; they are opt-in so the simpler 3dQwarp/moco callers keep their existing
(Gaussian-only) behaviour, while ffs_allineate matches 3dAllineate's weight.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from fastfuncstuff.utils import cpu_if_mps, replicate_pad_3d


def compute_weight_image(
    base: Tensor,
    edge_fraction: float = 0.04,
    gauss_fwhm: float = 4.5,
    median_radius: float = 0.0,
    clusterize: bool = False,
    hist_cliplevel: bool = False,
    edge_before_smoothing: bool = False,
    gauss_sigma: float | None = None,
    erode: str = "6conn",
    afni_filters: bool = False,
) -> Tensor:
    """Create a weight image from the base image.

    Args:
        base: (nz, ny, nx) base image.
        edge_fraction: Fraction of each dimension to zero at edges.
        gauss_fwhm: Gaussian smoothing FWHM in voxels.
        median_radius: If > 0, median pre-filter radius in voxels (AFNI 2.25).
        clusterize: If True, bottom-clip then keep the largest connected
            component and erode (AFNI's cleanup that drops the background).
        hist_cliplevel: If True, use AFNI's histogram ``THD_cliplevel`` for the
            clip thresholds instead of a plain quantile.
        edge_before_smoothing: Zero the face bands before filtering, matching
            3dQwarp's ``mri_weightize`` ordering. The default preserves the
            existing moco/allineate behavior and guarantees exactly zero output
            faces after filtering.
        gauss_sigma: Gaussian sigma in voxels; overrides ``gauss_fwhm`` when set.
            3dQwarp's ``FIR_blur_volume_3d`` takes 4.5 as a *sigma* (its log message
            calls it a FWHM).
        erode: the cleanup erosion between the two cluster passes. ``"6conn"``: a
            plain 6-connected erosion. ``"afni"``: AFNI's peel with re-dilation
            (:func:`mask.erode_many`, an opening), which keeps the boundary.
        afni_filters: filter as ``mri_weightize`` does: the median over nonzero
            voxels only, and AFNI's FIR Gaussian. Counting the zeros around a
            stripped brain pulled the weight of its rim down by up to 13%.

    Returns:
        (nz, ny, nx) weight image in [0, 1].
    """
    # The Gaussian-only weight is quicker on Metal (15 vs 87 ms at 1 mm), but its quantile
    # refuses more than 2**24 values.
    full = hist_cliplevel or clusterize or median_radius > 0 or base.numel() > 1 << 24
    w = base.to(cpu_if_mps(base.device, "weight_image") if full else base.device).abs()
    fades = _edge_fades(base.shape, edge_fraction)

    if edge_before_smoothing:
        w = _zero_edges(w, fades)

    # Clip super-large values (squash spikes to reasonability).
    cliplev = _thd_cliplevel(w, 0.5) if hist_cliplevel else _clip_level(w)
    w = w.clamp(max=3.0 * cliplev)

    # Median pre-filter: smashes localised spikes before the Gaussian blur.
    if median_radius > 0:
        w = _median_filter_ball(w, median_radius, within=w > 0 if afni_filters else None)

    # Gaussian smooth
    sigma = gauss_sigma if gauss_sigma is not None else gauss_fwhm / 2.355
    if sigma > 0 and w.sum() > 0:
        w = _gaussian_smooth_3d(w, sigma, afni=afni_filters)

    # Drop small values + isolated background: keep the largest cluster of
    # supra-threshold voxels (AFNI THD_mask_clust → erode → clust). Without this
    # the smoothed background fills the whole FOV (a "square", not a halo).
    if clusterize and w.sum() > 0:
        from .mask import largest_cluster_6conn

        wmax = float(w.max())
        clip2 = 0.33 * _thd_cliplevel(w, 0.33) if hist_cliplevel else 0.33 * _clip_level(w, 0.33)
        clip = max(0.05 * wmax, clip2)
        mask = w >= clip
        mask = largest_cluster_6conn(mask)
        if erode == "afni":
            from .mask import erode_many

            # THD_mask_erode: all 18 neighbours (its comment says 17, its code does not)
            mask = erode_many(mask, npeel=1, peelthr=18)
        else:
            from .mask import _erode_6conn

            mask = _erode_6conn(mask)
        mask = largest_cluster_6conn(mask)
        w = w * mask.to(w.dtype)

    if not edge_before_smoothing:
        # The moco/allineate policy guarantees exactly zero output faces. AFNI
        # qwarp instead zeros before filtering and lets clustering remove any
        # insignificant Gaussian bleed, selected by edge_before_smoothing.
        w = _zero_edges(w, fades)

    # Normalize to [0, 1]
    w_max = w.max()
    if w_max > 0:
        w = w / w_max
    else:
        w = torch.ones_like(w)

    return w.to(base.device)


def _edge_fades(shape: tuple[int, ...], edge_fraction: float) -> tuple[int, int, int]:
    """Per-axis (z, y, x) widths of the zero-weight border band (AFNI -edging)."""
    fades = []
    for n in shape[-3:]:
        fade = max(2, int(edge_fraction * n + 2))
        if 6 * fade >= n:
            fade = (n - 1) // 6
        fades.append(fade)
    return fades[0], fades[1], fades[2]


def _zero_edges(vol: Tensor, fades: tuple[int, int, int]) -> Tensor:
    zfade, yfade, xfade = fades
    if zfade > 0 and vol.shape[-3] > 1:
        vol[..., :zfade, :, :] = 0.0
        vol[..., -zfade:, :, :] = 0.0
    if xfade > 0:
        vol[..., :, :, :xfade] = 0.0
        vol[..., :, :, -xfade:] = 0.0
    if yfade > 0:
        vol[..., :, :yfade, :] = 0.0
        vol[..., :, -yfade:, :] = 0.0
    return vol


def flatten_brightness(vol: Tensor, sigma_mm: float, voxdims: Sequence[float]) -> Tensor:
    """``vol`` over its own local mean, so a smooth brightness difference between two
    images is gone before a whole-image correlation has to explain it by bending tissue.

    The mean is a Gaussian of ``sigma_mm`` over the object only (above 20% of the 98th
    percentile): averaging in the background would brighten the brain's rim. Voxels with
    no object within reach become 0. ``voxdims`` is (dx, dy, dz) in mm."""
    if sigma_mm <= 0:
        return vol
    v = vol.float().nan_to_num()
    k = max(1, int(0.98 * v.numel()))
    top = v.flatten().cpu().kthvalue(k).values.item()
    obj = (v > 0.2 * top).float()
    dx, dy, dz = (sigma_mm / float(d) for d in voxdims)
    share = _gaussian_smooth_3d(obj, (dz, dy, dx))
    mean = _gaussian_smooth_3d(v * obj, (dz, dy, dx)) / share.clamp_min(0.05)
    return torch.where(share > 0.05, v / mean.clamp_min(1e-3 * max(top, 1e-12)), 0.0)


def add_background_band(
    weight: Tensor,
    base: Tensor,
    radius: int,
    level: float = 1.0,
    edge_fraction: float = 0.04,
) -> Tensor:
    """Give the empty background around a masked base real weight.

    Correlation costs cannot see source tissue pushed onto voxels a weight of
    zero excludes, and a skull-stripped template's weight is zero just outside
    the brain -- so a strong optimizer is free to squeeze anatomy past the
    template edge. Flooring the weight in a ``radius``-voxel band around the
    base's nonzero support at ``level`` times the median in-support weight puts
    those template zeros back into the cost: tissue smeared onto them lowers the
    correlation.

    The support is the base's exact-nonzero voxels, so a base with a noisy
    (nonzero) background has no band and the weight is returned unchanged. The
    AFNI border band stays zero.
    """
    support = base != 0
    if radius <= 0 or not support.any() or support.all():
        return weight

    # Alternating 6-connected (L1) and 26-connected (L_inf) dilations commute and are
    # associative on a rectangular grid (monotone paths stay inside the bounding box).
    # Factoring into one L_inf box dilation of radius k26 = radius // 2 plus one L1
    # dilation of radius k6 = (radius + 1) // 2 is bit-identical and O(N) vs O(radius*N).
    if support.device.type == "cpu" and not torch.compiler.is_compiling():
        from .numba_kernels import dilate_octagonal_cpu

        grown_mask = dilate_octagonal_cpu(support, radius)
    else:
        k26 = radius // 2
        k6 = (radius + 1) // 2
        grown_mask = support
        if k26 > 0:
            # Three 1-D prefix-sum box dilations: O(1) per voxel independent of k26.
            for dim in (0, 1, 2):
                n = grown_mask.shape[dim]
                if k26 >= n - 1:
                    grown_mask = grown_mask.any(dim=dim, keepdim=True).expand_as(grown_mask)
                else:
                    pad = [0, 0, 0, 0, 0, 0]
                    ax = 2 - dim
                    pad[2 * ax] = k26 + 1
                    pad[2 * ax + 1] = k26
                    cs = F.pad(grown_mask.to(torch.int32), pad).cumsum(dim=dim)
                    win = 2 * k26 + 1
                    grown_mask = (cs.narrow(dim, win, n) - cs.narrow(dim, 0, n)) > 0
        if k6 > 0:
            for _ in range(k6):
                nxt = grown_mask.clone()
                if grown_mask.shape[0] > 1:
                    nxt[1:] |= grown_mask[:-1]
                    nxt[:-1] |= grown_mask[1:]
                if grown_mask.shape[1] > 1:
                    nxt[:, 1:] |= grown_mask[:, :-1]
                    nxt[:, :-1] |= grown_mask[:, 1:]
                if grown_mask.shape[2] > 1:
                    nxt[:, :, 1:] |= grown_mask[:, :, :-1]
                    nxt[:, :, :-1] |= grown_mask[:, :, 1:]
                grown_mask = nxt

    band = grown_mask & ~support
    floor = level * float(weight[support].median())
    out = torch.where(band, weight.clamp(min=floor), weight)
    return _zero_edges(out, _edge_fades(base.shape, edge_fraction))


def _clip_level(vol: Tensor, frac: float = 0.5) -> float:
    """Estimate a clip level for the volume (plain quantile of positive voxels)."""
    v = vol[vol > 0]
    if v.numel() == 0:
        return 1.0
    return float(v.quantile(frac).item())


def _thd_cliplevel(vol: Tensor, mfrac: float = 0.5) -> float:
    """AFNI ``THD_cliplevel``: ``mfrac`` times the median of the values above the cut, to a
    fixed point. This separates brain from background far better than a fixed quantile, so
    the bottom-clip actually drops the background instead of leaving it bright."""
    from .mask import _afni_cliplevel

    return _afni_cliplevel(vol.detach().cpu().numpy(), mfrac)


def _median_filter_ball(vol: Tensor, radius: float, within: Tensor | None = None) -> Tensor:
    """Median filter over a ball of the given radius (AFNI mri_medianfilter). ``within``
    is its mask: the median is over voxels inside it, and outside it the output is zero.

    Compiled on the CPU. Elsewhere in z-slabs, so peak memory stays bounded regardless of
    volume size.
    """
    nz, ny, nx = vol.shape
    r = int(math.ceil(radius))
    r2 = radius * radius
    offs = [
        (dz, dy, dx)
        for dz in range(-r, r + 1)
        for dy in range(-r, r + 1)
        for dx in range(-r, r + 1)
        if dz * dz + dy * dy + dx * dx <= r2
    ]
    host = cpu_if_mps(vol.device, "weight_image")
    if host.type == "cpu":
        from .volume_cpu import median_ball_cpu

        out = median_ball_cpu(vol.to(host).contiguous().numpy(), np.array(offs))
        med = torch.from_numpy(out)
        if within is not None:
            med = _masked_median_at_rim(med, vol.to(host), within.to(host), offs)
        return med.to(vol.device)
    vp = replicate_pad_3d(vol[None, None], (r, r, r, r, r, r))[0, 0]

    # Bound the stacked-neighbourhood tensor to ~256 MB.
    bytes_per_z = len(offs) * ny * nx * 4
    zc = max(1, int(256 * 1024 * 1024 / max(1, bytes_per_z)))
    out = torch.empty_like(vol)
    for z0 in range(0, nz, zc):
        z1 = min(z0 + zc, nz)
        stack = [
            vp[z0 + r + dz : z1 + r + dz, r + dy : r + dy + ny, r + dx : r + dx + nx]
            for (dz, dy, dx) in offs
        ]
        out[z0:z1] = torch.stack(stack, dim=0).median(dim=0).values
    return out if within is None else _masked_median_at_rim(out, vol, within, offs)


def _masked_median_at_rim(out: Tensor, vol: Tensor, within: Tensor, offs: list) -> Tensor:
    """Correct an unmasked ball median where the ball leaves ``within`` (a thin rim)."""
    r = max(abs(c) for o in offs for c in o)
    pad = (r,) * 6
    inside = torch.nn.functional.pad(within, pad, value=False)
    values = torch.nn.functional.pad(vol, pad, value=0.0)
    ny, nx = values.shape[1:]
    step = torch.tensor([(dz * ny + dy) * nx + dx for dz, dy, dx in offs], device=vol.device)
    whole = within.clone()
    for dz, dy, dx in offs:
        whole &= inside[r + dz : r + dz + vol.shape[0], r + dy : r + dy + vol.shape[1],
                        r + dx : r + dx + vol.shape[2]]  # fmt: skip
    rim = (within & ~whole).nonzero()
    at = ((rim[:, 0] + r) * ny + rim[:, 1] + r) * nx + rim[:, 2] + r
    out = out * within
    for lo in range(0, at.numel(), 500_000):
        near = at[lo : lo + 500_000, None] + step
        ok = inside.reshape(-1)[near]
        ball = torch.where(ok, values.reshape(-1)[near], float("inf")).sort(dim=1).values
        n = ok.sum(1, keepdim=True)
        mid = 0.5 * (ball.gather(1, (n - 1) // 2) + ball.gather(1, n // 2))
        z, y, x = rim[lo : lo + 500_000].unbind(1)
        out[z, y, x] = mid[:, 0].to(out.dtype)
    return out


def _gaussian_smooth_3d(
    vol: Tensor, sigma: float | tuple[float, float, float], afni: bool = False
) -> Tensor:
    """Separable 3-D Gaussian, edges repeated. ``sigma`` in voxels: one value, or one per
    tensor axis (z, y, x). ``afni`` uses AFNI's FIR taps."""
    sigmas = tuple(sigma) if isinstance(sigma, (tuple, list)) else (sigma,) * 3
    if max(sigmas) <= 0:
        return vol
    from .cost import _separable_smooth_3d

    return _separable_smooth_3d(vol, sigmas, "afni" if afni else "gauss")
