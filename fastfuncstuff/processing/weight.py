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

import torch
import torch.nn.functional as F
from torch import Tensor

from fastfuncstuff.utils import replicate_pad_3d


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

    Returns:
        (nz, ny, nx) weight image in [0, 1].
    """
    w = base.abs().clone()
    fades = _edge_fades(base.shape, edge_fraction)

    if edge_before_smoothing:
        w = _zero_edges(w, fades)

    # Clip super-large values (squash spikes to reasonability).
    cliplev = _thd_cliplevel(w, 0.5) if hist_cliplevel else _clip_level(w)
    w = w.clamp(max=3.0 * cliplev)

    # Median pre-filter: smashes localised spikes before the Gaussian blur.
    if median_radius > 0:
        w = _median_filter_ball(w, median_radius)

    # Gaussian smooth
    sigma = gauss_sigma if gauss_sigma is not None else gauss_fwhm / 2.355
    if sigma > 0 and w.sum() > 0:
        w = _gaussian_smooth_3d(w, sigma)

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

            mask = erode_many(mask, npeel=1, peelthr=17)
        else:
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

    return w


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
    """AFNI ``THD_cliplevel``: histogram-iterated background/foreground threshold.

    Finds a cut level equal to ``mfrac`` times the median of the values above the
    cut, iterating to convergence. This separates brain from background far
    better than a fixed quantile, so the bottom-clip below actually drops the
    background instead of leaving it bright.
    """
    if mfrac <= 0.0 or mfrac >= 0.99:
        mfrac = 0.5
    v = vol[vol > 0]
    if v.numel() <= 222:
        return 0.0
    vmax = float(v.max())
    if vmax < 1e-30:
        return 0.0

    nhist = 10000
    sfac = nhist / vmax
    kk = torch.floor(sfac * v + 0.499).long()
    kk = kk[kk <= nhist]
    npos = int(kk.numel())
    if npos <= 222:
        return 0.0
    # .cpu() before float64: MPS has no float64; this is a tiny scalar reduction.
    kk_f = kk.cpu().double()
    dsum = float((kk_f * kk_f).sum())
    hist = torch.bincount(kk, minlength=nhist + 1).cpu()
    h = hist.tolist()

    # Initial cut: include the upper ~65% of positive voxels (above a sqrt floor).
    qq = 0.65 * npos
    ib = int(round(0.5 * math.sqrt(dsum / npos)))
    ib = max(0, min(ib, nhist))
    acc = 0
    ii = nhist
    while ii >= ib and acc < qq:
        acc += h[ii]
        ii -= 1
    ncut = ii

    # Median-adjustment iteration.
    nold = -1
    it = 0
    while it < 66 and ncut != nold:
        npos_above = sum(h[ncut:])
        nhalf = npos_above // 2
        acc = 0
        jj = ncut
        while jj < nhist and acc < nhalf:
            acc += h[jj]
            jj += 1
        nold = ncut
        ncut = int(mfrac * jj)
        it += 1

    return ncut / sfac


def _erode_6conn(mask: Tensor) -> Tensor:
    """One-iteration 6-connectivity erosion (drop the boundary layer)."""
    kernel = torch.zeros(1, 1, 3, 3, 3, device=mask.device, dtype=torch.float32)
    for dz, dy, dx in [(1, 1, 1), (0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)]:
        kernel[0, 0, dz, dy, dx] = 1.0
    x = mask.float()[None, None]
    cnt = F.conv3d(x, kernel, padding=1)[0, 0]
    return (cnt >= 7.0) & mask  # survives only if it + all 6 neighbours are set


def _median_filter_ball(vol: Tensor, radius: float) -> Tensor:
    """Median filter over a ball of the given radius (AFNI mri_medianfilter).

    Processed in z-slabs so peak memory stays bounded regardless of volume size.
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
    return out


def _gaussian_smooth_3d(vol: Tensor, sigma: float | tuple[float, float, float]) -> Tensor:
    """Separable 3-D Gaussian, edges repeated. ``sigma`` in voxels: one value, or one per
    tensor axis (z, y, x)."""
    sigmas = tuple(sigma) if isinstance(sigma, (tuple, list)) else (sigma,) * 3
    if max(sigmas) <= 0:
        return vol
    v = vol[None, None]  # (1, 1, D, H, W)
    for axis, s in enumerate(sigmas):
        if s <= 0 or vol.shape[axis] <= 1:
            continue
        radius = max(1, int(3.0 * s + 0.5))
        x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=vol.device)
        k = torch.exp(-0.5 * (x / s) ** 2)
        k = k / k.sum()
        if axis == 0:
            v = F.conv3d(
                replicate_pad_3d(v, (0, 0, 0, 0, radius, radius)), k[None, None, :, None, None]
            )
        elif axis == 1:
            v = F.conv3d(
                F.pad(v, (0, 0, radius, radius, 0, 0), mode="replicate"),
                k[None, None, None, :, None],
            )
        else:
            v = F.conv3d(
                F.pad(v, (radius, radius, 0, 0, 0, 0), mode="replicate"),
                k[None, None, None, None, :],
            )
    return v[0, 0]
