"""Trilinear interpolation on GPU, including batched variants.

Provides fast 3D interpolation for warping images, matching the interpolation
used in AFNI's Hwarp_apply() and IW3D_warp_floatim().

Key functions:
  - trilinear_interpolate: single-volume, N sample points
  - warp_image_linear: apply displacement warp to full image
  - batched_trilinear_interpolate: B patches x V voxels, single volume
  - batched_compose_and_interpolate: fused warp composition + source sampling
"""

from __future__ import annotations

import functools
import json
import os
import time
from collections.abc import Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from fastfuncstuff.utils import cpu_if_mps

from .prefiltered_interp import (
    PREFILTERED,
    TAPS,
    edge_margin,
    pad_edges,
    prefilter,
    tap_weights,
)

try:
    from .interp_triton import separable_resample_3d_triton
except Exception:  # pragma: no cover - Triton is optional and CUDA-only
    separable_resample_3d_triton = None

try:
    from .compose_triton import compose_and_interpolate_triton, sample_scaled_triton
except Exception:  # pragma: no cover - Triton is optional and CUDA-only
    compose_and_interpolate_triton = None
    sample_scaled_triton = None

_compose_triton_unavailable = False


def _set_compose_triton_unavailable(message: str) -> None:
    """Latch the fused compose off for the rest of the process, saying so once."""
    global _compose_triton_unavailable
    _compose_triton_unavailable = True
    print(f"** {message}")


# Set when a fused launch actually fails on this machine (see _separable_resample_3d).
_triton_interp_unavailable = False


def _set_triton_interp_unavailable(message: str) -> None:
    """Latch the fused path off for the rest of the process and say so once."""
    global _triton_interp_unavailable
    if not _triton_interp_unavailable:
        _triton_interp_unavailable = True
        print(f"** {message}")


# Below this many sample points the re-slice below costs more than the threads
# win back. Measured on a 10-core M-series: the split pays from a few thousand
# points and is worth ~9x by 3.4M (a 170-candidate affine generation).
_CPU_GRID_SPLIT_MIN_POINTS = 1 << 13


# aten's integer spelling of the mode. No bicubic: grid_sampler_3d has none,
# so an unknown mode declines the split and raises from the stock call as before.
_INTERP_MODE_CODES = {"bilinear": 0, "nearest": 1}
_PADDING_MODE_BORDER = 1


class _LaneGridSample3d(torch.autograd.Function):
    """``grid_sampler_3d`` over pre-dealt lanes, differentiable in the grid only.

    The lane split (see :func:`_grid_sample_3d_cpu_threaded`) is what lets ATen
    thread the sample, but plain autograd cannot use it: the source is shared
    across lanes by ``expand``, so a grad_input would be materialised once per
    lane before being summed back down -- one full volume per core.

    Every FFS caller that backwards through the sampler differentiates the
    *transform*, not the image: the volume is data. So this asks the backward
    kernel for grad_grid alone (``output_mask``), which is per-point, needs no
    cross-lane reduction, and allocates nothing beyond the grid. The backward
    kernel threads over the batch exactly like the forward one.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        input: Tensor,
        lane_grid: Tensor,
        interp_mode: int,
        padding_mode: int,
        align_corners: bool,
    ) -> Tensor:
        lanes = lane_grid.shape[0]
        expanded = input.expand(lanes, -1, -1, -1, -1)
        with torch.no_grad():
            out = torch.ops.aten.grid_sampler_3d(
                expanded, lane_grid, interp_mode, padding_mode, align_corners
            )
        ctx.save_for_backward(input, lane_grid)
        ctx.sampler_config = (interp_mode, padding_mode, align_corners)
        return out

    @staticmethod
    def backward(ctx, *grad_outputs: Tensor):
        (grad_output,) = grad_outputs
        input, lane_grid = ctx.saved_tensors
        interp_mode, padding_mode, align_corners = ctx.sampler_config
        expanded = input.expand(lane_grid.shape[0], -1, -1, -1, -1)
        _, grad_grid = torch.ops.aten.grid_sampler_3d_backward(
            grad_output.contiguous(),
            expanded,
            lane_grid,
            interp_mode,
            padding_mode,
            align_corners,
            [False, True],
        )
        return None, grad_grid, None, None, None


def _grid_sample_3d_cpu_threaded(
    input: Tensor,
    grid: Tensor,
    mode: str,
    align_corners: bool,
) -> Tensor | None:
    """Re-slice an ``N=1`` CPU grid_sample across N so ATen threads it.

    ``grid_sampler_3d`` on CPU runs one ``at::parallel_for`` over the BATCH
    dimension and nothing else, so an ``N=1`` call -- which is how every FFS call
    site shapes it, packing the real batch into the grid's D/H/W instead -- pins
    the whole sample to a single core. Measured 40.3 ms against 4.5 ms for the
    same points split ten ways on a 10-core M-series.

    The sampler is elementwise in the points, so which slot a point occupies
    changes nothing: flattening the points and dealing them into N lanes gives a
    bit-identical result. The source is shared by every lane through ``expand``
    (stride 0), so no copy of the volume is made.

    Returns None when the split does not apply, and the caller falls through to
    the ordinary call.
    """
    if input.shape[0] != 1 or grid.shape[0] != 1:
        return None
    lanes = torch.get_num_threads()
    if lanes < 2:
        return None
    # A grad_input would be one full volume per lane (the source is shared by
    # stride-0 expand) before the sum back down. Nothing in FFS differentiates
    # the image -- the refiners differentiate the transform -- so that case is
    # left on the single-threaded path rather than given a memory cliff.
    if input.requires_grad:
        return None
    interp_mode = _INTERP_MODE_CODES.get(mode)
    if interp_mode is None:
        return None
    n_points = grid.shape[1] * grid.shape[2] * grid.shape[3]
    if n_points < _CPU_GRID_SPLIT_MIN_POINTS:
        return None

    lanes = min(lanes, n_points)
    pad = -n_points % lanes
    flat = grid.reshape(1, n_points, 1, 1, 3)
    if pad:
        # Repeat the last point rather than inventing coordinates: the padding is
        # trimmed off below, and a real in-bounds point cannot trip any clamping.
        # Detached so the duplicate never routes gradient back into the real
        # point it was copied from.
        flat = torch.cat([flat, flat[:, -1:].detach().expand(1, pad, 1, 1, 3)], dim=1)
    per_lane = (n_points + pad) // lanes

    channels = input.shape[1]
    sampled = _LaneGridSample3d.apply(
        input,
        flat.reshape(lanes, per_lane, 1, 1, 3),
        interp_mode,
        _PADDING_MODE_BORDER,
        align_corners,
    )  # (lanes, C, per_lane, 1, 1)
    # Lane l holds points [l*per_lane, (l+1)*per_lane), so concatenating the lanes
    # in order restores the caller's point order.
    merged = sampled.reshape(lanes, channels, per_lane).permute(1, 0, 2).reshape(channels, -1)
    return merged[:, :n_points].reshape(1, channels, *grid.shape[1:4])


def _grid_sample_3d(
    input: Tensor,
    grid: Tensor,
    mode: str = "bilinear",
    align_corners: bool = True,
) -> Tensor:
    """grid_sample wrapper, with a threaded CPU path.

    MPS used to lack ``padding_mode='border'`` and needed a clamp-the-grid
    workaround; torch 2.14 samples border natively and matches the CPU to
    1.2e-07, so every backend takes the same call now.
    """
    if input.device.type == "cpu":
        threaded = _grid_sample_3d_cpu_threaded(input, grid, mode, align_corners)
        if threaded is not None:
            return threaded
    return F.grid_sample(
        input,
        grid,
        mode=mode,
        padding_mode="border",
        align_corners=align_corners,
    )


def trilinear_interpolate(volume: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    """Trilinear interpolation of a 3D volume at arbitrary (x, y, z) locations.

    Uses PyTorch's grid_sample for GPU-accelerated interpolation.

    Args:
        volume: (nz, ny, nx) float tensor.
        x, y, z: (N,) float tensors - sample locations in index coordinates.

    Returns:
        (N,) float tensor of interpolated values.
    """
    nz, ny, nx = volume.shape

    # Ensure coordinates match volume dtype (grid_sample requires same dtype)
    x = x.to(dtype=volume.dtype)
    y = y.to(dtype=volume.dtype)
    z = z.to(dtype=volume.dtype)

    gx = 2.0 * x / (nx - 1) - 1.0 if nx > 1 else x * 0.0
    gy = 2.0 * y / (ny - 1) - 1.0 if ny > 1 else y * 0.0
    gz = 2.0 * z / (nz - 1) - 1.0 if nz > 1 else z * 0.0

    vol_5d = volume[None, None, :, :, :]
    grid = torch.stack([gx, gy, gz], dim=-1)[None, None, None, :, :]

    result = _grid_sample_3d(vol_5d, grid)
    return result.reshape(-1)


def trilinear_interpolate_multi(volume: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    """Trilinear interpolation of a **multi-channel** volume at ``(x, y, z)``.

    Same as :func:`trilinear_interpolate` but samples all channels in ONE ``grid_sample``
    call — the sample locations are shared across channels, so looping per channel just
    multiplies kernel launches (the dominant cost when many small interpolations run in a
    tight fit loop, e.g. sampling every TPM tissue at the warp grid).

    Args:
        volume: ``(C, nz, ny, nx)`` float tensor.
        x, y, z: ``(N,)`` sample locations in index coordinates.

    Returns:
        ``(N, C)`` interpolated values.
    """
    n_chan, nz, ny, nx = volume.shape
    x = x.to(dtype=volume.dtype)
    y = y.to(dtype=volume.dtype)
    z = z.to(dtype=volume.dtype)
    gx = 2.0 * x / (nx - 1) - 1.0 if nx > 1 else x * 0.0
    gy = 2.0 * y / (ny - 1) - 1.0 if ny > 1 else y * 0.0
    gz = 2.0 * z / (nz - 1) - 1.0 if nz > 1 else z * 0.0
    grid = torch.stack([gx, gy, gz], dim=-1)[None, None, None, :, :]  # (1,1,1,N,3)
    result = _grid_sample_3d(volume[None], grid)  # (1, C, 1, 1, N)
    return result.reshape(n_chan, -1).T.contiguous()  # (N, C)


def warp_image_linear(
    source: Tensor,
    warp_xd: Tensor,
    warp_yd: Tensor,
    warp_zd: Tensor,
    mask: Tensor | None = None,
    voxel_grid: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Apply a displacement warp to a source image using trilinear interpolation.

    The warp is defined as displacements: the voxel at index (i,j,k) in the
    OUTPUT (warp grid) maps to location (i + xd, j + yd, k + zd) in the source.
    """
    out_nz, out_ny, out_nx = warp_xd.shape
    src_nz, src_ny, src_nx = source.shape
    device = source.device
    if mask is None and device.type == "cpu":
        from .compose_cpu import warp_linear

        fused = warp_linear(source, warp_xd, warp_yd, warp_zd)
        if fused is not None:
            return fused

    if voxel_grid is None:
        kk, jj, ii = torch.meshgrid(
            torch.arange(out_nz, dtype=torch.float32, device=device),
            torch.arange(out_ny, dtype=torch.float32, device=device),
            torch.arange(out_nx, dtype=torch.float32, device=device),
            indexing="ij",
        )
    else:
        kk, jj, ii = voxel_grid

    x_coords = ii + warp_xd
    y_coords = jj + warp_yd
    z_coords = kk + warp_zd

    # Zero outside source bounds
    out_of_bounds = (
        (x_coords < -0.5)
        | (x_coords > src_nx - 0.5)
        | (y_coords < -0.5)
        | (y_coords > src_ny - 0.5)
        | (z_coords < -0.5)
        | (z_coords > src_nz - 0.5)
    )

    x_coords = x_coords.clamp(-0.499, src_nx - 0.501)
    y_coords = y_coords.clamp(-0.499, src_ny - 0.501)
    z_coords = z_coords.clamp(-0.499, src_nz - 0.501)

    gx = 2.0 * x_coords / (src_nx - 1) - 1.0 if src_nx > 1 else x_coords * 0.0
    gy = 2.0 * y_coords / (src_ny - 1) - 1.0 if src_ny > 1 else y_coords * 0.0
    gz = 2.0 * z_coords / (src_nz - 1) - 1.0 if src_nz > 1 else z_coords * 0.0

    grid = torch.stack([gx, gy, gz], dim=-1)[None, :, :, :, :]
    vol_5d = source[None, None, :, :, :]

    result = _grid_sample_3d(vol_5d, grid)[0, 0]
    result[out_of_bounds] = 0.0

    if mask is not None:
        result = result * mask.float()

    return result


def warp_image_wsinc5(
    source: Tensor,
    warp_xd: Tensor,
    warp_yd: Tensor,
    warp_zd: Tensor,
) -> Tensor:
    """Apply displacement warp using wsinc5 (Hanning-windowed sinc) interpolation.

    The warp is defined as displacements: voxel (i,j,k) in OUTPUT maps to
    (i + xd, j + yd, k + zd) in the source.
    """
    out_nz, out_ny, out_nx = warp_xd.shape
    device = source.device

    kk, jj, ii = torch.meshgrid(
        torch.arange(out_nz, dtype=torch.float32, device=device),
        torch.arange(out_ny, dtype=torch.float32, device=device),
        torch.arange(out_nx, dtype=torch.float32, device=device),
        indexing="ij",
    )

    x_coords = ii + warp_xd
    y_coords = jj + warp_yd
    z_coords = kk + warp_zd

    return wsinc5_resample_3d(source, x_coords, y_coords, z_coords)


# Selectable warp interpolation kernels, in increasing cost order. "linear" is
# the fast grid_sample path; the rest are AFNI's separable Lagrange / windowed-
# sinc interpolants (see _KERNELS below).
WARP_INTERP_MODES = ("nearest", "linear", "cubic", "quintic", "heptic", "wsinc5", *TAPS)

# For moving an atlas, not for an image: not in the list the registration tools offer.
LABEL = "label"

# Accept AFNI's "NN" spelling for nearest-neighbor.
_INTERP_ALIASES = {"nn": "nearest"}


def normalize_interp_mode(mode: str) -> str:
    """Canonicalize an interpolation-mode name (e.g. ``"NN"`` -> ``"nearest"``)."""
    m = mode.lower()
    m = _INTERP_ALIASES.get(m, m)
    if m not in WARP_INTERP_MODES and m != LABEL:
        raise ValueError(f"unknown interp mode {mode!r}; choose from {(*WARP_INTERP_MODES, LABEL)}")
    return m


def nearest_resample_3d(
    source: Tensor, x_coords: Tensor, y_coords: Tensor, z_coords: Tensor
) -> Tensor:
    """Nearest-neighbor resample (AFNI ``-interp NN``).

    No interpolation: each output samples the single closest source voxel. The
    only mode that preserves integer label values exactly, so it is the correct
    choice for atlas / ROI datasets. Out-of-bounds samples are 0, matching the
    other kernels.
    """
    nz, ny, nx = source.shape
    out_shape = x_coords.shape
    xf, yf, zf = x_coords.reshape(-1), y_coords.reshape(-1), z_coords.reshape(-1)
    out_of_bounds = (
        (xf < -0.5)
        | (xf > nx - 0.5)
        | (yf < -0.5)
        | (yf > ny - 0.5)
        | (zf < -0.5)
        | (zf > nz - 0.5)
    )
    xi = xf.round().long().clamp(0, nx - 1)
    yi = yf.round().long().clamp(0, ny - 1)
    zi = zf.round().long().clamp(0, nz - 1)
    result = source[zi, yi, xi]
    result[out_of_bounds] = 0.0
    return result.reshape(out_shape)


def label_resample_3d(source: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    """The label with the largest share of each point: ANTs' ``GenericLabel``.

    The eight voxels around a point vote with their trilinear weights and the label with
    most of them wins, the smallest of two equals. Only labels that are there come out, as
    with nearest neighbour, but a border follows the shape of its neighbourhood and not the
    voxel grid. ``source`` is (nz, ny, nx) or (C, nz, ny, nx); 0 outside the grid.
    """
    run_on = cpu_if_mps(source.device, "label_resample")
    volumes = (source if source.dim() == 4 else source[None]).to(run_on)
    pts = [c.reshape(-1).to(run_on) for c in (x, y, z)]
    if run_on.type == "cpu" and not torch.compiler.is_compiling():
        from .numba_kernels import label_resample_cpu

        out = label_resample_cpu(volumes, *pts)
    else:
        from ..memory import get_available_memory

        # eight indices, weights and labels a point, and the 8 x 8 ballot where they differ
        per_point = 8 * (8 + 4 + 4 * len(volumes)) + 64 * 5 + 64
        chunk = max(1, min(pts[0].numel(), int(get_available_memory(run_on) // per_point)))
        parts = zip(*(c.split(chunk) for c in pts), strict=True)
        out = torch.cat([_label_votes(volumes, *p) for p in parts], dim=1)
    return out.reshape((*source.shape[:-3], *x.shape)).to(source.device)


def _label_votes(volumes: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    index = torch.zeros((1, x.numel()), dtype=torch.long, device=x.device)
    weight = torch.ones((1, x.numel()), dtype=x.dtype, device=x.device)
    inside = torch.ones_like(x, dtype=torch.bool)
    for p, n in zip((z, y, x), volumes.shape[1:], strict=True):
        inside &= (p >= -0.5) & (p <= n - 0.5)
        low = p.floor()
        far = p - low
        low = low.long()
        ends = torch.stack((low, low + 1)).clamp(0, n - 1)
        index = (index[:, None] * n + ends[None]).flatten(0, 1)
        weight = (weight[:, None] * torch.stack((1 - far, far))[None]).flatten(0, 1)
    out = []
    for labels in volumes.reshape(len(volumes), -1)[:, index]:
        best = labels[0].clone()
        at = (labels != labels[:1]).any(0).nonzero()[:, 0]
        around, share = labels[:, at], weight[:, at]
        votes = ((around[:, None] == around[None]) * share[None]).sum(1)
        lost = votes < votes.amax(0)
        best[at] = around.masked_fill(lost, labels.amax()).amin(0)
        out.append(best * inside)
    return torch.stack(out)


def warp_image(
    source: Tensor,
    warp_xd: Tensor,
    warp_yd: Tensor,
    warp_zd: Tensor,
    mode: str = "linear",
    mask: Tensor | None = None,
) -> Tensor:
    """Apply a displacement warp to ``source`` with a selectable interpolation kernel.

    ``mode="linear"`` dispatches to :func:`warp_image_linear` (the fast estimation
    path); ``mode="nearest"`` to :func:`nearest_resample_3d`. Higher-order modes
    use the separable kernels for sharper output, as in AFNI's
    ``-ainterp``/``-final``. Displacement convention matches
    :func:`warp_image_linear`: output voxel (i,j,k) samples source at (i+xd,j+yd,k+zd).
    """
    mode = normalize_interp_mode(mode)
    if mode == "linear":
        return warp_image_linear(source, warp_xd, warp_yd, warp_zd, mask=mask)

    out_nz, out_ny, out_nx = warp_xd.shape
    device = source.device
    kk, jj, ii = torch.meshgrid(
        torch.arange(out_nz, dtype=torch.float32, device=device),
        torch.arange(out_ny, dtype=torch.float32, device=device),
        torch.arange(out_nx, dtype=torch.float32, device=device),
        indexing="ij",
    )
    if mode == "nearest":
        result = nearest_resample_3d(source, ii + warp_xd, jj + warp_yd, kk + warp_zd)
    elif mode == LABEL:
        result = label_resample_3d(source, ii + warp_xd, jj + warp_yd, kk + warp_zd)
    else:
        result = _separable_resample_3d(source, ii + warp_xd, jj + warp_yd, kk + warp_zd, mode)
    if mask is not None:
        result = result * mask.float()
    return result


def warp_image_multi(
    sources: Sequence[Tensor],
    warp_xd: Tensor,
    warp_yd: Tensor,
    warp_zd: Tensor,
    mode: str = "linear",
    *,
    sample_coords: tuple[Tensor, Tensor, Tensor] | None = None,
) -> list[Tensor]:
    """Warp several co-registered channels through one displacement field.

    The channels share the sample coordinates, so for the separable kernels
    (cubic/quintic/heptic/wsinc5) the OOB mask, grid-node fast path, index tables
    and kernel weights are built once and only the gather+contract repeats per
    channel -- the win when warping mag + real + imag for phase data, or any
    multi-echo stack, at the same pose. ``linear``/``nearest`` fall back to a
    per-channel loop (already cheap; grid_sample / gather dominate, not the setup).
    Returns one warped volume per input channel, in order.
    """
    mode = normalize_interp_mode(mode)
    if not sources:
        return []
    if sample_coords is None:
        out_nz, out_ny, out_nx = warp_xd.shape
        device = warp_xd.device
        kk, jj, ii = torch.meshgrid(
            torch.arange(out_nz, dtype=torch.float32, device=device),
            torch.arange(out_ny, dtype=torch.float32, device=device),
            torch.arange(out_nx, dtype=torch.float32, device=device),
            indexing="ij",
        )
        x, y, z = ii + warp_xd, jj + warp_yd, kk + warp_zd
    else:
        x, y, z = sample_coords

    # Treat co-registered inputs as grid_sample channels. This shares both the
    # coordinate grid and the interpolation launch; looping channels is especially
    # expensive on MPS, where launch latency dominates small/medium volumes.
    if mode == "linear":
        stack = torch.stack(tuple(sources), dim=0)
        src_nz, src_ny, src_nx = stack.shape[-3:]
        oob = (
            (x < -0.5)
            | (x > src_nx - 0.5)
            | (y < -0.5)
            | (y > src_ny - 0.5)
            | (z < -0.5)
            | (z > src_nz - 0.5)
        )
        x = x.clamp(-0.499, src_nx - 0.501)
        y = y.clamp(-0.499, src_ny - 0.501)
        z = z.clamp(-0.499, src_nz - 0.501)
        gx = 2.0 * x / (src_nx - 1) - 1.0 if src_nx > 1 else x * 0.0
        gy = 2.0 * y / (src_ny - 1) - 1.0 if src_ny > 1 else y * 0.0
        gz = 2.0 * z / (src_nz - 1) - 1.0 if src_nz > 1 else z * 0.0
        grid = torch.stack([gx, gy, gz], dim=-1)[None]
        result = _grid_sample_3d(stack[None], grid)[0]
        result[:, oob] = 0.0
        return list(result.unbind(0))

    if mode == "nearest":
        stack = torch.stack(tuple(sources), dim=0)
        src_nz, src_ny, src_nx = stack.shape[-3:]
        oob = (
            (x < -0.5)
            | (x > src_nx - 0.5)
            | (y < -0.5)
            | (y > src_ny - 0.5)
            | (z < -0.5)
            | (z > src_nz - 0.5)
        )
        result = stack[
            :,
            z.round().long().clamp(0, src_nz - 1),
            y.round().long().clamp(0, src_ny - 1),
            x.round().long().clamp(0, src_nx - 1),
        ]
        result[:, oob] = 0.0
        return list(result.unbind(0))

    if mode == LABEL:
        return list(label_resample_3d(torch.stack(tuple(sources)), x, y, z).unbind(0))

    if len(sources) == 1:
        # Keep a singleton source genuinely 3-D.  nwarp's per-frame path uses
        # this multi-channel entry point even when there is only magnitude data;
        # stacking it would hide the fused CUDA kernel behind the channel-batched
        # portable fallback.
        return [_separable_resample_3d(sources[0], x, y, z, mode)]
    stack = torch.stack(tuple(sources), dim=0)  # (C, nz, ny, nx)
    out = _separable_resample_3d(stack, x, y, z, mode)
    return list(out.unbind(0))


# ---------------------------------------------------------------------------
# Interpolation kernels
# ---------------------------------------------------------------------------

# M3(x) = minimum-sidelobe 3-term window (AFNI default, WFUN=0).
_M3_A, _M3_B, _M3_C = 0.4243801, 0.4973406, 0.0782793
# HW(x) = Hamming (minimum-sidelobe 2-term) window (AFNI AFNI_WSINC5_TAPERFUN=H).
_HW_A, _HW_B = 0.53836, 0.46164


def _is_compile_failure(exc: BaseException) -> bool:
    """True for a dynamo/inductor build failure rather than a runtime error."""
    return type(exc).__module__.startswith(("torch._inductor", "torch._dynamo"))


def _first_line(exc: BaseException) -> str:
    # Inductor wraps the real error: "backend='inductor' raised:" then its line.
    lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
    if len(lines) > 1 and lines[0].endswith("raised:"):
        lines = lines[1:]
    return (lines[0] if lines else "")[:300]


def compile_with_eager_fallback(fn, **compile_kwargs):
    """``torch.compile(fn)`` that latches to ``fn`` if the build fails.

    ``torch.compile`` is lazy: a toolchain that cannot build the kernel (inductor's
    CPU C++ codegen emitting undeclared temporaries under torch 2.12 is the bug of
    record) raises on the first CALL, past any try around ``torch.compile`` itself,
    and used to abort ffs_moco -device cpu outright. One failed attempt, then eager
    for the rest of the process. Callers keep this out of dynamo traces already.
    """
    state = {"fn": torch.compile(fn, **compile_kwargs)}

    def call(*args, **kwargs):
        if state["fn"] is fn:
            return fn(*args, **kwargs)
        try:
            return state["fn"](*args, **kwargs)
        except Exception as exc:
            if not _is_compile_failure(exc):
                raise
            state["fn"] = fn
            print(
                f"  [compile] {getattr(fn, '__name__', 'kernel')}: torch.compile failed "
                f"({type(exc).__name__}: {_first_line(exc)}); continuing eager"
            )
            return fn(*args, **kwargs)

    return functools.update_wrapper(call, state["fn"])


@lru_cache(maxsize=1)
def _wsinc5_params() -> tuple[int, float, float, bool]:
    """Read the ``AFNI_WSINC5_*`` env vars once, mirroring AFNI ``setup_wsinc5``.

    AFNI reads these at first wsinc5 use (``mri_genalign_util.c:setup_wsinc5``);
    hardcoding the defaults silently diverges from any site that sets them (some
    labs set ``AFNI_WSINC5_RADIUS=9`` globally). We honor the three that keep the
    kernel separable and refuse the one that does not:

      - ``AFNI_WSINC5_RADIUS``   -> IRAD (3..21), tap count = 2*IRAD
      - ``AFNI_WSINC5_TAPERCUT`` -> WCUT (0..0.8), start of the taper region
      - ``AFNI_WSINC5_TAPERFUN`` -> 'H' selects Hamming, else min-sidelobe 3-term
      - ``AFNI_WSINC5_SPHERICAL``-> 'Y' selects AFNI's non-separable spherical
        kernel, which this separable resampler cannot reproduce -> raise rather
        than silently use the cubical/tensor kernel.

    Cached (like AFNI's one-time setup); tests that toggle env must call
    ``_wsinc5_params.cache_clear()``.

    Returns:
        (irad, wrad, wcut, wfun_hamming).
    """
    irad = 5
    eee = os.environ.get("AFNI_WSINC5_RADIUS")
    if eee is not None:
        try:
            val = float(eee)
        except ValueError:
            val = -1.0
        if 3.0 <= val <= 21.9:
            irad = int(val)

    wcut = 0.0
    eee = os.environ.get("AFNI_WSINC5_TAPERCUT")
    if eee is not None:
        try:
            val = float(eee)
        except ValueError:
            val = -1.0
        if 0.0 <= val <= 0.8:
            wcut = val

    eee = os.environ.get("AFNI_WSINC5_TAPERFUN")
    wfun_hamming = eee is not None and eee[:1].upper() == "H"

    eee = os.environ.get("AFNI_WSINC5_SPHERICAL")
    if eee is not None and eee[:1].upper() == "Y":
        raise NotImplementedError(
            "AFNI_WSINC5_SPHERICAL=Y selects AFNI's non-separable spherical "
            "wsinc5 kernel, which this separable resampler cannot reproduce. "
            "Unset it for the default cubical/tensor kernel, or pick -interp "
            "cubic/quintic/heptic."
        )

    wrad = 0.001 + float(irad)
    return irad, wrad, wcut, wfun_hamming


def _wsinc5_kernel(fx: Tensor) -> Tensor:
    """Build AFNI-faithful wsinc5 weights (floor convention).

    Mirrors ``GA_interp_wsinc5p`` in AFNI's ``mri_genalign_util.c`` (the cubical
    tensor-product branch). For ``fx`` in [0, 1) the taps are at integer offsets
    ``-(IRAD-1) .. +IRAD`` from ``floor(x)`` (10 taps at the IRAD=5 default) and
    each weight is::

        d  = |fx - offset|
        xw = d / WRAD
        w  = sinc(d) * (xw > WCUT ? win((xw - WCUT) / (1 - WCUT)) : 1)

    with ``sinc(t) = sin(pi t)/(pi t)`` and ``win`` the min-sidelobe 3-term (or
    Hamming) window. IRAD/WCUT/window follow the ``AFNI_WSINC5_*`` env vars via
    :func:`_wsinc5_params`; the defaults (IRAD=5, WCUT=0, M3) reduce to the
    unconditional-window form and match ``3dNwarpApply -interp wsinc5``.

    Args:
        fx: (N,) fractional position in [0, 1) past the floor integer.

    Returns:
        (N, 2*IRAD) kernel weights, normalized to sum to 1.
    """
    return _wsinc5_taps(fx, *_wsinc5_params())


def _wsinc5_taps(fx: Tensor, irad: int, wrad: float, wcut: float, wfun_hamming: bool) -> Tensor:
    """The wsinc5 tap weights for explicit parameters.

    Split out of :func:`_wsinc5_kernel` so the AFNI_WSINC5_* settings arrive as
    ARGUMENTS. Under ``torch.compile`` that is the difference between correct and
    silently wrong: dynamo traces straight through the ``lru_cache`` on
    :func:`_wsinc5_params` and bakes whatever it read as an unguarded constant,
    and its code-object cache then survives a fresh ``torch.compile`` call -- so a
    process that changed AFNI_WSINC5_RADIUS mid-run kept getting the old tap
    count (measured: 10 taps returned where eager gave 18). As arguments they are
    guarded, and a change recompiles.
    """
    offsets = torch.arange(
        -(irad - 1), irad + 1, dtype=fx.dtype, device=fx.device
    )  # -(IRAD-1) .. +IRAD  (2*IRAD taps)
    d = (fx[:, None] - offsets[None, :]).abs()  # (N, ntaps)

    # Guard the divisor as well as the result: torch.where still backprops the
    # unselected branch, so a bare 0/0 hands autograd a NaN gradient at every
    # tap that lands exactly on a sample (i.e. every point of an identity warp).
    at_node = d < 1e-7
    pid = torch.pi * torch.where(at_node, torch.ones_like(d), d)
    sinc = torch.where(at_node, torch.ones_like(d), torch.sin(pid) / pid)

    # Window argument is remapped so win=1 at the taper start (xw==WCUT) and
    # tapers to the edge (xw==1); no window inside the cut region. WCUT=0 ->
    # arg == xw and the guard is always true (xw>0), i.e. unconditional window.
    xw = d / wrad
    arg = torch.pi * (xw - wcut) / (1.0 - wcut)
    if wfun_hamming:
        win = _HW_A + _HW_B * torch.cos(arg)
    else:
        win = _M3_A + _M3_B * torch.cos(arg) + _M3_C * torch.cos(2.0 * arg)
    win = torch.where(xw > wcut, win, torch.ones_like(win))

    w = sinc * win  # (N, ntaps)
    w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-10)
    return w


# ---------------------------------------------------------------------------
# Lagrange polynomial interpolation kernels (matching AFNI exactly)
#
# These are all based on floor(x) convention: fx in [0, 1) is the fraction
# past the floor integer.  Taps are at offsets from the floor position.
# ---------------------------------------------------------------------------

_CUBIC_HALF = 2  # 4 taps: floor-1 .. floor+2
_QUINTIC_HALF = 3  # 6 taps: floor-2 .. floor+3
_HEPTIC_HALF = 4  # 8 taps: floor-3 .. floor+4


def _cubic_kernel(fx: Tensor) -> Tensor:
    """4-tap cubic Lagrange kernel (AFNI MRI_CUBIC).

    Args:
        fx: (N,) fractional position in [0, 1).

    Returns:
        (N, 4) weights for taps at offsets [-1, 0, +1, +2] from floor.
    """
    # AFNI uses P_FACTOR=1/216=1/6^3 after all 3 separable passes.
    # For per-axis weights we need 1/6 so each axis sums to 1.
    P_FACTOR_1D = 1.0 / 6.0
    x = fx
    w_m1 = -(x) * (x - 1) * (x - 2)
    w_00 = 3 * (x + 1) * (x - 1) * (x - 2)
    w_p1 = -3 * x * (x + 1) * (x - 2)
    w_p2 = x * (x + 1) * (x - 1)
    w = torch.stack([w_m1, w_00, w_p1, w_p2], dim=1) * P_FACTOR_1D  # (N, 4)
    return w


def _quintic_kernel(fx: Tensor) -> Tensor:
    """6-tap quintic Lagrange kernel (AFNI MRI_QUINTIC).

    Args:
        fx: (N,) fractional position in [0, 1).

    Returns:
        (N, 6) weights for taps at offsets [-2, -1, 0, +1, +2, +3] from floor.
    """
    x = fx
    x2 = x * x
    x2m1 = x2 - 1.0
    x2m4 = x2 - 4.0
    w_m2 = x * x2m1 * (2.0 - x) * (x - 3.0) * 0.008333333
    w_m1 = x * x2m4 * (x - 1.0) * (x - 3.0) * 0.041666667
    w_00 = x2m4 * x2m1 * (3.0 - x) * 0.083333333
    w_p1 = x * x2m4 * (x + 1.0) * (x - 3.0) * 0.083333333
    w_p2 = x * x2m1 * (x + 2.0) * (3.0 - x) * 0.041666667
    w_p3 = x * x2m1 * x2m4 * 0.008333333
    w = torch.stack([w_m2, w_m1, w_00, w_p1, w_p2, w_p3], dim=1)  # (N, 6)
    return w


def _heptic_kernel(fx: Tensor) -> Tensor:
    """8-tap heptic Lagrange kernel (AFNI MRI_HEPTIC).

    Args:
        fx: (N,) fractional position in [0, 1).

    Returns:
        (N, 8) weights for taps at offsets [-3,-2,-1,0,+1,+2,+3,+4] from floor.
    """
    x = fx
    x2 = x * x
    x2m1 = x2 - 1.0
    x2m4 = x2 - 4.0
    x2m9 = x2 - 9.0
    w_m3 = x * x2m1 * x2m4 * (x - 3.0) * (4.0 - x) * 0.0001984126984
    w_m2 = x * x2m1 * (x - 2.0) * x2m9 * (x - 4.0) * 0.001388888889
    w_m1 = x * (x - 1.0) * x2m4 * x2m9 * (4.0 - x) * 0.004166666667
    w_00 = x2m1 * x2m4 * x2m9 * (x - 4.0) * 0.006944444444
    w_p1 = x * (x + 1.0) * x2m4 * x2m9 * (4.0 - x) * 0.006944444444
    w_p2 = x * x2m1 * (x + 2.0) * x2m9 * (x - 4.0) * 0.004166666667
    w_p3 = x * x2m1 * x2m4 * (x + 3.0) * (4.0 - x) * 0.001388888889
    w_p4 = x * x2m1 * x2m4 * x2m9 * 0.0001984126984
    w = torch.stack([w_m3, w_m2, w_m1, w_00, w_p1, w_p2, w_p3, w_p4], dim=1)
    return w


# ---------------------------------------------------------------------------
# Generic separable 3D resampling
# ---------------------------------------------------------------------------

# Kernel registry: name -> (kernel_fn, half_width, uses_floor_convention)
# Floor convention: fx in [0,1), taps offset from floor(x)
# Round convention: frac in [-0.5,0.5], taps offset from round(x)
_KERNELS = {
    "wsinc5": (_wsinc5_kernel, 5, True),  # floor convention, 10 taps (-4..+5)
    "cubic": (_cubic_kernel, 2, True),  # floor convention
    "quintic": (_quintic_kernel, 3, True),  # floor convention
    "heptic": (_heptic_kernel, 4, True),  # floor convention
    # Those in PREFILTERED read coefficients, not samples: prefilter comes first
    **{
        name: (functools.partial(tap_weights, name), taps // 2, True) for name, taps in TAPS.items()
    },
}


def _kernel_half_width(name: str) -> int:
    """Half-width (taps = 2*H) for a kernel. wsinc5 follows AFNI_WSINC5_RADIUS,
    so the resampler must read it here rather than the static registry value."""
    if name == "wsinc5":
        return _wsinc5_params()[0]
    return _KERNELS[name][1]


_resample_plan_cache: ContextVar[dict[tuple[int, int, str, int | None], int] | None] = ContextVar(
    "resample_plan_cache", default=None
)


@contextmanager
def cache_resample_plans():
    """Reuse Memory-module chunk plans within one fixed-geometry operation."""
    token = _resample_plan_cache.set({})
    try:
        yield
    finally:
        _resample_plan_cache.reset(token)


def _resample_chunk_size(n_points: int, ntaps: int, device: torch.device) -> int:
    """Voxels per chunk for the separable resampler.

    The three-pass contraction materializes only an ``ntaps**2`` slab per output
    sample (one z-plane at a time -- 100 floats for wsinc5, not the 1000 of a
    full ``ntaps**3`` neighborhood), so peak memory scales with ``ntaps**2``.
    Size the chunk from the memory module's available-memory estimate (which
    already applies the GPU 0.5 safety factor), per the [[Memory module]] rule.
    """
    from ..memory import get_available_memory

    cache = _resample_plan_cache.get()
    key = (n_points, ntaps, device.type, device.index)
    if cache is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached

    # Per-point peak of _gather_contract, in float32-equivalent (4-byte) units.
    # The dominant cost is *not* the float slab: advanced indexing
    # ``source[zi[:,t][:,None,None], yi[:,:,None], xi[:,None,:]]`` makes PyTorch
    # materialize three broadcasted (c, ntaps, ntaps) INT64 index grids (8 bytes
    # each) before the gather -- 6*ntaps**2 in 4-byte units, three times the whole
    # float slab. Omitting them (the old 2*ntaps**2 model) undersized the chunk ~3x
    # and OOM'd on large padded grids. Terms:
    #   6*ntaps**2 : 3 broadcasted int64 index grids (the real peak)
    #   2*ntaps**2 : the gathered slab + its (slab * wx) product
    #   6*ntaps    : xi/yi/zi int64 tap tables (3 * ntaps * 2)
    #   3*ntaps    : wx/wy/wz float tap tables
    #   8          : per-point coord/base scratch
    bytes_per_point = (8 * ntaps**2 + 9 * ntaps + 8) * 4
    # empty_cache=False: this runs once per resample (hundreds of times in a 4-D
    # warp), and empty_cache would force a device sync + allocator churn on each.
    # The resulting reserved-inclusive reading only underestimates free memory, so
    # chunks stay safe.
    avail = get_available_memory(device, empty_cache=False)
    chunk = int(avail // max(1, bytes_per_point))
    result = max(1, min(n_points, chunk))
    if cache is not None:
        cache[key] = result
    return result


_compiled_kernel_fns: dict[tuple, object] = {}


def _kernel_compile_key(kernel_fn, dt: str) -> tuple:
    """Cache key for a compiled tap-weight kernel."""
    return (getattr(kernel_fn, "__name__", repr(kernel_fn)), dt)


def _get_kernel_fn(kernel_fn, device: torch.device):
    """Return the compiled tap-weight kernel once the gather has earned a compile.

    A weight evaluation is a long elementwise chain -- wsinc5 is a sinc, a
    window, a renormalize -- that eager torch walks as ~20 separate passes over
    the point array. Inductor fuses it into one: measured 9.78 -> 1.96 ms (5.0x)
    for wsinc5 and 1.47 -> 0.36 ms (4.1x) for cubic at 311,904 points, both
    bit-identical. It matters because only the GATHER was ever compiled, and the
    weights feeding it cost more than it does: a ds005165 CPU profile had
    _wsinc5_kernel at 32.5s of ffs_nwarp's 135.6s against ~13.7s in the compiled
    gather, and _cubic_kernel at 9.4s of ffs_allineate's 54.1s against 3.8s.

    Gated on the gather's decision rather than a second eager budget: both
    compile in the same call, so one calibration covers the pair and there is no
    separate number to keep honest. ``_record_compile_cost`` then measures the
    warmup they now share.
    """
    dt = device.type
    if (
        _already_compiling()
        or dt not in ("cpu", "cuda")
        or _no_compile_depth
        or os.environ.get("FFS_NWARP_NO_COMPILE") == "1"
    ):
        return kernel_fn
    # Presence alone is not enough: a failed compile stores the eager function.
    gather = _compiled_gather_contract.get(dt)
    if gather is None or gather is _gather_contract:
        return kernel_fn
    key = _kernel_compile_key(kernel_fn, dt)
    existing = _compiled_kernel_fns.get(key)
    if existing is not None:
        return existing
    try:
        if kernel_fn is _wsinc5_kernel:
            # Read the params per call and pass them in, so they are guarded
            # values rather than constants frozen into the trace.
            inner = compile_with_eager_fallback(_wsinc5_taps, dynamic=True)

            def compiled(fx: Tensor) -> Tensor:
                return inner(fx, *_wsinc5_params())
        else:
            compiled = compile_with_eager_fallback(kernel_fn, dynamic=True)
    except Exception:
        compiled = kernel_fn  # compile unavailable on this build
    _compiled_kernel_fns[key] = compiled
    return compiled


def _axis_weights(kernel_fn, frac: Tensor) -> Tensor:
    """Per-axis kernel weights, reusing the kernel eval across repeated offsets.

    S1: a regular output grid commensurate with the warp's grid produces only a
    handful of distinct fractional offsets per axis (one, for an aligned grid),
    so evaluating the kernel on the *unique* fracs and gathering is far cheaper
    than the per-voxel eval AFNI does. A cheap probe (unique count on a 256-point
    prefix) detects low repetition; on arbitrary per-voxel displacements -- the
    common final-apply case -- it shows ~all-distinct and we skip straight to the
    direct eval, so the unique sort never runs on the hot path. The unique match
    is exact (no quantization), so the result is bit-identical to a direct eval.
    """
    # torch.unique has no derivative (_unique2), so the dedup path would break the
    # autograd optimizers (allineate/qwarp refine backward through the resample).
    c = frac.numel()
    # Keep the differentiable path eager: the optimizers backward through here,
    # and the compile buys nothing on the handful of points they evaluate.
    fn = kernel_fn if frac.requires_grad else _get_kernel_fn(kernel_fn, frac.device)
    if c >= 64 and not frac.requires_grad:
        probe = frac[: min(256, c)]
        if torch.unique(probe).numel() * 4 < probe.numel():
            uniq, inv = torch.unique(frac, return_inverse=True)
            return fn(uniq)[inv]
    return fn(frac)


def _gather_contract(
    source: Tensor,
    xi: Tensor,
    yi: Tensor,
    zi: Tensor,
    wx: Tensor,
    wy: Tensor,
    wz: Tensor,
) -> Tensor:
    """Three-pass separable gather+contract for one chunk (AFNI wsinc5p order).

    For each z-tap, gather that ``(c, ty, tx)`` plane, contract X then Y into a
    scalar, accumulate over Z. ``xi/yi/zi`` are clamped ``(c, ntaps)`` index
    tables; ``wx/wy/wz`` the ``(c, ntaps)`` weights. Pulled out as a standalone
    function so :func:`_get_gather_contract` can hand it to ``torch.compile`` --
    inductor fuses the gather with the multiply-reduce and never materializes the
    ntaps planes, ~10x over eager on both CPU and CUDA (measured). Eager and
    compiled share this one body.

    ``source`` may carry a leading channel dim ``(C, nz, ny, nx)``: co-registered
    channels sampled at the *same* coords (e.g. mag + real + imag for phase warps)
    share the index tables and kernel weights, so only the gather+contract is
    repeated per channel. Output is ``(C, c)`` then, else ``(c,)``.
    """
    ntaps = xi.shape[1]
    batched = source.dim() == 4
    if batched:
        # (C, c) accumulator; the channel axis broadcasts through the contraction.
        acc = torch.zeros((source.shape[0], xi.shape[0]), dtype=source.dtype, device=source.device)
        for t in range(ntaps):
            plane = source[
                :, zi[:, t][:, None, None], yi[:, :, None], xi[:, None, :]
            ]  # (C,c,ty,tx)
            sx = (plane * wx[:, None, :]).sum(dim=3)  # (C, c, ty)  contract X
            sxy = (sx * wy).sum(dim=2)  # (C, c)          contract Y
            acc = acc + sxy * wz[:, t]  # accumulate Z (broadcast over C)
        return acc
    acc = torch.zeros(xi.shape[0], dtype=source.dtype, device=source.device)
    for t in range(ntaps):
        plane = source[zi[:, t][:, None, None], yi[:, :, None], xi[:, None, :]]
        sx = (plane * wx[:, None, :]).sum(dim=2)  # (c, ty)  contract X
        sxy = (sx * wy).sum(dim=1)  # (c,)     contract Y
        acc = acc + sxy * wz[:, t]  # accumulate Z
    return acc


# The three-pass eager gather materializes a (C, chunk, ntaps, ntaps) plane ntaps
# times over; torch.compile avoids that -- inductor fuses the gather with the
# multiply-reduce and never materializes the planes: ~10x on BOTH CPU and CUDA
# (measured wsinc5 gather 461->43 ms on an RTX 5070 Ti). A hand-written Triton
# kernel was prototyped and only matched inductor (1.02-1.07x) -- inductor already
# emits near-optimal Triton here -- so it was not worth the CUDA-only complexity.
#
# When to switch from eager to compiled is a payback question, and the two sides
# scale differently: the eager cost grows with the data, while the warmup is a
# near-constant property of the machine and torch build. It is NOT amortized by
# inductor's FX graph cache -- that cache elides Triton codegen, but dynamo
# tracing, fake-tensor propagation, guard construction and even hashing the cache
# key are redone in every process (measured 2.1s against a fully warm 2.9 GB
# cache, of which the cache load was 0.07s). A tool run as N short-lived CLI
# invocations therefore pays it N times, which is how ffs_moco lost ~1.4s/run in
# the benchmark while looking fine under -batch.
#
# So the gate is time, not call counts or voxel counts: accumulate eager seconds
# and compile once they reach what a warmup actually costs *here*, measured on the
# first compile and remembered across runs. Worst case (workload ends right after
# the switch) is ~2x the warmup; best case is the full ~10x on everything after
# it. Disable entirely with FFS_NWARP_NO_COMPILE=1.
#
# dynamic=True on BOTH devices, because the batch dim is a *content-dependent*
# count, not a property of the data: _separable_resample_3d hands us only the
# heavy voxels (in_bounds & ~tiny), and how many survive shifts with the
# transform. Registering a moving series therefore mints a graph per volume.
# CPU was on static shapes for the fusion, but the churn dwarfs it -- across 12
# transforms with a realistically drifting M (480,807 down to 459,000, the range
# one 300-volume run actually produces): eager 151 ms/call, dynamic=False 948
# ms/call, dynamic=True 20 ms/call. Static shapes blow dynamo's recompile cap of
# 8 and fall back to eager for the rest of the process, having paid for eight
# compiles first -- 6x SLOWER than never compiling at all.
_COMPILE_COST_BOOTSTRAP_S = 2.0  # only until the first real measurement lands
_eager_seconds = {"cpu": 0.0, "cuda": 0.0}
_pending_cuda_timings: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
_compiled_gather_contract: dict[str, object] = {}
_compile_cost_cache: dict[str, float] = {}
_compile_pending_measure: set[str] = set()
_no_compile_depth = 0


# Bumped whenever the compile itself changes shape (flags, or what gets traced)
# or how the cost is recorded: a cost measured under the old regime does not
# predict the new one. v2 = the move to dynamic=True, whose recorded costs were
# inflated by recompile churn. v3 = keeping the cheapest measurement rather than
# the last, which discards the cold-compile high-water marks v2 accumulated (a
# CPU shear entry had drifted to 25.2s against a 5.9s warm cost).
_COMPILE_COST_SCHEMA = "v3"


def _compile_cost_key(dt: str, what: str = "gather") -> str:
    """Warmup cost is per device type and per torch build, so a torch upgrade
    recalibrates rather than inheriting a stale number.

    ``what`` namespaces the entry per compiled function: the gather and the 1D
    shear pass (shear._get_shear_interp) have genuinely different warmups -- the
    shear's cold compile measured 4x the gather's -- so sharing one key makes
    whichever compiled last mis-gate the other.
    """
    return f"{what}:{dt}:{torch.__version__}:{_COMPILE_COST_SCHEMA}"


def _compile_cost_path() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(root) / "fastfuncstuff" / "gather_compile_cost.json"


def _measured_compile_cost(dt: str, what: str = "gather", bootstrap: float | None = None) -> float:
    """Seconds a torch.compile warmup costs on this machine, from the last time we
    paid one. Falls back to a bootstrap prior that the first real measurement
    replaces -- an unfamiliar machine mis-compiles at most once.

    The number wanted here is what the NEXT process will pay, and that is the
    warm-cache cost: a cold inductor cache costs several times a warm one (the
    same shear graph measured 11.8s cold against 5.9s in a following process,
    and the CPU calibration this replaced had drifted to 25.2s). So the record
    keeps the cheapest measurement for a key rather than the last, which is why
    a first-ever cold compile no longer sets the bar for every run after it.
    """
    key = _compile_cost_key(dt, what)
    if key in _compile_cost_cache:
        return _compile_cost_cache[key]
    cost = _COMPILE_COST_BOOTSTRAP_S if bootstrap is None else bootstrap
    try:
        with open(_compile_cost_path()) as f:
            stored = json.load(f).get(key)
        if isinstance(stored, int | float) and stored > 0:
            cost = float(stored)
    except (OSError, ValueError):
        pass  # no calibration yet, or an unreadable cache -- the prior is fine
    _compile_cost_cache[key] = cost
    return cost


# A "warmup" faster than this did not include a compile -- something short-
# circuited -- and must not be allowed to pin the bar near zero.
_MIN_CREDIBLE_COMPILE_S = 0.05


def _record_compile_cost(dt: str, seconds: float, what: str = "gather") -> None:
    """Persist the cheapest warmup seen for this key. Best-effort: a read-only or
    racing cache only means the next process uses the prior again.

    Cheapest, not latest, because the gate is asking what a warmup costs in
    steady state and a cold-cache compile is a one-off that will not repeat for
    that graph. Recording the last value instead let one cold compile set a bar
    2-4x too high, and every process after it then burned that many seconds of
    eager work -- at ~13x the compiled rate -- before it would switch."""
    key = _compile_cost_key(dt, what)
    if seconds < _MIN_CREDIBLE_COMPILE_S:
        return
    path = _compile_cost_path()
    try:
        try:
            with open(path) as f:
                data = json.load(f)
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        # Against the FILE, never the in-memory value: that one may still hold the
        # bootstrap prior, and mining a prior would record a warmup nobody paid.
        stored = data.get(key)
        if isinstance(stored, int | float) and stored > 0:
            seconds = min(seconds, float(stored))
        data[key] = seconds
        _compile_cost_cache[key] = seconds
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, path)  # atomic, so a concurrent reader never sees a partial file
    except OSError:
        _compile_cost_cache[key] = seconds  # unwritable cache: at least this process learns


@contextmanager
def no_gather_compile():
    """Keep the resample gather eager for a block of one-shot work.

    Some callers know statically that their resamples run once per process --
    ffs_moco's derivative images, for instance. No accumulated-time heuristic can
    infer that from the inside (six full-volume resamples look exactly like the
    start of a long loop), so the call site declares it. Work inside the block is
    also kept out of the eager budget: it must not push a *later* loop over the
    line on its own.
    """
    global _no_compile_depth
    _no_compile_depth += 1
    try:
        yield
    finally:
        _no_compile_depth -= 1


def _already_compiling() -> bool:
    """True while dynamo is tracing us (i.e. a caller wrapped the whole resample
    in ``torch.compile`` — e.g. ffs_moco's ``torch.compile(resample_affine_fast)``).
    dynamo constant-folds this to True during trace and False otherwise."""
    is_comp = getattr(torch.compiler, "is_compiling", None)
    try:
        return bool(is_comp()) if is_comp is not None else False
    except Exception:
        return False


def _drain_cuda_timings() -> None:
    """Fold finished CUDA event pairs into the eager budget.

    ``query()`` rather than ``synchronize()``: the whole point of the budget is to
    be free, and a pair that isn't ready yet simply counts on the next call.
    """
    if not _pending_cuda_timings:
        return
    unfinished = []
    for start, end in _pending_cuda_timings:
        if end.query():
            _eager_seconds["cuda"] += start.elapsed_time(end) / 1000.0
        else:
            unfinished.append((start, end))
    _pending_cuda_timings[:] = unfinished


def _budget_accounted(device: torch.device) -> bool:
    """Whether this call's runtime should feed the eager budget at all."""
    return (
        device.type in ("cpu", "cuda")
        and not _no_compile_depth
        and not _already_compiling()
        and device.type not in _compiled_gather_contract
        and os.environ.get("FFS_NWARP_NO_COMPILE") != "1"
    )


def _get_gather_contract(device: torch.device):
    """Return the compiled _gather_contract once eager time has covered what a
    warmup costs on this machine, else the eager function.

    If a caller already has us inside a ``torch.compile`` trace, return the EAGER
    function and skip the budget entirely: dynamo inlines it into the caller's
    graph, and — critically — we never touch the module globals while traced. That
    mutation is invisible to eager use but becomes a dynamo guard when traced,
    which recompiles on every call and melts down (the ffs_moco `-cost` resample
    path hit exactly this)."""
    dt = device.type
    if (
        _already_compiling()
        or dt not in ("cpu", "cuda")
        or _no_compile_depth
        or os.environ.get("FFS_NWARP_NO_COMPILE") == "1"
    ):
        return _gather_contract
    existing = _compiled_gather_contract.get(dt)
    if existing is not None:
        return existing
    if dt == "cuda":
        _drain_cuda_timings()
    if _eager_seconds[dt] < _measured_compile_cost(dt):
        return _gather_contract
    try:
        compiled = compile_with_eager_fallback(_gather_contract, dynamic=True)
    except Exception:
        compiled = _gather_contract  # compile unavailable
    _compiled_gather_contract[dt] = compiled
    if compiled is not _gather_contract:
        _compile_pending_measure.add(dt)  # first call through it pays the warmup
    return compiled


# A CPU call with more heavy points than this is split into chunks with the compile
# gate re-checked between them (see _separable_resample_3d).
_REGATE_MIN_POINTS = 1 << 20


def _one_pass_on_metal(source: Tensor, x: Tensor, y: Tensor, z: Tensor, kernel_name: str) -> bool:
    """Whether metal_kernels.separable_resample_metal can stand in for the gather: float32,
    no gradient, and wsinc5 with AFNI's radius and an uncut taper."""
    if source.device.type != "mps" or not _KERNELS[kernel_name][2]:
        return False
    if any(t.dtype != torch.float32 for t in (source, x, y, z)):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in (source, x, y, z)):
        return False
    irad, _, wcut, _ = _wsinc5_params()
    return kernel_name != "wsinc5" or (irad == 5 and wcut == 0.0)


def _separable_resample_3d(
    source: Tensor,
    x_coords: Tensor,
    y_coords: Tensor,
    z_coords: Tensor,
    kernel_name: str,
) -> Tensor:
    """Resample a 3D volume using separable 1D kernel interpolation.

    Applied separably in three passes per AFNI's ``GA_interp_wsinc5p``: for each
    z-tap plane, contract along X then Y into a scalar, then accumulate across Z
    weighted by the z kernel. This keeps only an ``(ntaps, ntaps)`` slab live at
    a time instead of the full ``ntaps**3`` neighborhood -- ~10x less peak memory
    for wsinc5, so chunks can be ~10x larger. The result is mathematically
    identical to the one-shot ``einsum("ctuv,ct,cu,cv->c")`` contraction.

    Args:
        source: (nz, ny, nx), or (C, nz, ny, nx) to resample several co-registered
            channels through the *same* coordinates in one pass -- the OOB mask,
            grid-node fast path, index tables and kernel weights are all built once
            and only the gather+contract repeats per channel. Output gains the same
            leading ``C`` axis then.
        x_coords, y_coords, z_coords: output sample locations in index space.
        kernel_name: one of "wsinc5", "cubic", "quintic", "heptic", or a name in
            ``prefiltered_interp.TAPS``.

    Returns:
        Resampled volume with same shape as coordinate arrays (a leading ``C`` axis
        is prepended when ``source`` is channel-batched).
    """
    if _one_pass_on_metal(source, x_coords, y_coords, z_coords, kernel_name):
        from ..metal_kernels import separable_resample_metal

        _, wrad, _, hamming = _wsinc5_params()
        pts = (c.reshape(-1) for c in (x_coords, y_coords, z_coords))
        out = separable_resample_metal(source, *pts, kernel_name, float(wrad), bool(hamming))
        return out.reshape((*source.shape[:-3], *x_coords.shape))
    # The gather below runs correctly on Metal but loses badly there (3-19x, see
    # _MPS_CPU_OPS): it is launch-bound, taking much the same time for 0.1M output voxels
    # as for 12.6M, where the CPU scales with the work. The round trip is ~1 ms on unified
    # memory, so routing wins even when the caller wants the result back on MPS.
    run_on = cpu_if_mps(source.device, "separable_resample")
    if run_on != source.device:
        out = _separable_resample_3d(
            source.to(run_on),
            x_coords.to(run_on),
            y_coords.to(run_on),
            z_coords.to(run_on),
            kernel_name,
        )
        return out.to(source.device)

    needs_grad = torch.is_grad_enabled() and (
        source.requires_grad
        or x_coords.requires_grad
        or y_coords.requires_grad
        or z_coords.requires_grad
    )
    default_wsinc = kernel_name != "wsinc5" or _wsinc5_params() == (5, 5.001, 0.0, False)
    if (
        separable_resample_3d_triton is not None
        and not _triton_interp_unavailable
        and source.device.type == "cuda"
        and source.dtype == torch.float32
        and source.dim() == 3
        and x_coords.numel() >= 65536
        and not needs_grad
        and default_wsinc
        and kernel_name not in TAPS
        and not _already_compiling()
        and os.environ.get("FFS_INTERP_NO_TRITON") != "1"
    ):
        try:
            return separable_resample_3d_triton(source, x_coords, y_coords, z_coords, kernel_name)
        except AssertionError:
            raise  # a failed assertion is a bug here, not a missing GPU capability
        except Exception as exc:  # pragma: no cover - needs a Triton-hostile GPU
            # A driver or architecture that cannot build the kernel must degrade
            # to the portable gather, not abort a run mid-series. Latch it off so
            # the failure costs one attempt, not one per frame. Safe to mutate the
            # global here: the gate above keeps us out of any dynamo trace.
            _set_triton_interp_unavailable(
                f"fused CUDA interpolation unavailable ({type(exc).__name__}: {exc}); "
                "falling back to the portable resampler"
            )

    kernel_fn, _, use_floor = _KERNELS[kernel_name]
    H = _kernel_half_width(kernel_name)  # wsinc5 honors AFNI_WSINC5_RADIUS
    batched = source.dim() == 4
    n_ch = source.shape[0] if batched else 1
    nz, ny, nx = source.shape[-3:]
    out_shape = x_coords.shape
    device = source.device
    dtype = source.dtype
    x_flat = x_coords.reshape(-1)
    y_flat = y_coords.reshape(-1)
    z_flat = z_coords.reshape(-1)
    N = x_flat.numel()

    if use_floor:
        # Floor convention: fx in [0,1), taps offset from floor position.
        # cubic(H=2): 4 taps [-1..+2], quintic(H=3): 6 [-2..+3],
        # heptic(H=4): 8 [-3..+4], wsinc5(H=5): 10 [-4..+5].
        ntaps = H * 2
        offsets = torch.arange(-(H - 1), H + 1, device=device)  # (ntaps,)
    else:
        # Round convention: frac in [-0.5, 0.5], symmetric taps [-H..+H].
        ntaps = 2 * H + 1
        offsets = torch.arange(-H, H + 1, device=device)

    fused = device.type == "cpu" and dtype == torch.float32 and not needs_grad and use_floor
    if fused and (kernel_name != "wsinc5" or (H == 5 and _wsinc5_params()[2] == 0.0)):
        # Bounds, grid nodes, weights and taps in one pass per point: no masks, no index
        # tables, no planes, no compile warm-up.
        from .numba_kernels import separable_resample_cpu

        out = separable_resample_cpu(
            source, x_flat, y_flat, z_flat, kernel_name, _wsinc5_params(), zero_outside=True
        )
        return out.reshape((n_ch, *out_shape) if batched else out_shape)

    result = torch.zeros((n_ch, N) if batched else (N,), dtype=dtype, device=device)
    samples = source
    if kernel_name in PREFILTERED:
        source = prefilter(source, kernel_name)
    margin = 0
    if kernel_name in TAPS:
        margin, source = edge_margin(kernel_name), pad_edges(source, kernel_name)

    # Per-point bases (cheap elementwise) for the OOB and grid-node masks below.
    if use_floor:
        xb_all, yb_all, zb_all = x_flat.floor(), y_flat.floor(), z_flat.floor()
    else:
        xb_all, yb_all, zb_all = x_flat.round(), y_flat.round(), z_flat.round()

    # S2 (AFNI :630-632): out-of-bounds centers contribute nothing (outval=0).
    # result starts at 0, so we simply never compute them. Bounds match the old
    # end-zeroing window [-0.5, n-0.5], so in-bounds output is unchanged -- this
    # just skips the kernel for voxels that would have been zeroed (often
    # 30-50% of the grid for skull-stripped / cropped-FOV warps).
    in_bounds = (
        (x_flat >= -0.5)
        & (x_flat <= nx - 0.5)
        & (y_flat >= -0.5)
        & (y_flat <= ny - 0.5)
        & (z_flat >= -0.5)
        & (z_flat <= nz - 0.5)
    )

    # S3 (AFNI ISTINY, :638-641): a center sitting on a grid node (fractional
    # part < 1e-4 on every axis) interpolates to that node's value for every
    # kernel here, so take it directly and keep it out of the heavy gather.
    # The shortcut is a plain lookup, so it carries no dependence on the
    # coordinates -- fine for a forward resample, fatal when the caller is
    # differentiating the cost w.r.t. them (allineate's Adam refine). An exact
    # identity start puts *every* point on a node, which made the whole cost
    # grad-free; take the heavy path instead whenever the coords carry grad.
    differentiable = torch.is_grad_enabled() and (
        x_flat.requires_grad or y_flat.requires_grad or z_flat.requires_grad
    )
    tiny = (
        in_bounds
        & ((x_flat - xb_all).abs() < 1e-4)
        & ((y_flat - yb_all).abs() < 1e-4)
        & ((z_flat - zb_all).abs() < 1e-4)
    )
    if differentiable:
        tiny = torch.zeros_like(in_bounds)
    if bool(tiny.any()):
        ti = tiny.nonzero(as_tuple=True)[0]
        node = samples[
            ...,
            zb_all[ti].long().clamp(0, nz - 1),
            yb_all[ti].long().clamp(0, ny - 1),
            xb_all[ti].long().clamp(0, nx - 1),
        ]  # (C, n_tiny) when batched, else (n_tiny,)
        result[..., ti] = node

    heavy = in_bounds & ~tiny
    idx = heavy.nonzero(as_tuple=True)[0]
    M = idx.numel()
    if M == 0:
        return result.reshape((n_ch, *out_shape) if batched else out_shape)
    xin, yin, zin = x_flat[idx], y_flat[idx], z_flat[idx]

    # Chunk over the surviving voxels: the gather materializes a
    # (C, chunk, ntaps, ntaps) slab per z-tap, so chunking keeps peak memory
    # bounded (and makes the kernel affordable on MPS/CPU and auto-padded grids).
    # The channel count scales the slab, so shrink the chunk to match.
    chunk = max(1, _resample_chunk_size(M, ntaps, device) // n_ch)
    offsets = offsets + margin
    nz, ny, nx = nz + 2 * margin, ny + 2 * margin, nx + 2 * margin
    if fused:
        # A non-default wsinc5 (AFNI_WSINC5_RADIUS, _TAPERCUT): same idea, any tap count.
        from .numba_kernels import separable_resample_cpu

        result[..., idx] = separable_resample_cpu(
            source, xin, yin, zin, kernel_name, _wsinc5_params()
        )
        return result.reshape((n_ch, *out_shape) if batched else out_shape)
    gather_contract = _get_gather_contract(device)  # compiled once eager time pays for it
    # On the CPU one call can be the whole job: ffs_allineate's final wsinc5 is a
    # single 21 s eager call in a fresh process, so a gate checked once per call
    # never sees the time it is spending. Split a long eager call into a few
    # chunks and re-ask the gate between them (CPU only: CUDA time is async, and
    # its eager path is the Triton kernel above anyway).
    regate = (
        device.type == "cpu"
        and gather_contract is _gather_contract
        and M > _REGATE_MIN_POINTS
        and not needs_grad
        and _budget_accounted(device)
    )
    if regate:
        chunk = min(chunk, max(_REGATE_MIN_POINTS // 4, M // 16))
    measuring_warmup = device.type in _compile_pending_measure
    accounted = _budget_accounted(device)
    # Wall clock for the warmup (it is host-side work, which CUDA events can't
    # see); CUDA events for the eager budget (the work is async, so wall clock
    # would time the launches, not the kernels).
    t_wall = time.perf_counter() if (measuring_warmup or accounted) else 0.0
    ev_start = ev_end = None
    if accounted and device.type == "cuda":
        ev_start, ev_end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        ev_start.record()
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        xf, yf, zf = xin[s:e], yin[s:e], zin[s:e]

        if use_floor:
            xb, yb, zb = xf.floor(), yf.floor(), zf.floor()
        else:
            xb, yb, zb = xf.round(), yf.round(), zf.round()

        wx = _axis_weights(kernel_fn, xf - xb)  # (c, ntaps)
        wy = _axis_weights(kernel_fn, yf - yb)
        wz = _axis_weights(kernel_fn, zf - zb)

        # Clamped (c, ntaps) index tables; the three-pass gather+contract is in
        # _gather_contract so the CPU path can run it under torch.compile.
        xi = (xb.long()[:, None] + offsets[None, :]).clamp(0, nx - 1)  # (c, ntaps)
        yi = (yb.long()[:, None] + offsets[None, :]).clamp(0, ny - 1)
        zi = (zb.long()[:, None] + offsets[None, :]).clamp(0, nz - 1)

        if regate:
            t_chunk = time.perf_counter()
            result[..., idx[s:e]] = gather_contract(source, xi, yi, zi, wx, wy, wz)
            if gather_contract is _gather_contract:
                _eager_seconds["cpu"] += time.perf_counter() - t_chunk
                gather_contract = _get_gather_contract(device)
            elif "cpu" in _compile_pending_measure:
                # The first chunk through the compiled function paid the warmup.
                _compile_pending_measure.discard("cpu")
                _record_compile_cost("cpu", time.perf_counter() - t_chunk)
            continue
        result[..., idx[s:e]] = gather_contract(source, xi, yi, zi, wx, wy, wz)

    if regate:
        return result.reshape((n_ch, *out_shape) if batched else out_shape)
    if measuring_warmup:
        # This call ran the compile; almost all of the wall time is it. Remember
        # what it cost so the next process gates on this machine's number.
        _compile_pending_measure.discard(device.type)
        _record_compile_cost(device.type, time.perf_counter() - t_wall)
    elif accounted:
        if ev_end is not None and ev_start is not None:
            ev_end.record()
            _pending_cuda_timings.append((ev_start, ev_end))
        else:
            _eager_seconds[device.type] += time.perf_counter() - t_wall

    return result.reshape((n_ch, *out_shape) if batched else out_shape)


def wsinc5_resample_3d(
    source: Tensor,
    x_coords: Tensor,
    y_coords: Tensor,
    z_coords: Tensor,
) -> Tensor:
    """Resample a 3D volume at arbitrary coordinates using separable wsinc5."""
    return _separable_resample_3d(source, x_coords, y_coords, z_coords, "wsinc5")


def cubic_resample_3d(
    source: Tensor,
    x_coords: Tensor,
    y_coords: Tensor,
    z_coords: Tensor,
) -> Tensor:
    """Resample using cubic (4-tap) Lagrange interpolation (AFNI -cubic)."""
    return _separable_resample_3d(source, x_coords, y_coords, z_coords, "cubic")


def quintic_resample_3d(
    source: Tensor,
    x_coords: Tensor,
    y_coords: Tensor,
    z_coords: Tensor,
) -> Tensor:
    """Resample using quintic (6-tap) Lagrange interpolation (AFNI -quintic)."""
    return _separable_resample_3d(source, x_coords, y_coords, z_coords, "quintic")


def heptic_resample_3d(
    source: Tensor,
    x_coords: Tensor,
    y_coords: Tensor,
    z_coords: Tensor,
) -> Tensor:
    """Resample using heptic (8-tap) Lagrange interpolation (AFNI -heptic)."""
    return _separable_resample_3d(source, x_coords, y_coords, z_coords, "heptic")


# ---------------------------------------------------------------------------
# Batched interpolation for parallel patch processing
# ---------------------------------------------------------------------------


def batched_trilinear_interpolate(
    volume: Tensor,
    x: Tensor,
    y: Tensor,
    z: Tensor,
) -> Tensor:
    """Interpolate a single volume at (B, V) locations.

    Args:
        volume: (nz, ny, nx) single volume.
        x, y, z: each (B, V) - B patches, V voxels each.

    Returns:
        (B, V) interpolated values.
    """
    B, V = x.shape
    nz, ny, nx = volume.shape

    gx = 2.0 * x / (nx - 1) - 1.0 if nx > 1 else x * 0.0
    gy = 2.0 * y / (ny - 1) - 1.0 if ny > 1 else y * 0.0
    gz = 2.0 * z / (nz - 1) - 1.0 if nz > 1 else z * 0.0

    # (B, 1, 1, V, 3) grid for grid_sample
    grid = torch.stack([gx, gy, gz], dim=-1)[:, None, None, :, :]

    # Expand volume to batch: (B, 1, D, H, W) via broadcast
    vol_5d = volume[None, None].expand(B, 1, nz, ny, nx)

    result = _grid_sample_3d(vol_5d, grid)
    return result.reshape(B, V)


def batched_interp_3ch(
    vol_3ch: Tensor,
    x: Tensor,
    y: Tensor,
    z: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Interpolate a 3-channel volume at (B, V) locations in one grid_sample call.

    This fuses the 3 separate warp displacement interpolations into one call.

    Args:
        vol_3ch: (3, nz, ny, nx) - stacked xd, yd, zd fields.
        x, y, z: each (B, V) - sample locations.

    Returns:
        Three tensors of shape (B, V). They are views into one packed result --
        see :func:`batched_interp_3ch_packed` if you want it whole.
    """
    packed = batched_interp_3ch_packed(vol_3ch, x, y, z)
    return packed[:, 0], packed[:, 1], packed[:, 2]


def batched_interp_3ch_packed(
    vol_3ch: Tensor,
    x: Tensor,
    y: Tensor,
    z: Tensor,
) -> Tensor:
    """:func:`batched_interp_3ch` without splitting the result: one (B, 3, V) tensor.

    The three channels come out of ``grid_sample`` already packed along a single
    contiguous axis, so a caller that wants them stacked should take this and read
    it by stride rather than take the split views and ``torch.stack`` them back
    together -- that restack copies three volume-equivalents per call, and in the
    qwarp Gauss-Newton loop it ran once per iteration.
    """
    B, V = x.shape
    _, nz, ny, nx = vol_3ch.shape

    gx = 2.0 * x / (nx - 1) - 1.0 if nx > 1 else x * 0.0
    gy = 2.0 * y / (ny - 1) - 1.0 if ny > 1 else y * 0.0
    gz = 2.0 * z / (nz - 1) - 1.0 if nz > 1 else z * 0.0

    grid = torch.stack([gx, gy, gz], dim=-1)[:, None, None, :, :]  # (B, 1, 1, V, 3)

    # (B, 3, D, H, W) via expand
    vol_5d = vol_3ch[None].expand(B, 3, nz, ny, nx)

    result = _grid_sample_3d(vol_5d, grid)
    # result: (B, 3, 1, 1, V) -> (B, 3, V)
    return result.reshape(B, 3, V)


def linear_slope(vol: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    """(3, B, V) slope of ``vol``'s linear interpolation at (B, V) voxel positions, along x,
    y and z: from the two voxels it lies between, on a voxel from that one and the next.

    Interpolating central differences instead (:func:`torch.gradient`) hides a cost's rise
    when a shift of part of a voxel averages neighbours and blurs noise away. For moves
    under a voxel in unsmoothed EPIs that is much of the cost."""
    if x.device.type == "cuda":
        try:
            from .newton_triton import linear_slope_triton
        except Exception:  # pragma: no cover - Triton is optional and CUDA-only
            pass
        else:
            return linear_slope_triton(vol, x, y, z)
    elif x.device.type == "cpu":
        from .newton_cpu import linear_slope_cpu

        return linear_slope_cpu(vol, x, y, z)
    return _linear_slope_torch(vol, x, y, z)


def _linear_slope_torch(vol: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    nz, ny, nx = vol.shape
    flat = vol.reshape(-1)
    lo = [c.floor() for c in (x, y, z)]
    u, v, w = (c - f for c, f in zip((x, y, z), lo, strict=True))
    i, j, k = (
        [(f.long() + d).clamp(0, n - 1) for d in (0, 1)]
        for f, n in zip(lo, (nx, ny, nz), strict=True)
    )
    c = [[[flat[(kk * ny + jj) * nx + ii] for ii in i] for jj in j] for kk in k]
    q, s, t = 1 - u, 1 - v, 1 - w
    (a00, b00), (a10, b10) = c[0]
    (a01, b01), (a11, b11) = c[1]
    return torch.stack([
        t * (s * (b00 - a00) + v * (b10 - a10)) + w * (s * (b01 - a01) + v * (b11 - a11)),
        t * (q * (a10 - a00) + u * (b10 - b00)) + w * (q * (a11 - a01) + u * (b11 - b01)),
        s * (q * (a01 - a00) + u * (b01 - b00)) + v * (q * (a11 - a10) + u * (b11 - b10)),
    ])  # fmt: skip


def _compose_cpu_applies(
    source: Tensor, warp_3ch: Tensor | None, base_i: Tensor | None, patch_xd: Tensor
) -> bool:
    """Whether the fused Numba compose-and-sample can stand in for the torch route.

    Same contract as the Triton branch (no autograd: the Adam path backpropagates
    through the tensor form), on the CPU, float32 throughout. Off under
    torch.compile, which is also the switch the tests use to reach the torch route.
    """
    return (
        warp_3ch is not None
        and base_i is not None
        and source.device.type == "cpu"
        and source.dim() == 3
        and source.dtype == torch.float32
        and warp_3ch.dtype == torch.float32
        and patch_xd.dtype == torch.float32
        and base_i.dtype == torch.float32
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
    )


def batched_compose_and_interpolate(
    source: Tensor,
    global_xd: Tensor,
    global_yd: Tensor,
    global_zd: Tensor,
    patch_xd: Tensor,
    patch_yd: Tensor,
    patch_zd: Tensor,
    ii_p: Tensor,
    jj_p: Tensor,
    kk_p: Tensor,
    ibots: Tensor,
    jbots: Tensor,
    kbots: Tensor,
    nx: int,
    ny: int,
    nz: int,
    global_warp_3ch: Tensor | None = None,
    base_i: Tensor | None = None,
    base_j: Tensor | None = None,
    base_k: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compose patch warps with global warp and interpolate source for B patches.

    This is the fused hot-path operation: one call handles warp composition
    and source sampling for all patches in a checkerboard phase.

    Args:
        source: (nz, ny, nx) source image.
        global_xd/yd/zd: (nz, ny, nx) current global displacement.
        patch_xd/yd/zd: (B, V) local patch displacements.
        ii_p/jj_p/kk_p: (V,) local coordinate grids for a patch.
        ibots/jbots/kbots: (B,) patch origin offsets.
        nx, ny, nz: Full image dimensions.
        global_warp_3ch: Optional pre-stacked (3, nz, ny, nx) tensor with
            [global_xd, global_yd, global_zd]. Avoids re-stacking every
            optimizer iteration (~45 MB saved per call for typical volumes).
        base_i/base_j/base_k: Optional pre-computed (B, V) coordinate offsets
            (ibots[:, None] + ii_p[None, :]). Avoids recomputing every iteration.

    Returns:
        warped_vals: (B, V) interpolated source values.
        ah_xd, ah_yd, ah_zd: (B, V) composed displacement fields.
    """
    # One kernel for the whole thing: the coordinate bookkeeping around these two
    # gathers is ~40 (B, V) passes and two grid stacks, none of which anything but
    # grid_sample's calling convention requires. Not differentiable, so the Adam
    # path -- which backpropagates through exactly this -- keeps the tensor form.
    if (
        compose_and_interpolate_triton is not None
        and not _compose_triton_unavailable
        and global_warp_3ch is not None
        and base_i is not None
        and source.device.type == "cuda"
        and source.dtype == torch.float32
        and source.dim() == 3
        and not torch.is_grad_enabled()
        and os.environ.get("FFS_COMPOSE_NO_TRITON") != "1"
    ):
        try:
            return compose_and_interpolate_triton(
                source, global_warp_3ch, patch_xd, patch_yd, patch_zd, base_i, base_j, base_k
            )
        except AssertionError:
            raise  # a failed assertion is a bug here, not a missing GPU capability
        except Exception as exc:  # pragma: no cover - needs a Triton-hostile GPU
            _set_compose_triton_unavailable(
                f"fused compose-and-sample unavailable ({type(exc).__name__}: {exc}); "
                "falling back to the portable path"
            )

    if _compose_cpu_applies(source, global_warp_3ch, base_i, patch_xd):
        from .numba_kernels import compose_and_sample_cpu

        assert global_warp_3ch is not None and base_i is not None
        assert base_j is not None and base_k is not None
        return compose_and_sample_cpu(
            source, global_warp_3ch, patch_xd, patch_yd, patch_zd, base_i, base_j, base_k
        )[:4]

    # Global coordinates after local patch displacement: (B, V)
    if base_i is not None:
        xq = (base_i + patch_xd).clamp(0, nx - 1)
        yq = (base_j + patch_yd).clamp(0, ny - 1)
        zq = (base_k + patch_zd).clamp(0, nz - 1)
    else:
        xq = (ibots[:, None] + ii_p[None, :] + patch_xd).clamp(0, nx - 1)
        yq = (jbots[:, None] + jj_p[None, :] + patch_yd).clamp(0, ny - 1)
        zq = (kbots[:, None] + kk_p[None, :] + patch_zd).clamp(0, nz - 1)

    # Fused 3-channel global warp interpolation
    if global_warp_3ch is not None:
        warp_3ch = global_warp_3ch
    else:
        warp_3ch = torch.stack([global_xd, global_yd, global_zd], dim=0)
    axd, ayd, azd = batched_interp_3ch(warp_3ch, xq, yq, zq)

    # Composed displacement
    ah_xd = patch_xd + axd
    ah_yd = patch_yd + ayd
    ah_zd = patch_zd + azd

    # Source sample locations
    if base_i is not None:
        src_x = (ah_xd + base_i).clamp(-0.499, nx - 0.501)
        src_y = (ah_yd + base_j).clamp(-0.499, ny - 0.501)
        src_z = (ah_zd + base_k).clamp(-0.499, nz - 0.501)
    else:
        src_x = (ah_xd + ii_p[None, :] + ibots[:, None]).clamp(-0.499, nx - 0.501)
        src_y = (ah_yd + jj_p[None, :] + jbots[:, None]).clamp(-0.499, ny - 0.501)
        src_z = (ah_zd + kk_p[None, :] + kbots[:, None]).clamp(-0.499, nz - 0.501)

    # Batched source interpolation
    warped_vals = batched_trilinear_interpolate(source, src_x, src_y, src_z)

    return warped_vals, ah_xd, ah_yd, ah_zd


# ---------------------------------------------------------------------------
# Source-batched (multi-volume) variants — for batching qwarp over N volumes
# that share one base (and thus one patch lattice). The batch is arranged as
# grid_sample's N dim with (P, V) in the spatial dims, so the N source/warp
# volumes are indexed natively with no per-patch copies. See
# [[Outstanding issues]] "Batched many-to-one nonlinear warp".
# ---------------------------------------------------------------------------


def batched_interp_3ch_multi(
    vol_3ch: Tensor, x: Tensor, y: Tensor, z: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Per-volume 3-channel interpolation: sample volume n at its own coords.

    Args:
        vol_3ch: (N, 3, nz, ny, nx) - N stacked [xd, yd, zd] fields.
        x, y, z: each (N, P, V) - P patches x V voxels, per volume.

    Returns:
        Three (N, P, V) tensors.
    """
    N, P, V = x.shape
    _, _, nz, ny, nx = vol_3ch.shape
    gx = 2.0 * x / (nx - 1) - 1.0 if nx > 1 else x * 0.0
    gy = 2.0 * y / (ny - 1) - 1.0 if ny > 1 else y * 0.0
    gz = 2.0 * z / (nz - 1) - 1.0 if nz > 1 else z * 0.0
    grid = torch.stack([gx, gy, gz], dim=-1).reshape(N, 1, P, V, 3)
    result = _grid_sample_3d(vol_3ch, grid)  # (N, 3, 1, P, V)
    result = result.reshape(N, 3, P, V)
    return result[:, 0], result[:, 1], result[:, 2]


def batched_trilinear_interpolate_multi(volumes: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    """Per-volume trilinear interpolation: sample volume n at its own coords.

    Args:
        volumes: (N, nz, ny, nx) - N source volumes.
        x, y, z: each (N, P, V).

    Returns:
        (N, P, V) interpolated values.
    """
    N, P, V = x.shape
    nz, ny, nx = volumes.shape[1:]
    gx = 2.0 * x / (nx - 1) - 1.0 if nx > 1 else x * 0.0
    gy = 2.0 * y / (ny - 1) - 1.0 if ny > 1 else y * 0.0
    gz = 2.0 * z / (nz - 1) - 1.0 if nz > 1 else z * 0.0
    grid = torch.stack([gx, gy, gz], dim=-1).reshape(N, 1, P, V, 3)
    result = _grid_sample_3d(volumes[:, None], grid)  # (N, 1, 1, P, V)
    return result.reshape(N, P, V)


def batched_sample_scaled(
    volumes: Tensor,
    scale: Tensor,
    disp_x: Tensor,
    disp_y: Tensor,
    disp_z: Tensor,
    base_i: Tensor,
    base_j: Tensor,
    base_k: Tensor,
) -> Tensor:
    """Sample volume ``n`` at ``base + scale[n] * disp``, trilinear, border-clamped.

    The multi-echo qwarp polish samples each echo (and each echo's gradient) at the
    one shared displacement scaled by that echo's alpha. On CUDA this is one fused
    pass in voxel space; the portable path builds ``grid_sample``'s interleaved
    normalised grid, whose stack was the polish's largest GPU kernel.

    Args:
        volumes: (N, nz, ny, nx).
        scale: (N, 3) per-volume factors on the x, y, z displacement.
        disp_x, disp_y, disp_z, base_i, base_j, base_k: (B, V); bases broadcast.

    Returns:
        (N, B, V).
    """
    nz, ny, nx = volumes.shape[1:]
    if (
        sample_scaled_triton is not None
        and not _compose_triton_unavailable
        and volumes.device.type == "cuda"
        and volumes.dtype == torch.float32
        and not torch.is_grad_enabled()
        and os.environ.get("FFS_COMPOSE_NO_TRITON") != "1"
    ):
        try:
            return sample_scaled_triton(
                volumes, scale, disp_x, disp_y, disp_z, base_i, base_j, base_k
            )
        except AssertionError:
            raise
        except Exception as exc:  # pragma: no cover - needs a Triton-hostile GPU
            _set_compose_triton_unavailable(
                f"fused scaled sampling unavailable ({type(exc).__name__}: {exc}); "
                "falling back to the portable path"
            )
    s = scale.to(device=volumes.device, dtype=disp_x.dtype)
    sx = (base_i[None] + s[:, 0, None, None] * disp_x[None]).clamp(-0.499, nx - 0.501)
    sy = (base_j[None] + s[:, 1, None, None] * disp_y[None]).clamp(-0.499, ny - 0.501)
    sz = (base_k[None] + s[:, 2, None, None] * disp_z[None]).clamp(-0.499, nz - 0.501)
    return batched_trilinear_interpolate_multi(volumes, sx, sy, sz)


def batched_compose_and_interpolate_multi(
    source: Tensor,  # (N, nz, ny, nx)
    global_warp_3ch: Tensor,  # (N, 3, nz, ny, nx)
    patch_xd: Tensor,  # (N, P, V)
    patch_yd: Tensor,
    patch_zd: Tensor,
    base_i: Tensor,  # (P, V) shared patch lattice (ibots[:,None] + ii_p[None,:])
    base_j: Tensor,
    base_k: Tensor,
    nx: int,
    ny: int,
    nz: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Source-batched analogue of :func:`batched_compose_and_interpolate`.

    N volumes sharing one base (one patch lattice, so ``base_i/j/k`` are (P, V)
    and broadcast over N). For each volume it composes the P patch warps with
    that volume's global warp and samples that volume's source. Equivalent to
    calling the single-volume version once per volume; verified to sub-voxel.

    Returns warped_vals, ah_xd, ah_yd, ah_zd — each (N, P, V).
    """
    xq = (base_i[None] + patch_xd).clamp(0, nx - 1)
    yq = (base_j[None] + patch_yd).clamp(0, ny - 1)
    zq = (base_k[None] + patch_zd).clamp(0, nz - 1)

    axd, ayd, azd = batched_interp_3ch_multi(global_warp_3ch, xq, yq, zq)
    ah_xd = patch_xd + axd
    ah_yd = patch_yd + ayd
    ah_zd = patch_zd + azd

    src_x = (ah_xd + base_i[None]).clamp(-0.499, nx - 0.501)
    src_y = (ah_yd + base_j[None]).clamp(-0.499, ny - 0.501)
    src_z = (ah_zd + base_k[None]).clamp(-0.499, nz - 0.501)

    warped_vals = batched_trilinear_interpolate_multi(source, src_x, src_y, src_z)
    return warped_vals, ah_xd, ah_yd, ah_zd
