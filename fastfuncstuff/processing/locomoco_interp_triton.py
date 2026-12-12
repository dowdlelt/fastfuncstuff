"""Fused CUDA interpolation for locomoco's active warp dimensions.

The tensor rank is not the interpolation dimensionality: a single-PE field in
a 3-D EPI is still a 1-D resample, while dual PE is a 2-D resample embedded in
that volume.  These kernels sample only the axes the displacement can move.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from fastfuncstuff.triton_key import install_triton_key_cache

# Triton hashes its whole installation on the first kernel launch of every
# process (~1s).  Do this before any @triton.jit function can be launched.
install_triton_key_cache()


@triton.jit
def _lanczos_weight(frac, k: tl.constexpr, RADIUS: tl.constexpr):
    x = frac - k
    pix = 3.141592653589793 * tl.where(tl.abs(x) < 1.0e-7, 1.0, x)
    sinc = tl.where(tl.abs(x) < 1.0e-7, 1.0, tl.sin(pix) / pix)
    xr = x / RADIUS
    pixr = 3.141592653589793 * tl.where(tl.abs(xr) < 1.0e-7, 1.0, xr)
    window = tl.where(tl.abs(xr) < 1.0e-7, 1.0, tl.sin(pixr) / pixr)
    return sinc * window


@triton.jit
def _keys_weight(frac, k: tl.constexpr):
    # PyTorch grid_sample bicubic uses Keys cubic convolution with alpha=-0.75.
    a = -0.75
    if k == -1:
        x = frac + 1.0
        return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    elif k == 0:
        x = frac
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    elif k == 1:
        x = 1.0 - frac
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    else:
        x = 2.0 - frac
        return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a


@triton.jit
def _lanczos3_weights(frac):
    """Exact 6-tap Lanczos-3 weights using 1 sin + 1 cos (replacing 12 sin calls).

    For f = frac in [0, 1), common factors sin(pi*f) and 3/pi^2 cancel upon
    normalization, leaving three periodic numerators from theta = pi*f/3:
      t0 = sin(theta)                        for k = 0, 3
      t1 = sqrt(3)/2*cos(theta) - 0.5*sin    for k = -2, 1
      t2 = -0.5*sin - sqrt(3)/2*cos(theta)   for k = -1, 2
    """
    # Mirrors locomoco._shift1d_lanczos_body: g is the distance to the nearest node,
    # every weight is scaled by g² so only g == 0 is singular (no snapping band, and
    # no hc - hs cancellation near frac = 1).
    flip = frac > 0.5
    g = tl.where(flip, 1.0 - frac, frac)
    theta = 1.0471975511965976 * g  # pi / 3
    s = tl.sin(theta)
    hc = 0.8660254037844386 * tl.cos(theta)
    hs = 0.5 * s
    g2 = g * g
    a = (hc - hs) * g2
    b = (-hc - hs) * g2
    gp2 = g + 2.0
    gp1 = g + 1.0
    gm1 = g - 1.0
    gm2 = g - 2.0
    gm3 = g - 3.0
    r0 = a / (gp2 * gp2)
    r1 = b / (gp1 * gp1)
    r2 = tl.where(g == 0.0, 1.0, s)
    r3 = a / (gm1 * gm1)
    r4 = b / (gm2 * gm2)
    r5 = s * g2 / (gm3 * gm3)
    wm2 = tl.where(flip, r5, r0)
    wm1 = tl.where(flip, r4, r1)
    w0 = tl.where(flip, r3, r2)
    w1 = tl.where(flip, r2, r3)
    w2 = tl.where(flip, r1, r4)
    w3 = tl.where(flip, r0, r5)
    inv_den = 1.0 / (wm2 + wm1 + w0 + w1 + w2 + w3)
    return wm2 * inv_den, wm1 * inv_den, w0 * inv_den, w1 * inv_den, w2 * inv_den, w3 * inv_den


@triton.jit
def _shift1d_kernel(
    inp,
    shift,
    out,
    n_values,
    axis_size,
    axis_stride,
    IDX: tl.constexpr,
    RADIUS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # IDX is int32 unless the series really exceeds 2**31 values: 64-bit address
    # math is emulated on 32-bit integer hardware and costs occupancy. Every
    # product below carries ``idx``, so the scalars need no cast of their own --
    # Triton constant-folds a stride of 1 into a plain Python int anyway.
    idx = tl.program_id(0).to(IDX) * BLOCK + tl.arange(0, BLOCK).to(IDX)
    mask = idx < n_values
    pos = (idx // axis_stride) % axis_size
    row = idx - pos * axis_stride
    coord = pos + tl.load(shift + idx, mask=mask, other=0.0)
    base = tl.floor(coord).to(tl.int32)
    frac = coord - base
    if RADIUS == 3:
        wm2, wm1, w0, w1, w2, w3 = _lanczos3_weights(frac)
        t_m2 = tl.minimum(tl.maximum(base - 2, 0), axis_size - 1).to(IDX)
        t_m1 = tl.minimum(tl.maximum(base - 1, 0), axis_size - 1).to(IDX)
        t_0 = tl.minimum(tl.maximum(base, 0), axis_size - 1).to(IDX)
        t_1 = tl.minimum(tl.maximum(base + 1, 0), axis_size - 1).to(IDX)
        t_2 = tl.minimum(tl.maximum(base + 2, 0), axis_size - 1).to(IDX)
        t_3 = tl.minimum(tl.maximum(base + 3, 0), axis_size - 1).to(IDX)
        val = (
            wm2 * tl.load(inp + row + t_m2 * axis_stride, mask=mask, other=0.0)
            + wm1 * tl.load(inp + row + t_m1 * axis_stride, mask=mask, other=0.0)
            + w0 * tl.load(inp + row + t_0 * axis_stride, mask=mask, other=0.0)
            + w1 * tl.load(inp + row + t_1 * axis_stride, mask=mask, other=0.0)
            + w2 * tl.load(inp + row + t_2 * axis_stride, mask=mask, other=0.0)
            + w3 * tl.load(inp + row + t_3 * axis_stride, mask=mask, other=0.0)
        )
        tl.store(out + idx, val, mask=mask)
    else:
        num = tl.zeros([BLOCK], tl.float32)
        den = tl.zeros([BLOCK], tl.float32)
        for k in tl.static_range(-(RADIUS - 1), RADIUS + 1):
            tap = tl.minimum(tl.maximum(base + k, 0), axis_size - 1).to(IDX)
            w = _lanczos_weight(frac, k, RADIUS)
            val = tl.load(inp + row + tap * axis_stride, mask=mask, other=0.0)
            num += w * val
            den += w
        tl.store(out + idx, num / den, mask=mask)


@triton.jit
def _shift2d_kernel(
    inp,
    shift0,
    shift1,
    out,
    n_values,
    size0,
    size1,
    stride0,
    stride1,
    MODE: tl.constexpr,
    IDX: tl.constexpr,
    RADIUS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0).to(IDX) * BLOCK + tl.arange(0, BLOCK).to(IDX)
    mask = idx < n_values
    p0 = (idx // stride0) % size0
    p1 = (idx // stride1) % size1
    row = idx - p0 * stride0 - p1 * stride1
    c0 = p0 + tl.load(shift0 + idx, mask=mask, other=0.0)
    c1 = p1 + tl.load(shift1 + idx, mask=mask, other=0.0)
    b0, b1 = tl.floor(c0).to(tl.int32), tl.floor(c1).to(tl.int32)
    f0, f1 = c0 - b0, c1 - b1
    num = tl.zeros([BLOCK], tl.float32)
    if MODE == 1:
        if RADIUS == 3:
            # 2 sin + 2 cos total instead of 84 sin calls; hoist all 6 axis-1 weights & offsets.
            a0, a1, a2, a3, a4, a5 = _lanczos3_weights(f0)
            w1_0, w1_1, w1_2, w1_3, w1_4, w1_5 = _lanczos3_weights(f1)
            o1_0 = tl.minimum(tl.maximum(b1 - 2, 0), size1 - 1).to(IDX) * stride1
            o1_1 = tl.minimum(tl.maximum(b1 - 1, 0), size1 - 1).to(IDX) * stride1
            o1_2 = tl.minimum(tl.maximum(b1, 0), size1 - 1).to(IDX) * stride1
            o1_3 = tl.minimum(tl.maximum(b1 + 1, 0), size1 - 1).to(IDX) * stride1
            o1_4 = tl.minimum(tl.maximum(b1 + 2, 0), size1 - 1).to(IDX) * stride1
            o1_5 = tl.minimum(tl.maximum(b1 + 3, 0), size1 - 1).to(IDX) * stride1
            for k0 in tl.static_range(-2, 4):
                w0 = (
                    a0
                    if k0 == -2
                    else (
                        a1
                        if k0 == -1
                        else (a2 if k0 == 0 else (a3 if k0 == 1 else (a4 if k0 == 2 else a5)))
                    )
                )
                base0 = row + tl.minimum(tl.maximum(b0 + k0, 0), size0 - 1).to(IDX) * stride0
                acc1 = (
                    w1_0 * tl.load(inp + base0 + o1_0, mask=mask, other=0.0)
                    + w1_1 * tl.load(inp + base0 + o1_1, mask=mask, other=0.0)
                    + w1_2 * tl.load(inp + base0 + o1_2, mask=mask, other=0.0)
                    + w1_3 * tl.load(inp + base0 + o1_3, mask=mask, other=0.0)
                    + w1_4 * tl.load(inp + base0 + o1_4, mask=mask, other=0.0)
                    + w1_5 * tl.load(inp + base0 + o1_5, mask=mask, other=0.0)
                )
                num += w0 * acc1
        else:
            den0 = tl.zeros([BLOCK], tl.float32)
            den1 = tl.zeros([BLOCK], tl.float32)
            for k0 in tl.static_range(-(RADIUS - 1), RADIUS + 1):
                t0 = tl.minimum(tl.maximum(b0 + k0, 0), size0 - 1).to(IDX)
                w0 = _lanczos_weight(f0, k0, RADIUS)
                den0 += w0
                for k1 in tl.static_range(-(RADIUS - 1), RADIUS + 1):
                    t1 = tl.minimum(tl.maximum(b1 + k1, 0), size1 - 1).to(IDX)
                    w1 = _lanczos_weight(f1, k1, RADIUS)
                    if k0 == -(RADIUS - 1):
                        den1 += w1
                    val = tl.load(inp + row + t0 * stride0 + t1 * stride1, mask=mask, other=0.0)
                    num += val * w0 * w1
            num /= den0 * den1
    else:
        for k0 in tl.static_range(-1, 3):
            t0 = tl.minimum(tl.maximum(b0 + k0, 0), size0 - 1).to(IDX)
            w0 = _keys_weight(f0, k0)
            for k1 in tl.static_range(-1, 3):
                t1 = tl.minimum(tl.maximum(b1 + k1, 0), size1 - 1).to(IDX)
                w1 = _keys_weight(f1, k1)
                val = tl.load(inp + row + t0 * stride0 + t1 * stride1, mask=mask, other=0.0)
                num += val * w0 * w1
    tl.store(out + idx, num, mask=mask)


def _broadcast_shift(shift: Tensor, shape: torch.Size) -> Tensor:
    """Materialize a shift field at ``shape``, without copying one already there.

    Every buffer these kernels touch -- input, output, shift -- is full-size and
    unavoidable, so there is nothing chunk-sized to plan against; the only lever
    is to skip the copy when the caller already handed us a matching field.
    """
    if shift.shape == shape and shift.is_contiguous():
        return shift
    return shift.expand(shape).contiguous()


def shift1d_lanczos_triton(vol: Tensor, shift: Tensor, dim: int, radius: int) -> Tensor:
    """Lanczos shift along one tensor dimension; CUDA float32, no autograd."""
    if not vol.is_contiguous():
        vol = vol.contiguous()
    shift = _broadcast_shift(shift, vol.shape)
    out = torch.empty_like(vol)
    block = 256
    _shift1d_kernel[(triton.cdiv(vol.numel(), block),)](
        vol,
        shift,
        out,
        vol.numel(),
        vol.shape[dim],
        vol.stride(dim),
        IDX=tl.int64 if vol.numel() >= 2**31 else tl.int32,
        RADIUS=radius,
        BLOCK=block,
    )
    return out


def shift2d_triton(
    vol: Tensor,
    shift0: Tensor,
    shift1: Tensor,
    dim0: int,
    dim1: int,
    mode: str,
    radius: int = 3,
) -> Tensor:
    """Cubic-convolution or Lanczos shift along two tensor dimensions."""
    if mode not in ("bicubic", "lanczos"):
        raise ValueError(f"unsupported fused 2-D mode {mode!r}")
    if not vol.is_contiguous():
        vol = vol.contiguous()
    shift0 = _broadcast_shift(shift0, vol.shape)
    shift1 = _broadcast_shift(shift1, vol.shape)
    out = torch.empty_like(vol)
    block = 128
    _shift2d_kernel[(triton.cdiv(vol.numel(), block),)](
        vol,
        shift0,
        shift1,
        out,
        vol.numel(),
        vol.shape[dim0],
        vol.shape[dim1],
        vol.stride(dim0),
        vol.stride(dim1),
        MODE=1 if mode == "lanczos" else 2,
        IDX=tl.int64 if vol.numel() >= 2**31 else tl.int32,
        RADIUS=radius,
        BLOCK=block,
    )
    return out
