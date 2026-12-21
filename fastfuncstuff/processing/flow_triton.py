"""The last third of a Horn-Schunck Jacobi step in one CUDA kernel: smooth the flow along x
(edges replicated) and relax it onto the brightness constraint. Eager, the update alone is
eight launches over the whole field."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from fastfuncstuff.triton_key import install_triton_key_cache

install_triton_key_cache()


@triton.jit
def _relax_x_kernel(
    a_ptr, gx_ptr, gy_ptr, gz_ptr, e_ptr, q_ptr, w_ptr, out_ptr, nx, n_vox, R, BLOCK: tl.constexpr
):
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = i < nx
    row = tl.program_id(0).to(tl.int64) * nx
    w = tl.load(w_ptr + R)
    ax = w * tl.load(a_ptr + row + i, mask=m, other=0.0)
    ay = w * tl.load(a_ptr + n_vox + row + i, mask=m, other=0.0)
    az = w * tl.load(a_ptr + 2 * n_vox + row + i, mask=m, other=0.0)
    for j in range(1, R + 1):
        w = tl.load(w_ptr + R + j)
        p = row + tl.minimum(i + j, nx - 1)
        q = row + tl.maximum(i - j, 0)
        ax += w * (tl.load(a_ptr + p, mask=m, other=0.0) + tl.load(a_ptr + q, mask=m, other=0.0))
        p += n_vox
        q += n_vox
        ay += w * (tl.load(a_ptr + p, mask=m, other=0.0) + tl.load(a_ptr + q, mask=m, other=0.0))
        p += n_vox
        q += n_vox
        az += w * (tl.load(a_ptr + p, mask=m, other=0.0) + tl.load(a_ptr + q, mask=m, other=0.0))
    at = row + i
    gx = tl.load(gx_ptr + at, mask=m, other=0.0)
    gy = tl.load(gy_ptr + at, mask=m, other=0.0)
    gz = tl.load(gz_ptr + at, mask=m, other=0.0)
    e = tl.load(e_ptr + at, mask=m, other=0.0)
    r = (gx * ax + gy * ay + gz * az + e) * tl.load(q_ptr + at, mask=m, other=0.0)
    tl.store(out_ptr + at, ax - gx * r, mask=m)
    tl.store(out_ptr + n_vox + at, ay - gy * r, mask=m)
    tl.store(out_ptr + 2 * n_vox + at, az - gz * r, mask=m)


def relax_x(
    a3: Tensor, grad: tuple[Tensor, Tensor, Tensor], diff: Tensor, inv_denom: Tensor, taps: Tensor
) -> Tensor:
    """``a3`` (1, 3, nz, ny, nx), smoothed along z and y already, to the next flow iterate.
    All float32 on one CUDA device; ``taps`` symmetric, odd length."""
    _, _, nz, ny, nx = a3.shape
    out = torch.empty_like(a3)
    block = min(256, triton.next_power_of_2(nx))
    gx, gy, gz = (g.contiguous() for g in grad)
    _relax_x_kernel[(nz * ny, triton.cdiv(nx, block))](
        a3.contiguous(), gx, gy, gz, diff.contiguous(), inv_denom.contiguous(),
        taps.to(dtype=torch.float32).contiguous(), out, nx, nz * ny * nx,
        R=taps.numel() // 2, BLOCK=block,
    )  # fmt: skip
    return out
