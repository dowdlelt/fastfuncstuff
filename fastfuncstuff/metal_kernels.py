"""One-pass Metal kernels for loops torch can only express as many whole-array passes.

The Mac's counterpart of the ``*_triton.py`` kernels. Arguments that are not buffers go
in as typed tensors: a Python int reaches ``compile_shader`` kernels as 64 bits, so a
list of ints read as ``int4`` silently scrambles the grid's shape.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import torch
from torch import Tensor

_DIFFUSE_SRC = """
#include <metal_stdlib>
using namespace metal;

// links: bit 0 the voxel is in the mask; bits 1-6 its -x +x -y +y -z +z neighbour is too.
kernel void diffuse_step(device const float* a [[buffer(0)]],
                         device float* b [[buffer(1)]],
                         device const uchar* links [[buffer(2)]],
                         device const int* n [[buffer(3)]],
                         device const float* w [[buffer(4)]],
                         uint3 g [[thread_position_in_grid]]) {
    const int nx = n[0], nxy = n[0] * n[1], nxyz = nxy * n[2];
    const int v = int(g.x) + nxy * int(g.y);  // g = (in-plane voxel, slice, volume)
    const uchar f = links[v];
    if (!f) return;  // both buffers start at 0 there
    const long p = long(g.z) * nxyz + v;
    const float c = a[p];
    float s = c;
    if (f & 2)  s += w[0] * (a[p - 1] - c);
    if (f & 4)  s += w[0] * (a[p + 1] - c);
    if (f & 8)  s += w[1] * (a[p - nx] - c);
    if (f & 16) s += w[1] * (a[p + nx] - c);
    if (f & 32) s += w[2] * (a[p - nxy] - c);
    if (f & 64) s += w[2] * (a[p + nxy] - c);
    b[p] = s;
}
"""

_BLOK_SRC = """
#include <metal_stdlib>
using namespace metal;

// One thread per (blok, candidate): trilinear-sample the blok's points under the
// candidate's matrix and keep sum(w y), sum(w y^2), sum(w x y). Points past the half-voxel
// border read 0 (affine._trilinear_points_batched). y is taken relative to the blok's
// first sample, which leaves the variance and covariance as they are and keeps float32
// from cancelling when a blok's mean is large against its spread.
kernel void blok_sums(device const float* src [[buffer(0)]],
                      device const float* mats [[buffer(1)]],
                      device const packed_float3* pts [[buffer(2)]],
                      device const float* w [[buffer(3)]],
                      device const float* wx [[buffer(4)]],
                      device const int* ptr [[buffer(5)]],
                      device float* out [[buffer(6)]],
                      device const int* n [[buffer(7)]],
                      uint2 g [[thread_position_in_grid]]) {
    const int nx = n[0], ny = n[1], nz = n[2], nblok = n[3];
    device const float* m = mats + 16 * g.y;
    const float3 r0(m[0], m[1], m[2]), r1(m[4], m[5], m[6]), r2(m[8], m[9], m[10]);
    const float3 shift(m[3], m[7], m[11]);
    const float3 top = float3(nx - 1, ny - 1, nz - 1);
    const int3 last = max(int3(nx, ny, nz) - 2, 0);
    const int dx = nx > 1 ? 1 : 0, dy = ny > 1 ? nx : 0, dz = nz > 1 ? nx * ny : 0;
    float swy = 0, swyy = 0, swxy = 0, y0 = 0;
    const int first = ptr[g.x], stop = ptr[g.x + 1];
    for (int i = first; i < stop; i++) {
        const float3 p = float3(pts[i]);
        float3 s = float3(dot(r0, p), dot(r1, p), dot(r2, p)) + shift;
        float y = 0;
        if (!(any(s < -0.5f) || any(s > top + 0.5f))) {
            s = clamp(s, float3(0), top);
            const int3 q = min(int3(s), last);
            const float3 f = s - float3(q);
            const int o = q.x + nx * (q.y + ny * q.z);
            const float4 lo(src[o], src[o + dy], src[o + dz], src[o + dy + dz]);
            const float4 hi(src[o + dx], src[o + dx + dy], src[o + dx + dz], src[o + dx + dy + dz]);
            const float4 e = mix(lo, hi, f.x);
            const float2 h = mix(e.xz, e.yw, f.y);
            y = mix(h.x, h.y, f.z);
        }
        if (i == first) y0 = y;
        y -= y0;
        const float wy = w[i] * y;
        swy += wy;
        swyy += wy * y;
        swxy += wx[i] * y;
    }
    device float* r = out + 3 * (long(g.y) * nblok + g.x);
    r[0] = swy;
    r[1] = swyy;
    r[2] = swxy;
}
"""

_HS_SRC = """
#include <metal_stdlib>
using namespace metal;

// One axis of the neighbourhood average, edges replicated. n = nx, ny, nz, radius, axis.
static inline float3 average(device const packed_float3* a, device const float* w,
                             device const int* n, int3 g, long p) {
    const int r = n[3], ax = n[4], last = n[ax] - 1, i = g[ax];
    const long stride = ax == 0 ? 1 : (ax == 1 ? long(n[0]) : long(n[0]) * n[1]);
    float3 s = w[r] * float3(a[p]);
    for (int j = 1; j <= r; j++)
        s += w[r + j] * (float3(a[p + (min(i + j, last) - i) * stride])
                         + float3(a[p + (max(i - j, 0) - i) * stride]));
    return s;
}

kernel void hs_average(device const packed_float3* a [[buffer(0)]],
                       device packed_float3* b [[buffer(1)]],
                       device const float* w [[buffer(2)]],
                       device const int* n [[buffer(3)]],
                       uint3 g [[thread_position_in_grid]]) {
    const long p = g.x + long(n[0]) * (g.y + long(n[1]) * g.z);
    b[p] = packed_float3(average(a, w, n, int3(g), p));
}

// The last axis, and the step back onto the brightness constraint.
kernel void hs_relax(device const packed_float3* a [[buffer(0)]],
                     device packed_float3* b [[buffer(1)]],
                     device const float* w [[buffer(2)]],
                     device const int* n [[buffer(3)]],
                     device const packed_float3* grad [[buffer(4)]],
                     device const float* diff [[buffer(5)]],
                     device const float* inv_denom [[buffer(6)]],
                     uint3 g [[thread_position_in_grid]]) {
    const long p = g.x + long(n[0]) * (g.y + long(n[1]) * g.z);
    const float3 m = average(a, w, n, int3(g), p), d = float3(grad[p]);
    b[p] = packed_float3(m - d * ((dot(d, m) + diff[p]) * inv_denom[p]));
}
"""

# Point samples per dispatch: ~40 ms on an M4 Max. One long command buffer would freeze the
# desktop and can trip macOS's GPU watchdog on a smaller chip.
_MAX_SAMPLES = 2 * 10**8


@cache
def _library(src: str):
    return torch.mps.compile_shader(src)


def _ints(*v: int) -> Tensor:
    return torch.tensor(v, dtype=torch.int32, device="mps")


def diffuse_in_mask_metal(
    data: np.ndarray,
    mask: np.ndarray,
    fwhm_xyz: tuple[float, float, float],
    voxel_mm: tuple[float, float, float],
) -> np.ndarray:
    """:func:`stats.smooth3d.diffuse_in_mask` for a host ``(X, Y, Z, T)`` series, one read
    and one write a step (a 7T run: 30 s in torch, 0.7 s here). Returns an F-ordered
    array, 0 outside the mask."""
    from .memory import get_available_memory
    from .stats.smooth3d import afni_diffusion_steps

    device = torch.device("mps")
    nrep, fac = afni_diffusion_steps(fwhm_xyz, voxel_mm)
    xt = np.ascontiguousarray(np.asarray(data, dtype=np.float32).T)  # (T, Z, Y, X); free if F
    if not xt.flags.writeable:  # torch will not wrap read-only memory (a memmap)
        xt = xt.copy()
    out = np.empty_like(xt)
    m = np.ascontiguousarray(mask.T).astype(bool)
    nt, nz, ny, nx = xt.shape
    links = m.astype(np.uint8)
    for bit, axis in ((2, 2), (8, 1), (32, 0)):
        lo = tuple(slice(None, -1) if a == axis else slice(None) for a in range(3))
        hi = tuple(slice(1, None) if a == axis else slice(None) for a in range(3))
        both = (m[lo] & m[hi]).astype(np.uint8)
        links[hi] |= both * np.uint8(bit)
        links[lo] |= both * np.uint8(2 * bit)
    links_t = torch.from_numpy(links).to(device)
    mask_t = torch.from_numpy(m).to(device)
    n = _ints(nx, ny, nz)
    w = torch.tensor([2.0 * f for f in fac], dtype=torch.float32, device=device)
    step = _library(_DIFFUSE_SRC).diffuse_step
    # two buffers and the upload, with room to spare; past ~16 volumes nothing gets faster
    chunk = int(max(1, min(nt, 16, get_available_memory(device) // (4 * 4 * m.size))))
    for t0 in range(0, nt, chunk):
        a = torch.from_numpy(xt[t0 : t0 + chunk]).to(device) * mask_t
        b = torch.zeros_like(a)
        for _ in range(nrep):
            step(a, b, links_t, n, w, threads=(nx * ny, nz, a.shape[0]))
            a, b = b, a
        torch.from_numpy(out[t0 : t0 + chunk]).copy_(a)
    return out.T


def blok_sums_metal(
    source: Tensor, matrices: Tensor, points: Tensor, w: Tensor, wx: Tensor, bin_ptr: Tensor
) -> Tensor:
    """``(B, nblok, 3)`` sums of ``w y``, ``w y^2`` and ``w x y`` over each blok, ``y`` the
    source ``(nz, ny, nx)`` sampled at ``points`` ``(M, 3)`` xyz under each of ``matrices``
    ``(B, 4, 4)`` and measured from the blok's first sample. Points are sorted by blok,
    ``bin_ptr`` ``(nblok + 1,)`` int32 where each starts."""
    nz, ny, nx = source.shape
    nblok, b = bin_ptr.numel() - 1, matrices.shape[0]
    out = torch.empty(b, nblok, 3, dtype=torch.float32, device=source.device)
    src, mats = source.contiguous(), matrices.to(torch.float32).contiguous()
    n = _ints(nx, ny, nz, nblok)
    kernel = _library(_BLOK_SRC).blok_sums
    step = max(1, _MAX_SAMPLES // max(1, points.shape[0]))
    for s in range(0, b, step):
        rows = min(step, b - s)
        kernel(src, mats[s : s + rows], points, w, wx, bin_ptr, out[s : s + rows], n,
               threads=(nblok, rows))  # fmt: skip
    return out


def horn_schunck_metal(
    grad: tuple[Tensor, Tensor, Tensor],
    diff: Tensor,
    inv_denom: Tensor,
    taps: Tensor,
    n_iter: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """The Jacobi loop of ``optiwarp._flow_hs`` on ``(nz, ny, nx)`` float32 volumes, three
    dispatches an iteration. ``taps`` symmetric, odd length."""
    nz, ny, nx = diff.shape
    g = torch.stack(grad, dim=-1)  # xyz together: a neighbour is one read, not three
    diff, inv_denom, taps = diff.contiguous(), inv_denom.contiguous(), taps.contiguous()
    # The first step starts from no flow, whose neighbourhood average is zero.
    a = -g * (diff * inv_denom)[..., None] if n_iter > 0 else torch.zeros_like(g)
    b = torch.empty_like(a)
    lib, grid = _library(_HS_SRC), (nx, ny, nz)
    nx_axis, ny_axis, nz_axis = (_ints(*grid, taps.numel() // 2, ax) for ax in range(3))
    for _ in range(n_iter - 1):
        lib.hs_average(a, b, taps, nz_axis, threads=grid)
        lib.hs_average(b, a, taps, ny_axis, threads=grid)
        lib.hs_relax(a, b, taps, nx_axis, g, diff, inv_denom, threads=grid)
        a, b = b, a
    dx, dy, dz = a.movedim(-1, 0).contiguous()
    return dx, dy, dz
