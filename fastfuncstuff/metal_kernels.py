"""One-pass Metal kernels for loops torch can only express as many whole-array passes.

The Mac's counterpart of the ``*_triton.py`` kernels. Arguments that are not buffers go
in as typed tensors: a Python int reaches ``compile_shader`` kernels as 64 bits, so a
list of ints read as ``int4`` silently scrambles the grid's shape.
"""

from __future__ import annotations

from functools import cache, lru_cache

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

// The eight corners round a point under one candidate's matrix. Points past the half-voxel
// border are not `in` and read 0 (affine._trilinear_points_batched).
struct Corners {
    float3 s, f;
    float4 lo, hi;  // at x and x + 1: (y, z), (y + 1, z), (y, z + 1), (y + 1, z + 1)
    bool in;
};

struct Grid {
    int nx, ny;
    int3 last, d;
    float3 top;
    Grid(device const int* n) : nx(n[0]), ny(n[1]) {
        const int3 size(n[0], n[1], n[2]);
        last = max(size - 2, 0);
        d = select(int3(0), int3(1, nx, nx * ny), size > 1);
        top = float3(size - 1);
    }
};

inline Corners corners(device const float* src, device const float* m, float3 p,
                       thread const Grid& g) {
    Corners c;
    c.s = float3(dot(float3(m[0], m[1], m[2]), p), dot(float3(m[4], m[5], m[6]), p),
                 dot(float3(m[8], m[9], m[10]), p)) + float3(m[3], m[7], m[11]);
    c.in = !(any(c.s < -0.5f) || any(c.s > g.top + 0.5f));
    if (!c.in) return c;
    const float3 s = clamp(c.s, float3(0), g.top);
    const int3 q = min(int3(s), g.last);
    c.f = s - float3(q);
    const int o = q.x + g.nx * (q.y + g.ny * q.z), dx = g.d.x, dy = g.d.y, dz = g.d.z;
    c.lo = float4(src[o], src[o + dy], src[o + dz], src[o + dy + dz]);
    c.hi = float4(src[o + dx], src[o + dx + dy], src[o + dx + dz], src[o + dx + dy + dz]);
    return c;
}

inline float value(thread const Corners& c) {
    if (!c.in) return 0;
    const float4 e = mix(c.lo, c.hi, c.f.x);
    const float2 h = mix(e.xz, e.yw, c.f.y);
    return mix(h.x, h.y, c.f.z);
}

// One thread per (blok, candidate): trilinear-sample the blok's points under the
// candidate's matrix and keep sum(w y), sum(w y^2), sum(w x y). y is taken relative to the
// blok's first sample, which leaves the variance and covariance as they are and keeps
// float32 from cancelling when a blok's mean is large against its spread.
kernel void blok_sums(device const float* src [[buffer(0)]],
                      device const float* mats [[buffer(1)]],
                      device const packed_float3* pts [[buffer(2)]],
                      device const float* w [[buffer(3)]],
                      device const float* wx [[buffer(4)]],
                      device const int* ptr [[buffer(5)]],
                      device float* out [[buffer(6)]],
                      device const int* n [[buffer(7)]],
                      uint2 g [[thread_position_in_grid]]) {
    const Grid grid(n);
    device const float* m = mats + 16 * g.y;
    float swy = 0, swyy = 0, swxy = 0, y0 = 0;
    const int first = ptr[g.x], stop = ptr[g.x + 1];
    for (int i = first; i < stop; i++) {
        float y = value(corners(src, m, float3(pts[i]), grid));
        if (i == first) y0 = y;
        y -= y0;
        const float wy = w[i] * y;
        swy += wy;
        swyy += wy * y;
        swxy += wx[i] * y;
    }
    device float* r = out + 3 * (long(g.y) * n[3] + g.x);
    r[0] = swy;
    r[1] = swyy;
    r[2] = swxy;
}

// One thread per (run of 1024 points, candidate): sum(w y), y the trilinear sample.
kernel void weighted_sums(device const float* src [[buffer(0)]],
                          device const float* mats [[buffer(1)]],
                          device const packed_float3* pts [[buffer(2)]],
                          device const float* w [[buffer(3)]],
                          device float* out [[buffer(4)]],
                          device const int* n [[buffer(5)]],
                          uint2 g [[thread_position_in_grid]],
                          uint2 size [[threads_per_grid]]) {
    const Grid grid(n);
    device const float* m = mats + 16 * g.y;
    float sum = 0;
    const int first = 1024 * g.x, stop = min(first + 1024, n[3]);
    for (int i = first; i < stop; i++) sum += w[i] * value(corners(src, m, float3(pts[i]), grid));
    out[g.y * size.x + g.x] = sum;
}

// d(score)/d(matrix) from one blok: its points' share pull . d(sums)/dy, times the source's
// slope at the point, times the point. Along an axis where the point is clamped to the edge
// the sample does not move, so the slope is 0 there.
kernel void blok_pull(device const float* src [[buffer(0)]],
                      device const float* mats [[buffer(1)]],
                      device const packed_float3* pts [[buffer(2)]],
                      device const float* w [[buffer(3)]],
                      device const float* wx [[buffer(4)]],
                      device const int* ptr [[buffer(5)]],
                      device const float* pull [[buffer(6)]],
                      device float* out [[buffer(7)]],
                      device const int* n [[buffer(8)]],
                      uint2 g [[thread_position_in_grid]]) {
    const Grid grid(n);
    device const float* m = mats + 16 * g.y;
    const long row = long(g.y) * n[3] + g.x;
    const float3 p = float3(pull[3 * row], pull[3 * row + 1], pull[3 * row + 2]);
    float4 gx = 0, gy = 0, gz = 0;
    float y0 = 0;
    const int first = ptr[g.x], stop = ptr[g.x + 1];
    for (int i = first; i < stop; i++) {
        const float3 at = float3(pts[i]);
        const Corners c = corners(src, m, at, grid);
        const float y = value(c);
        if (i == first) y0 = y;
        if (!c.in) continue;
        const float4 step = c.hi - c.lo, e = mix(c.lo, c.hi, c.f.x);
        const float2 sx = mix(step.xz, step.yw, c.f.y), h = mix(e.xz, e.yw, c.f.y);
        const float3 slope(mix(sx.x, sx.y, c.f.z), mix(e.y - e.x, e.w - e.z, c.f.z), h.y - h.x);
        const float t = w[i] * (p.x + 2 * p.y * (y - y0)) + wx[i] * p.z;
        const float3 v = select(float3(0), t * slope, c.s >= 0 && c.s <= grid.top);
        const float4 q(at, 1);
        gx += v.x * q;
        gy += v.y * q;
        gz += v.z * q;
    }
    device packed_float4* r = (device packed_float4*)(out + 12 * row);
    r[0] = gx;
    r[1] = gy;
    r[2] = gz;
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

# @NT@ taps an axis, their weights polynomials in 2 f - 1: numba_kernels._poly_resample_kernel.
_RESAMPLE_SRC = """
#include <metal_stdlib>
using namespace metal;
constant int NT = @NT@, POWERS = @POWERS@, LANES = @LANES@;

static inline void taps(float f, constant float* c, thread float* w) {
    const float t = 2.0f * f - 1.0f;
    for (int j = 0; j < NT; j++) w[j] = c[(POWERS - 1) * LANES + j];
    for (int k = POWERS - 2; k >= 0; k--)
        for (int j = 0; j < NT; j++) w[j] = fma(w[j], t, c[k * LANES + j]);
}

kernel void resample(device const float* src [[buffer(0)]],
                     device const float* xs [[buffer(1)]],
                     device const float* ys [[buffer(2)]],
                     device const float* zs [[buffer(3)]],
                     constant float* coef [[buffer(4)]],
                     constant int* n [[buffer(5)]],  // nx, ny, nz, sample is exact on a node
                     device float* out [[buffer(6)]],
                     uint p [[thread_position_in_grid]]) {
    const int3 size(n[0], n[1], n[2]);
    const float3 s(xs[p], ys[p], zs[p]);
    // Zero beyond half a voxel outside; a NaN coordinate fails the test as well.
    if (!(all(s >= -0.5f) && all(s <= float3(size) - 0.5f))) { out[p] = 0; return; }
    const float3 b = floor(s), f = s - b;
    const int3 q = int3(b);
    if (n[3] && all(f < 1e-4f)) {
        const int3 k = clamp(q, 0, size - 1);
        out[p] = src[k.x + long(size.x) * (k.y + long(size.y) * k.z)];
        return;
    }
    float wx[NT], wy[NT], wz[NT];
    taps(f.x, coef, wx);
    taps(f.y, coef, wy);
    taps(f.z, coef, wz);
    const int lo = 1 - NT / 2, x0 = q.x + lo;
    const bool inside = x0 >= 0 && x0 + NT <= size.x;
    float acc = 0;
    for (int t = 0; t < NT; t++) {
        const long plane = long(clamp(q.z + lo + t, 0, size.z - 1)) * size.y;
        float part = 0;
        for (int u = 0; u < NT; u++) {
            device const float* row = src + (plane + clamp(q.y + lo + u, 0, size.y - 1)) * size.x;
            float r = 0;
            if (inside) {
                row += x0;
                for (int v = 0; v < NT; v++) r = fma(row[v], wx[v], r);
            } else {
                for (int v = 0; v < NT; v++) r = fma(row[clamp(x0 + v, 0, size.x - 1)], wx[v], r);
            }
            part = fma(r, wy[u], part);
        }
        acc = fma(part, wz[t], acc);
    }
    out[p] = acc;
}
"""

# Point samples per dispatch: ~40 ms on an M4 Max. One long command buffer would freeze the
# desktop and can trip macOS's GPU watchdog on a smaller chip.
_MAX_SAMPLES = 2 * 10**8


@cache
def _library(src: str):
    return torch.mps.compile_shader(src)


@lru_cache(maxsize=256)  # an upload is 0.4 ms, a third of a small call; the shaders only read it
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


def blok_pull_metal(
    source: Tensor,
    matrices: Tensor,
    points: Tensor,
    w: Tensor,
    wx: Tensor,
    bin_ptr: Tensor,
    pull: Tensor,
) -> Tensor:
    """:func:`processing.blok_triton.blok_pull_cuda` on Metal: ``(B, 3, 4)`` gradient over
    each matrix's rows of a function of :func:`blok_sums_metal`'s sums, from its gradient
    ``pull`` ``(B, nblok, 3)`` over them."""
    nz, ny, nx = source.shape
    nblok, b = bin_ptr.numel() - 1, matrices.shape[0]
    out = torch.empty(b, nblok, 12, dtype=torch.float32, device=source.device)
    src, mats = source.contiguous(), matrices.to(torch.float32).contiguous()
    pull = pull.to(source.device, torch.float32).contiguous()
    n = _ints(nx, ny, nz, nblok)
    kernel = _library(_BLOK_SRC).blok_pull
    step = max(1, _MAX_SAMPLES // max(1, points.shape[0]))
    for s in range(0, b, step):
        rows = min(step, b - s)
        kernel(src, mats[s : s + rows], points, w, wx, bin_ptr, pull[s : s + rows],
               out[s : s + rows], n, threads=(nblok, rows))  # fmt: skip
    return out.sum(dim=1).reshape(b, 3, 4)


@cache
def _resampler(kernel_name: str, wrad: float, hamming: bool):
    """The compiled kernel and its tap polynomials, on the device."""
    from .processing.numba_kernels import _POLY_LANES, SEPARABLE_KERNEL_IDS, _tap_polynomials
    from .processing.prefiltered_interp import PREFILTERED, tap_polynomials

    if kernel_name in PREFILTERED:
        table = np.ascontiguousarray(tap_polynomials(kernel_name), np.float32)
        taps = lanes = table.shape[1]
        coef = table.reshape(-1)
    else:
        taps, coef = _tap_polynomials(SEPARABLE_KERNEL_IDS[kernel_name], wrad, hamming)
        lanes = _POLY_LANES[taps]
    src = _RESAMPLE_SRC
    for k, v in (("@NT@", taps), ("@POWERS@", coef.size // lanes), ("@LANES@", lanes)):
        src = src.replace(k, str(v))
    return _library(src).resample, torch.from_numpy(coef.copy()).to("mps"), taps


def separable_resample_metal(
    source: Tensor, x: Tensor, y: Tensor, z: Tensor, kernel_name: str, wrad: float, hamming: bool
) -> Tensor:
    """``interp._separable_resample_3d`` in one pass on Metal: float32 ``source``
    ``(nz, ny, nx)`` or ``(C, nz, ny, nx)`` at flat coordinates ``(M,)`` -> ``(M,)`` or
    ``(C, M)``. ``wrad`` and ``hamming`` shape wsinc5's window (radius 5 only)."""
    from .processing.prefiltered_interp import PREFILTERED, prefilter

    kernel, coef, taps = _resampler(kernel_name, wrad, hamming)
    prefiltered = kernel_name in PREFILTERED
    nz, ny, nx = source.shape[-3:]
    n = _ints(nx, ny, nz, not prefiltered)  # a coefficient is not the sample
    pts = [c.to(torch.float32).contiguous() for c in (x, y, z)]
    m, step = x.numel(), _MAX_SAMPLES * 16 // taps**3
    channels = source if source.dim() == 4 else source[None]
    out = torch.empty(channels.shape[0], m, dtype=torch.float32, device=source.device)
    for vol, res in zip(channels, out, strict=True):
        vol = (prefilter(vol, kernel_name) if prefiltered else vol).contiguous()
        for s in range(0, m, step):
            e = min(m, s + step)
            kernel(vol, *(c[s:e] for c in pts), coef, n, res[s:e], threads=(e - s,))
    return out if source.dim() == 4 else out[0]


def weighted_sums_metal(source: Tensor, matrices: Tensor, points: Tensor, w: Tensor) -> Tensor:
    """``(B,)`` sums of ``w`` times ``source`` ``(nz, ny, nx)`` sampled at ``points``
    ``(M, 3)`` xyz under each of ``matrices`` ``(B, 4, 4)``."""
    nz, ny, nx = source.shape
    m, b = points.shape[0], matrices.shape[0]
    runs = -(-m // 1024)
    out = torch.empty(b, runs, dtype=torch.float32, device=source.device)
    src, mats = source.contiguous(), matrices.to(torch.float32).contiguous()
    pts, w = points.to(torch.float32).contiguous(), w.to(torch.float32).contiguous()
    kernel, n = _library(_BLOK_SRC).weighted_sums, _ints(nx, ny, nz, m)
    step = max(1, _MAX_SAMPLES // max(1, m))
    for s in range(0, b, step):
        rows = min(step, b - s)
        kernel(src, mats[s : s + rows], pts, w, out[s : s + rows], n, threads=(runs, rows))
    return out.sum(dim=1)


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
