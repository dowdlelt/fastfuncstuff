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

# One separable pass over (volumes, nz, ny, nx), symmetric taps. n = nx, ny, nz, radius, axis,
# and whether the edge value goes on (1) or there is nothing past it (0).
_BLUR_SRC = """
#include <metal_stdlib>
using namespace metal;

kernel void blur(device const float* a [[buffer(0)]], device float* b [[buffer(1)]],
                 device const float* w [[buffer(2)]], device const int* n [[buffer(3)]],
                 uint3 g [[thread_position_in_grid]]) {
    const int r = n[3], ax = n[4];
    const long nx = n[0], nxy = nx * n[1], p = g.x + nx * g.y + nxy * g.z;
    const long stride = ax == 0 ? 1 : (ax == 1 ? nx : nxy);
    const int i = ax == 2 ? int(g.z) % n[2] : int(g[ax]), last = n[ax] - 1;
    float s = w[r] * a[p];
    if (i >= r && i + r <= last) {
        for (int j = 1; j <= r; j++) s += w[r + j] * (a[p + j * stride] + a[p - j * stride]);
    } else if (n[5]) {
        for (int j = 1; j <= r; j++)
            s += w[r + j] * (a[p + (min(i + j, last) - i) * stride]
                             + a[p + (max(i - j, 0) - i) * stride]);
    } else {
        for (int j = 1; j <= r; j++) {
            if (i + j <= last) s += w[r + j] * a[p + j * stride];
            if (i - j >= 0) s += w[r + j] * a[p - j * stride];
        }
    }
    b[p] = s;
}
"""

# formwarp._local_cc_update around its box sums: numba_kernels.local_cc_update_cpu.
_LOCAL_CC_SRC = """
#include <metal_stdlib>
using namespace metal;

kernel void cc_products(device const float* f [[buffer(0)]], device const float* m [[buffer(1)]],
                        device const float* w [[buffer(2)]], device float* out [[buffer(3)]],
                        device const int* n [[buffer(4)]], uint p [[thread_position_in_grid]]) {
    const long v = n[3];
    const float a = f[p], b = m[p], wa = w[p] * a, wb = w[p] * b;
    out[p] = wa; out[p + v] = wb; out[p + 2 * v] = wa * a; out[p + 3 * v] = wb * b;
    out[p + 4 * v] = wa * b;
    if (n[4]) out[p + 5 * v] = w[p];
}

// Half a difference on the first face, nothing on the last (formwarp._itk_gradient).
static inline float3 slope(device const float* v, device const int* n, int3 g, long p) {
    const long3 stride = long3(1, n[0], long(n[0]) * n[1]);
    float3 s;
    for (int a = 0; a < 3; a++)
        s[a] = g[a] < n[a] - 1 ? 0.5f * (v[p + stride[a]] - v[p - (g[a] > 0 ? stride[a] : 0)]) : 0.0f;
    return s;
}

kernel void cc_force(device const float* f [[buffer(0)]], device const float* m [[buffer(1)]],
                     device const float* w [[buffer(2)]], device const float* sums [[buffer(3)]],
                     device const float* count [[buffer(4)]], device float* uf [[buffer(5)]],
                     device float* um [[buffer(6)]], device float* r2 [[buffer(7)]],
                     device const int* n [[buffer(8)]], constant float& eps [[buffer(9)]],
                     constant float& thr [[buffer(10)]], uint3 g [[thread_position_in_grid]]) {
    const long p = g.x + long(n[0]) * (g.y + long(n[1]) * g.z), v = n[3];
    float3 a = 0.0f, b = 0.0f;
    r2[p] = 0.0f;
    if (w[p] > 0 && count[p] > 0) {
        const float c = max(count[p], eps), mf = sums[p] / c, mm = sums[p + v] / c;
        const float vff = sums[p + 2 * v] - sums[p] * mf, vmm = sums[p + 3 * v] - sums[p + v] * mm;
        const float vfm = sums[p + 4 * v] - sums[p] * mm;
        const float raw = vff * vmm, prod = max(raw, FLT_MIN);
        r2[p] = (vff > 0 && vmm > 0 && raw > thr) ? vfm * vfm / prod : 1.0f;
        if (vff > thr && vmm > thr) {
            const float common = 2.0f * vfm / prod, fa = f[p] - mf, ma = m[p] - mm;
            a = common * (ma - vfm / vff * fa);
            b = common * (fa - vfm / vmm * ma);
            if (!n[5]) { a *= slope(f, n, int3(g), p); b *= slope(m, n, int3(g), p); }
        }
    }
    uf[p] = a.x; uf[p + v] = a.y; uf[p + 2 * v] = a.z;
    um[p] = b.x; um[p + v] = b.y; um[p + 2 * v] = b.z;
}
"""

_FIELD_SRC = """
#include <metal_stdlib>
using namespace metal;

// A three-part field at p, trilinear, nothing outside: numba_kernels._trilinear_zeros_3ch.
static inline float3 pull(device const float* dx, device const float* dy, device const float* dz,
                          device const int* n, float3 p) {
    for (int a = 0; a < 3; a++) if (n[a] == 1) p[a] = 0.0f;
    if (any(p <= -1.0f) || any(p >= float3(n[0], n[1], n[2]))) return float3(0.0f);
    const float3 f0 = floor(p), f = p - f0;
    const int3 i = int3(f0);
    float3 s = 0.0f;
    for (int c = 0; c < 8; c++) {
        const int3 o = int3(c & 1, (c >> 1) & 1, c >> 2), q = i + o;
        if (any(q < 0) || q.x >= n[0] || q.y >= n[1] || q.z >= n[2]) continue;
        const float3 w = select(1.0f - f, f, o == 1);
        const long at = q.x + long(n[0]) * (q.y + long(n[1]) * q.z);
        s += (w.x * w.y * w.z) * float3(dx[at], dy[at], dz[at]);
    }
    return s;
}

// squared length by formwarp._ruler: xx, yy, zz, xy, xz, yz
static inline float measure(float3 d, constant float* u) {
    return d.x * (u[0] * d.x + u[3] * d.y + u[4] * d.z) + d.y * (u[1] * d.y + u[5] * d.z)
         + u[2] * d.z * d.z;
}

// c = e + scale d(p + e), and with n[3] set its length too
kernel void field_compose(device const float* dx [[buffer(0)]], device const float* dy [[buffer(1)]],
                          device const float* dz [[buffer(2)]], device const float* ex [[buffer(3)]],
                          device const float* ey [[buffer(4)]], device const float* ez [[buffer(5)]],
                          device float* cx [[buffer(6)]], device float* cy [[buffer(7)]],
                          device float* cz [[buffer(8)]], device float* norm [[buffer(9)]],
                          device const int* n [[buffer(10)]],
                          constant float& scale [[buffer(11)]],
                          constant float* ruler [[buffer(12)]],
                          uint3 g [[thread_position_in_grid]]) {
    const long at = g.x + long(n[0]) * (g.y + long(n[1]) * g.z);
    const float3 e = float3(ex[at], ey[at], ez[at]);
    const float3 r = e + scale * pull(dx, dy, dz, n, float3(g) + e);
    cx[at] = r.x; cy[at] = r.y; cz[at] = r.z;
    if (n[3]) norm[at] = sqrt(measure(r, ruler));
}

// the longest vector of each row, squared
kernel void field_peak(device const float* dx [[buffer(0)]], device const float* dy [[buffer(1)]],
                       device const float* dz [[buffer(2)]], device float* row [[buffer(3)]],
                       device const int* n [[buffer(4)]], constant float* ruler [[buffer(5)]],
                       uint g [[thread_position_in_grid]]) {
    float top = 0.0f;
    for (long at = long(g) * n[0], end = at + n[0]; at < end; at++) {
        const float3 d = float3(dx[at], dy[at], dz[at]);
        top = max(top, measure(d, ruler));
    }
    row[g] = top;
}

// An image at the displaced points of a grid that shares its centre, step voxels apart. n is
// the image's size, the grid's, and whether its edge goes on past it (1) or only for half a
// voxel, and then the value beyond (0).
kernel void field_warp(device const float* v [[buffer(0)]], device const float* ex [[buffer(1)]],
                       device const float* ey [[buffer(2)]], device const float* ez [[buffer(3)]],
                       device float* out [[buffer(4)]], device const int* n [[buffer(5)]],
                       constant float3& step [[buffer(6)]], constant float& beyond [[buffer(7)]],
                       uint3 g [[thread_position_in_grid]]) {
    const int3 size = int3(n[0], n[1], n[2]), grid = int3(n[3], n[4], n[5]);
    const long at = g.x + long(grid.x) * (g.y + long(grid.y) * g.z);
    float3 p = 0.5f * float3(size - 1) - 0.5f * float3(grid - 1) * step
             + (float3(g) + float3(ex[at], ey[at], ez[at])) * step;
    if (!n[6] && (any(p < -0.5f) || any(p >= float3(size) - 0.5f))) { out[at] = beyond; return; }
    p = clamp(p, 0.0f, float3(size - 1));
    const float3 f0 = floor(p), f = p - f0;
    const int3 i = int3(f0);
    float s = 0.0f;
    for (int c = 0; c < 8; c++) {
        const int3 o = int3(c & 1, (c >> 1) & 1, c >> 2), q = i + o;
        if (any(q < 0) || any(q >= size)) continue;
        const float3 w = select(1.0f - f, f, o == 1);
        s += (w.x * w.y * w.z) * v[q.x + long(size.x) * (q.y + long(size.y) * q.z)];
    }
    out[at] = s;
}

// formwarp._tilted_gradient: step[3 i + d] voxels along i for scanner axis d, then back
kernel void field_tilted_slope(device const float* v [[buffer(0)]], device float* gx [[buffer(1)]],
                               device float* gy [[buffer(2)]], device float* gz [[buffer(3)]],
                               device const int* n [[buffer(4)]], constant float* step [[buffer(5)]],
                               constant float* back [[buffer(6)]], uint3 g [[thread_position_in_grid]]) {
    const int3 size = int3(n[0], n[1], n[2]);
    const float face = 1e-6f;
    float3 out = 0.0f;
    for (int d = 0; d < 3; d++) {
        const float3 o = float3(step[d], step[3 + d], step[6 + d]);
        float diff = 0.0f;
        bool in = true;
        for (int side = 0; side < 2 && in; side++) {
            const float sign = side ? -1.0f : 1.0f;
            // by the offset from the voxel: a coordinate of 200 has no room for the 1e-6
            const float3 lo = float3(g) + 0.5f, hi = float3(size - 1 - int3(g)) + 0.5f;
            in = all(sign * o >= -lo - face) && all(sign * o < hi - face);
            const float3 q = clamp(float3(g) + sign * o, 0.0f, float3(size - 1));
            const int3 i = int3(q), j = min(i + 1, size - 1);
            const float3 f = q - float3(i);
            const long row = size.x, plane = long(size.x) * size.y;
            const long a = i.z * plane + i.y * row, b = i.z * plane + j.y * row;
            const long c = j.z * plane + i.y * row, e = j.z * plane + j.y * row;
            const float near = mix(mix(v[a + i.x], v[a + j.x], f.x), mix(v[b + i.x], v[b + j.x], f.x), f.y);
            const float far = mix(mix(v[c + i.x], v[c + j.x], f.x), mix(v[e + i.x], v[e + j.x], f.x), f.y);
            diff += sign * mix(near, far, f.z);
        }
        if (in) out += float3(back[d], back[3 + d], back[6 + d]) * diff;
    }
    const long at = g.x + long(n[0]) * (g.y + long(n[1]) * g.z);
    gx[at] = out.x; gy[at] = out.y; gz[at] = out.z;
}

// e -= step c, the step shortened where c is longer than the cap; e is zero on the faces
kernel void field_relax(device float* ex [[buffer(0)]], device float* ey [[buffer(1)]],
                        device float* ez [[buffer(2)]], device const float* cx [[buffer(3)]],
                        device const float* cy [[buffer(4)]], device const float* cz [[buffer(5)]],
                        device const float* norm [[buffer(6)]], device const int* n [[buffer(7)]],
                        constant float& eps [[buffer(8)]], constant float& cap [[buffer(9)]],
                        uint3 g [[thread_position_in_grid]]) {
    const long at = g.x + long(n[0]) * (g.y + long(n[1]) * g.z);
    if (any(g == 0) || int(g.x) == n[0] - 1 || int(g.y) == n[1] - 1 || int(g.z) == n[2] - 1) {
        ex[at] = 0.0f; ey[at] = 0.0f; ez[at] = 0.0f;
        return;
    }
    const float s = norm[at] > cap ? eps * cap / max(norm[at], 1e-30f) : eps;
    ex[at] -= s * cx[at]; ey[at] -= s * cy[at]; ez[at] -= s * cz[at];
}
"""

# Mattes mutual information, numba_kernels._mattes_*: each thread counts a run of voxels into a
# table of its own, so none wait for each other at the background's bin.
_MATTES_SRC = """
#include <metal_stdlib>
using namespace metal;

static inline int first_bin(float a, float b, constant float4& s, int bins, thread int& row,
                            thread float& t) {
    row = clamp(int((a - s.x) / s.y + 2.0f), 2, bins - 3);
    const float term = (b - s.z) / s.w + 2.0f;
    const int k = clamp(int(term), 2, bins - 3);
    t = float(k + 1) - term;
    return k - 1;
}

kernel void mattes_count(device const float* f [[buffer(0)]], device const float* m [[buffer(1)]],
                         device const float* inside [[buffer(2)]], device float* tables [[buffer(3)]],
                         constant float4& s [[buffer(4)]], device const int* n [[buffer(5)]],
                         uint g [[thread_position_in_grid]]) {
    const int bins = n[0], cells = bins * bins;
    device float* h = tables + long(g) * cells;
    for (int c = 0; c < cells; c++) h[c] = 0.0f;
    for (long p = long(g) * n[1], end = min(p + n[1], long(n[2])); p < end; p++) {
        if (!(inside[p] > 0)) continue;
        int row; float t;
        device float* at = h + first_bin(f[p], m[p], s, bins, row, t);
        at += row * bins;
        const float u = 1.0f - t;
        at[0] += t * t * t / 6.0f;
        at[1] += (4.0f + u * u * (3.0f * u - 6.0f)) / 6.0f;
        at[2] += (4.0f + t * t * (3.0f * t - 6.0f)) / 6.0f;
        at[3] += u * u * u / 6.0f;
    }
}

kernel void mattes_force(device const float* f [[buffer(0)]], device const float* m [[buffer(1)]],
                         device const float* inside [[buffer(2)]], device const float* table [[buffer(3)]],
                         device float* out [[buffer(4)]], constant float4& s [[buffer(5)]],
                         device const int* n [[buffer(6)]], uint p [[thread_position_in_grid]]) {
    out[p] = 0.0f;
    if (!(inside[p] > 0)) return;
    int row; float t;
    device const float* at = table + first_bin(f[p], m[p], s, n[0], row, t);
    at += row * n[0];
    const float u = 1.0f - t;
    out[p] = 0.5f * u * u * at[3] + t * (2.0f - 1.5f * t) * at[2]
           - u * (2.0f - 1.5f * u) * at[1] - 0.5f * t * t * at[0];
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
                     // nx, ny, nz, sample is exact on a node, voxels added on every side
                     constant int* n [[buffer(5)]],
                     device float* out [[buffer(6)]],
                     uint p [[thread_position_in_grid]]) {
    const int3 size(n[0], n[1], n[2]);
    const float3 s(xs[p], ys[p], zs[p]);
    // Zero beyond half a voxel outside; a NaN coordinate fails the test as well.
    if (!(all(s >= -0.5f) && all(s <= float3(size - 2 * n[4]) - 0.5f))) { out[p] = 0; return; }
    const float3 b = floor(s), f = s - b;
    const int3 q = int3(b) + n[4];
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
    from .processing.prefiltered_interp import TAPS, tap_polynomials

    if kernel_name in TAPS:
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
    from .processing.prefiltered_interp import PREFILTERED, TAPS, edge_margin, pad_edges, prefilter

    kernel, coef, taps = _resampler(kernel_name, wrad, hamming)
    prefiltered = kernel_name in PREFILTERED
    margin = edge_margin(kernel_name) if kernel_name in TAPS else 0
    nz, ny, nx = (s + 2 * margin for s in source.shape[-3:])
    n = _ints(nx, ny, nz, not prefiltered, margin)  # a coefficient is not the sample
    pts = [c.to(torch.float32).contiguous() for c in (x, y, z)]
    m, step = x.numel(), _MAX_SAMPLES * 16 // taps**3
    channels = source if source.dim() == 4 else source[None]
    out = torch.empty(channels.shape[0], m, dtype=torch.float32, device=source.device)
    for vol, res in zip(channels, out, strict=True):
        vol = prefilter(vol, kernel_name) if prefiltered else vol
        vol = (pad_edges(vol, kernel_name) if margin else vol).contiguous()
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


_Field = tuple[Tensor, Tensor, Tensor]


def compose_field_metal(update: _Field, warping: _Field, scale: float) -> _Field:
    """``formwarp._compose_update``, one dispatch for its dozen."""
    nz, ny, nx = warping[0].shape
    d, e = ([c.contiguous() for c in v] for v in (update, warping))
    cx, cy, cz = (torch.empty_like(c) for c in e)
    lib = _library(_FIELD_SRC)
    n, unused = _ints(nx, ny, nz, 0), [0.0] * 6
    lib.field_compose(*d, *e, cx, cy, cz, cx, n, scale, unused, threads=(nx, ny, nz))
    return cx, cy, cz


def tilted_gradient_metal(vol: Tensor, step: np.ndarray, back: np.ndarray) -> _Field:
    """``numba_kernels.tilted_gradient_cpu``."""
    nz, ny, nx = vol.shape
    gx, gy, gz = (torch.empty_like(vol, memory_format=torch.contiguous_format) for _ in range(3))
    how = [[float(v) for v in m.reshape(-1)] for m in (step, back)]
    _library(_FIELD_SRC).field_tilted_slope(
        vol.contiguous(), gx, gy, gz, _ints(nx, ny, nz), *how, threads=(nx, ny, nz)
    )
    return gx, gy, gz


def field_peak_metal(d: _Field, ruler: tuple[float, ...]) -> float:
    """Length of a field's longest vector by ``formwarp._ruler``."""
    nz, ny, nx = d[0].shape
    rows = torch.empty(nz * ny, dtype=torch.float32, device=d[0].device)
    d_c = [c.contiguous() for c in d]
    _library(_FIELD_SRC).field_peak(*d_c, rows, _ints(nx), list(ruler), threads=(nz * ny,))
    return float(rows.max()) ** 0.5


def warp_image_metal(
    image: Tensor,
    d: _Field,
    factors: tuple[int, int, int] = (1, 1, 1),
    replicate: bool = False,
    beyond: float = 0.0,
) -> Tensor:
    """Trilinear ``image`` at the displaced points of a centred grid, ``factors`` (z, y, x) of
    its voxels apart: ``formwarp._warp_level_from_full``, or its ``_warp_diff``."""
    grid = tuple(reversed(d[0].shape))
    n = _ints(*reversed(image.shape), *grid, int(replicate))
    out = torch.empty_like(d[0], memory_format=torch.contiguous_format)
    step = [float(f) for f in reversed(factors)]
    e = [c.contiguous() for c in d]
    _library(_FIELD_SRC).field_warp(image.contiguous(), *e, out, n, step, beyond, threads=grid)
    return out


def mattes_histogram_metal(
    f: Tensor, m: Tensor, inside: Tensor, scale: tuple[float, float, float, float], bins: int
) -> Tensor:
    """``numba_kernels.mattes_histogram_cpu``."""
    n, run = f.numel(), 2048
    tables = torch.empty((-(-n // run), bins * bins), dtype=torch.float32, device=f.device)
    a, b, w = f.contiguous(), m.contiguous(), inside.contiguous()
    count = _library(_MATTES_SRC).mattes_count
    count(a, b, w, tables, list(scale), _ints(bins, run, n), threads=(tables.shape[0],))
    return tables.cpu().double().sum(0).view(bins, bins)


def mattes_force_metal(
    f: Tensor, m: Tensor, inside: Tensor, scale: tuple[float, float, float, float], table: Tensor
) -> Tensor:
    """``numba_kernels.mattes_force_cpu``."""
    out = torch.empty_like(f, memory_format=torch.contiguous_format)
    a, b, w = f.contiguous(), m.contiguous(), inside.contiguous()
    t, n = table.to(torch.float32).to(f.device), _ints(table.shape[0])
    _library(_MATTES_SRC).mattes_force(a, b, w, t, out, list(scale), n, threads=(f.numel(),))
    return out


def invert_field_itk_metal(
    d: _Field,
    init: _Field | None,
    max_iter: int,
    mean_tol: float,
    max_tol: float,
    ruler: tuple[float, ...],
) -> _Field:
    """``formwarp._invert_field_itk``, two dispatches a sweep and one wait for the GPU."""
    nz, ny, nx = d[0].shape
    d_c = [c.contiguous() for c in d]
    ex, ey, ez = (
        (torch.zeros_like(c) for c in d_c)
        if init is None
        else (c.clone(memory_format=torch.contiguous_format) for c in init)
    )
    c = [torch.empty_like(ex) for _ in range(3)]
    norm = torch.empty_like(ex)
    lib, n = _library(_FIELD_SRC), _ints(nx, ny, nz, 1)
    for it in range(max_iter):
        lib.field_compose(*d_c, ex, ey, ez, *c, norm, n, 1.0, list(ruler), threads=(nx, ny, nz))
        max_n, mean_n = torch.stack((norm.max(), norm.mean())).tolist()
        eps = 0.75 if it == 0 else 0.5
        lib.field_relax(ex, ey, ez, *c, norm, n, eps, eps * max_n, threads=(nx, ny, nz))
        if max_n <= max_tol or mean_n <= mean_tol:
            break
    return ex, ey, ez


def blur_metal(vol: Tensor, taps: Tensor, axis: int, replicate: bool = True) -> Tensor:
    """``cost._conv1d_along_axis`` in one read and one write: ``vol`` (1, G, nz, ny, nx)
    float32, ``taps`` symmetric and of odd length, ``axis`` 2, 3 or 4."""
    _, groups, nz, ny, nx = vol.shape
    vol, out = vol.contiguous(), torch.empty_like(vol, memory_format=torch.contiguous_format)
    n = _ints(nx, ny, nz, taps.numel() // 2, 4 - axis, int(replicate))
    grid = (nx, ny, groups * nz)
    _library(_BLUR_SRC).blur(vol, out, taps.contiguous().to(torch.float32), n, threads=grid)
    return out


def local_cc_update_metal(
    f: Tensor,
    m: Tensor,
    weight: Tensor,
    radius: int,
    eps: float,
    thr: float,
    n_box: Tensor | None,
    bare: bool = False,
) -> tuple[Tensor, _Field, _Field]:
    """``formwarp._local_cc_update``: the products, three box passes, then the force.
    ``bare`` leaves out the gradients, each half's factor in all three parts."""
    nz, ny, nx = f.shape
    f, m, w = f.contiguous(), m.contiguous(), weight.contiguous()
    n = _ints(nx, ny, nz, f.numel(), int(n_box is None), int(bare))
    sums = torch.empty((1, 5 + (n_box is None), nz, ny, nx), dtype=f.dtype, device=f.device)
    lib = _library(_LOCAL_CC_SRC)
    lib.cc_products(f, m, w, sums, n, threads=(f.numel(),))
    ones = torch.ones(2 * radius + 1, dtype=torch.float32, device=f.device)
    for axis in (4, 3, 2):
        sums = blur_metal(sums, ones, axis, replicate=False)
    count = sums[0, 5].contiguous() if n_box is None else n_box.contiguous()
    uf, um = (torch.empty((3, nz, ny, nx), dtype=f.dtype, device=f.device) for _ in range(2))
    r2 = torch.empty_like(f)
    lib.cc_force(f, m, w, sums, count, uf, um, r2, n, eps, thr, threads=(nx, ny, nz))
    cost = -r2.sum() / ((w > 0) & (count > 0)).sum().clamp(min=1)
    return cost, (uf[0], uf[1], uf[2]), (um[0], um[1], um[2])
