"""Fused CUDA kernels for qwarp's steps on its reported cost (``gn_target="cost"``).

Written out in torch, one step's correlation and penalty terms are some 300 launches
over tensors that take microseconds each: the card sat idle for five sixths of a fit.
Here the correlation's sums, the rows of its normal equations, and the penalty's slope
and curvature are one launch each.

Voxels are split into fixed ranges whose partial sums torch adds afterwards, as in
:mod:`gn_triton`, so runs repeat to the bit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from fastfuncstuff.triton_key import install_triton_key_cache

install_triton_key_cache()

_TARGET_PROGRAMS = 1024


@triton.jit
def _clip(x, lo, hi, below, above, MODE: tl.constexpr):
    """``cost.apply_incor_clip``: the value, and whether it was replaced (AFNI's rule only)
    or, for the clamp, passed its limits. MODE 0 none, 1 clamp, 2 AFNI."""
    if MODE == 0:
        return x, x != x
    elif MODE == 1:
        return tl.minimum(tl.maximum(x, lo), hi), (x < lo) | (x > hi)
    else:
        out = tl.where(x <= lo, below, tl.where(x >= hi, above, x))
        return out, (x <= lo) | (x >= hi)


@triton.jit
def _moments_kernel(
    x_ptr, y_ptr, w_ptr,  # (B, V)
    out_ptr,  # (B, NSPLIT, 6) float64: w, wx, wy, wxx, wyy, wxy
    V, n_split,
    xlo, xhi, xbelow, xabove,
    ylo, yhi, ybelow, yabove,
    XMODE: tl.constexpr, YMODE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid_b, pid_s = tl.program_id(0), tl.program_id(1)
    per_split = tl.cdiv(tl.cdiv(V, BLOCK), n_split) * BLOCK
    v_start = pid_s * per_split
    v_end = tl.minimum(v_start + per_split, V)
    acc = tl.zeros((8,), dtype=tl.float64)
    slot = tl.arange(0, 8)
    for v0 in tl.range(v_start, v_end, BLOCK):
        offs = v0 + tl.arange(0, BLOCK)
        ok = offs < v_end
        at = pid_b * V + offs
        x, cx = _clip(tl.load(x_ptr + at, mask=ok, other=0.0), xlo, xhi, xbelow, xabove, XMODE)
        y, cy = _clip(tl.load(y_ptr + at, mask=ok, other=0.0), ylo, yhi, ybelow, yabove, YMODE)
        w = tl.load(w_ptr + at, mask=ok, other=0.0)
        n = tl.zeros((BLOCK,), dtype=tl.float32)
        if XMODE == 2:
            n += tl.where(cx, 1.0, 0.0)
        if YMODE == 2:
            n += tl.where(cy, 1.0, 0.0)
        w = w / (1.0 + n)
        wx, wy = w * x, w * y
        # A block's own sum is safe in float32; it is the running total that is not.
        s = tl.where(slot == 0, tl.sum(w).to(tl.float64), 0.0)
        s = tl.where(slot == 1, tl.sum(wx).to(tl.float64), s)
        s = tl.where(slot == 2, tl.sum(wy).to(tl.float64), s)
        s = tl.where(slot == 3, tl.sum(wx * x).to(tl.float64), s)
        s = tl.where(slot == 4, tl.sum(wy * y).to(tl.float64), s)
        s = tl.where(slot == 5, tl.sum(wx * y).to(tl.float64), s)
        acc += s
    tl.store(out_ptr + (pid_b * n_split + pid_s) * 6 + slot, acc, mask=slot < 6)


@triton.jit
def _statistics_kernel(
    part_ptr,  # (B, NSPLIT, 6) float64
    fixed_ptr,  # (B, 6) float64
    r_ptr,  # (B,) float64
    stat_ptr,  # (5, B) float32
    B, n_split,
    FISHER: tl.constexpr, NSPLIT_PAD: tl.constexpr,
):  # fmt: skip
    b = tl.program_id(0)
    at = tl.arange(0, NSPLIT_PAD)
    ok = at < n_split
    p = part_ptr + b * n_split * 6 + at * 6
    f = fixed_ptr + b * 6
    sw = tl.load(f) + tl.sum(tl.load(p, mask=ok, other=0.0))
    inv = 1.0 / tl.maximum(sw, 1e-10)
    xbar = (tl.load(f + 1) + tl.sum(tl.load(p + 1, mask=ok, other=0.0))) * inv
    ybar = (tl.load(f + 2) + tl.sum(tl.load(p + 2, mask=ok, other=0.0))) * inv
    vxx = (tl.load(f + 3) + tl.sum(tl.load(p + 3, mask=ok, other=0.0))) * inv - xbar * xbar
    vyy = (tl.load(f + 4) + tl.sum(tl.load(p + 4, mask=ok, other=0.0))) * inv - ybar * ybar
    vxy = (tl.load(f + 5) + tl.sum(tl.load(p + 5, mask=ok, other=0.0))) * inv - xbar * ybar
    vxx, vyy = tl.maximum(vxx, 1e-20), tl.maximum(vyy, 1e-20)
    sd = tl.sqrt(vxx * vyy)
    r = vxy / sd
    a, c = inv / sd, inv / vyy
    if FISHER:
        fz = tl.where((r > -0.9999) & (r < 0.9999), 1.0 / (1.0 - r * r), 0.0)
        a, c = a * fz, c * fz
    tl.store(r_ptr + b, r)
    tl.store(stat_ptr + b, a.to(tl.float32))
    tl.store(stat_ptr + B + b, (c * r).to(tl.float32))
    tl.store(stat_ptr + 2 * B + b, xbar.to(tl.float32))
    tl.store(stat_ptr + 3 * B + b, ybar.to(tl.float32))
    tl.store(stat_ptr + 4 * B + b, (c * tl.maximum(r, 0.1)).to(tl.float32))


@triton.jit
def _rows_kernel(
    x_ptr, y_ptr, w_ptr,  # (B, V)
    stat_ptr,  # (5, B): a, b, xbar, ybar, curv
    inv_ptr, rwres_ptr,  # (B, V)
    V, B,
    xlo, xhi, xbelow, xabove,
    ylo, yhi, ybelow, yabove,
    XMODE: tl.constexpr, YMODE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid_b = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < V
    at = pid_b * V + offs
    a, b = tl.load(stat_ptr + pid_b), tl.load(stat_ptr + B + pid_b)
    xbar, ybar = tl.load(stat_ptr + 2 * B + pid_b), tl.load(stat_ptr + 3 * B + pid_b)
    root = tl.sqrt(tl.load(stat_ptr + 4 * B + pid_b))
    x, cx = _clip(tl.load(x_ptr + at, mask=ok, other=0.0), xlo, xhi, xbelow, xabove, XMODE)
    y, cy = _clip(tl.load(y_ptr + at, mask=ok, other=0.0), ylo, yhi, ybelow, yabove, YMODE)
    w = tl.load(w_ptr + at, mask=ok, other=0.0)
    if XMODE == 2:
        w = tl.where(cx, 0.5 * w, w)
    if YMODE != 0:
        w = tl.where(cy, 0.0, w)  # a replaced value does not follow the image
    rw = tl.sqrt(w)
    tl.store(inv_ptr + at, rw * root, mask=ok)
    tl.store(rwres_ptr + at, rw * (a * (x - xbar) - b * (y - ybar)) / root, mask=ok)


@triton.jit
def _slope_kernel(
    src_ptr,  # (nz, ny, nx)
    x_ptr, y_ptr, z_ptr,  # (N,)
    out_ptr,  # (3, N)
    N, nx, ny, nz, BLOCK: tl.constexpr,
):  # fmt: skip
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = at < N
    x = tl.load(x_ptr + at, mask=ok, other=0.0)
    y = tl.load(y_ptr + at, mask=ok, other=0.0)
    z = tl.load(z_ptr + at, mask=ok, other=0.0)
    fx, fy, fz = tl.floor(x), tl.floor(y), tl.floor(z)
    u, v, w = x - fx, y - fy, z - fz
    i, j, k = fx.to(tl.int32), fy.to(tl.int32), fz.to(tl.int32)
    i0, i1 = tl.minimum(tl.maximum(i, 0), nx - 1), tl.minimum(tl.maximum(i + 1, 0), nx - 1)
    j0, j1 = tl.minimum(tl.maximum(j, 0), ny - 1), tl.minimum(tl.maximum(j + 1, 0), ny - 1)
    k0, k1 = tl.minimum(tl.maximum(k, 0), nz - 1), tl.minimum(tl.maximum(k + 1, 0), nz - 1)
    r00, r10 = (k0 * ny + j0) * nx, (k0 * ny + j1) * nx
    r01, r11 = (k1 * ny + j0) * nx, (k1 * ny + j1) * nx
    a00, b00 = tl.load(src_ptr + r00 + i0, mask=ok), tl.load(src_ptr + r00 + i1, mask=ok)
    a10, b10 = tl.load(src_ptr + r10 + i0, mask=ok), tl.load(src_ptr + r10 + i1, mask=ok)
    a01, b01 = tl.load(src_ptr + r01 + i0, mask=ok), tl.load(src_ptr + r01 + i1, mask=ok)
    a11, b11 = tl.load(src_ptr + r11 + i0, mask=ok), tl.load(src_ptr + r11 + i1, mask=ok)
    q, s, t = 1.0 - u, 1.0 - v, 1.0 - w
    gx = t * (s * (b00 - a00) + v * (b10 - a10)) + w * (s * (b01 - a01) + v * (b11 - a11))
    gy = t * (q * (a10 - a00) + u * (b10 - b00)) + w * (q * (a11 - a01) + u * (b11 - b01))
    gz = s * (q * (a01 - a00) + u * (b01 - b00)) + v * (q * (a11 - a10) + u * (b11 - b10))
    tl.store(out_ptr + at, gx, mask=ok)
    tl.store(out_ptr + N + at, gy, mask=ok)
    tl.store(out_ptr + 2 * N + at, gz, mask=ok)


def linear_slope_triton(vol: Tensor, x: Tensor, y: Tensor, z: Tensor) -> Tensor:
    """:func:`interp.linear_slope` in one launch."""
    n = x.numel()
    out = torch.empty((3, *x.shape), device=vol.device, dtype=torch.float32)
    _slope_kernel[(triton.cdiv(n, 1024),)](
        vol.contiguous(), x.contiguous(), y.contiguous(), z.contiguous(), out,
        n, vol.shape[2], vol.shape[1], vol.shape[0], BLOCK=1024,
    )  # fmt: skip
    return out


def _clip_args(clip: tuple[float, ...] | None) -> tuple[int, tuple[float, float, float, float]]:
    if not clip:
        return 0, (0.0, 0.0, 0.0, 0.0)
    if len(clip) == 2:
        return 1, (float(clip[0]), float(clip[1]), 0.0, 0.0)
    return 2, (float(clip[0]), float(clip[1]), float(clip[2]), float(clip[3]))


def _split(b: int, v: int, block: int) -> int:
    return max(1, min(triton.cdiv(v, block), triton.cdiv(_TARGET_PROGRAMS, b)))


def moments_triton(x: Tensor, y: Tensor, w: Tensor, x_clip, y_clip) -> Tensor:
    """(B, 6) float64 weighted sums ``w, wx, wy, wxx, wyy, wxy`` of clipped (B, V) patches."""
    return _moments(x, y, w, x_clip, y_clip).sum(1)


def statistics_triton(
    x: Tensor, y: Tensor, w: Tensor, x_clip, y_clip, fixed: Tensor, fisher_z: bool
) -> tuple[Tensor, Tensor]:
    """``r`` (B,), float64 and before the Fisher z, and ``a, b, xbar, ybar, curv`` as a
    (5, B) float32 table (see ``BatchedIncrementalCorrelation.evaluate_parts``), from the
    patches' sums added to the (B, 6) ones outside them."""
    part = _moments(x, y, w, x_clip, y_clip)
    b, n = part.shape[:2]
    r = torch.empty(b, device=x.device, dtype=torch.float64)
    stats = torch.empty((5, b), device=x.device, dtype=torch.float32)
    _statistics_kernel[(b,)](
        part, fixed.contiguous(), r, stats, b, n,
        FISHER=fisher_z, NSPLIT_PAD=triton.next_power_of_2(n),
    )  # fmt: skip
    return r, stats


def _moments(x: Tensor, y: Tensor, w: Tensor, x_clip, y_clip) -> Tensor:
    b, v = x.shape
    n = _split(b, v, 128)
    xm, xa = _clip_args(x_clip)
    ym, ya = _clip_args(y_clip)
    out = torch.empty((b, n, 6), device=x.device, dtype=torch.float64)
    _moments_kernel[(b, n)](
        x.contiguous(), y.contiguous(), w.contiguous(), out, v, n, *xa, *ya,
        XMODE=xm, YMODE=ym, BLOCK=128,
    )  # fmt: skip
    return out


def newton_rows_triton(
    x: Tensor, y: Tensor, w: Tensor, stats: Tensor, x_clip, y_clip
) -> tuple[Tensor, Tensor]:
    """``sqrt(weight * curv)`` and ``slope / sqrt(weight * curv)`` per voxel, (B, V): what
    :func:`gn_triton.gn_rows_triton` folds into the normal equations. ``stats`` is (5, B)
    float32: a, b, xbar, ybar, curv of ``BatchedIncrementalCorrelation.evaluate_parts``."""
    b, v = x.shape
    xm, xa = _clip_args(x_clip)
    ym, ya = _clip_args(y_clip)
    inv, rwres = (torch.empty((b, v), device=x.device, dtype=torch.float32) for _ in range(2))
    _rows_kernel[(b, triton.cdiv(v, 256))](
        x.contiguous(), y.contiguous(), w.contiguous(), stats.contiguous(), inv, rwres, v, b,
        *xa, *ya, XMODE=xm, YMODE=ym, BLOCK=256,
    )  # fmt: skip
    return inv, rwres


@triton.jit
def _penalty_newton_kernel(
    d_ptr,  # three (B, V) displacement fields, x y z: xd
    e_ptr,  # yd
    f_ptr,  # zd
    db_ptr,  # (V, 3, NB): each basis function's derivative along x, y, z
    hw_ptr,  # (ND,)
    dim_ptr,  # (ND,) direction of each block of columns
    h_ptr,  # (B, NSPLIT, PAD, PAD)
    g_ptr,  # (B, NSPLIT, PAD)
    s_ptr,  # (B, NSPLIT)
    V, nx, ny, nz, n_split,
    CUT: tl.constexpr, NB: tl.constexpr, NCOL: tl.constexpr, PAD: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid_b, pid_s = tl.program_id(0), tl.program_id(1)
    per_split = tl.cdiv(tl.cdiv(V, BLOCK), n_split) * BLOCK
    v_start = pid_s * per_split
    v_end = tl.minimum(v_start + per_split, V)
    plane = nx * ny
    base = pid_b * V

    cols = tl.arange(0, PAD)
    c_ok = cols < NCOL
    d_at, m_at = cols // NB, cols % NB
    hw = tl.load(hw_ptr + d_at, mask=c_ok, other=0.0)
    dim = tl.load(dim_ptr + d_at, mask=c_ok, other=0)
    is0, is1 = (dim == 0)[None, :], (dim == 1)[None, :]

    acc = tl.zeros((PAD, PAD), dtype=tl.float32)
    gacc = tl.zeros((PAD,), dtype=tl.float32)
    total = 0.0

    for v0 in tl.range(v_start, v_end, BLOCK):
        v = v0 + tl.arange(0, BLOCK)
        ok = v < v_end
        i, j, k = v % nx, (v // nx) % ny, v // plane
        i1 = tl.minimum(i + 1, nx - 1)
        j1 = tl.minimum(j + 1, ny - 1)
        k1 = tl.minimum(k + 1, nz - 1)
        o0 = base + k * plane + j * nx + i
        o1 = base + k * plane + j * nx + i1
        o2 = base + k * plane + j1 * nx + i
        o3 = base + k * plane + j1 * nx + i1
        o4 = base + k1 * plane + j * nx + i
        o5 = base + k1 * plane + j * nx + i1
        o6 = base + k1 * plane + j1 * nx + i
        o7 = base + k1 * plane + j1 * nx + i1
        # f_ad: derivative along a of displacement d, the mean of the differences at the
        # 000 and 111 corners (penalty.compute_hexahedron_energy)
        p0, p7 = tl.load(d_ptr + o0, mask=ok, other=0.0), tl.load(d_ptr + o7, mask=ok, other=0.0)
        fxx = (
            0.5
            * (
                (tl.load(d_ptr + o1, mask=ok, other=0.0) - p0)
                + (p7 - tl.load(d_ptr + o6, mask=ok, other=0.0))
            )
            + 1.0
        )
        fyx = 0.5 * (
            (tl.load(d_ptr + o2, mask=ok, other=0.0) - p0)
            + (p7 - tl.load(d_ptr + o5, mask=ok, other=0.0))
        )
        fzx = 0.5 * (
            (tl.load(d_ptr + o4, mask=ok, other=0.0) - p0)
            + (p7 - tl.load(d_ptr + o3, mask=ok, other=0.0))
        )
        p0, p7 = tl.load(e_ptr + o0, mask=ok, other=0.0), tl.load(e_ptr + o7, mask=ok, other=0.0)
        fxy = 0.5 * (
            (tl.load(e_ptr + o1, mask=ok, other=0.0) - p0)
            + (p7 - tl.load(e_ptr + o6, mask=ok, other=0.0))
        )
        fyy = (
            0.5
            * (
                (tl.load(e_ptr + o2, mask=ok, other=0.0) - p0)
                + (p7 - tl.load(e_ptr + o5, mask=ok, other=0.0))
            )
            + 1.0
        )
        fzy = 0.5 * (
            (tl.load(e_ptr + o4, mask=ok, other=0.0) - p0)
            + (p7 - tl.load(e_ptr + o3, mask=ok, other=0.0))
        )
        p0, p7 = tl.load(f_ptr + o0, mask=ok, other=0.0), tl.load(f_ptr + o7, mask=ok, other=0.0)
        fxz = 0.5 * (
            (tl.load(f_ptr + o1, mask=ok, other=0.0) - p0)
            + (p7 - tl.load(f_ptr + o6, mask=ok, other=0.0))
        )
        fyz = 0.5 * (
            (tl.load(f_ptr + o2, mask=ok, other=0.0) - p0)
            + (p7 - tl.load(f_ptr + o5, mask=ok, other=0.0))
        )
        fzz = (
            0.5
            * (
                (tl.load(f_ptr + o4, mask=ok, other=0.0) - p0)
                + (p7 - tl.load(f_ptr + o3, mask=ok, other=0.0))
            )
            + 1.0
        )

        # penalty._strain_energy_grads
        cxx, cxy, cxz = fyy * fzz - fyz * fzy, fyz * fzx - fyx * fzz, fyx * fzy - fyy * fzx
        cyx, cyy, cyz = fxz * fzy - fxy * fzz, fxx * fzz - fxz * fzx, fxy * fzx - fxx * fzy
        czx, czy, czz = fxy * fyz - fxz * fyy, fxz * fyx - fxx * fyz, fxx * fyy - fxy * fyx
        raw = fxx * cxx + fxy * cxy + fxz * cxz
        det = tl.minimum(tl.maximum(raw, 0.1), 10.0)
        free = tl.where(raw == det, 1.0, 0.0)
        inv = 1.0 / det
        je = (det - inv) * (det - inv) * (1.0 / 3.0)
        txy, txz, tyz = fxy - fyx, fxz - fzx, fyz - fzy
        size = (fxx * fxx + fxy * fxy + fxz * fxz + fyx * fyx + fyy * fyy + fyz * fyz
                + fzx * fzx + fzy * fzy + fzz * fzz + 2.0 * (txy * txy + txz * txz + tyz * tyz))  # fmt: skip
        scale = tl.exp(tl.log(det) * (-2.0 / 3.0))
        se = tl.maximum(size * scale - 3.0, 0.0)
        oj = tl.where(ok, tl.maximum(je - CUT, 0.0), 0.0)
        os = tl.where(ok, tl.maximum(se - CUT, 0.0), 0.0)
        here = tl.sum(oj * oj * oj * oj + os * os * os * os)
        if here > 0.0:
            total += here
            sj = free * (2.0 / 3.0) * (det - inv) * (1.0 + inv * inv)  # d je / d cofactor
            sc = -free * (2.0 / 3.0) * size * scale * inv
            both = ok[:, None] & c_ok[None, :]
            at = v[:, None] * (3 * NB) + m_at[None, :]
            bx = tl.load(db_ptr + at, mask=both, other=0.0)
            by = tl.load(db_ptr + at + NB, mask=both, other=0.0)
            bz = tl.load(db_ptr + at + 2 * NB, mask=both, other=0.0)
            cof = (bx * tl.where(is0, cxx[:, None], tl.where(is1, cxy[:, None], cxz[:, None]))
                   + by * tl.where(is0, cyx[:, None], tl.where(is1, cyy[:, None], cyz[:, None]))
                   + bz * tl.where(is0, czx[:, None], tl.where(is1, czy[:, None], czz[:, None])))  # fmt: skip
            own = (bx * tl.where(is0, (2.0 * fxx)[:, None], tl.where(is1, (2.0 * fxy + 4.0 * txy)[:, None], (2.0 * fxz + 4.0 * txz)[:, None]))
                   + by * tl.where(is0, (2.0 * fyx - 4.0 * txy)[:, None], tl.where(is1, (2.0 * fyy)[:, None], (2.0 * fyz + 4.0 * tyz)[:, None]))
                   + bz * tl.where(is0, (2.0 * fzx - 4.0 * txz)[:, None], tl.where(is1, (2.0 * fzy - 4.0 * tyz)[:, None], (2.0 * fzz)[:, None])))  # fmt: skip
            gj = sj[:, None] * cof * hw[None, :]
            gs = (scale[:, None] * own + sc[:, None] * cof) * hw[None, :]
            gacc += tl.sum(
                4.0 * ((oj * oj * oj)[:, None] * gj + (os * os * os)[:, None] * gs), axis=0
            )
            qj, qs = oj[:, None] * gj, os[:, None] * gs
            acc += tl.dot(tl.trans(qj), qj, input_precision="ieee")
            acc += tl.dot(tl.trans(qs), qs, input_precision="ieee")

    prog = pid_b * n_split + pid_s
    tl.store(h_ptr + prog * PAD * PAD + cols[:, None] * PAD + cols[None, :], acc)
    tl.store(g_ptr + prog * PAD + cols, gacc)
    tl.store(s_ptr + prog, total)


def penalty_newton_triton(
    xd: Tensor, yd: Tensor, zd: Tensor, cut: float, pen_fac: float, external_sums: Tensor,
    dbasis: Tensor, half_widths: Tensor, dims: list[int],
) -> tuple[Tensor, Tensor]:  # fmt: skip
    """``(slope (B, n), curvature (B, n, n))`` of the penalty in a patch's parameters: see
    :func:`penalty.penalty_curvature`. ``dbasis`` is (3, nb, V), up to 32 columns in all."""
    b, nz, ny, nx = xd.shape
    v = nz * ny * nx
    nb = dbasis.shape[1]
    ncol = len(dims) * nb
    pad = max(16, triton.next_power_of_2(ncol))
    n = _split(b, v, 64)
    dev = xd.device
    h = torch.empty((b, n, pad, pad), device=dev, dtype=torch.float32)
    g = torch.empty((b, n, pad), device=dev, dtype=torch.float32)
    s = torch.empty((b, n), device=dev, dtype=torch.float32)
    _penalty_newton_kernel[(b, n)](
        xd.contiguous(), yd.contiguous(), zd.contiguous(), dbasis.permute(2, 0, 1).contiguous(),
        half_widths.contiguous(), torch.tensor(dims, device=dev, dtype=torch.int32), h, g, s,
        v, nx, ny, nz, n, CUT=cut, NB=nb, NCOL=ncol, PAD=pad, BLOCK=64, num_stages=1,
    )  # fmt: skip
    total = (external_sums + s.sum(1)).clamp_min(1e-30)
    coef = (0.25 * pen_fac * total.pow(-0.75)).float()
    ds = g.sum(1)[:, :ncol]
    curv = 12.0 * h.sum(1)[:, :ncol, :ncol]
    curv -= torch.bmm(ds[:, :, None], ds[:, None, :]) * (0.75 / total).float()[:, None, None]
    return ds * coef[:, None], curv * coef[:, None, None]
