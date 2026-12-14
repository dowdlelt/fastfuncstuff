"""Shear-based rigid resampling — AFNI's THD_rota_vol method on the GPU.

A rigid rotation+shift is applied as an optional 180-degree flip plus four
successive 1D fractional shears (Cox's xzyx decomposition), instead of one
scattered 3D interpolation per voxel. For heptic that is 4x8 = 32 taps/voxel
along contiguous rows versus 8^3 = 512 scattered taps — far less work and far
better memory locality. This is exactly what 3dvolreg does, so it is both
faster and *more* faithful to the reference than a general affine resample.

The closed-form ``shear_xzyx`` factorization and the ``shear_best`` 6-way
axis-permutation search are ported from AFNI's ``thd_shear3d.c``, vectorized so
they factor a whole batch of per-volume matrices at once. The 180-degree flip
branch (large rotations only) is not implemented; the returned ``valid`` mask
is False there and the caller must fall back to a general resample.

See ``../afni/src/fastreg/fr_gpu_rota.cu`` and ``thd_shear3d.c``.
"""

from __future__ import annotations

import math
import os
import time

import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.utils import prefer_cpu_row_convolution

from . import interp as _interp
from .interp import _cubic_kernel, _heptic_kernel, _quintic_kernel

_BIG_NORM = 1.0e38

# floor-convention kernels shared with interp._separable_resample_3d.
_FLOOR_KERNELS = {
    "cubic": (_cubic_kernel, 2),
    "quintic": (_quintic_kernel, 3),
    "heptic": (_heptic_kernel, 4),
}


# Shear modes that move rows by a DFT phase ramp instead of a polynomial kernel.
# EPI is reconstructed by a DFT in-plane, so every image row is a periodic
# trigonometric polynomial and a phase ramp is its exact shift. A polynomial
# kernel instead smooths by an amount that varies with the fractional shift,
# which pulls the GN fit toward half-voxel positions: ~1.5% of a voxel at 1/4
# and 3/4, small motions read ~8% large, on real data as on synthetic truth.
# "fourier" keeps the polynomial along the slice axis (k), which a 2D
# acquisition samples by slice profile, not by DFT (a phase ramp there tripled
# the z error); "fourier3d" shifts k by FFT too, for 3D slab EPI.
FOURIER_AXES = {"fourier": (0, 1), "fourier3d": (0, 1, 2)}
FOURIER_POLY = "heptic"


def split_fourier_mode(mode: str) -> tuple[tuple[int, ...], str]:
    """(shear axes moved by FFT, polynomial mode for the rest) for ``mode``."""
    axes = FOURIER_AXES.get(mode)
    return (axes, FOURIER_POLY) if axes is not None else ((), mode)


def fft_shift_rows(vol: Tensor, dim: int, af: Tensor) -> Tensor:
    """``out[..,p,..] = vol[..,p-af,..]`` by a DFT phase ramp along ``dim``.

    Periodic and unpadded on purpose: a DFT-reconstructed row is periodic, and
    AFNI's zero-padded -Fourier breaks that at a slab's ends (its z bias on a
    thin slab). ``af`` has size 1 along ``dim`` and broadcasts over the rest.
    """
    n = vol.shape[dim]
    spec = torch.fft.rfft(vol, dim=dim)
    k = torch.fft.rfftfreq(n, device=vol.device, dtype=vol.dtype)
    shape = [1] * vol.dim()
    shape[dim] = k.numel()
    spec *= torch.exp((af * k.reshape(shape)) * (-2j * math.pi))
    return torch.fft.irfft(spec, n=n, dim=dim)


def fft_shear_rows_batched(
    vol: Tensor, out: Tensor, lanes: Tensor, fr_axis: int, a: Tensor, b: Tensor, s: Tensor
) -> None:
    """:func:`_apply_one_shear` along ``fr_axis`` by FFT, for volumes ``lanes``.

    Reads ``vol`` (B, nz, ny, nx), writes those lanes of ``out`` in place;
    ``a``, ``b``, ``s`` are (B,). A lane whose shear is below AFNI's 1e-3 voxel
    floor is copied through, as in the single-volume path. The shift is linear
    in the two driving coordinates, so its phase ramp is applied as three small
    broadcast factors: a full-size complex ramp per volume cost the VRAM that
    pushed a 160x160x114 batch into an allocator OOM.
    """
    _, nz, ny, nx = vol.shape
    sizes = {0: nx, 1: ny, 2: nz}
    centers = {k: (v - 1) / 2.0 for k, v in sizes.items()}
    tdim, (p1fr, p1dim), (p2fr, p2dim) = _AXIS_INFO[fr_axis]
    st = a[lanes].abs() * centers[p1fr] + b[lanes].abs() * centers[p2fr] + s[lanes].abs()
    move = st >= 1.0e-3
    still = lanes[~move]
    if still.numel():
        out[still] = vol[still]
    rows = lanes[move]
    if rows.numel() == 0:
        return
    device, dtype = vol.device, vol.dtype
    dim = tdim + 1
    k_shape = [1, 1, 1, 1]
    k_shape[dim] = sizes[fr_axis] // 2 + 1
    k = torch.fft.rfftfreq(sizes[fr_axis], device=device, dtype=dtype).reshape(k_shape)
    shp1 = [1, 1, 1, 1]
    shp1[p1dim + 1] = sizes[p1fr]
    shp2 = [1, 1, 1, 1]
    shp2[p2dim + 1] = sizes[p2fr]
    c1 = (torch.arange(sizes[p1fr], device=device, dtype=dtype) - centers[p1fr]).reshape(shp1)
    c2 = (torch.arange(sizes[p2fr], device=device, dtype=dtype) - centers[p2fr]).reshape(shp2)
    col = (-1, 1, 1, 1)
    w = -2j * math.pi
    spec = torch.fft.rfft(vol[rows], dim=dim)
    spec *= torch.exp((a[rows].to(dtype).reshape(col) * k * c1) * w)
    spec *= torch.exp((b[rows].to(dtype).reshape(col) * k * c2) * w)
    spec *= torch.exp((s[rows].to(dtype).reshape(col) * k) * w)
    out[rows] = torch.fft.irfft(spec, n=sizes[fr_axis], dim=dim)


# ---------------------------------------------------------------------------
# xzyx shear factorization (ported from thd_shear3d.c:shear_xzyx, vectorized)
# ---------------------------------------------------------------------------


def _shear_xzyx(q: Tensor, d: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Factor q (B,3,3) + shift d (B,3) into 4 shears Q = Sx2 Sz Sy Sx1.

    Returns (ax, scl, sft, valid):
      ax  : (B,4) long, shear axis per step — fixed [0,1,2,0] (x,y,z,x).
      scl : (B,4,3) shear matrix rows (diagonal entry is the f stretch).
      sft : (B,4) per-shear shift.
      valid: (B,) bool, False where a denominator vanished.
    The struct layout matches AFNI's MCW_3shear.
    """
    q11, q12, q13 = q[:, 0, 0], q[:, 0, 1], q[:, 0, 2]
    q21, q22, q23 = q[:, 1, 0], q[:, 1, 1], q[:, 1, 2]
    q31, q32, q33 = q[:, 2, 0], q[:, 2, 1], q[:, 2, 2]
    xdel, ydel, zdel = d[:, 0], d[:, 1], d[:, 2]

    valid = torch.ones_like(q11, dtype=torch.bool)

    ay = q21
    dy = ydel
    t1 = q21 * q12
    t3 = q13 * q22
    t4 = t3 * q31
    t5 = q21 * q13
    t6 = t5 * q32
    t7 = q23 * q11
    t8 = t7 * q32
    t9 = q12 * q23
    t10 = t9 * q31
    t11 = q22 * q11
    t12 = t11 * q33
    t13 = t1 * q33 + t4 - t6 + t8 - t10 - t12
    t15 = q32 * q32
    t16 = t15 * q32
    t17 = q21 * q21
    t18 = t17 * q21
    t19 = t16 * t18
    t20 = q22 * q22
    t22 = q31 * q31
    t23 = t22 * q32
    t24 = q21 * t20 * t23
    t25 = t20 * q22
    t26 = t22 * q31
    t27 = t25 * t26
    t28 = t15 * t17
    t29 = q22 * q31
    t30 = t28 * t29
    t32 = t13 * t13
    t34 = (-t19 - 3.0 * t24 + t27 + 3.0 * t30) * t32
    t34 = torch.sign(t34) * t34.abs().pow(1.0 / 3.0)
    valid = valid & (t13 != 0.0)
    t35 = 1 / t13 * t34
    t36 = t35 + q31
    t37 = t36 * q21
    t38 = q12 * q33
    t44 = t36 * q23
    t45 = q11 * q32
    t47 = t36 * q12
    t50 = t36 * q22
    t51 = q11 * q33
    t53 = q32 * t17
    t54 = t53 * q12
    t55 = q32 * q21
    t57 = q32 * q31
    t61 = q32 * q23 * q11 * q31
    t62 = q31 * q21
    t64 = q22 * q12
    t66 = t22 * q23
    t67 = t66 * q12
    t68 = t22 * q13
    t69 = t68 * q22
    t70 = t29 * t51
    t73 = (
        -t37 * t38
        - t36 * q13 * t29
        + t37 * q13 * q32
        - t44 * t45
        + t47 * q23 * q31
        + t50 * t51
        + t54
        - t55 * t11
        - t57 * t5
        + t61
        + t62 * t38
        - t62 * t64
        - t67
        + t69
        - t70
        + q31 * t20 * q11
    )
    t75 = t20 * t22
    t77 = t28 - 2.0 * t29 * t55 + t75
    valid = valid & (t77 != 0.0)
    t77 = 1 / t77
    cx2 = t73 * t77
    t78 = t44 * q31
    t79 = t62 * q22
    t80 = t62 * q33
    t81 = t37 * q33
    t84 = t34 * t34
    valid = valid & (t84 != 0.0)
    t85 = 1 / t84
    cy = (-t78 + t79 - t80 + t81 - t53 + t66) * t32 * t85
    t86 = q21 * t22
    t87 = t64 * t36
    t89 = t17 * q12
    t90 = t89 * t36
    t92 = t51 * t22
    t94 = t68 * q32
    t96 = t36 * t36
    t102 = t51 * q31
    t107 = t11 * t36
    t109 = t38 * t22
    t113 = (
        t86 * t87
        - t57 * t90
        + 2.0 * t50 * t92
        + 2.0 * t37 * t94
        + t96 * t22 * t3
        + t96 * q31 * t8
        - 3.0 * t24
        - t96 * q22 * t102
        + 3.0 * t30
        + t27
        - 2.0 * t36 * t26 * t3
        - t19
        - t62 * q32 * t107
        - 2.0 * t37 * t109
        - t26 * q21 * t64
    )
    t118 = q32 * q22
    t119 = t118 * q11
    t121 = q11 * t36
    t123 = t26 * q13
    t125 = t26 * q23
    t127 = q33 * t26
    t129 = t96 * q12
    t131 = t96 * q21
    t132 = t38 * q31
    t134 = t22 * t22
    t141 = q31 * q13 * q32
    t145 = (
        -q11 * t15 * t17 * q31
        + t23 * t89
        + t86 * t119
        + t121 * t28
        - t123 * t55
        + t125 * t45
        + t1 * t127
        - t129 * t66
        + t131 * t132
        + t134 * q13 * q22
        - t9 * t134
        - 2.0 * t36 * t22 * t8
        - t131 * t141
        - t11 * t127
        + 2.0 * t47 * t125
    )
    valid = valid & (t34 != 0.0)
    t148 = 1 / t34
    valid = valid & (q21 != 0.0)
    t150 = 1 / q21
    t151 = t148 * t77 * t150
    bx2 = (t113 + t145) * t13 * t151
    az = -t35
    f = (-t29 + t55) * t13 * t148
    t157 = ydel * q12
    t160 = zdel * t17
    t163 = ydel * t22
    t164 = t163 * q21
    t167 = ydel * t26
    t185 = xdel * q21
    t190 = ydel * q11
    t193 = (
        -ydel * q22 * t51 * t26
        - t157 * q23 * t134
        - t160 * t129 * q33
        + t164 * t119
        + t163 * t54
        - t167 * q21 * q22 * q12
        + ydel * t134 * t3
        + t157 * q21 * q33 * t26
        - t167 * t6
        - 3.0 * ydel * q21 * t75 * q32
        + t167 * t8
        + 3.0 * ydel * t15 * t17 * q22 * q31
        + t185 * t20 * t26
        - ydel * t16 * t18
        - t190 * t28 * q31
    )
    t194 = zdel * q21
    t195 = t125 * q12
    t203 = xdel * t18
    t206 = xdel * t17
    t207 = q22 * t22
    t210 = t160 * q32
    t220 = zdel * t18
    t221 = q32 * q12
    t224 = t123 * q22
    t230 = t194 * t96
    t233 = (
        t194 * t195
        + t194 * t22 * t12
        + t160 * t94
        - t194 * q32 * t7 * t22
        + t203 * q31 * t15
        - 2.0 * t206 * t207 * q32
        - t210 * t107
        - t194 * t75 * q11
        + t194 * q31 * t20 * q11 * t36
        + t210 * t11 * q31
        - t220 * t221 * q31
        - t194 * t224
        + t160 * t207 * q12
        + ydel * t25 * t26
        - t230 * t8
        - t160 * t109
    )
    t238 = t194 * t36
    t240 = ydel * t96
    t241 = t240 * q21
    t252 = ydel * t36
    t264 = (
        -t203 * t36 * t15
        + t230 * t12
        + 2.0 * t238 * t61
        - t241 * t141
        - t240 * q22 * t102
        + t220 * t221 * t36
        - t160 * q31 * t87
        + 2.0 * t206 * t36 * t29 * q32
        - 2.0 * t252 * t22 * t8
        + t164 * t87
        + t190 * t36 * t17 * t15
        - t240 * t67
        - 2.0 * t252 * t224
        + 2.0 * t252 * q22 * t92
        + t241 * t132
    )
    t267 = t160 * t36
    t269 = ydel * q31
    t275 = t252 * q21
    t292 = (
        -2.0 * t238 * t67
        + t240 * t69
        + 2.0 * t267 * t132
        - t269 * q32 * t90
        - t185 * t36 * t20 * t22
        + 2.0 * t275 * t94
        + t230 * t10
        + 2.0 * t238 * t69
        + 2.0 * t252 * t195
        - t230 * t4
        - 2.0 * t275 * t109
        - 2.0 * t267 * t141
        - 2.0 * t238 * t70
        + t240 * q31 * t8
        - t269 * q21 * t118 * t121
        + t160 * t96 * q13 * q32
    )
    dx = -(t193 + t233 + t264 + t292) * t13 * t151
    bz = t36 * t150
    cx1 = -(t78 + t79 - t80 - t96 * q23 + t81 - t53) * t150 * t32 * t85
    dz = (-t252 + t194) * t150
    bx1 = -(-t50 + t55) * t150 * t13 * t148

    B = q11.shape[0]
    one = torch.ones_like(q11)
    zero = torch.zeros_like(q11)
    ax = torch.tensor([0, 1, 2, 0], device=q.device).expand(B, 4).clone()
    scl = torch.stack(
        [
            torch.stack([one, bx1, cx1], dim=-1),  # x1: [1, bx1, cx1]
            torch.stack([ay, f, cy], dim=-1),  # y : [ay, f, cy]
            torch.stack([az, bz, f], dim=-1),  # z : [az, bz, f]
            torch.stack([f, bx2, cx2], dim=-1),  # x2: [f, bx2, cx2]
        ],
        dim=1,
    )  # (B,4,3)
    sft = torch.stack([zero, dy, dz, dx], dim=-1)  # (B,4)

    valid = valid & torch.isfinite(scl).all(dim=(1, 2)) & torch.isfinite(sft).all(dim=1)
    return ax, scl, sft, valid


def _norm_3shear(ax: Tensor, scl: Tensor, valid: Tensor) -> Tensor:
    """Max shear (stretch) magnitude over the first 3 shears; BIG if invalid."""
    B = ax.shape[0]
    top = torch.zeros(B, device=ax.device, dtype=scl.dtype)
    for ii in range(3):
        jj = ax[:, ii]
        o1 = (jj + 1) % 3
        o2 = (jj + 2) % 3
        v1 = scl[torch.arange(B), ii, o1].abs()
        v2 = scl[torch.arange(B), ii, o2].abs()
        top = torch.maximum(top, torch.maximum(v1, v2))
    return torch.where(valid, top, torch.full_like(top, _BIG_NORM))


def _permute_back(ax: Tensor, scl: Tensor, sft: Tensor, pi: list[int]):
    """permute_3shear: ax->pi[ax]; scl[:, ii, pi[j]] = scl_in[:, ii, j]."""
    aout = torch.tensor(pi, device=ax.device)[ax]  # (B,4)
    scl_out = torch.empty_like(scl)
    for j in range(3):
        scl_out[:, :, pi[j]] = scl[:, :, j]
    return aout, scl_out, sft


_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def _shear_best(q: Tensor, d: Tensor, common: bool = False):
    """6-way axis-permutation search; returns the min-shear-norm plan per lane.

    ``common``: one permutation for every lane -- the valid-everywhere one with
    the smallest worst-lane shear -- so each of the four steps runs along a
    single axis for the whole batch (per-lane choice when none is valid for all).
    Returns (ax (B,4), scl (B,4,3), sft (B,4), valid (B,)).
    """
    B = q.shape[0]
    device = q.device

    # All six permutations in ONE _shear_xzyx call. The factorization is a few
    # hundred elementwise ops on tensors with only B lanes, so per-call torch
    # dispatch -- not arithmetic -- sets the cost, and calling it six times pays
    # that six times over. A ds005165 CPU profile caught it: 95,622 calls (6 per
    # frame, B=1 on the ffs_moco path) for 24.8s of the moco stage's 104.4s, a
    # quarter of the run spent decomposing 4x4 matrices. Measured 1829 -> 314 us
    # for the six (5.8x). Every reduction inside is per lane, so stacking the
    # permutations along the batch changes nothing about the result.
    perms = [list(pi) for pi in _PERMS]
    idxs = [torch.tensor(pi, device=device) for pi in perms]
    # permute_dmat33 / permute_dfvec3: qq[i,j]=q[pi[i],pi[j]], xx[i]=d[pi[i]]
    qq_all = torch.cat([q[:, i][:, :, i] for i in idxs], dim=0)  # (6B, 3, 3)
    xx_all = torch.cat([d[:, i] for i in idxs], dim=0)  # (6B, 3)
    ax_all, scl_all, sft_all, valid_all = _shear_xzyx(qq_all, xx_all)

    plans = []
    norms = []
    for k, pi in enumerate(perms):
        lanes = slice(k * B, (k + 1) * B)
        ax, scl, sft = _permute_back(ax_all[lanes], scl_all[lanes], sft_all[lanes], pi)
        valid = valid_all[lanes]
        plans.append((ax, scl, sft, valid))
        norms.append(_norm_3shear(ax, scl, valid))

    norms = torch.stack(norms, dim=1)  # (B,6)
    if common:
        # Lanes no permutation can factor (identity, exact single-axis) take
        # their own route downstream, so they do not get a vote.
        valid_k = norms < _BIG_NORM  # (B,6)
        voters = valid_k.any(dim=1)
        ok = (valid_k | ~voters[:, None]).all(dim=0)  # (6,)
        if bool(ok.any()) and bool(voters.any()):
            big = torch.full_like(norms[0], _BIG_NORM)
            worst = torch.where(ok, torch.where(voters[:, None], norms, 0.0).max(dim=0).values, big)
            k = int(worst.argmin())
            ax_k, scl_k, sft_k, _ = plans[k]
            # Valid is not well conditioned: near a lane's degenerate axis the
            # factorization returns large cancelling shears, whose zero-filled
            # slice-axis step lost content and sent GN 7 mm astray on a sweep of
            # single-axis rotations. Such lanes go back to the per-lane route.
            own_best = norms.min(dim=1).values
            fine = norms[:, k] <= 2.0 * own_best + 0.01
            return ax_k, scl_k, sft_k, voters & fine
    best = norms.argmin(dim=1)
    any_valid = norms.min(dim=1).values < _BIG_NORM
    ar = torch.arange(B, device=device)
    ax = torch.stack([p[0] for p in plans], dim=1)[ar, best]
    scl = torch.stack([p[1] for p in plans], dim=1)[ar, best]
    sft = torch.stack([p[2] for p in plans], dim=1)[ar, best]
    return ax, scl, sft, any_valid


def _reconstruct_pull(
    ax: Tensor, scl: Tensor, sft: Tensor, shape: tuple[int, int, int]
) -> tuple[Tensor, Tensor]:
    """Compose the pull transform the 4-shear plan *actually* applies.

    Mirrors ``_apply_one_shear`` exactly: each step is a unit-diagonal shear
    along ``ax`` whose offset is ``a*c_p1 + b*c_p2 + s`` over the two driving
    axes' centred coordinates. Returns the net (B,3,3) linear part and (B,3)
    shift in x,y,z index order, so it can be compared against the requested
    pull matrix to detect a degenerate factorization (see ``rigid_matrix_to_shears``).
    """
    B = ax.shape[0]
    device, dtype = scl.device, scl.dtype
    nz, ny, nx = shape
    ctr = torch.tensor([(nx - 1) / 2.0, (ny - 1) / 2.0, (nz - 1) / 2.0], device=device, dtype=dtype)
    # per-step shear coeffs (fr_gpu_unpack): a on driving axis p1, b on p2.
    a_co = torch.where(ax == 0, scl[..., 1], scl[..., 0])  # (B,4)
    b_co = torch.where(ax == 0, scl[..., 2], torch.where(ax == 1, scl[..., 2], scl[..., 1]))
    # driving axes per ax: 0->(y,z), 1->(x,z), 2->(x,y)
    p1 = torch.where(ax == 0, 1, 0)  # (B,4)
    p2 = torch.where(ax == 2, 1, 2)

    ar = torch.arange(B, device=device)
    Lt = torch.eye(3, device=device, dtype=dtype)[None].repeat(B, 1, 1)
    bt = torch.zeros(B, 3, device=device, dtype=dtype)
    for step in range(4):
        a_s, p1_s, p2_s = ax[:, step], p1[:, step], p2[:, step]
        ac, bc, s_s = a_co[:, step], b_co[:, step], sft[:, step]
        Li = torch.eye(3, device=device, dtype=dtype)[None].repeat(B, 1, 1)
        Li[ar, a_s, p1_s] -= ac
        Li[ar, a_s, p2_s] -= bc
        bi = torch.zeros(B, 3, device=device, dtype=dtype)
        bi[ar, a_s] = ac * ctr[p1_s] + bc * ctr[p2_s] - s_s
        bt = (Lt @ bi.unsqueeze(-1)).squeeze(-1) + bt
        Lt = Lt @ Li
    return Lt, bt


def rigid_matrix_to_shears(matrix: Tensor, shape: tuple[int, int, int], common: bool = False):
    """Decompose a voxel-index pull matrix into a 4-shear plan (shear_best).

    ``matrix`` (4,4) or (B,4,4) maps output index (i,j,k) to source sample
    location: ``out(p) = source(A p + t)``. Returns (ax, scl, sft, valid),
    each batched over B, with axes x=nx, y=ny, z=nz.
    """
    if matrix.dim() == 2:
        matrix = matrix[None]
    B = matrix.shape[0]
    out_dtype = matrix.dtype
    out_device = matrix.device
    # The closed-form xzyx factorization (cube roots + chained divisions) loses
    # ~7 digits, so in float32 a near-single-axis rotation (pitch with tiny
    # roll/yaw, as real GN fits of pitch-dominated motion produce) decomposes
    # into a catastrophically wrong plan — a spurious rotation 10-100% off the
    # request. AFNI's thd_shear3d.c is robust only because it is entirely double;
    # the math is identical. So we decompose in float64 (cheap: per-volume 3x3)
    # and cast the plan back for the float32 shear apply. The reconstruction
    # guard below still catches the genuinely degenerate exact-single-axis case.
    # Always factor on CPU in float64: ``matrix`` is tiny ((B, 4, 4), a few KB)
    # and the closed-form decomposition launches ~100 small ops + syncs on CUDA
    # (~65 ms cold vs ~1.5 ms on CPU for 200 volumes), while MPS lacks float64.
    dtype = torch.float64
    device = torch.device("cpu")
    matrix = matrix.detach().to(device=device, dtype=dtype)
    A = matrix[:, :3, :3]
    t = matrix[:, :3, 3]
    nz, ny, nx = shape
    c = torch.tensor([(nx - 1) / 2.0, (ny - 1) / 2.0, (nz - 1) / 2.0], device=device, dtype=dtype)

    # Re-express the pull about the centre, then map to the centred forward
    # map the shear apply realises: q = A^-1, d = -A^-1 (A c + t - c). A true
    # inverse, not A^T: a rotation in mm seen through anisotropic voxels is
    # D^-1 R D, whose inverse is D^-1 R^T D. The transpose left those plans off
    # by ~4e-3 in the linear part and 0.2 voxel in the shift, inside the guard.
    d_c = (A @ c) + t - c
    q = plinalg.inv(A)
    d = -(q @ d_c.unsqueeze(-1)).squeeze(-1)

    # near-identity special case (shear_best): trivial shears, shifts only.
    trace = q[:, 0, 0] + q[:, 1, 1] + q[:, 2, 2]
    esum = (
        q[:, 0, 1].abs()
        + q[:, 0, 2].abs()
        + q[:, 1, 0].abs()
        + q[:, 1, 2].abs()
        + q[:, 2, 0].abs()
        + q[:, 2, 1].abs()
    )
    near_id = (trace >= 2.99999) & (esum / trace.clamp(min=1e-12) < 1.0e-6)

    ax, scl, sft, any_valid = _shear_best(q, d, common=common)
    shared = common and bool((ax == ax[:1]).all())

    # overwrite near-identity lanes with a trivial plan (shifts d only)
    if bool(near_id.any()):
        if shared:
            # Same axis order as the batch: zero shears, each axis's shift on its
            # last step (the order is a,b,c,a, so the first step carries none).
            order = ax[0].tolist()
            triv_ax = ax[:1].expand(B, 4)
            triv_scl = torch.zeros(B, 4, 3, device=device, dtype=dtype)
            cols = []
            for st, a_st in enumerate(order):
                triv_scl[:, st, a_st] = 1.0
                last = a_st not in order[st + 1 :]
                cols.append(d[:, a_st] if last else torch.zeros_like(d[:, 0]))
            triv_sft = torch.stack(cols, dim=-1)
        else:
            triv_ax = torch.tensor([0, 1, 2, 0], device=device).expand(B, 4)
            triv_scl = torch.zeros(B, 4, 3, device=device, dtype=dtype)
            triv_scl[:, 0, 0] = 1.0
            triv_scl[:, 1, 1] = 1.0
            triv_scl[:, 2, 2] = 1.0
            triv_scl[:, 3, 0] = 1.0
            triv_sft = torch.stack([torch.zeros_like(d[:, 0]), d[:, 1], d[:, 2], d[:, 0]], dim=-1)
        m = near_id
        ax = torch.where(m[:, None], triv_ax, ax)
        scl = torch.where(m[:, None, None], triv_scl, scl)
        sft = torch.where(m[:, None], triv_sft, sft)
        any_valid = any_valid | near_id

    # Safety net: the plan must reproduce the requested pull. In float64 this
    # rejects only the genuinely degenerate exact-single-axis rotation (where the
    # factorization is NaN regardless of precision); those lanes fall back to a
    # general resample. Honest plans reproduce the pull to ~1e-11; the loosest
    # legitimate one is the near-identity shortcut (~3e-6 linear, ~5e-5 voxel
    # shift). The shift is checked too: a 1e-2 linear-only guard let plans
    # through that were 0.2 voxel off (transpose taken for the inverse).
    Lt, bt = _reconstruct_pull(ax, scl, sft, shape)
    recon_err = (Lt - A).abs().amax(dim=(1, 2))
    shift_err = (bt - t).abs().amax(dim=1)
    any_valid = any_valid & (recon_err <= 1.0e-5) & (shift_err <= 1.0e-3)

    # Plan returns to the caller's device (CPU→original when MPS).
    return (
        ax.to(device=out_device, dtype=torch.int64),
        scl.to(device=out_device, dtype=out_dtype),
        sft.to(device=out_device, dtype=out_dtype),
        any_valid.to(out_device),
    )


# ---------------------------------------------------------------------------
# 1D fractional shear application (matches fr_gpu_rota.cu:fr_shear_kernel)
# ---------------------------------------------------------------------------


def _shear_taps(aa: Tensor, mode: str) -> tuple[tuple[int, ...], list[Tensor]]:
    """Tap offsets and per-tap weights (each shaped like ``aa``) for one 1D shear."""
    if mode == "linear":
        return (0, 1), [1.0 - aa, aa]
    if mode == "nn":
        return (0,), [torch.ones_like(aa)]
    if mode == "wsinc5":
        offs = tuple(range(-4, 6))  # AFNI floor wsinc5: 10 taps, raw
        wlist = []
        for k in offs:
            dist = (aa - k).abs()
            pid = torch.pi * dist
            s = torch.where(dist > 0.01, torch.sin(pid) / pid, 1.0 - 1.6449341 * dist * dist)
            mx = 0.19999 * dist
            m3 = (
                0.4243801
                + 0.4973406 * torch.cos(torch.pi * mx)
                + 0.0782793 * torch.cos(torch.pi * mx * 2.0)
            )
            wlist.append(s * m3)
        return offs, wlist
    kfn, H = _FLOOR_KERNELS[mode]
    w = kfn(aa.reshape(-1))  # (K, ntaps)
    return tuple(range(-(H - 1), H + 1)), [w[:, j].reshape(aa.shape) for j in range(w.shape[1])]


def _interp_1d_along(vol: Tensor, dim: int, af: Tensor, mode: str) -> Tensor:
    """Shift each row of ``vol`` along ``dim``: out[..,p,..] = vol[..,p-af,..].

    AFNI pull convention: ia = floor(-af), aa = -af - ia in [0,1), zero-fill
    outside [0,n). ``af`` has size 1 along ``dim`` (constant within a row) and
    broadcasts over the other two axes. Gathers directly along ``dim`` — no
    transpose/copy — so the shear stays cheap.
    """
    n = vol.shape[dim]
    device = vol.device
    nshift = -af  # shape S, with S[dim] == 1
    ia = torch.floor(nshift)
    aa = nshift - ia  # in [0,1), shape S
    ia_l = ia.to(torch.long)
    offs, wlist = _shear_taps(aa, mode)

    p_shape = [1, 1, 1]
    p_shape[dim] = n
    p = torch.arange(n, device=device).reshape(p_shape)

    acc = torch.zeros_like(vol)
    for w, off in zip(wlist, offs, strict=True):
        idx = (p + ia_l + off).expand(vol.shape)  # full-shape gather index
        inb = (idx >= 0) & (idx < n)
        g = torch.gather(vol, dim, idx.clamp(0, n - 1))
        acc = acc + w * torch.where(inb, g, torch.zeros((), device=device, dtype=vol.dtype))

    return acc


def _interp_1d_rowconv(vol: Tensor, dim: int, af: Tensor, mode: str) -> Tensor:
    """:func:`_interp_1d_along` as one depthwise FIR per row, then one gather.

    The shift is constant along a row, so a row's taps are a fixed filter: run
    every row through its own filter (``conv1d`` with one group per row) over a
    zero-padded copy, then pick each output's window start. That replaces the
    per-tap index/mask/gather/where passes with one conv and one gather -- ~10x
    on a single CPU thread (heptic 154 -> 16 ms per pass on 85x130x130), equal
    to float rounding.

    Only ONE full-size integer op may build the gather index: the per-row
    constants fold into a (K, 1) offset first, and the pad is sized from the
    largest actual shift so no clamp is needed. Written the obvious way,
    ``(p + shift - lo + pad).clamp(...)`` was four full-volume int64 passes and
    half the pass's time. A shift is capped at row length + kernel width, past
    which the window lies wholly in the zero pad either way: AFNI's zero-fill.
    """
    n = vol.shape[dim]
    nshift = -af
    ia = torch.floor(nshift)
    aa = nshift - ia
    offs, wlist = _shear_taps(aa, mode)
    ntaps, lo = len(offs), -offs[0]

    rows = vol.movedim(dim, -1)
    lead = rows.shape[:-1]
    K = rows[..., 0].numel()
    af_shape = tuple(1 if d == dim else vol.shape[d] for d in range(vol.ndim))
    cap = n + ntaps
    shift = ia.to(torch.long).expand(af_shape).movedim(dim, -1).reshape(K, 1).clamp(-cap, cap)
    pad = int(shift.abs().max()) + ntaps
    padded = torch.nn.functional.pad(rows.reshape(1, K, n), (pad, pad))
    w = torch.stack([wt.expand(af_shape).movedim(dim, -1).reshape(K) for wt in wlist], dim=-1)
    filt = torch.nn.functional.conv1d(padded, w.reshape(K, 1, ntaps).to(vol.dtype), groups=K)[0]
    start = torch.arange(n, device=vol.device) + (shift + (pad - lo))
    return torch.gather(filt, -1, start).reshape(*lead, n).movedim(-1, dim)


def _interp_1d_cpu(vol: Tensor, dim: int, af: Tensor, mode: str) -> Tensor:
    """Fused threaded Numba 1-D shear on CPU (falls back if compiling, grad, or exotic dtype)."""
    if (
        vol.dtype in (torch.float32, torch.float64)
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and (vol.requires_grad or af.requires_grad))
    ):
        from .numba_kernels import shear_1d_cpu

        nshift = -af
        ia = torch.floor(nshift)
        aa = nshift - ia
        offs, wlist = _shear_taps(aa, mode)
        lo = -offs[0]
        af_shape = tuple(1 if d == dim else vol.shape[d] for d in range(vol.ndim))
        sh = ia.to(torch.int64).expand(af_shape).squeeze(dim).contiguous() - lo
        w = (
            torch.stack([wt.expand(af_shape).squeeze(dim) for wt in wlist], dim=-1)
            .to(vol.dtype)
            .contiguous()
        )
        return shear_1d_cpu(vol, dim, sh, w)
    return (
        _interp_1d_rowconv(vol, dim, af, mode)
        if prefer_cpu_row_convolution()
        else _interp_1d_along(vol, dim, af, mode)
    )


# The eager pass above runs ~6 unfused full-volume ops per tap (materialized
# int64 index, gather, bounds mask, where, FMA) x ntaps x 4 shears -- ~1.6 GB of
# traffic for a 2.8 MB volume. Inductor fuses the whole tap loop and never
# materializes the index tensors: heptic 63.3 -> 5.7 ms, wsinc5 86.1 -> 6.1 ms
# on an M4 Max, bit-identical output (max|diff| exactly 0, measured).
#
# Unlike interp._gather_contract this is shape-stable, which is the whole reason
# static shapes are safe here: a shear always spans the full volume, so the only
# specializations are the three tensor dims and the kernel mode (~3 graphs). The
# gather's batch dim is a *content-dependent* count (in_bounds & ~tiny) that
# drifts with the transform, mints a graph per volume, and blows dynamo's
# recompile limit -- see the note on _resample_chunk_size.
#
# So the two want OPPOSITE settings, and the shear's matters more: dynamic=True
# measures 27.1 ms/resample against 4.79 ms static (the unrolled tap loop is
# exactly what dynamic shapes stop inductor fusing), where for the gather
# dynamic=True was the 7x win. Do not "unify" these.
#
# Known limit: the ~3 graphs are per volume shape, so a process spanning more
# than two grids (a -batch manifest mixing resolutions) exceeds dynamo's cap of
# 8 and falls back to eager for the rest of the run. That is a graceful
# degradation -- eager shear is still ~2.7x the gather it replaced -- unlike the
# gather's failure mode, which was 6x SLOWER than eager. Untested above two grids.
#
# Gating mirrors interp._get_gather_contract: accumulate eager seconds, compile
# once they cover what a warmup actually costs here (~2.7s against a warm
# inductor cache, ~25s cold). Separate counter from the gather's -- one having
# earned a compile says nothing about whether the other has.
#
# The prior is above the gather's 2.0s because this compile is bigger (the tap
# loop unrolls per kernel mode): ~3s warm, ~20s cold. 5s means any workload worth
# compiling for still trips it -- 5s of eager shear is ~75 volumes of estimation
# -- while a trivial one-off run never pays a cold warmup it can't earn back.
_SHEAR_COMPILE_BOOTSTRAP_S = 5.0
_shear_eager_seconds: dict[str, float] = {"cuda": 0.0}
_compiled_shear_interp: dict[str, object] = {}
_shear_compile_pending: set[str] = set()


def _sync(device: torch.device) -> None:
    """Make elapsed wall time meaningful on an async device.

    Only ever called while the budget is still accumulating (a handful of calls
    before the compile decision lands), so serializing here costs nothing once
    the steady state is reached.
    """
    if device.type == "cuda":
        torch.cuda.synchronize()


def _shear_compile_allowed(device: torch.device) -> bool:
    return (
        device.type in _shear_eager_seconds
        and not _interp._no_compile_depth
        and not _interp._already_compiling()
        and os.environ.get("FFS_NWARP_NO_COMPILE") != "1"
    )


def _get_shear_interp(device: torch.device):
    """Return the compiled 1D shear pass once eager time has paid for a warmup.

    Returns the EAGER function whenever a caller already has us inside a
    ``torch.compile`` trace: dynamo inlines it into the caller's graph, and we
    must not touch module globals while traced (that mutation becomes a guard
    and recompiles every call -- interp._get_gather_contract has the full story).
    """
    if device.type == "cpu":
        return _interp_1d_cpu
    if device.type == "mps":
        # Depthwise conv1d runs natively on Metal (~1-2 ms/shear) with zero
        # torch.compile warmup; compiling _interp_1d_along with dynamic=False paid
        # ~18 s per new volume shape on Apple Silicon (M4 Max, torch 2.14).
        return _interp_1d_rowconv
    if not _shear_compile_allowed(device):
        return _interp_1d_along
    dt = device.type
    existing = _compiled_shear_interp.get(dt)
    if existing is not None:
        return existing
    if _shear_eager_seconds[dt] < _interp._measured_compile_cost(
        dt, "shear", _SHEAR_COMPILE_BOOTSTRAP_S
    ):
        return _interp_1d_along
    try:
        compiled = _interp.compile_with_eager_fallback(_interp_1d_along, dynamic=False)
    except Exception:
        compiled = _interp_1d_along  # compile unavailable on this build
    _compiled_shear_interp[dt] = compiled
    if compiled is not _interp_1d_along:
        _shear_compile_pending.add(dt)  # the first call through it pays the warmup
    return compiled


# fr-axis (0=x,1=y,2=z) -> tensor dim (vol is (nz,ny,nx)), plus the two driving
# axes (p1,p2) with their fr-axis id and tensor dim.
_AXIS_INFO = {
    0: (2, (1, 1), (2, 0)),  # x: tdim2; p1=y(fr1,dim1), p2=z(fr2,dim0)
    1: (1, (0, 2), (2, 0)),  # y: tdim1; p1=x(fr0,dim2), p2=z(fr2,dim0)
    2: (0, (0, 2), (1, 1)),  # z: tdim0; p1=x(fr0,dim2), p2=y(fr1,dim1)
}


def _apply_one_shear(
    vol: Tensor, fr_axis: int, a: float, b: float, s: float, mode: str, interp_fn=None
) -> Tensor:
    nz, ny, nx = vol.shape
    sizes = {0: nx, 1: ny, 2: nz}
    centers = {0: (nx - 1) / 2.0, 1: (ny - 1) / 2.0, 2: (nz - 1) / 2.0}
    tdim, (p1fr, p1dim), (p2fr, p2dim) = _AXIS_INFO[fr_axis]

    st = abs(a) * centers[p1fr] + abs(b) * centers[p2fr] + abs(s)
    if st < 1.0e-3:
        return vol  # identity shear

    device, dtype = vol.device, vol.dtype
    coord1 = torch.arange(sizes[p1fr], device=device, dtype=dtype) - centers[p1fr]
    coord2 = torch.arange(sizes[p2fr], device=device, dtype=dtype) - centers[p2fr]
    shp1 = [1, 1, 1]
    shp1[p1dim] = sizes[p1fr]
    shp2 = [1, 1, 1]
    shp2[p2dim] = sizes[p2fr]
    fft_axes, poly = split_fourier_mode(mode)
    if fr_axis in fft_axes:
        # The ramp exp(-2 pi i k (a c1 + b c2 + s)) as three small broadcast
        # factors: a full-size complex exp was the costliest op of a CPU moco run.
        n = sizes[fr_axis]
        spec = torch.fft.rfft(vol, dim=tdim)
        k_shape = [1, 1, 1]
        k_shape[tdim] = n // 2 + 1
        k = torch.fft.rfftfreq(n, device=device, dtype=dtype).reshape(k_shape)
        w = -2j * math.pi
        for coef, crd in ((a, coord1.reshape(shp1)), (b, coord2.reshape(shp2))):
            if coef != 0.0:
                spec *= torch.exp((coef * k * crd) * w)
        if s != 0.0:
            spec *= torch.exp((s * k) * w)
        return torch.fft.irfft(spec, n=n, dim=tdim)
    af = a * coord1.reshape(shp1) + b * coord2.reshape(shp2) + s
    return (interp_fn or _interp_1d_along)(vol, tdim, af, poly)


# unpack MCW_3shear (ax, scl) -> per-shear (a, b) (matches fr_gpu_unpack)
def _unpack(ax: int, scl3) -> tuple[float, float]:
    if ax == 0:  # x: a=scl[1], b=scl[2]
        return scl3[1], scl3[2]
    elif ax == 1:  # y: a=scl[0], b=scl[2]
        return scl3[0], scl3[2]
    else:  # z: a=scl[0], b=scl[1]
        return scl3[0], scl3[1]


def _single_axis_plan(matrix: Tensor, shape: tuple[int, int, int]):
    """Paeth plan for a pull that rotates about ONE voxel axis, else ``None``.

    The 4-shear factorization is NaN for an exact single-axis rotation, and
    AFNI's remedy (conjugate by a 1e-6 rad rotation, thd_shear3d.c:rot_to_shear)
    yields a valid but cancelling +/-0.65 vox/slice shear pair whose zero-filled
    output measured 57% wrong. A plane rotation needs only three well-conditioned
    shears, R = Su(-tan t/2) Sv(sin t) Su(-tan t/2), so take that route instead.
    It matters because moco's rotation derivative images are exactly this case;
    on the gather they cost ~50 s on one CPU thread.

    Returns a list of ``(fr_axis, a, b, s)`` steps for ``_apply_one_shear``, in
    its centred coordinates. The in-plane shift rides on the shears' offsets
    (folding it in halved the error vs separate translation passes); only a shift
    along the rotation axis costs a pass of its own.
    """
    M = matrix.detach().to(device="cpu").to(torch.float64).reshape(-1, 4, 4)[0]
    A, t = M[:3, :3], M[:3, 3]
    nz, ny, nx = shape
    c = torch.tensor([(nx - 1) / 2.0, (ny - 1) / 2.0, (nz - 1) / 2.0], dtype=torch.float64)
    for k in range(3):
        u, v = [i for i in range(3) if i != k]
        off = A[k, u].abs() + A[k, v].abs() + A[u, k].abs() + A[v, k].abs()
        if off > 1e-12 or abs(float(A[k, k]) - 1.0) > 1e-12:
            continue
        a_uu, a_uv, a_vu, a_vv = (float(A[u, u]), float(A[u, v]), float(A[v, u]), float(A[v, v]))
        # Any unit-determinant plane matrix is Su(alpha) Sv(beta) Su(gamma) with
        # beta = a_vu, alpha = (a_uu - 1)/a_vu, gamma = (a_vv - 1)/a_vu. For a
        # rotation that is Paeth's -tan(t/2), sin t, -tan(t/2); for a rotation
        # in mm seen through anisotropic voxels (D^-1 R D) it is the same three
        # shears with unequal outer coefficients.
        # 1e-5: a float32 rotation's determinant is only good to ~1e-7.
        if abs(a_uu * a_vv - a_uv * a_vu - 1.0) > 1e-5 or abs(a_vu) < 1e-12:
            return None
        alpha, beta, gamma = (a_uu - 1.0) / a_vu, a_vu, (a_vv - 1.0) / a_vu
        d = A @ c + t - c  # out(p) = src(c + A (p - c) + d), p centred

        def step(axis: int, other: int, coef: float, off: float):
            # pull out(p) = in(p + (coef * p_other + off) e_axis)  <=>  af = -(...)
            p1fr = _AXIS_INFO[axis][1][0]
            a, b = (-coef, 0.0) if other == p1fr else (0.0, -coef)
            return (axis, a, b, -off)

        # src(S1 (S2 (S3 p) + s2 e_v) + s1 e_u) = src(A p + S1 s2 e_v + s1 e_u)
        s2 = float(d[v])
        s1 = float(d[u]) - alpha * s2
        steps = [step(u, v, alpha, s1), step(v, u, beta, s2), step(u, v, gamma, 0.0)]
        if abs(float(d[k])) > 0.0:
            steps.insert(0, (k, 0.0, 0.0, -float(d[k])))
        return steps
    return None


def unpack_shear_ab(ax: Tensor, scl: Tensor) -> tuple[Tensor, Tensor]:
    """Vectorized fr_gpu_unpack: (ax,scl) -> per-step (a,b). ax (B,4), scl (B,4,3)."""
    a = torch.where(ax == 0, scl[..., 1], scl[..., 0])  # x:scl1 else scl0
    b = torch.where(ax == 0, scl[..., 2], torch.where(ax == 1, scl[..., 2], scl[..., 1]))
    return a, b


def batched_shear_available(device: torch.device, mode: str) -> bool:
    """Whether :func:`shear_resample_batched` runs ``mode`` on ``device``."""
    if device.type == "cuda":
        try:
            from .shear_triton import shear_resample_triton  # noqa: F401
        except Exception:
            return False
        return True
    return device.type == "cpu" and not split_fourier_mode(mode)[0]


def shear_resample_batched(
    sources: Tensor, matrices: Tensor, shape: tuple[int, int, int], mode: str
) -> tuple[Tensor, Tensor]:
    """Batched rigid resample by 4 shears: fused Triton on CUDA, Numba on the CPU.

    sources: (B,nz,ny,nx). matrices: (B,4,4) voxel-index pull matrices. Returns
    (out, valid (B,)); volumes with a degenerate decomposition come back
    unmodified for the caller to resample another way. The CPU path runs each
    volume's four shears on one thread (see numba_kernels._shear4_per_volume).
    """
    if sources.device.type == "cuda":
        from .shear_triton import shear_resample_triton

        return shear_resample_triton(sources, matrices, shape, mode)
    from .numba_kernels import shear4_batched_cpu

    ax, a4, b4, sft, valid = _cpu_shear_plans(matrices, shape)
    out = shear4_batched_cpu(sources, ax, a4, b4, sft, valid, mode)
    return out.to(sources.dtype), valid


def _cpu_shear_plans(matrices: Tensor, shape: tuple[int, int, int]):
    """Per-volume (ax, a, b, s) step plans (B, 4) for the CPU kernels, float64.

    The 4-shear factorization is NaN for an exact single-axis rotation -- moco's
    rotation derivative images are exactly that -- so those lanes take the Paeth
    plan of :func:`_single_axis_plan` padded with identity steps (which the kernel
    skips) instead of being handed back invalid.
    """
    ax, scl, sft, valid = rigid_matrix_to_shears(matrices.to(torch.float64), shape)
    a4, b4 = unpack_shear_ab(ax, scl)
    if not bool(valid.all()):
        ax, a4, b4, sft, valid = ax.clone(), a4.clone(), b4.clone(), sft.clone(), valid.clone()
        for i in (~valid).nonzero(as_tuple=True)[0].tolist():
            plan = _single_axis_plan(matrices[i], shape)
            if plan is None or len(plan) > 4:
                continue
            plan = plan + [(0, 0.0, 0.0, 0.0)] * (4 - len(plan))
            for st, (axis, a, b, sh) in enumerate(plan):
                ax[i, st], a4[i, st], b4[i, st], sft[i, st] = axis, a, b, sh
            valid[i] = True
    return ax, a4, b4, sft, valid


def shear_gn_rhs_cpu(
    sources: Tensor,
    sel: Tensor,
    matrices: Tensor,
    shape: tuple[int, int, int],
    mode: str,
    base_flat: Tensor,
    weight_flat: Tensor,
    WJ: Tensor,
    save: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Gauss-Newton RHS ``w (base - warp) @ WJ.T`` for ``sources[sel]``, fused.

    The CPU estimator's inner step: each volume is warped by its 4-shear plan and
    reduced against the 6 Jacobian columns on one thread, so the (B, N) warped
    batch and residual need not be materialized. Optional save=(indices, out)
    retains flattened warps for the specified plan indices in that order. Returns (rhs (P,6) float64, valid (P,)).
    """
    from .numba_kernels import shear4_gn_rhs_cpu

    ax, a4, b4, sft, valid = _cpu_shear_plans(matrices, shape)
    rhs = shear4_gn_rhs_cpu(
        sources, sel, ax, a4, b4, sft, valid, mode, base_flat, weight_flat, WJ, save
    )
    return rhs, valid


def shear_resample(
    source: Tensor, matrix: Tensor, shape: tuple[int, int, int], mode: str
) -> Tensor | None:
    """Resample ``source`` by a rigid pull ``matrix`` via 4 shears.

    Drop-in for ``resample_affine_fast`` on rigid transforms. Returns the
    resampled volume, or ``None`` if the decomposition is invalid (caller falls
    back to a general resample).
    """
    ax_t, scl_t, sft_t, valid = rigid_matrix_to_shears(matrix, shape)
    if not bool(valid.all()):
        plan = _single_axis_plan(matrix, shape)
        if plan is None:
            return None
        interp_fn = _get_shear_interp(source.device)
        vol = source
        for axis, a, b, sft in plan:
            vol = _apply_one_shear(vol, axis, a, b, sft, mode, interp_fn)
        return vol
    ax_l = ax_t[0].tolist()
    scl_l = scl_t[0].tolist()
    sft_l = sft_t[0].tolist()

    device = source.device
    interp_fn = _get_shear_interp(device)
    measuring = device.type in _shear_compile_pending
    # Only time while the decision is still open: eager calls feed the budget,
    # and the one call that runs the compile reports what the warmup cost.
    accounted = interp_fn is _interp_1d_along and _shear_compile_allowed(device)
    if measuring or accounted:
        _sync(device)
        t0 = time.perf_counter()

    vol = source
    for step in range(4):
        ax = ax_l[step]
        a, b = _unpack(ax, scl_l[step])
        vol = _apply_one_shear(vol, ax, a, b, sft_l[step], mode, interp_fn)

    if measuring or accounted:
        _sync(device)
        elapsed = time.perf_counter() - t0
        if measuring:
            # This call ran the compile; almost all of its wall time is that.
            _shear_compile_pending.discard(device.type)
            _interp._record_compile_cost(device.type, elapsed, "shear")
        else:
            _shear_eager_seconds[device.type] += elapsed
    return vol
