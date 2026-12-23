"""Prefiltered (generalised) interpolation: filter the volume once, then resample with a
short kernel. Prototype, not wired to any CLI.

A short kernel that need not pass through the samples can be far more accurate than one
that must (Thevenaz, Blu & Unser 2000). The price is one pass over the volume to turn
samples into coefficients. Every kernel here, wsinc5 included, is held as one polynomial
in the sub-voxel fraction per tap, so a single compiled loop runs them all and a speed
comparison is between kernels rather than between implementations.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import torch
from numba import njit, prange
from torch import Tensor

from .numba_kernels import (
    _PATCH_PAD,
    _patch_sum_4,
    _patch_sum_6,
    _patch_sum_8,
    _patch_sum_10,
    _with_threads,
)

KERNELS = ("cubic", "heptic", "wsinc5", "lanczos5", "bspline5", "omoms3", "omoms5", "kb6")
KB6_BETA = 11.0
_M3 = (0.4243801, 0.4973406, 0.0782793)


def _bspline(x: np.ndarray, n: int, d: int = 0) -> np.ndarray:
    """``d``-th derivative of the centred B-spline of degree ``n``."""
    r = np.zeros_like(x)
    for k in range(n + 2):
        t = x - k + (n + 1) / 2
        r += (-1) ** k * math.comb(n + 1, k) * np.where(t > 0, np.abs(t) ** (n - d), 0.0)
    return r / math.factorial(n - d)


def _phi(name: str):
    """``(kernel, taps, needs a prefilter)``. The polynomial Lagrange kernels are built in
    :func:`_taps_at`, since each is defined per tap and not as one function of distance."""
    if name == "wsinc5":
        # AFNI divides by 5.001, not 5: keep it, this is the arm that must match AFNI.
        def win(t):
            return _M3[0] + _M3[1] * np.cos(np.pi * t) + _M3[2] * np.cos(2 * np.pi * t)

        return (lambda x: np.sinc(x) * win(x / 5.001)), 10, False
    if name == "lanczos5":
        return (lambda x: np.sinc(x) * np.sinc(x / 5)), 10, False
    if name == "bspline5":
        return (lambda x: _bspline(x, 5)), 6, True
    if name == "omoms3":
        return (lambda x: _bspline(x, 3) + _bspline(x, 3, 2) / 42), 4, True
    if name == "omoms5":
        return (
            (lambda x: _bspline(x, 5) + _bspline(x, 5, 2) / 33 + _bspline(x, 5, 4) / 7920),
            6,
            True,
        )
    if name == "kb6":

        def kaiser(x):
            return np.i0(KB6_BETA * np.sqrt(np.clip(1 - (x / 3) ** 2, 0, None))) / np.i0(KB6_BETA)

        return kaiser, 6, True
    raise ValueError(f"unknown kernel {name!r}; have {KERNELS}")


def _taps_at(name: str, f: np.ndarray) -> np.ndarray:
    """Exact float64 weights ``(len(f), taps)`` at offsets ``-(taps/2 - 1) .. taps/2``."""
    if name in ("cubic", "heptic"):
        nt = 4 if name == "cubic" else 8
        o = np.arange(1 - nt // 2, nt // 2 + 1)
        return np.stack(
            [np.prod([(f - q) / (p - q) for q in o if q != p], axis=0) for p in o], axis=1
        )
    phi, nt, prefiltered = _phi(name)
    o = np.arange(1 - nt // 2, nt // 2 + 1)
    w = phi(f[:, None] - o[None, :])
    return w if prefiltered else w / w.sum(1, keepdims=True)


@cache
def tap_polynomials(name: str) -> np.ndarray:
    """``(taps, degree + 1)`` coefficients in ``2 f - 1``, lowest power first. Exact for the
    piecewise polynomials; for the others a Chebyshev fit, checked to 1e-7."""
    deg = {"cubic": 3, "omoms3": 3, "bspline5": 5, "omoms5": 5, "heptic": 7}.get(name, 11)
    # Interior nodes: o-Moms jump in slope (or value) at the knots, i.e. at f = 0 and 1.
    t = np.cos(np.pi * (np.arange(64) + 0.5) / 64)
    y = _taps_at(name, (t + 1) / 2)
    cheb = np.polynomial.chebyshev.chebfit(t, y, deg)
    out = np.stack([np.polynomial.chebyshev.cheb2poly(c) for c in cheb.T])
    t = np.linspace(-0.999, 0.999, 501)
    worst = np.abs(np.polynomial.polynomial.polyval(t, out.T).T - _taps_at(name, (t + 1) / 2)).max()
    assert worst < 1e-7, (name, worst)
    return out


@cache
def _prefilter_matrix(name: str, n: int) -> np.ndarray | None:
    """The ``(n, n)`` matrix from samples to coefficients along one axis, float64.

    The inverse of what the resampler does at whole-number positions, edge rule and all
    (taps past the end read the end coefficient), so the result passes through every
    sample right up to the border."""
    _, nt, prefiltered = _phi(name) if name not in ("cubic", "heptic") else (None, 0, False)
    if not prefiltered:
        return None
    w = np.array(np.polynomial.polynomial.polyval(-1.0, tap_polynomials(name).T))
    b = np.zeros((n, n))
    rows = np.arange(n)
    for j in range(nt):
        np.add.at(b, (rows, np.clip(rows + 1 - nt // 2 + j, 0, n - 1)), w[j])
    return np.linalg.inv(b)


def prefilter(volume: Tensor, name: str) -> Tensor:
    """Samples to coefficients: one matrix product per axis. ``volume`` (..., nz, ny, nx)."""
    nz, ny, nx = volume.shape[-3:]
    mats = [_prefilter_matrix(name, n) for n in (nz, ny, nx)]
    if mats[0] is None:
        return volume
    mz, my, mx = (torch.as_tensor(m, dtype=volume.dtype, device=volume.device) for m in mats)
    out = volume @ mx.T
    out = my @ out
    return (mz @ out.flatten(-2)).reshape(volume.shape)


@njit(parallel=True, cache=True)
def _resample_kernel(vol, nz, ny, nxp, nx, xs, ys, zs, coef, out):  # pragma: no cover - compiled
    npt = xs.shape[0]
    blk = 512
    nt, nc = coef.shape
    lo = 1 - nt // 2
    for bi in prange((npt + blk - 1) // blk):  # ty: ignore[not-iterable]
        p0 = bi * blk
        m = min(npt, p0 + blk) - p0
        t = np.empty(blk)
        W = np.empty((3, nt, blk))
        B = np.empty((3, blk), np.int64)
        for a in range(3):
            pts = xs if a == 0 else ys if a == 1 else zs
            for i in range(m):
                b = math.floor(pts[p0 + i])
                B[a, i] = int(b)
                t[i] = 2.0 * (pts[p0 + i] - b) - 1.0
            for j in range(nt):
                row = W[a, j]
                for i in range(m):
                    row[i] = coef[j, nc - 1]
                for k in range(nc - 2, -1, -1):
                    ck = coef[j, k]
                    for i in range(m):
                        row[i] = row[i] * t[i] + ck
        wx = np.zeros(16, np.float32)
        wy = np.zeros(10, np.float32)
        wz = np.zeros(10, np.float32)
        yo = np.empty(10, np.int64)
        zo = np.empty(10, np.int64)
        for i in range(m):
            x, y, z = xs[p0 + i], ys[p0 + i], zs[p0 + i]
            if not (-0.5 <= x <= nx - 0.5 and -0.5 <= y <= ny - 0.5 and -0.5 <= z <= nz - 0.5):
                out[p0 + i] = 0.0
                continue
            for j in range(nt):
                wx[j] = W[0, j, i]
                wy[j] = W[1, j, i]
                wz[j] = W[2, j, i]
                yo[j] = min(max(B[1, i] + lo + j, 0), ny - 1) * nxp
                zo[j] = min(max(B[2, i] + lo + j, 0), nz - 1) * ny * nxp
            base = B[0, i] + lo + _PATCH_PAD[0]
            if nt == 10:
                out[p0 + i] = _patch_sum_10(vol, base, yo, zo, wy, wz, wx)
            elif nt == 8:
                out[p0 + i] = _patch_sum_8(vol, base, yo, zo, wy, wz, wx)
            elif nt == 6:
                out[p0 + i] = _patch_sum_6(vol, base, yo, zo, wy, wz, wx)
            else:
                out[p0 + i] = _patch_sum_4(vol, base, yo, zo, wy, wz, wx)


def resample(coefficients: Tensor, x: Tensor, y: Tensor, z: Tensor, name: str) -> Tensor:
    """Sample ``coefficients`` (nz, ny, nx), as :func:`prefilter` returns them, at voxel
    coordinates. Zero outside ``[-0.5, n - 0.5]``, as ``interp._separable_resample_3d``."""
    nz, ny, nx = coefficients.shape
    vol = coefficients.detach().to("cpu", torch.float32).numpy()
    vol = np.pad(vol, ((0, 0), (0, 0), _PATCH_PAD), mode="edge").reshape(-1)
    pts = [c.detach().to("cpu", torch.float32).reshape(-1).numpy() for c in (x, y, z)]
    out = np.empty(pts[0].shape[0], np.float32)
    _with_threads(
        _resample_kernel, vol, nz, ny, nx + sum(_PATCH_PAD), nx, *pts, tap_polynomials(name), out
    )
    return torch.from_numpy(out).reshape(x.shape)


def interpolate(volume: Tensor, x: Tensor, y: Tensor, z: Tensor, name: str) -> Tensor:
    """:func:`prefilter`, then :func:`resample`."""
    return resample(prefilter(volume, name), x, y, z, name)
