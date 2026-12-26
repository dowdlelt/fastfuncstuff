"""Kernels kept as one polynomial per tap: o-Moms, and ANTs/ITK's B-splines and sincs.

o-Moms and B-splines filter the volume once, then resample with a short kernel. A kernel
that need not pass through the samples can be far more accurate than one that
must (Thevenaz, Blu & Unser 2000). The price is one pass over the volume that turns samples
into coefficients; the reward is 4 or 6 taps an axis where wsinc5 reads 10. Chosen among
seven kernels on 60 real runs: ``scripts/interp_kernels/README.md``.

The B-splines and windowed sincs give what ``antsApplyTransforms -n`` gives, edges
included: ITK mirrors the B-spline's image there and reads zeros past the sinc's. ITK does
not rescale a sinc's weights to sum to 1, so midway between voxels an image comes out up to
1.7% dimmer (lanczos; 1.3% cosine, 0.8% welch, 0.1% blackman) or 0.7% brighter (hamming).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import cache

import numpy as np
import torch
from torch import Tensor

#: kernel -> (taps, {derivative order: factor on that derivative of the B-spline})
_FILTERED = {
    "omoms3": (4, {0: 1.0, 2: 1 / 42}),
    "omoms5": (6, {0: 1.0, 2: 1 / 33, 4: 1 / 7920}),
    "bspline3": (4, {0: 1.0}),
    "bspline5": (6, {0: 1.0}),
}
PREFILTERED = tuple(_FILTERED)

#: The windows ITK puts on a sinc three voxels a side.
_WINDOWS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "lanczos": lambda x: np.sinc(x / 3),
    "hamming": lambda x: 0.54 + 0.46 * np.cos(np.pi * x / 3),
    "welch": lambda x: 1 - x**2 / 9,
    "cosine": lambda x: np.cos(np.pi * x / 6),
    "blackman": lambda x: 0.42 + 0.5 * np.cos(np.pi * x / 3) + 0.08 * np.cos(2 * np.pi * x / 3),
}
#: Within 4e-8 of the windowed sinc.
_WINDOW_DEGREE = 9

#: Every kernel here -> how many voxels it reads an axis.
TAPS = {**{k: v[0] for k, v in _FILTERED.items()}, **dict.fromkeys(_WINDOWS, 6)}

#: What a tap past the edge reads, where that is not the edge voxel.
_EDGE = {"bspline3": "mirror", "bspline5": "mirror", **dict.fromkeys(_WINDOWS, "zero")}


def edge_margin(name: str) -> int:
    """How far to pad a volume with :func:`edge_table` before resampling; 0 for a kernel
    that repeats the edge voxel, as the resamplers do by themselves."""
    return TAPS[name] // 2 if name in _EDGE else 0


@cache
def edge_table(name: str, n: int, margin: int) -> np.ndarray:
    """``(n + 2 margin,)``: the voxel read at ``-margin .. n - 1 + margin``, -1 for none."""
    i, rule = np.arange(-margin, n + margin), _EDGE.get(name)
    if rule == "zero":
        return np.where((i < 0) | (i >= n), -1, i)
    if rule == "mirror" and n > 1:
        i = np.abs(i) % (2 * n - 2)
        return np.where(i < n, i, 2 * n - 2 - i)
    return np.clip(i, 0, n - 1)


def pad_edges(volume: Tensor, name: str) -> Tensor:
    """``(..., nz, ny, nx)`` grown by :func:`edge_margin` on every side."""
    m = edge_margin(name)
    if not m:
        return volume
    if _EDGE[name] == "zero":
        nz, ny, nx = volume.shape[-3:]
        out = volume.new_zeros((*volume.shape[:-3], nz + 2 * m, ny + 2 * m, nx + 2 * m))
        out[..., m : m + nz, m : m + ny, m : m + nx] = volume
        return out
    for ax in (-3, -2, -1):
        at = torch.from_numpy(edge_table(name, volume.shape[ax], m)).to(volume.device)
        volume = volume.index_select(ax, at)
    return volume


def _bspline(x: np.ndarray, n: int, d: int = 0) -> np.ndarray:
    """``d``-th derivative of the centred B-spline of degree ``n``."""
    r = np.zeros_like(x)
    for k in range(n + 2):
        t = x - k + (n + 1) / 2
        r += (-1) ** k * math.comb(n + 1, k) * np.where(t > 0, np.abs(t) ** (n - d), 0.0)
    return r / math.factorial(n - d)


@cache
def tap_polynomials(name: str) -> np.ndarray:
    """``(degree + 1, taps)`` weights as polynomials in ``2 f - 1``, lowest power first, for
    taps at ``-(taps/2 - 1) .. taps/2`` from the voxel below."""
    nt = TAPS[name]
    # Interior nodes: o-Moms jump in slope at the knots, i.e. at f = 0 and 1.
    t = np.cos(np.pi * (np.arange(4 * nt) + 0.5) / (4 * nt))
    d = (t[:, None] + 1) / 2 - np.arange(1 - nt // 2, nt // 2 + 1)
    if name in _WINDOWS:
        degree, y = _WINDOW_DEGREE, _WINDOWS[name](d) * np.sinc(d)
    else:
        degree = nt - 1
        y = sum(c * _bspline(d, degree, k) for k, c in _FILTERED[name][1].items())
    cheb = np.polynomial.chebyshev.chebfit(t, y, degree)
    return np.stack([np.polynomial.chebyshev.cheb2poly(c) for c in cheb.T], axis=1)


def tap_weights(name: str, frac: Tensor) -> Tensor:
    """``(N, taps)`` weights at sub-voxel fractions ``frac`` in [0, 1)."""
    coef = torch.as_tensor(tap_polynomials(name), device=frac.device).to(frac.dtype)
    t = 2.0 * frac[:, None] - 1.0
    w = coef[-1].expand(frac.shape[0], -1)
    for c in reversed(coef[:-1].unbind(0)):
        w = w * t + c
    return w


@cache
def _sampling_matrix(name: str, n: int) -> np.ndarray:
    """``(n, n)``: what resampling at the whole voxels does to coefficients along one axis,
    edge rule and all (:func:`edge_table`). Undoing exactly this is what makes the result
    pass through every sample, up to the border."""
    w = np.polynomial.polynomial.polyval(-1.0, tap_polynomials(name))
    half = len(w) // 2
    m = np.zeros((n, n))
    rows, read = np.arange(n), edge_table(name, n, half)
    for j in range(2 * half):
        np.add.at(m, (rows, read[rows + 1 + j]), w[j])
    return m


@cache
def prefilter_matrix(name: str, n: int) -> np.ndarray:
    """``(n, n)`` float64 matrix from samples to coefficients along one axis."""
    return np.linalg.inv(_sampling_matrix(name, n))


@cache
def prefilter_bands(name: str, n: int) -> np.ndarray:
    """``(n, 5)`` float32: the same solve as two sweeps, ``y[i] = x[i] - b0 y[i-1] -
    b1 y[i-2]`` up and ``c[i] = b4 y[i] - b2 c[i+1] - b3 c[i+2]`` down. The matrix has at
    most two bands a side and a dominant diagonal, so its LU needs no pivoting."""
    u = _sampling_matrix(name, n).copy()
    b = np.zeros((n, 5))
    for i in range(n):
        for k in (2, 1):
            if i >= k:
                b[i, k - 1] = f = u[i, i - k] / u[i - k, i - k]
                u[i] -= f * u[i - k]
        b[i, 4] = 1 / u[i, i]
        for k in (1, 2):
            if i + k < n:
                b[i, 1 + k] = u[i, i + k] / u[i, i]
    return b.astype(np.float32)


def prefilter(volume: Tensor, name: str) -> Tensor:
    """Samples to coefficients, ``(..., nz, ny, nx)``: one matrix product per axis, for
    devices and dtypes ``numba_kernels.prefilter_cpu`` does not serve, and for autograd."""
    mz, my, mx = (
        torch.as_tensor(prefilter_matrix(name, n)).to(volume.dtype).to(volume.device)
        for n in volume.shape[-3:]
    )
    out = my @ (volume @ mx.T)
    return (mz @ out.flatten(-2)).reshape(volume.shape)
