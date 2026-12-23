"""o-Moms interpolation: filter the volume once, then resample with a short kernel.

A kernel that need not pass through the samples can be far more accurate than one that
must (Thevenaz, Blu & Unser 2000). The price is one pass over the volume that turns samples
into coefficients; the reward is 4 or 6 taps an axis where wsinc5 reads 10. Chosen among
seven kernels on 60 real runs: ``scripts/interp_kernels/README.md``.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import torch
from torch import Tensor

#: kernel -> (taps, {derivative order: factor on that derivative of the B-spline})
_OMOMS = {
    "omoms3": (4, {0: 1.0, 2: 1 / 42}),
    "omoms5": (6, {0: 1.0, 2: 1 / 33, 4: 1 / 7920}),
}
PREFILTERED = tuple(_OMOMS)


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
    nt, terms = _OMOMS[name]
    # Interior nodes: o-Moms jump in slope at the knots, i.e. at f = 0 and 1.
    t = np.cos(np.pi * (np.arange(4 * nt) + 0.5) / (4 * nt))
    d = (t[:, None] + 1) / 2 - np.arange(1 - nt // 2, nt // 2 + 1)
    y = sum(c * _bspline(d, nt - 1, k) for k, c in terms.items())
    cheb = np.polynomial.chebyshev.chebfit(t, y, nt - 1)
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
    edge rule and all (taps past the end read the end coefficient). Undoing exactly this is
    what makes the result pass through every sample, up to the border."""
    w = np.polynomial.polynomial.polyval(-1.0, tap_polynomials(name))
    nt = len(w)
    m = np.zeros((n, n))
    rows = np.arange(n)
    for j in range(nt):
        np.add.at(m, (rows, np.clip(rows + 1 - nt // 2 + j, 0, n - 1)), w[j])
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
