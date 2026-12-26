"""Prewhitening inside the band ``-afni_mode`` keeps, on the CPU.

3dREMLfit cuts the ARMA(1,1) correlation off where it falls below 1e-4, 40 to 90 lags out.
A banded R has a banded Cholesky factor but a full inverse, and :class:`RunWhitener` applies
that inverse: for the 2,247 volumes of ds004645 a T x T product per (a, b), nearly all of it
with entries too small to matter, some of them denormal (2 s a pair, 60 where those were
many). Solving with the band instead takes T x band operations per voxel and gives the same
numbers; the full matrices, 40 MB a pair, are never formed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from numba import prange
from torch import Tensor

from fastfuncstuff.processing.numba_kernels import njit, numba_threads

from .whiten import RunWhitener, run_bounds

if TYPE_CHECKING:
    from collections.abc import Sequence

_LANES = 16  # voxels solved side by side, so the inner loop vectorises


@njit(cache=True)
def _factor(corr, m):
    """Cholesky of the m x m Toeplitz matrix with first row ``corr`` (zero past its end).

    Row ``t`` of the result is ``1 / L[t, t], L[t, t-1], L[t, t-2], ...``; ``logdiag[t]`` is
    ``log L[t, t]``."""
    w = corr.shape[0] - 1
    band = np.zeros((m, w + 1))
    logdiag = np.empty(m)
    for t in range(m):
        for k in range(min(w, t), 0, -1):  # columns left to right
            j = t - k
            s = corr[k]
            for q in range(1, min(w - k, j) + 1):
                s -= band[t, k + q] * band[j, q]
            band[t, k] = s * band[j, 0]
        d = corr[0]
        for k in range(1, min(w, t) + 1):
            d -= band[t, k] * band[t, k]
        root = np.sqrt(d)
        band[t, 0] = 1.0 / root
        logdiag[t] = np.log(root + 1e-10)  # as arma11_whiteners has it
    return band, logdiag


@njit(cache=True)
def _solve_tile(z, band):
    """Solve ``L z = z`` in place for the columns of ``z`` (m, _LANES)."""
    m = z.shape[0]
    w = band.shape[1] - 1
    for t in range(m):
        here = z[t]
        for k in range(1, min(w, t) + 1):
            c = band[t, k]
            before = z[t - k]
            for i in range(_LANES):
                here[i] -= c * before[i]
        scale = band[t, 0]
        for i in range(_LANES):
            here[i] *= scale


@njit(parallel=True, cache=True)
def _solve_rows(y, band, out):
    n_rows, m = y.shape
    for tile in prange((n_rows + _LANES - 1) // _LANES):  # ty: ignore[not-iterable]
        first = np.int64(tile) * _LANES
        n = min(_LANES, n_rows - first)
        z = np.zeros((m, _LANES), dtype=y.dtype)
        for i in range(n):
            for t in range(m):
                z[t, i] = y[first + i, t]
        _solve_tile(z, band)
        for i in range(n):
            for t in range(m):
                out[first + i, t] = z[t, i]


@njit(parallel=True, cache=True)
def _residual_ss(y, rows, band, starts, stops, q, out):
    # ||z||^2 - ||q' z||^2 with z = L^-1 y, one tile of voxels at a time: writing z out for
    # every voxel and reading it back cost several times the solve.
    n_rows = rows.shape[0]
    n_cols = q.shape[1]
    for tile in prange((n_rows + _LANES - 1) // _LANES):  # ty: ignore[not-iterable]
        first = np.int64(tile) * _LANES
        n = min(_LANES, n_rows - first)
        total = np.zeros(_LANES)
        project = np.zeros((n_cols, _LANES))
        for r in range(starts.shape[0]):
            s = starts[r]
            m = stops[r] - s
            z = np.zeros((m, _LANES), dtype=y.dtype)
            for i in range(n):
                row = rows[first + i]
                for t in range(m):
                    z[t, i] = y[row, s + t]
            _solve_tile(z, band)
            for t in range(m):
                here = z[t]
                for i in range(_LANES):
                    total[i] += np.float64(here[i]) * here[i]
                for c in range(n_cols):
                    weight = q[s + t, c]
                    into = project[c]
                    for i in range(_LANES):
                        into[i] += weight * here[i]
        for c in range(n_cols):
            for i in range(_LANES):
                total[i] -= project[c, i] * project[c, i]
        for i in range(n):
            out[first + i] = total[i]


class BandedWhitener(RunWhitener):
    """L⁻¹ of a banded R that repeats per run, by forward substitution. CPU only."""

    def __init__(self, band: Tensor, bounds: list[tuple[int, int]], n: int):
        self.band = band.contiguous()  # of the longest run; a shorter one uses its first rows
        self.bounds = bounds
        self.groups = []
        self.n = n

    @property
    def device(self) -> torch.device:
        return self.band.device

    @property
    def dtype(self) -> torch.dtype:
        return self.band.dtype

    @property
    def nbytes(self) -> int:
        return int(self.band.nbytes)

    def to(self, device, dtype=None) -> BandedWhitener:
        if torch.device(device).type != "cpu":
            raise ValueError("BandedWhitener has only a CPU kernel; build a RunWhitener instead")
        dt = dtype or self.dtype
        return self if dt == self.dtype else BandedWhitener(self.band.to(dt), self.bounds, self.n)

    def rows(self, Y: Tensor) -> Tensor:
        """``Y @ L⁻ᵀ`` for Y of shape (V, T): each row whitened."""
        band = self.band.to(dtype=Y.dtype).numpy()
        out = torch.empty_like(Y, memory_format=torch.contiguous_format)
        with numba_threads():
            for s, e in self.bounds:
                part = Y[:, s:e].contiguous().numpy()
                solved = out[:, s:e].numpy() if len(self.bounds) == 1 else np.empty_like(part)
                _solve_rows(part, band[: e - s], solved)
                if len(self.bounds) > 1:
                    out[:, s:e] = torch.from_numpy(solved)
        return out

    def residual_ss(self, Y: Tensor, rows: Tensor, Q: Tensor) -> Tensor:
        """``||L⁻¹y||² - ||Q'L⁻¹y||²`` of ``Y[rows]`` (V, T), float64: the REML search's RSS."""
        starts, stops = (np.array(x, dtype=np.int64) for x in zip(*self.bounds, strict=True))
        out = np.empty(rows.numel())
        with numba_threads():
            _residual_ss(
                Y.contiguous().numpy(), rows.contiguous().numpy(),
                self.band.to(dtype=Y.dtype).numpy(), starts, stops,
                Q.to(torch.float64).contiguous().numpy(), out,
            )  # fmt: skip
        return torch.from_numpy(out)

    def cols(self, M: Tensor) -> Tensor:
        """``L⁻¹ @ M`` for M of shape (T, k) (or (T,))."""
        if M.ndim == 1:
            return self.rows(M.unsqueeze(0)).squeeze(0)
        return self.rows(M.T.contiguous()).T.contiguous()


def band_width(a: float, b: float, longest: int) -> int:
    """How many lags of R ``-afni_mode`` keeps below the diagonal, for runs up to ``longest``."""
    from .arma import _REML_MODE, _afni_bmax

    return min(_afni_bmax(a, _lam(a, b), _REML_MODE.corcut), longest - 1)


def _lam(a: float, b: float) -> float:
    from .arma import _compute_arma11_lambda

    a_, b_ = (torch.tensor([x], dtype=torch.float64) for x in (a, b))
    return float(_compute_arma11_lambda(a_, b_)[0])


def arma11_banded_whiteners(
    a_grid: Tensor, b_grid: Tensor, n: int, *, run_starts: Sequence[int] | Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[list[BandedWhitener], Tensor, list[tuple[float, float]]]:  # fmt: skip
    """:func:`whiten.arma11_whiteners` for ``-afni_mode`` without censoring, on the CPU."""
    from .arma import build_arma11_covariance_batch

    bounds = run_bounds(n, run_starts)
    lens = [e - s for s, e in bounds]
    # Two volumes are enough to learn which pairs are valid.
    _, _, pairs = build_arma11_covariance_batch(a_grid, b_grid, 2, torch.device("cpu"), dtype)
    whiteners, logdets = [], []
    for a, b in pairs:
        w = band_width(a, b, max(lens))
        corr = np.concatenate([[1.0], _lam(a, b) * a ** np.arange(w, dtype=np.float64)])
        band, logdiag = _factor(corr, max(lens))
        cum = np.cumsum(logdiag)
        logdets.append(2.0 * sum(cum[m - 1] for m in lens))
        whiteners.append(BandedWhitener(torch.from_numpy(band).to(dtype), bounds, n))
    return whiteners, torch.tensor(logdets, dtype=dtype), pairs
