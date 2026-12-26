"""ANTs' B-spline smoothing of a displacement field (``BSplineSyN``).

ITK fits a coarse lattice of B-spline control points to the field, treating every voxel as
a scattered point (Lee, Wolberg & Shin 1997), and reads the field back from it. The points
here fill a grid, so each sum over them splits by axis: the fit is one small matrix an axis,
a division on the lattice, and one matrix an axis back. The edge voxels are held at zero by a
weight of 1e10 rather than by force, which is a second product of the same shape.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from ..utils import full_fp32_matmul
from .prefiltered_interp import _bspline

Field = tuple[Tensor, Tensor, Tensor]

_EDGE_WEIGHT = 1e10
_SPAN_EPS = 1e-3  # the last voxel sits this far (in voxels) inside the last span


def mesh_for_knots(shape: Sequence[int], spacing: Sequence[float], knots: float) -> list[int]:
    """Spans per axis (x, y, z) for knots ``knots`` apart on a (nz, ny, nx) grid, in the unit
    of ``spacing`` (x, y, z): ANTs' ``CalculateMeshSizeForSpecifiedKnotSpacing``."""
    size = reversed(shape)
    return [math.ceil((n - 1) * s / knots - 1e-6) for n, s in zip(size, spacing, strict=True)]


def _basis(n: int, spans: int, order: int) -> np.ndarray:
    """(n, spans + order) weights of each control point at each voxel."""
    p = np.arange(n) * (spans / max(n - 1, 1))
    p[-1] = spans - _SPAN_EPS * spans / max(n - 1, 1)
    first = p.astype(int)
    out = np.zeros((n, spans + order))
    for k in range(order + 1):
        out[np.arange(n), first + k] = _bspline(p - first - k + 0.5 * (order - 1), order)
    return out


class BSplineFieldSmoother:
    """Smooth fields on one grid with a lattice of ``mesh`` (x, y, z) spans."""

    def __init__(
        self,
        shape: Sequence[int],
        mesh: Sequence[int],
        order: int = 3,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.basis: list[Tensor] = []  # z, y, x
        self._fit: list[Tensor] = []
        self._square: list[Tensor] = []
        every, inner = [], []
        for n, spans in zip(shape, reversed(mesh), strict=True):
            b = _basis(n, spans, order)
            inside = np.ones(n)
            inside[[0, -1]] = 0.0
            cube = (b**3 / (b**2).sum(1, keepdims=True) * inside[:, None]).T
            square = (b**2 * inside[:, None]).T
            every.append((b**2).sum(0))
            inner.append(square.sum(1))
            for store, m in ((self.basis, b), (self._fit, cube), (self._square, square)):
                store.append(torch.from_numpy(m).to(dtype).to(device))
        a, i = (np.einsum("i,j,k->ijk", *v) for v in (every, inner))
        self._edge = torch.from_numpy(_EDGE_WEIGHT * (a - i))
        self._inner = torch.from_numpy(i)
        self._scale = self._reciprocal(self._inner).to(dtype).to(device)

    def _reciprocal(self, inner: Tensor) -> Tensor:
        weight = self._edge + inner.cpu().double()
        return torch.where(weight > 1e-30, 1.0 / weight.clamp(min=1e-30), torch.zeros_like(weight))

    @staticmethod
    def _apply(mats: Sequence[Tensor], vol: Tensor) -> Tensor:
        """``mats`` (z, y, x), each (out, in), on the last three axes of ``vol``."""
        mz, my, mx = mats
        with full_fp32_matmul():  # formwarp turns TF32 on, and these are long sums
            out = mz @ (my @ (vol @ mx.T)).flatten(-2)
        return out.view(*vol.shape[:-3], mz.shape[0], my.shape[0], mx.shape[0])

    def __call__(self, field: Field, confidence: Tensor | None = None) -> Field:
        """``confidence`` weighs each voxel's vote (0 has none); the edges keep theirs."""
        v, scale = torch.stack(field), self._scale
        if confidence is not None:
            v = v * confidence
            inner = self._apply(self._square, confidence)
            scale = self._reciprocal(inner).to(v.dtype).to(v.device)
        lattice = self._apply(self._fit, v) * scale
        x, y, z = self._apply(self.basis, lattice)
        return x, y, z
