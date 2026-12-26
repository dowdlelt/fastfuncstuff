"""Sign-free edge agreement between an aligned image and its base.

Shared by ``-cost auto`` (to choose between finished fits) and the allineate bench
check (as a judge). It ignores which image is brighter, so it can compare fits made
with costs of opposite contrast sign, which lpc and lpa scores cannot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


def _blur_and_thin(n: int, sigma: float, step: int, like: Tensor) -> Tensor:
    """Every ``step``-th row of a Gaussian blur of ``n`` samples, cut at 4 sigma and mirrored
    at the ends (scipy's gaussian_filter). Folding the mirror into the matrix leaves one
    matrix product an axis: no padding, and nothing computed that is then thrown away."""
    reach = int(4.0 * sigma + 0.5)
    taps = np.arange(-reach, reach + 1)
    weight = np.exp(-0.5 * (taps / sigma) ** 2)
    weight /= weight.sum()
    rows = np.arange(0, n, step)
    seen = (rows[:, None] + taps) % (2 * n)
    seen = np.minimum(seen, 2 * n - 1 - seen)
    m = np.zeros((len(rows), n))
    np.add.at(
        m, (np.repeat(np.arange(len(rows)), len(taps)), seen.ravel()), np.tile(weight, len(rows))
    )
    return torch.as_tensor(m, dtype=torch.float32, device=like.device)


def _along(m: Tensor, v: Tensor, axis: int) -> Tensor:
    return torch.tensordot(m, v, dims=([1], [axis])).movedim(0, axis)


def _neighbours(v: Tensor, axis: int) -> tuple[Tensor, Tensor]:
    """The samples before and after each one, the end ones standing in for their own."""
    n = v.shape[axis]
    before = torch.cat([v.narrow(axis, 0, 1), v.narrow(axis, 0, n - 1)], axis)
    after = torch.cat([v.narrow(axis, 1, n - 1), v.narrow(axis, n - 1, 1)], axis)
    return before, after


def _gradient_magnitude(v: Tensor, sigma: np.ndarray, step: int) -> Tensor:
    """Sobel magnitude of the blurred volume at every ``step``-th voxel."""
    for axis in range(3):
        v = _along(_blur_and_thin(v.shape[axis], float(sigma[axis]), step, v), v, axis)
    total = torch.zeros_like(v)
    for axis in range(3):
        before, after = _neighbours(v, axis)
        g = after - before
        for other in {0, 1, 2} - {axis}:
            before, after = _neighbours(g, other)
            g = before + 2 * g + after
        total += g * g
    return total.sqrt()


def _grow(mask: Tensor, times: int) -> Tensor:
    """``times`` dilations of a bool volume by its six face neighbours."""
    for _ in range(times):
        grown = mask.clone()
        for axis, n in enumerate(mask.shape):
            grown.narrow(axis, 0, n - 1).logical_or_(mask.narrow(axis, 1, n - 1))
            grown.narrow(axis, 1, n - 1).logical_or_(mask.narrow(axis, 0, n - 1))
        mask = grown
    return mask


@dataclass(frozen=True)
class BaseEdges:
    """What the base contributes, worked out once for all the images compared with it."""

    edges: Tensor
    near_brain: Tensor
    sigma: np.ndarray
    step: int
    shrink: int


def base_edges(t1, brain, vox_mm, sigma_mm: float = 1.5) -> BaseEdges:
    """``vox_mm`` in the order of the array's own axes."""
    vox = np.asarray(vox_mm, dtype=float)
    step = max(1, int(round(1.6 / float(vox.mean()))))  # work near 1.6 mm: edges, not texture
    near = _grow(torch.as_tensor(brain).bool(), max(1, round(3.0 / float(vox.mean()))))
    return BaseEdges(
        edges=_gradient_magnitude(torch.as_tensor(t1).float(), sigma_mm / vox, step),
        near_brain=near[::step, ::step, ::step],
        sigma=sigma_mm / vox,
        step=step,
        shrink=max(1, int(round(3 * sigma_mm / float((vox * step).mean())))),
    )


def edge_agreement(epi, base: BaseEdges) -> float:
    """Edge agreement of an aligned EPI with the stripped T1 (same grid), sign-free: the
    correlation of the two gradient magnitudes (both blurred) over the brain dilated 3 mm,
    inside the EPI's field of view shrunk by 3 blurs so the slab's own cut edge never
    counts. NaN when under 500 thinned voxels are left."""
    epi = torch.as_tensor(epi).to(base.edges.device).float()
    s = base.step
    size = epi.abs()
    covered = (size > 1e-6 * (float(size.max()) or 1.0))[::s, ::s, ::s]
    # Shrinking the view is growing what lies outside it, the world beyond the grid included.
    outside = torch.ones([n + 2 for n in covered.shape], dtype=torch.bool, device=epi.device)
    outside[1:-1, 1:-1, 1:-1] = ~covered
    region = base.near_brain & ~_grow(outside, base.shrink)[1:-1, 1:-1, 1:-1]
    if int(region.sum()) < 500:
        return float("nan")
    x, y = _gradient_magnitude(epi, base.sigma, s)[region], base.edges[region]
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / ((x * x).sum() * (y * y).sum() + 1e-30).sqrt())


def edge_alignment(epi, t1, brain, vox_mm, sigma_mm: float = 1.5) -> float:
    """:func:`edge_agreement` for a single pair, arrays or tensors on one device."""
    return edge_agreement(epi, base_edges(t1, brain, vox_mm, sigma_mm))
