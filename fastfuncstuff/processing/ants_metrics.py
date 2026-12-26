"""antsRegistration's image metrics other than CC, as SyN update fields.

ITK's v4 metrics give SyN a *force* per voxel, not the gradient of the printed cost: the
derivative of the voxel's own term times the central-difference gradient of the warped
image. SyN scales the field to a maximum step, so where that force is large and how it
falls off is the whole result, and an autograd gradient of the same cost lands elsewhere.

Every function takes the two images already warped to the middle and returns
``(cost, u_fixed, u_moving)`` as ``formwarp._local_cc_update`` does (which is CC's own):
``u_moving`` points where the moving image's sampling points should go, ``u_fixed`` the
same with the roles swapped, and the cost is the mean of the two passes, which is what
ANTs prints and what its stop rule sees.

Derived from ITK 5.4 (Apache 2.0), Modules/Registration/Metricsv4.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor

from ..utils import accum_dtype, cpu_if_mps

Field = tuple[Tensor, Tensor, Tensor]

ANTS_METRICS = ("mse", "demons", "mi")
"""Metrics with an ANTs force here. ``mi`` is ANTs' MI and Mattes (one metric in ANTs 2.5:
Mattes et al. 2003, a cubic B-spline window on the moving image and a box on the fixed).
GC is left out on purpose: ITK's version has no dense-field derivative, so in ANTs
``SyN`` with ``GC`` returns the identity warp (measured: 0.00 mm on NIREP na02 -> na08)."""

_DOUBLE_EPS = 2.220446049250313e-16


def _force(
    f: Tensor,
    m: Tensor,
    inside: Tensor,
    metric: str,
    bins: int,
    support: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """(value, coefficient) of one pass, where the update is coefficient * grad(m)."""
    if metric == "mse":
        diff = (f - m) * inside
        n = inside.sum().clamp(min=1)
        return diff.square().sum(dtype=accum_dtype(f.device)) / n, 2.0 * diff
    if metric == "mi":
        return _mattes_force(f, m, inside, bins, support)
    raise ValueError(f"no ANTs force for metric {metric!r}; choose from {ANTS_METRICS}")


def _mattes_by_scatter(
    f: Tensor, m: Tensor, inside: Tensor, scale: tuple[float, float, float, float], bins: int
) -> tuple[Tensor, Callable[[Tensor], Tensor]]:
    """``numba_kernels.mattes_histogram_cpu`` in tensor operations, for a GPU, and the
    ``mattes_force_cpu`` that goes with it."""
    f_lo, f_width, m_lo, m_width = scale
    term = (m - m_lo) / m_width + 2.0
    first = term.long().clamp(2, bins - 3) - 1
    row = ((f - f_lo) / f_width + 2.0).long().clamp(2, bins - 3) * bins + first
    t = (first + 2).to(term.dtype) - term
    s = 1.0 - t
    weights = (
        t**3 / 6.0,
        (4.0 - 6.0 * s**2 + 3.0 * s**3) / 6.0,
        (4.0 - 6.0 * t**2 + 3.0 * t**3) / 6.0,
        s**3 / 6.0,
    )
    # One scatter for the four bins, into a table per slice: the background is millions of
    # voxels in one bin, which float32 loses count of and a GPU queues up for.
    nz, cells = f.shape[0], bins * bins
    part = torch.arange(nz, device=f.device)[:, None, None] * cells + row
    four = torch.stack(weights, dim=-1).mul_(inside[..., None]).reshape(-1, 4)
    quad = torch.zeros(nz * cells, 4, dtype=f.dtype, device=f.device)
    quad = quad.index_add_(0, part.reshape(-1), four).view(nz, cells, 4)
    quad = quad.cpu().double().sum(0)
    joint = torch.zeros(cells, dtype=torch.float64)
    for k in range(4):
        joint[k:] += quad[: cells - k, k]

    def force(table: Tensor) -> Tensor:
        flat = table.to(f.dtype).to(f.device).reshape(-1)
        # rows overlap by three bins, so the table is read once, four across
        reach = torch.stack([flat.roll(-k) for k in range(4)], dim=-1)
        reach = reach[row.reshape(-1)].view(*f.shape, 4)
        slopes = (0.5 * t**2, 2.0 * s - 1.5 * s**2, -2.0 * t + 1.5 * t**2, -0.5 * s**2)
        return -(torch.stack(slopes, dim=-1) * reach).sum(-1) * inside

    return joint.view(bins, bins), force


def _mattes_force(
    f: Tensor,
    m: Tensor,
    inside: Tensor,
    bins: int,
    support: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Mattes mutual information: ``-MI`` and the dense-transform derivative.

    Each voxel adds a box in the fixed direction and a cubic B-spline over four moving bins
    to the joint histogram. Its force is the spline's slope at those four bins weighted by
    ``log(p(f, m) / p(m))``, over the moving bin width and the number of voxels."""
    dt = accum_dtype(f.device)
    nothing = torch.zeros((), dtype=dt, device=f.device), torch.zeros_like(f)
    n = float(inside.sum(dtype=dt))
    if n == 0:
        return nothing
    # each image's range comes from its own mask, not from where the two overlap
    f_all, m_all = (f, m) if support is None else (f[support[0]], m[support[1]])
    f_lo, f_hi, m_lo, m_hi = (float(v) for v in (*f_all.aminmax(), *m_all.aminmax()))
    if not (f_hi > f_lo and m_hi > m_lo):
        return nothing
    # two spare bins at each end hold the spline's reach
    scale = f_lo, (f_hi - f_lo) / (bins - 4), m_lo, (m_hi - m_lo) / (bins - 4)
    if f.device.type == "cpu" and f.dtype in (torch.float32, torch.float64):
        from .numba_kernels import mattes_force_cpu, mattes_histogram_cpu

        joint = mattes_histogram_cpu(f, m, inside, scale, bins)
        force = partial(mattes_force_cpu, f, m, inside, scale)
    elif f.device.type == "mps" and f.dtype == torch.float32:
        from ..metal_kernels import mattes_force_metal, mattes_histogram_metal

        joint = mattes_histogram_metal(f, m, inside, scale, bins)
        force = partial(mattes_force_metal, f, m, inside, scale)
    else:
        joint, force = _mattes_by_scatter(f, m, inside, scale, bins)
    joint = joint / joint.sum()
    # a voxel's four weights add up to one, so the fixed marginal is the row sum
    p_f, p_m = joint.sum(1), joint.sum(0)

    ok = (joint > _DOUBLE_EPS) & (p_m > _DOUBLE_EPS)[None] & (p_f > _DOUBLE_EPS)[:, None]
    ratio = torch.where(ok, joint / p_m.clamp(min=_DOUBLE_EPS)[None], torch.ones_like(joint)).log()
    value = -(joint * (ratio - p_f.clamp(min=_DOUBLE_EPS).log()[:, None]) * ok).sum()
    return value.to(dt).to(f.device), force(ratio / (scale[3] * n))


def _demons_force(
    f: Tensor, m: Tensor, inside: Tensor, grad_f: Field, spacing_sq: float
) -> tuple[Tensor, Tensor]:
    """Thirion's force. ITK takes the *fixed* image's gradient here, unlike its other metrics.
    A difference under 0.001 (of images on [0, 1]) or a denominator under 1e-9 moves nothing."""
    diff = f - m
    denom = diff.square() / spacing_sq + grad_f[0] ** 2 + grad_f[1] ** 2 + grad_f[2] ** 2
    move = (inside > 0) & (diff.abs() >= 1e-3) & (denom >= 1e-9)
    coef = torch.where(move, diff / denom.clamp(min=1e-9), torch.zeros_like(diff))
    value = (diff.square() * inside).sum(dtype=accum_dtype(f.device))
    return value / inside.sum().clamp(min=1), coef


def ants_update(
    f: Tensor,
    m: Tensor,
    weight: Tensor,
    metric: str,
    gradient: Callable[[Tensor], Field],
    bins: int = 32,
    mean_sq_voxel: float = 1.0,
    support: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Field, Field]:
    """``(cost, u_fixed, u_moving)`` for one of :data:`ANTS_METRICS`.

    ``weight`` is a mask here (anything above 0 is in), as ANTs' masks are. ``gradient`` is
    CC's (``formwarp._itk_gradient``), per voxel or, with ``mean_sq_voxel`` in the same
    unit squared, per mm. ``support`` is each image's own mask where they differ."""
    inside = (weight > 0).to(f.dtype)
    gf, gm = gradient(f), gradient(m)
    if metric == "demons":
        v_m, c_m = _demons_force(f, m, inside, gf, mean_sq_voxel)
        v_f, c_f = _demons_force(m, f, inside, gm, mean_sq_voxel)
        along_m, along_f = gf, gm
    else:
        swapped = None if support is None else (support[1], support[0])
        v_m, c_m = _force(f, m, inside, metric, bins, support)
        v_f, c_f = _force(m, f, inside, metric, bins, swapped)
        along_m, along_f = gm, gf
    u_m = (c_m * along_m[0], c_m * along_m[1], c_m * along_m[2])
    u_f = (c_f * along_f[0], c_f * along_f[1], c_f * along_f[2])
    return 0.5 * (v_m + v_f), u_f, u_m


def combine_updates(parts: list[tuple[Tensor, Field, Field]], weights: list[float]):
    """Several metrics as one update, ITK's ``ObjectToObjectMultiMetricv4``.

    Each field is divided by its own size over the whole volume, weighted (the weights sum
    to 1) and rescaled by the mean size, so a weight is a share of the *force* and not of
    the costs, whose units differ. The value is the first metric's alone: it is the only
    one the stop rule sees."""
    total = sum(weights)
    if len(parts) == 1:
        return parts[0]
    out = []
    for half in (1, 2):
        sizes = [
            torch.stack([c.square().sum(dtype=accum_dtype(c.device)) for c in p[half]]).sum().sqrt()
            for p in parts
        ]
        mean = torch.stack(sizes).mean()
        scale = [
            (w / total * mean / s) if float(s) > _DOUBLE_EPS else torch.zeros_like(s)
            for w, s in zip(weights, sizes, strict=True)
        ]
        out.append(
            tuple(
                sum(k.to(p[half][c].dtype) * p[half][c] for k, p in zip(scale, parts, strict=True))
                for c in range(3)
            )
        )
    return parts[0][0], out[0], out[1]


# ------------------------------------------------------------------ intensities


def _histogram(v: Tensor, lo: float, hi: float, bins: int) -> tuple[Tensor, Tensor]:
    """(counts, edges) over ``[lo, hi]``, values outside dropped, ``hi`` in the last bin."""
    v = v.to(cpu_if_mps(v.device, "bincount"))
    v = v[(v >= lo) & (v <= hi)]
    idx = ((v - lo) * (bins / (hi - lo))).long().clamp(0, bins - 1)
    edges = torch.linspace(lo, hi, bins + 1, dtype=torch.float64)
    return torch.bincount(idx, minlength=bins).cpu().double(), edges


def _histogram_quantile(counts: Tensor, edges: Tensor, p: float) -> float:
    """ITK ``Histogram::Quantile``: linear inside the bin where the count reaches ``p``,
    counted up from the bottom under one half and down from the top above it."""
    n = counts.numel()
    share = (counts / counts.sum().clamp(min=1)).tolist()
    if p < 0.5:
        below = 0.0
        for i in range(n):
            if below + share[i] >= p or i == n - 1:
                break
            below += share[i]
        inside = (p - below) / share[i] if share[i] > 0 else 0.0
        return float(edges[i] + inside * (edges[i + 1] - edges[i]))
    above = 0.0
    for i in range(n - 1, -1, -1):
        if 1.0 - (above + share[i]) <= p or i == 0:
            break
        above += share[i]
    inside = (1.0 - above - p) / share[i] if share[i] > 0 else 0.0
    return float(edges[i + 1] - inside * (edges[i + 1] - edges[i]))


def _window(v: Tensor, lower: float, upper: float) -> Tensor:
    """The image clipped at two quantiles of its 256-bin histogram and stretched to [0, 1]."""
    lo, hi = float(v.min()), float(v.max())
    if not hi > lo:
        return torch.zeros_like(v)
    counts, edges = _histogram(v, lo, hi + (hi - lo) / 256.0 / 10.0, 256)
    a, b = _histogram_quantile(counts, edges, lower), _histogram_quantile(counts, edges, upper)
    if not b > a:
        return torch.zeros_like(v)
    return ((v - a) / (b - a)).clamp(0.0, 1.0)


def _match_histogram(v: Tensor, ref: Tensor, bins: int = 256, points: int = 12) -> Tensor:
    """ITK ``HistogramMatchingImageFilter`` as ANTs sets it: a piecewise-linear map through
    12 quantiles of the voxels above each image's own mean."""

    def table(x: Tensor) -> list[float]:
        x = x.to(cpu_if_mps(x.device, "bincount"))  # which has float64 too, for the mean
        lo, hi, mean = float(x.min()), float(x.max()), float(x.double().mean())
        counts, edges = _histogram(x, mean, hi, bins)
        edges[0] = lo  # the filter widens the first bin to the image minimum
        inner = [_histogram_quantile(counts, edges, j / (points + 1)) for j in range(1, points + 1)]
        return [lo, mean, *inner, hi]

    src, dst = table(v), table(ref)
    knots = torch.tensor(src, dtype=v.dtype, device=v.device)
    vals = torch.tensor(dst, dtype=v.dtype, device=v.device)
    seg = (torch.searchsorted(knots, v.contiguous(), right=True) - 1).clamp(0, len(src) - 2)
    x0, x1, y0, y1 = knots[seg], knots[seg + 1], vals[seg], vals[seg + 1]
    slope = torch.where(x1 > x0, (y1 - y0) / (x1 - x0).clamp(min=1e-30), torch.zeros_like(x0))
    return y0 + (v - x0) * slope


def rest_at_zero(scaled: Tensor, raw: Tensor) -> tuple[Tensor, float]:
    """``scaled`` moved so its empty background is exactly 0, and what ITK then reads beyond
    the image (its own 0). For CC, which an offset does not change.

    Interpolation rings below zero, so [0, 1] puts the zeros of an aligned scan at 0.03, say.
    CC calls a window flat below a variance of 2e-16, and in float32 a background of 0.03 is
    not that flat once it is resampled: the first cost was 2% off and the warp 0.3 mm."""
    empty = raw == 0
    if not int(empty.sum()) > int((raw == raw.min()).sum()):
        return scaled, 0.0
    level = float(torch.where(empty, scaled, torch.full_like(scaled, -torch.inf)).max())
    return scaled - level, -level


def ants_intensities(
    fixed: Tensor,
    moving: Tensor,
    winsorize: tuple[float, float] = (0.0, 1.0),
    histogram_match: bool = False,
) -> tuple[Tensor, Tensor]:
    """Both images as antsRegistration hands them to its metrics: windowed to [0, 1]
    (``-w``), then the moving one's histogram matched to the fixed one's (``-u 1``)."""
    f, m = _window(fixed, *winsorize), _window(moving, *winsorize)
    if histogram_match:
        m = _match_histogram(m, f)
    return f, m
