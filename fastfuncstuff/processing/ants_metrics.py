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


def _parzen_term(v: Tensor, lo: Tensor, hi: Tensor, bins: int) -> tuple[Tensor, Tensor]:
    """Continuous bin position of each value, and the bin it falls in, two bins padded."""
    width = (hi - lo) / (bins - 4)
    term = (v - lo) / width + 2.0
    return term, term.long().clamp(2, bins - 3)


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
    keep = inside > 0
    dt = accum_dtype(f.device)
    fv, mv = f[keep], m[keep]
    if fv.numel() == 0:
        return torch.zeros((), dtype=dt, device=f.device), torch.zeros_like(f)
    # each image's range comes from its own mask, not from where the two overlap
    f_all, m_all = (f, m) if support is None else (f[support[0]], m[support[1]])
    f_lo, f_hi, m_lo, m_hi = f_all.min(), f_all.max(), m_all.min(), m_all.max()
    if not (float(f_hi) > float(f_lo) and float(m_hi) > float(m_lo)):
        return torch.zeros((), dtype=dt, device=f.device), torch.zeros_like(f)
    _, fi = _parzen_term(fv, f_lo, f_hi, bins)
    term, mi_ = _parzen_term(mv, m_lo, m_hi, bins)
    # distance of each value from the first of its four bins, in (-2, -1]: u runs over the
    # four window arguments by adding 0..3
    arg0 = (mi_ - 1).to(term.dtype) - term
    first = fi * bins + mi_ - 1

    # Cubic B-spline and its slope at arg0 + k. With t = arg0 + 2 in [0, 1) the four
    # weights are the usual uniform-spline polynomials.
    t = arg0 + 2.0
    s = 1.0 - t
    weights = (
        t**3 / 6.0,
        (4.0 - 6.0 * s**2 + 3.0 * s**3) / 6.0,
        (4.0 - 6.0 * t**2 + 3.0 * t**3) / 6.0,
        s**3 / 6.0,
    )
    slopes = (
        0.5 * t**2,
        2.0 * s - 1.5 * s**2,
        -2.0 * t + 1.5 * t**2,
        -0.5 * s**2,
    )

    joint = torch.zeros(bins * bins, dtype=dt, device=f.device)
    for k in range(4):
        joint.index_add_(0, first + k, weights[k].to(dt))
    joint = (joint / joint.sum()).view(bins, bins)
    p_f = torch.zeros(bins, dtype=dt, device=f.device)
    p_f.index_add_(0, fi, torch.ones_like(fi, dtype=dt))
    p_f = p_f / p_f.sum()
    p_m = joint.sum(0)

    ok = (joint > _DOUBLE_EPS) & (p_m > _DOUBLE_EPS)[None] & (p_f > _DOUBLE_EPS)[:, None]
    ratio = torch.where(ok, joint / p_m.clamp(min=_DOUBLE_EPS)[None], torch.ones_like(joint)).log()
    value = -(joint * (ratio - p_f.clamp(min=_DOUBLE_EPS).log()[:, None]) * ok).sum()

    table = (ratio / ((m_hi - m_lo).to(dt) / (bins - 4) * fv.numel())).reshape(-1).to(f.dtype)
    force = torch.zeros_like(fv)
    for k in range(4):
        force -= slopes[k] * table[first + k]
    coef = torch.zeros_like(f)
    coef[keep] = force
    return value, coef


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
