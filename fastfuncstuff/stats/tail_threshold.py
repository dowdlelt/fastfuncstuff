"""Tail threshold: where a two-Gaussian mixture's posterior crosses 50/50.

A data-driven cut between a bulk of values and its upper tail, for splitting voxels by
task R² into a noise pool and task voxels without a fixed number. Port of GLMsingle's
``findtailthreshold`` (two-component 1-D Gaussian mixture, then the last point, scanning
down from the top of a robust range, where the right-hand component's posterior is still
above one half).
"""

from __future__ import annotations

import numpy as np

MAX_VALUES = 1_000_000  # fit on a fixed random subset above this many values
N_GRID = 500
N_STARTS = 3
N_BINS = 16384


def robust_range(x: np.ndarray) -> tuple[float, float]:
    """A range covering most values but not far outliers (GLMsingle's robustrange)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    while True:
        lo_abs, hi_abs = float(x.min()), float(x.max())
        p01, p10, p50, p90, p999 = np.percentile(x, [0.1, 10, 50, 90, 99.9])
        pmn, pmx = p50 - 5 * (p50 - p10), p50 + 5 * (p90 - p50)
        rerun = False
        if p999 <= pmx:
            hi = hi_abs if hi_abs <= p50 + 1.1 * (p999 - p50) else p999
        else:
            rerun, x = True, x[x <= pmx]
        if p01 >= pmn:
            lo = lo_abs if lo_abs >= p50 - 1.1 * (p50 - p01) else p01
        else:
            rerun, x = True, x[x >= pmn]
        if not rerun:
            return float(lo), float(hi)


def _em(c: np.ndarray, n: np.ndarray, mu: np.ndarray, iters: int = 1000, tol: float = 1e-12):
    """Weighted EM over bin centres ``c`` with counts ``n``."""
    tot = n.sum()
    w = np.array([0.5, 0.5])
    var = np.full(2, float((n * (c - (n * c).sum() / tot) ** 2).sum() / tot) / 4 + 1e-12)
    prev = -np.inf
    for _ in range(iters):
        logp = -0.5 * ((c[:, None] - mu) ** 2 / var + np.log(2 * np.pi * var)) + np.log(w)
        m = logp.max(1, keepdims=True)
        ll_i = m[:, 0] + np.log(np.exp(logp - m).sum(1))
        r = np.exp(logp - ll_i[:, None]) * n[:, None]
        nk = r.sum(0) + 1e-300
        w = nk / tot
        mu = (r * c[:, None]).sum(0) / nk
        var = np.maximum((r * (c[:, None] - mu) ** 2).sum(0) / nk, 1e-12)
        ll = float((ll_i * n).sum() / tot)
        if ll - prev < tol:
            break
        prev = ll
    return w, mu, var, ll


def fit_two_gaussians(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(weights, means, variances) of the best of N_STARTS EM fits, means ascending.

    Fitted to a histogram of N_BINS bins: a 1-D mixture needs no more, and EM over
    720k raw values took 18 s of a 54 s ffs_denoise run (12-07)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    n, edges = np.histogram(x, bins=N_BINS)
    c = 0.5 * (edges[1:] + edges[:-1])
    keep = n > 0
    c, n = c[keep], n[keep].astype(np.float64)
    best = None
    for q in ((25, 75), (10, 90), (50, 99)):
        fit = _em(c, n, np.percentile(x, q).astype(np.float64))
        if best is None or fit[3] > best[3]:
            best = fit
    assert best is not None
    w, mu, var, _ = best
    o = np.argsort(mu)
    return w[o], mu[o], var[o]


def tail_threshold(values) -> tuple[float, np.ndarray, np.ndarray]:
    """(threshold, [mean_low, mean_high], [sd_low, sd_high]) for finite ``values``."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size < 10:
        raise ValueError(f"tail threshold needs values; got {v.size} finite")
    if v.size > MAX_VALUES:
        v = np.random.default_rng(0).choice(v, MAX_VALUES, replace=False)
    w, mu, var = fit_two_gaussians(v)
    lo, hi = robust_range(v)
    lo, hi = min(lo, mu[0]), max(hi, mu[1])
    grid = np.linspace(lo, hi, N_GRID)
    logp = -0.5 * ((grid[:, None] - mu) ** 2 / var + np.log(var)) + np.log(w)
    post_hi = 1.0 / (1.0 + np.exp(np.clip(logp[:, 0] - logp[:, 1], -700, 700)))
    # the right-hand component: the one that owns the top of the range
    right = post_hi if post_hi[-1] > 0.5 else 1.0 - post_hi
    below = np.flatnonzero(right <= 0.5)
    ix = int(below[-1]) if below.size else 0
    return float(grid[ix]), mu, np.sqrt(var)
