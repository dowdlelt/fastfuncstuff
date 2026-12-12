"""TE-dependence component metrics (tedana ``metrics.collect.generate_metrics``).

Every map here is ``(V, C)`` -- classification-mask voxels by components -- and every
per-component loop in tedana becomes one batched operation:

* Regressions share one tiny pseudo-inverse of the mixing matrix (float64 on the CPU),
  so each "fit" is a single ``(V, T) @ (T, C)`` GEMM on the compute device.
* The pseudo-F maps use an echo-availability weight instead of tedana's loop over
  adaptive-mask values; a voxel with ``j`` good echoes sums over its first ``j``.
* Cluster-extent thresholding labels every component (and both signs) in one
  connected-components pass (:func:`cluster_sizes_batched`). tedana's iterative
  ``threshold_to_match`` search runs all components in lockstep, one batched labelling
  per round, reproducing its exact step sequence.

The scalar statistics at the end (Welch t-tests on unique values, rank scores) are a
few hundred numbers and stay in numpy/scipy, where their tie and NaN semantics match.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch import Tensor

from fastfuncstuff.stats.cluster_gpu import build_neighbor_table, cluster_sizes_batched
from fastfuncstuff.utils import widest_float_dtype

F_MAX = 500.0
PROPORTION_THRESHOLD = 95  # top 5% of voxels in the standardized-beta maps


def f_bounds(n_independent: int) -> tuple[float, float, float]:
    """F(1, n-1) critical values at p = 0.05, 0.025, 0.01."""
    f05, f025, f01 = (float(stats.f.ppf(1 - q, 1, n_independent - 1)) for q in (0.05, 0.025, 0.01))
    return f05, f025, f01


def cluster_min_size(n_voxels: int) -> int:
    return max(int(n_voxels * 0.0005) + 5, 20)


def zscore_cols64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=0)) / x.std(axis=0)


def _pinv_t(design: np.ndarray, device: torch.device, dtype: torch.dtype) -> Tensor:
    """``pinv(design).T`` (T, C) on the device: ``data @ it`` is ``lstsq(design, data.T).T``."""
    p = np.linalg.pinv(np.asarray(design, dtype=np.float64))
    return torch.from_numpy(np.ascontiguousarray(p.T)).to(device=device, dtype=dtype)


def zscore_rows_(x: Tensor) -> Tensor:
    x = x - x.mean(dim=1, keepdim=True)
    sd = x.square().mean(dim=1, keepdim=True).sqrt()
    return x / sd


def standardized_betas(optcom: Tensor, mixing: np.ndarray) -> Tensor:
    """Regression of z-scored data on the z-scored mixing matrix (``map weight``)."""
    return zscore_rows_(optcom) @ _pinv_t(zscore_cols64(mixing), optcom.device, optcom.dtype)


def optcom_betas(optcom: Tensor, mixing: np.ndarray) -> Tensor:
    """Unstandardized betas of the demeaned data (``map optcom betas``)."""
    dm = optcom - optcom.mean(dim=1, keepdim=True)
    return dm @ _pinv_t(mixing, optcom.device, optcom.dtype)


def component_signs(weights: Tensor) -> np.ndarray:
    """Sign that makes each map positively skewed (tedana ``determine_signs``)."""
    # Skewness is a sign decision on near-symmetric maps; use float64 where it exists.
    w = weights.to(widest_float_dtype(weights.device))
    c = w - w.mean(dim=0, keepdim=True)
    m2 = c.square().mean(dim=0)
    m3 = (c.square() * c).mean(dim=0)
    skew = (m3 / m2.pow(1.5)).cpu().numpy().astype(np.float64)
    skew = np.nan_to_num(skew, nan=1.0)
    skew[skew == 0] = 1
    return np.sign(skew).astype(int)


def f_maps(
    data_cat: Tensor,
    mixing: np.ndarray,
    adaptive: Tensor,
    tes: Tensor,
    n_independent: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Pseudo-F maps for the TE-dependent (T2*) and TE-independent (S0) models.

    Per echo, the component betas (with an intercept) are fit by one GEMM; then at each
    voxel the beta-across-echoes profile is regressed through the origin onto the mean
    signal (S0 model) and onto TE x mean signal (T2* model), over the voxel's good
    echoes only.
    """
    v, n_e, _ = data_cat.shape
    design = np.column_stack([mixing, np.ones(mixing.shape[0])])
    pt = _pinv_t(design, data_cat.device, data_cat.dtype)[:, :-1]  # (T, C)
    betas = torch.einsum("vet,tc->vec", data_cat, pt)  # (V, E, C)
    mu = data_cat.mean(dim=2)  # (V, E)
    tes = tes.to(device=data_cat.device, dtype=data_cat.dtype)
    good = (torch.arange(n_e, device=data_cat.device)[None, :] < adaptive[:, None]).to(
        data_cat.dtype
    )
    alpha = (betas.square() * good[..., None]).sum(dim=1)  # (V, C)
    j = adaptive.to(data_cat.dtype)
    if n_independent is not None:
        j = torch.clamp(j, max=float(n_independent))
    dof = (j - 1).unsqueeze(1)

    def one(x: Tensor) -> Tensor:
        xw = x * good  # (V, E)
        coef = (betas * xw[..., None]).sum(dim=1) / xw.square().sum(dim=1, keepdim=True)
        resid = betas - x[..., None] * coef[:, None, :]
        sse = (resid.square() * good[..., None]).sum(dim=1)
        return ((alpha - sse) * dof / sse).clamp(max=F_MAX)

    f_s0 = one(mu)
    f_t2 = one(mu * tes[None, :])
    valid = (adaptive >= 3).unsqueeze(1)
    zero = torch.zeros((), dtype=data_cat.dtype, device=data_cat.device)
    return torch.where(valid, f_t2, zero), torch.where(valid, f_s0, zero)


def _higher_percentile_abs(maps: Tensor, q: float) -> Tensor:
    """``np.percentile(|maps|, q, axis=0, method='higher')`` per column."""
    n = maps.shape[0]
    k = int(np.ceil(q / 100.0 * (n - 1))) + 1
    return torch.kthvalue(maps.abs(), k, dim=0).values


def cluster_threshold(
    maps: Tensor, thresholds: Tensor, nbr: Tensor, csize: int, bisided: bool = True
) -> Tensor:
    """Binary cluster-extent map per column: ``>= thr`` (and ``<= -thr``) clusters of size >= csize.

    tedana ``threshold_map(..., sided='bi')``: the positive and negative tails are
    labelled separately, so touching opposite-sign voxels never merge.
    """
    pos = maps.T >= thresholds[:, None]
    if bisided:
        neg = maps.T <= -thresholds[:, None]
        act = torch.cat([pos, neg], dim=0)
    else:
        act = pos
    keep = cluster_sizes_batched(act, nbr) >= csize
    c = maps.shape[1]
    out = keep[:c]
    if bisided:
        out = out | keep[c:]
    return out.T  # (V, C)


def threshold_to_match(maps: Tensor, n_sig: np.ndarray, nbr: Tensor, csize: int) -> Tensor:
    """tedana ``threshold_to_match``, with all components searched in lockstep.

    Each component lowers a rank threshold in steps of ``max(target // 10, 1)`` until
    its cluster-extent map holds more than ``target`` voxels (or none), then steps back
    once. Every round labels all still-searching components together.
    """
    v, c = maps.shape
    device = maps.device
    order = maps.abs().argsort(dim=0)
    ranks = torch.empty((v, c), dtype=torch.int64, device=device)
    ranks.scatter_(
        0, order, torch.arange(1, v + 1, device=device).unsqueeze(1).expand(v, c).contiguous()
    )
    target = np.asarray(n_sig, dtype=np.int64)
    out = torch.zeros((v, c), dtype=torch.bool, device=device)
    thresh = v - target
    step = np.maximum(target // 10, 1)
    state = np.where(target > 0, 1, 0)  # 0 done, 1 searching, 2 final re-label
    while (state > 0).any():
        live = np.flatnonzero(state > 0)
        th = torch.as_tensor(thresh[live], device=device)
        act = ranks[:, live].T >= th[:, None]
        clmap = (cluster_sizes_batched(act, nbr) >= csize).T  # (V, n_live)
        n_found = clmap.sum(dim=0).cpu().numpy()
        for i, comp in enumerate(live):
            if state[comp] == 2 or thresh[comp] <= 0:
                out[:, comp] = clmap[:, i]
                state[comp] = 0
                continue
            if target[comp] - n_found[i] < 0 or n_found[i] == 0:
                thresh[comp] += step[comp]
                state[comp] = 2
            else:
                thresh[comp] -= step[comp]
    return out


def dice(a: Tensor, b: Tensor) -> np.ndarray:
    a = a.to(torch.int64)
    b = b.to(torch.int64)
    denom = (a.sum(dim=0) + b.sum(dim=0)).cpu().numpy().astype(float)
    inter = (a & b).sum(dim=0).cpu().numpy().astype(float)
    out = np.zeros_like(denom)
    np.divide(2.0 * inter, denom, out=out, where=denom != 0)
    return out


def signal_minus_noise_t(
    noise: np.ndarray, signal: np.ndarray, f_t2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Welch t of log10 unique F(T2*) values in clusters vs outside them."""
    n_comp = f_t2.shape[1]
    t = np.zeros(n_comp)
    p = np.zeros(n_comp)
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(n_comp):
            nz = np.log10(np.unique(f_t2[noise[:, i], i]))
            sz = np.log10(np.unique(f_t2[signal[:, i], i]))
            t[i], p[i] = stats.ttest_ind(sz, nz, equal_var=False)
    return np.nan_to_num(t, nan=0.0), np.nan_to_num(p, nan=0.0)


def decision_table_score(descending: list[np.ndarray], ascending: list[np.ndarray]) -> np.ndarray:
    n = len((descending + ascending)[0])
    ranks = [stats.rankdata(m) for m in ascending]
    ranks += [n - stats.rankdata(m) for m in descending]
    return np.vstack(ranks).T.mean(axis=1)


@dataclass
class MetricMaps:
    weights: Tensor  # standardized betas, sign-flipped
    betas: Tensor  # optcom betas, sign-flipped
    f_t2: Tensor
    f_s0: Tensor


def generate_metrics(
    data_cat: Tensor,
    optcom: Tensor,
    mixing: np.ndarray,
    adaptive: Tensor,
    mask: Tensor,
    tes: Tensor,
    n_independent: int | None = None,
    label: str = "ICA",
    nbr: Tensor | None = None,
) -> tuple[pd.DataFrame, np.ndarray, MetricMaps]:
    """Component table for the tedana_orig / meica / minimal trees.

    Args:
        data_cat: ``(V, E, T)`` multi-echo data inside the classification mask.
        optcom: ``(V, T)`` optimally combined data, same voxels.
        mixing: ``(T, C)`` mixing matrix (float64 numpy).
        adaptive: ``(V,)`` good-echo counts (all >= 3 in the classification mask).
        mask: ``(nz, ny, nx)`` boolean grid of those voxels (for clustering).
        tes: ``(E,)`` echo times (any unit; the F-statistics are scale-free).
        n_independent: independent echoes for the F-tests (EPTI); default ``E``.
        label: component-name prefix.
        nbr: cached neighbour table for ``mask`` (built here if omitted).

    Returns:
        ``(table, mixing_flipped, maps)``.
    """
    n_e = data_cat.shape[1]
    v = data_cat.shape[0]
    n_comp = mixing.shape[1]
    if nbr is None:
        nbr = build_neighbor_table(mask.cpu().numpy(), 1, data_cat.device)
    f05, _, _ = f_bounds(n_independent or n_e)
    csize = cluster_min_size(v)

    weights = standardized_betas(optcom, mixing)
    signs = component_signs(weights)
    sgn = torch.as_tensor(signs, device=weights.device, dtype=weights.dtype)
    weights = weights * sgn
    mixing = mixing * signs[None, :]
    betas = optcom_betas(optcom, mixing)
    f_t2, f_s0 = f_maps(data_cat, mixing, adaptive, tes, n_independent)

    w_thr = _higher_percentile_abs(weights, PROPORTION_THRESHOLD)
    w_cl = cluster_threshold(weights, w_thr, nbr, csize)
    f_thr = torch.full((n_comp,), f05, device=f_t2.device, dtype=f_t2.dtype)
    ft2_cl = cluster_threshold(f_t2, f_thr, nbr, csize)
    fs0_cl = cluster_threshold(f_s0, f_thr, nbr, csize)
    countsig_t2 = ft2_cl.sum(dim=0).cpu().numpy()
    countsig_s0 = fs0_cl.sum(dim=0).cpu().numpy()
    beta_t2_cl = threshold_to_match(betas, countsig_t2, nbr, csize)
    beta_s0_cl = threshold_to_match(betas, countsig_s0, nbr, csize)

    wz = weights.square()
    wsum = wz.sum(dim=0)
    kappa = ((f_t2 * wz).sum(dim=0) / wsum).cpu().double().numpy()
    rho = ((f_s0 * wz).sum(dim=0) / wsum).cpu().double().numpy()
    bsq = betas.square().sum(dim=0).cpu().double().numpy()
    varex = 100 * bsq / bsq.sum()
    wsq = wsum.cpu().double().numpy()
    norm_varex = 100 * wsq / wsq.sum()

    noise = (weights.abs() > w_thr[None, :]) & ~w_cl
    countnoise = noise.sum(dim=0).cpu().numpy()
    snt, snp = signal_minus_noise_t(
        noise.cpu().numpy(), w_cl.cpu().numpy(), f_t2.cpu().double().numpy()
    )
    dice_t2 = dice(beta_t2_cl, ft2_cl)
    dice_s0 = dice(beta_s0_cl, fs0_cl)

    width = len(str(n_comp))
    table = pd.DataFrame(
        {
            "Component": [f"{label}_{i:0{width}d}" for i in range(n_comp)],
            "kappa": kappa,
            "rho": rho,
            "countnoise": countnoise.astype(int),
            "countsigFT2": countsig_t2.astype(int),
            "countsigFS0": countsig_s0.astype(int),
            "dice_FT2": dice_t2,
            "dice_FS0": dice_s0,
            "signal-noise_t": snt,
            "signal-noise_p": snp,
            "variance explained": varex,
            "normalized variance explained": norm_varex,
            "optimal sign": signs,
        }
    )
    table["d_table_score"] = decision_table_score(
        descending=[kappa, dice_t2, snt, countsig_t2.astype(float)],
        ascending=[countnoise.astype(float)],
    )
    return table, mixing, MetricMaps(weights=weights, betas=betas, f_t2=f_t2, f_s0=f_s0)
