"""ME-ICA denoising pipeline (tedana's ``tedana_workflow`` core), on the GPU.

adaptive mask -> T2*/S0 -> optimal combination -> MA-PCA reduction -> ICA ->
TE-dependence metrics -> decision tree -> removal of the rejected components.

Defaults reproduce tedana's (``-tedpca aic``, FastICA logcosh seed 42, ``tedana_orig``),
so the same inputs classify the same components; see ``docs``/wiki "ffs_micare".
Oversized runs keep echoes and outputs on the host. Echo fitting, F maps and
denoising stream to the compute device. Global PCA and ICA require a separate budget.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from tqdm.auto import trange

from fastfuncstuff import memory
from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.decomposition.mapca import MapcaResult, mapca, zscore_rows
from fastfuncstuff.micare.ica import IcaFit, ffs_ica, robustica, sklearn_fastica
from fastfuncstuff.micare.metrics import generate_metrics
from fastfuncstuff.micare.selection import Selector
from fastfuncstuff.processing import multiecho as me
from fastfuncstuff.stats.cluster_gpu import build_neighbor_table
from fastfuncstuff.utils import linalg_device


@dataclass
class MicareResult:
    adaptive: Tensor  # (V,) good-echo counts over the base mask
    t2s: Tensor  # (V,) ms, tedana "full" map
    s0: Tensor
    optcom: Tensor  # (V, T)
    denoised: Tensor  # (V, T), optcom outside the denoising mask
    accepted_ts: Tensor | None  # (V, T) high-kappa series, if requested
    mixing: np.ndarray  # (T, C), sign-flipped as tedana writes it
    table: pd.DataFrame
    status: pd.DataFrame
    cross: dict
    pca: MapcaResult | None
    ica: IcaFit
    n_restarts: int
    timings: dict[str, float] = field(default_factory=dict)


class _Timer:
    def __init__(self, device: torch.device, out: dict[str, float]):
        self.device, self.out, self.t = device, out, time.perf_counter()

    def mark(self, name: str) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
        now = time.perf_counter()
        self.out[name] = self.out.get(name, 0.0) + now - self.t
        self.t = now


def tedpca_reduce(
    optcom_clf: Tensor, clf_grid: Tensor, method: str | int | float = "aic"
) -> tuple[Tensor, int, MapcaResult | None]:
    """Dimensionality reduction of the optimally combined data (tedana ``tedpca``).

    ``aic``/``kic``/``mdl`` estimate the order with MA-PCA; an int keeps that many
    components and a float in (0, 1) keeps that fraction of variance. Returns the
    reduced data -- the z-scored data projected onto the retained principal time
    courses, re-z-scored over time -- which is what tedana hands to ICA.
    """
    res = None
    if isinstance(method, str):
        res = mapca(optcom_clf, clf_grid, criterion=method)
        comps, n = res.components, res.n_components
        xz = zscore_rows(optcom_clf.float())
    else:
        xz = zscore_rows(optcom_clf.float())
        g = plinalg.stable_mm(xz.T, xz)
        m = xz.mean(dim=0, keepdim=True)
        g = g - xz.shape[0] * (m.T @ m)
        g64 = g.to(linalg_device(g.device)).to(torch.float64)
        evals, evecs = plinalg.eigh(0.5 * (g64 + g64.T))
        evals, comps = evals.flip(0), evecs.flip(1)
        if isinstance(method, float):
            ratio = (evals / evals.sum()).cpu().numpy()
            n = int(np.searchsorted(np.cumsum(ratio), method) + 1)
        else:
            n = int(method)
    vk = comps[:, :n].to(device=xz.device, dtype=xz.dtype)
    # Project the *column-centred* data: tedana's PCA (sklearn, and mapca's) is fit with
    # copy=False, which centres each time point across voxels in place, so the voxel
    # weights it reconstructs from carry that centring.
    xc = xz - xz.mean(dim=0, keepdim=True)
    kept = zscore_rows((xc @ vk) @ vk.T)
    return kept, n, res


def denoise(
    optcom: Tensor,
    mixing: np.ndarray,
    accepted: np.ndarray,
    rejected: np.ndarray,
    want_accepted: bool,
    *,
    compute_device: torch.device | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Subtract rejected components while keeping the mean, sharing one inverse."""
    dev, dt = compute_device or optcom.device, optcom.dtype
    v, t = optcom.shape
    chunk = memory.micare_voxel_chunk(v, 1, t, dev, n_components=mixing.shape[1])
    p = torch.tensor(np.linalg.pinv(mixing).T, device=dev, dtype=dt)
    mix = torch.tensor(mixing, device=dev, dtype=dt)
    rej = torch.tensor(rejected, device=dev, dtype=torch.long)
    acc = torch.tensor(accepted, device=dev, dtype=torch.long)
    out = torch.empty_like(optcom)
    acc_ts = torch.empty_like(optcom) if want_accepted else None
    for start in trange(0, v, chunk, desc="MICARE denoise", leave=True, disable=v <= chunk):
        sl = slice(start, start + chunk)
        x = optcom[sl].to(dev)
        betas = (x - x.mean(dim=1, keepdim=True)) @ p
        out[sl].copy_(x - betas[:, rej] @ mix[:, rej].T if rej.numel() else x)
        if acc_ts is not None:
            acc_ts[sl].copy_(betas[:, acc] @ mix[:, acc].T)
        del x, betas
    return out, acc_ts


def run_micare(
    data_cat: Tensor,
    tes: Tensor,
    mask: Tensor,
    *,
    compute_device: torch.device | None = None,
    tedpca: str | int | float = "aic",
    tree: str = "tedana_orig",
    fittype: str = "loglin",
    combmode: str = "t2s",
    masktype: tuple[str, ...] = ("dropout",),
    ica_method: str = "fastica",
    ica_fun: str | None = None,
    n_robust_runs: int = 30,
    seed: int = 42,
    max_iter: int = 500,
    max_restart: int = 10,
    n_independent: int | None = None,
    mixing: np.ndarray | None = None,
    want_accepted: bool = False,
    verbose: bool = False,
) -> MicareResult:
    """Run the pipeline on masked multi-echo data.

    Args:
        data_cat: ``(V, E, T)`` float32 data inside ``mask`` (C-order voxels).
        compute_device: accelerator for CPU-backed inputs. Stream if the full plan exceeds memory.
        tes: ``(E,)`` echo times in ms.
        mask: ``(nz, ny, nx)`` boolean base mask.
        tedpca: ``aic``/``kic``/``mdl``, an int (#components) or a float (variance).
        tree: built-in tree name or a tedana-format JSON path.
        ica_method: ``fastica``/``robustica`` (tedana's) or ``melodic``/``infomax``
            (ffs_ica's); see :mod:`fastfuncstuff.micare.ica`.
        ica_fun: FastICA contrast; default ``logcosh`` (tedana) or ``pow3`` (melodic).
        mixing: a fixed ``(T, C)`` mixing matrix (skips PCA and ICA, like ``--mix``).

    Returns:
        :class:`MicareResult` over the base mask's voxels.
    """
    compute = compute_device or data_cat.device
    timings: dict[str, float] = {}
    tm = _Timer(compute, timings)
    n_v, n_e, n_t = data_cat.shape
    chunk = memory.micare_voxel_chunk(n_v, n_e, n_t, compute, curvefit=fittype == "curvefit")
    # Keep the host copy for oversized jobs. Only classification indices, never
    # a second full echo stack, are retained for subsequent metric calculation.
    if chunk >= n_v and memory.micare_decomposition_fits(n_v, n_t, compute):
        data_cat = data_cat.to(compute)
    elif data_cat.device.type != "cpu":
        data_cat = data_cat.cpu()
    device = data_cat.device
    if device != compute:
        warnings.warn(
            f"MICARE streaming echo blocks to {compute}; global masks and maps on CPU", stacklevel=2
        )
    tes = tes.to(compute)
    _, adaptive = me.make_adaptive_mask(data_cat, methods=tuple(masktype), chunk_size=chunk)
    den = adaptive >= 1
    clf = adaptive >= 3
    if not clf.any():
        raise ValueError("MICARE requires voxels with at least three usable echoes")
    tm.mark("adaptive mask")

    t2s = data_cat.new_zeros(n_v)
    s0 = torch.zeros_like(t2s)
    optcom = data_cat.new_zeros((n_v, n_t))
    den_idx = den.nonzero().flatten()
    for start in trange(
        0, len(den_idx), chunk, desc="MICARE echo fit", leave=True, disable=len(den_idx) <= chunk
    ):
        idx = den_idx[start : start + chunk]
        block = data_cat.index_select(0, idx).to(compute)
        ad = adaptive[idx].to(compute)
        fit = me.fit_decay(block, tes, ad, fittype=fittype, fitmode="all", fit_all_timepoints=True)
        # Only the limited maps use a percentile cap. MICARE uses the full maps.
        t2, s, _, _ = me.modify_t2s_s0_maps(fit["t2s"], fit["s0"], ad, tes)
        t2s[idx], s0[idx] = t2.to(device), s.to(device)
        optcom[idx] = me.make_optcom(block, tes, ad, t2s=t2, combmode=combmode).to(device)
        del block, fit, ad, t2, s
    tm.mark("T2* + optcom")

    clf_grid = torch.zeros(mask.shape, dtype=torch.bool, device=device)
    clf_grid[mask.to(device)] = clf
    oc_clf = optcom[clf].contiguous()
    clf_idx = clf.nonzero().flatten()
    ad_clf = adaptive[clf]
    nbr = build_neighbor_table(clf_grid.cpu().numpy(), 1, torch.device("cpu")).numpy()

    pca = None
    kept = None
    if mixing is None:
        decomp = compute
        if compute.type != "cpu" and not memory.micare_decomposition_fits(
            len(clf_idx), n_t, compute
        ):
            warnings.warn(
                "MICARE global PCA and ICA exceed accelerator budget; using CPU for decomposition",
                stacklevel=2,
            )
            decomp = torch.device("cpu")
        kept, n_comp, pca = tedpca_reduce(oc_clf.to(decomp), clf_grid.to(decomp), tedpca)
        tm.mark("PCA")

    n_restarts = 0
    cur_seed = seed
    while True:
        if kept is not None:
            if ica_method == "fastica":
                ica = sklearn_fastica(
                    kept,
                    n_comp,
                    cur_seed,
                    max_iter,
                    max_restart - n_restarts,
                    fun=ica_fun or "logcosh",
                    verbose=verbose,
                )
                n_restarts = ica.seed - seed
            elif ica_method == "robustica":
                ica = robustica(
                    kept, n_comp, cur_seed, n_robust_runs, max_iter, fun=ica_fun or "logcosh"
                )
            elif ica_method in ("melodic", "infomax"):
                ica = ffs_ica(kept, n_comp, ica_method, cur_seed, max_iter, fun=ica_fun or "pow3")
            else:
                raise ValueError(f"unknown ICA method {ica_method!r}")
            mix_in = ica.mixing
            tm.mark("ICA")
        else:
            ica = IcaFit(
                mixing=np.asarray(mixing, dtype=np.float64), seed=seed, n_iter=0, converged=True
            )
            mix_in = ica.mixing
        table, mix_flipped, maps = generate_metrics(
            data_cat,
            oc_clf,
            mix_in,
            ad_clf,
            clf_grid,
            tes,
            n_independent,
            nbr=nbr,
            rows=clf_idx,
            compute_device=compute,
        )
        del maps
        tm.mark("metrics")
        sel = Selector(tree, n_echos=n_e, n_vols=n_t, n_independent=n_independent).select(table)
        tm.mark("selection")
        # tedana never restarts robustica: the consensus is already over many seeds.
        if (
            sel.n_likely_bold > 0
            or kept is None
            or ica_method == "robustica"
            or n_restarts >= max_restart
        ):
            break
        # tedana: no BOLD-like component -> rerun ICA from the next seed.
        cur_seed = ica.seed + 1
        n_restarts += 1

    if ica.method == "robustica":
        sel.cross["fastica_convergence_warning_count"] = ica.n_nonconverged
        sel.cross["robustica_mean_index_quality"] = ica.index_quality

    # Outside the denoising mask optcom is zero, so both projections stay zero.
    del kept, oc_clf
    denoised, accepted_ts = denoise(
        optcom, mix_flipped, sel.accepted, sel.rejected, want_accepted, compute_device=compute
    )
    tm.mark("denoise")

    return MicareResult(
        adaptive=adaptive,
        t2s=t2s,
        s0=s0,
        optcom=optcom,
        denoised=denoised,
        accepted_ts=accepted_ts,
        mixing=mix_flipped,
        table=sel.table,
        status=sel.status,
        cross=sel.cross,
        pca=pca,
        ica=ica,
        n_restarts=n_restarts,
        timings=timings,
    )
