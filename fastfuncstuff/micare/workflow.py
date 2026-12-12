"""ME-ICA denoising pipeline (tedana's ``tedana_workflow`` core), on the GPU.

adaptive mask -> T2*/S0 -> optimal combination -> MA-PCA reduction -> FastICA ->
TE-dependence metrics -> decision tree -> removal of the rejected components.

Defaults reproduce tedana's (``-tedpca aic``, FastICA logcosh seed 42, ``tedana_orig``),
so the same inputs classify the same components; see ``docs``/wiki "ffs_micare".
Everything voxel-sized lives on the compute device in float32; everything
component-sized (T x T, C x C) is float64 on the CPU, where it is both exact and cheap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.decomposition.ica import fastica_batch
from fastfuncstuff.decomposition.mapca import MapcaResult, mapca, zscore_rows
from fastfuncstuff.micare.metrics import generate_metrics
from fastfuncstuff.micare.selection import Selector
from fastfuncstuff.processing import multiecho as me
from fastfuncstuff.stats.cluster_gpu import build_neighbor_table
from fastfuncstuff.utils import linalg_device


@dataclass
class IcaFit:
    mixing: np.ndarray  # (T, C) z-scored, before metric sign flips
    seed: int
    n_iter: int
    converged: bool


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


def _sklearn_whiten(x: Tensor, n: int) -> tuple[Tensor, np.ndarray]:
    """scikit-learn's FastICA whitening of ``x`` (V samples x T features).

    Centre each feature over samples, take the left singular vectors of the (T, V)
    transpose with the sign convention ``u *= sign(u[0])``, and scale so the whitened
    rows have unit variance. Returns ``(X1 (n, V), K (n, T))``.
    """
    v = x.shape[0]
    xc = x - x.mean(dim=0, keepdim=True)
    g = plinalg.stable_mm(xc.T, xc)
    g64 = g.to(linalg_device(g.device)).to(torch.float64)
    evals, u = plinalg.eigh(0.5 * (g64 + g64.T))
    evals, u = evals.flip(0)[:n].clamp_min(1e-300), u.flip(1)[:, :n]
    u = u * torch.sign(u[0:1, :])
    k = (u / evals.sqrt()).T  # (n, T)
    x1 = (k.to(device=x.device, dtype=x.dtype) @ xc.T) * float(np.sqrt(v))
    return x1, k.cpu().numpy()


def sklearn_fastica(
    data: Tensor,
    n_components: int,
    seed: int = 42,
    max_iter: int = 500,
    max_restart: int = 10,
    tol: float = 1e-4,
    verbose: bool = False,
) -> IcaFit:
    """tedana ``f_ica``: sklearn FastICA (parallel, logcosh), reseeding on non-convergence.

    The starting matrices are numpy ``RandomState(seed).normal`` draws, exactly as
    scikit-learn makes them, so seed 42 here starts where tedana's seed 42 starts. The
    first seed runs alone; if it fails, every remaining seed runs as one batch and the
    first to converge (in seed order) is taken -- the answer tedana's sequential loop
    would reach, in one pass.
    """
    x1, k = _sklearn_whiten(data, n_components)

    def run(seeds: list[int]):
        w0 = np.stack(
            [np.random.RandomState(s).normal(size=(n_components, n_components)) for s in seeds]
        )
        return fastica_batch(
            x1,
            len(seeds),
            n_components,
            fun="logcosh",
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            w_init=torch.from_numpy(w0),
        )

    w, n_iter, conv = run([seed])
    chosen, it, ok = 0, int(n_iter[0]), bool(conv[0])
    if not ok and max_restart > 0:
        seeds = list(range(seed + 1, seed + 1 + max_restart))
        w, n_iter, conv = run(seeds)
        conv_np = conv.cpu().numpy()
        chosen = int(np.argmax(conv_np)) if conv_np.any() else len(seeds) - 1
        seed, it, ok = seeds[chosen], int(n_iter[chosen]), bool(conv_np[chosen])
    w_np = w[chosen].cpu().to(torch.float64).numpy()
    mixing = np.linalg.pinv(w_np @ k)  # (T, n); the unit-variance rescale cancels in the z-score
    mixing = (mixing - mixing.mean(axis=0)) / mixing.std(axis=0)
    return IcaFit(mixing=mixing, seed=seed, n_iter=it, converged=ok)


def denoise(
    optcom: Tensor,
    mixing: np.ndarray,
    accepted: np.ndarray,
    rejected: np.ndarray,
    want_accepted: bool,
) -> tuple[Tensor, Tensor | None]:
    """tedana ``denoise_ts``: subtract the rejected components' fit, keeping the mean."""
    p = np.linalg.pinv(mixing).T  # (T, C)
    dm = optcom - optcom.mean(dim=1, keepdim=True)
    dev, dt = optcom.device, optcom.dtype
    betas = dm @ torch.from_numpy(np.ascontiguousarray(p)).to(device=dev, dtype=dt)
    mix = torch.from_numpy(np.ascontiguousarray(mixing)).to(device=dev, dtype=dt)
    rej = torch.as_tensor(rejected, device=dev, dtype=torch.long)
    out = optcom - betas[:, rej] @ mix[:, rej].T if rej.numel() else optcom.clone()
    acc_ts = None
    if want_accepted:
        acc = torch.as_tensor(accepted, device=dev, dtype=torch.long)
        acc_ts = betas[:, acc] @ mix[:, acc].T
    return out, acc_ts


def run_micare(
    data_cat: Tensor,
    tes: Tensor,
    mask: Tensor,
    *,
    tedpca: str | int | float = "aic",
    tree: str = "tedana_orig",
    fittype: str = "loglin",
    combmode: str = "t2s",
    masktype: tuple[str, ...] = ("dropout",),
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
        tes: ``(E,)`` echo times in ms.
        mask: ``(nz, ny, nx)`` boolean base mask.
        tedpca: ``aic``/``kic``/``mdl``, an int (#components) or a float (variance).
        tree: built-in tree name or a tedana-format JSON path.
        mixing: a fixed ``(T, C)`` mixing matrix (skips PCA and ICA, like ``--mix``).

    Returns:
        :class:`MicareResult` over the base mask's voxels.
    """
    device = data_cat.device
    timings: dict[str, float] = {}
    tm = _Timer(device, timings)
    n_v, n_e, n_t = data_cat.shape

    _, adaptive = me.make_adaptive_mask(data_cat, methods=tuple(masktype))
    den = adaptive >= 1
    clf = adaptive >= 3
    tm.mark("adaptive mask")

    fit = me.fit_decay(
        data_cat[den], tes, adaptive[den], fittype=fittype, fitmode="all", fit_all_timepoints=True
    )
    t2s_d, s0_d, _, _ = me.modify_t2s_s0_maps(fit["t2s"], fit["s0"], adaptive[den], tes)
    t2s = torch.zeros(n_v, device=device, dtype=data_cat.dtype)
    s0 = torch.zeros_like(t2s)
    t2s[den], s0[den] = t2s_d, s0_d
    optcom = me.make_optcom(data_cat, tes, adaptive, t2s=t2s, combmode=combmode)
    optcom[~den] = 0
    tm.mark("T2* + optcom")

    clf_grid = torch.zeros(mask.shape, dtype=torch.bool, device=device)
    clf_grid[mask.to(device)] = clf
    oc_clf = optcom[clf].contiguous()
    dc_clf = data_cat[clf].contiguous()
    ad_clf = adaptive[clf]
    nbr = build_neighbor_table(clf_grid.cpu().numpy(), 1, torch.device("cpu")).numpy()

    pca = None
    kept = None
    if mixing is None:
        kept, n_comp, pca = tedpca_reduce(oc_clf, clf_grid, tedpca)
        tm.mark("PCA")

    n_restarts = 0
    cur_seed = seed
    while True:
        if kept is not None:
            ica = sklearn_fastica(
                kept, n_comp, cur_seed, max_iter, max_restart - n_restarts, verbose=verbose
            )
            n_restarts = ica.seed - seed
            mix_in = ica.mixing
            tm.mark("ICA")
        else:
            ica = IcaFit(
                mixing=np.asarray(mixing, dtype=np.float64), seed=seed, n_iter=0, converged=True
            )
            mix_in = ica.mixing
        table, mix_flipped, _ = generate_metrics(
            dc_clf, oc_clf, mix_in, ad_clf, clf_grid, tes, n_independent, nbr=nbr
        )
        tm.mark("metrics")
        sel = Selector(tree, n_echos=n_e, n_vols=n_t, n_independent=n_independent).select(table)
        tm.mark("selection")
        if sel.n_likely_bold > 0 or kept is None or n_restarts >= max_restart:
            break
        # tedana: no BOLD-like component -> rerun ICA from the next seed.
        cur_seed = ica.seed + 1
        n_restarts += 1

    den_idx = den.nonzero().squeeze(1)
    dn, acc_ts = denoise(optcom[den_idx], mix_flipped, sel.accepted, sel.rejected, want_accepted)
    denoised = optcom.clone()
    denoised[den_idx] = dn
    accepted_ts = None
    if acc_ts is not None:
        accepted_ts = torch.zeros_like(optcom)
        accepted_ts[den_idx] = acc_ts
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
