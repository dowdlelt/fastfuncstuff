"""ffs_micare primitives: MA-PCA, sklearn-exact FastICA, TE-dependence metrics, trees.

End-to-end parity with tedana (identical classifications on ds003823 and ds002278) is
checked against a tedana install, not here; these pin the pieces that parity rests on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.ndimage as ndi
import torch

from fastfuncstuff.decomposition.mapca import _gram_eigh, mapca, zscore_rows
from fastfuncstuff.micare.metrics import cluster_min_size, f_maps, threshold_to_match
from fastfuncstuff.micare.selection import BUILTIN_TREES, Selector
from fastfuncstuff.micare.workflow import sklearn_fastica
from fastfuncstuff.processing import multiecho as me
from fastfuncstuff.stats.cluster_gpu import build_neighbor_table, cluster_sizes_batched

CPU = torch.device("cpu")


def test_gram_eigh_reports_exact_null_as_zero():
    # z-scored rows are orthogonal to a constant time course: one exact zero eigenvalue.
    # Through the Gram it came back as ~1e-15 (> eps), which mapca keeps, moving the
    # criterion curves (KIC 40 -> 41 on a real run).
    x = zscore_rows(torch.randn(5000, 80, dtype=torch.float64))
    evals, _ = _gram_eigh(x)
    assert evals[-1] == 0
    assert evals[-2] > 1.0


def test_mapca_recovers_planted_order():
    rng = np.random.default_rng(1)
    mask = np.zeros((24, 24, 24), bool)
    mask[2:-2, 2:-2, 2:-2] = True
    v, t, k = int(mask.sum()), 80, 6
    maps = rng.standard_normal((v, k)) * np.linspace(6, 3, k)
    data = maps @ rng.standard_normal((k, t)) + rng.standard_normal((v, t))
    res = mapca(torch.from_numpy(data), torch.from_numpy(mask), criterion="mdl")
    assert res.subsample_depth == 1  # white noise is already i.i.d.
    assert res.n_mdl == k
    assert res.n_aic >= res.n_kic >= res.n_mdl


def test_sklearn_fastica_reproduces_sklearn():
    from sklearn.decomposition import FastICA

    rng = np.random.default_rng(0)
    src = rng.laplace(size=(4000, 6))
    data = src @ rng.standard_normal((6, 40)) + 0.1 * rng.standard_normal((4000, 40))
    ref = FastICA(6, algorithm="parallel", fun="logcosh", max_iter=500, random_state=42)
    ref.fit(data)
    ref_mix = (ref.mixing_ - ref.mixing_.mean(0)) / ref.mixing_.std(0)
    fit = sklearn_fastica(torch.from_numpy(data), 6, seed=42)
    assert fit.n_iter == ref.n_iter_
    r = np.corrcoef(fit.mixing.T, ref_mix.T)[:6, 6:]
    np.testing.assert_allclose(np.diag(r), 1.0, atol=1e-6)


def test_cluster_sizes_match_scipy_label():
    rng = np.random.default_rng(3)
    mask = rng.random((14, 16, 12)) > 0.15
    maps = rng.random((3, *mask.shape)) > 0.5
    nbr = build_neighbor_table(mask, 1, CPU)
    act = torch.from_numpy(np.stack([m[mask] for m in maps]))
    sizes = cluster_sizes_batched(act, nbr).numpy()
    for i, m in enumerate(maps):
        lab, _ = ndi.label(m & mask, ndi.generate_binary_structure(3, 1))
        ref = np.bincount(lab.ravel())[lab[mask]] * (lab[mask] > 0)
        np.testing.assert_array_equal(sizes[i], ref)


def _threshold_to_match_tedana(vals: np.ndarray, mask: np.ndarray, target: int, csize: int):
    """tedana's sequential loop, with scipy labelling, for one map."""
    from scipy.stats import rankdata

    n = vals.size
    ranks = np.zeros(mask.shape)
    ranks[mask] = rankdata(np.abs(vals))
    struct = ndi.generate_binary_structure(3, 1)

    def clmap(th):
        lab, _ = ndi.label(ranks >= th, struct)
        cnt = np.bincount(lab.ravel())
        keep = (lab > 0) & (cnt[lab] >= csize)
        return keep[mask]

    step, th = max(target // 10, 1), n - target
    while True:
        cl = clmap(th)
        found = int(cl.sum())
        if th <= 0:
            return cl
        if target - found < 0 or found == 0:
            return clmap(th + step)
        th -= step


def test_threshold_to_match_follows_tedana_search():
    rng = np.random.default_rng(5)
    mask = np.ones((20, 20, 16), bool)
    smooth = np.stack(
        [ndi.gaussian_filter(rng.standard_normal(mask.shape), 1.5)[mask] for _ in range(4)], 1
    )
    targets = np.array([150, 40, 600, 0])
    csize = cluster_min_size(int(mask.sum()))
    nbr = build_neighbor_table(mask, 1, CPU)
    got = threshold_to_match(torch.from_numpy(smooth).float(), targets, nbr, csize).numpy()
    for c, tgt in enumerate(targets):
        ref = _threshold_to_match_tedana(smooth[:, c], mask, int(tgt), csize) if tgt else 0
        np.testing.assert_array_equal(got[:, c], ref)


def test_f_maps_separate_te_dependent_from_independent():
    # Echo betas proportional to TE * mean signal are pure T2* (BOLD) change;
    # proportional to the mean signal alone, pure S0 change.
    rng = np.random.default_rng(2)
    v, t = 50, 120
    tes = torch.tensor([12.0, 28.0, 44.0, 60.0])
    mu = 1000 * torch.exp(-tes / 35.0)
    ts = rng.standard_normal((t, 2))
    bold = torch.from_numpy(ts[:, 0]).float()
    s0 = torch.from_numpy(ts[:, 1]).float()
    data = mu[None, :, None] * (1 + 0.01 * (tes[None, :, None] / 30.0) * bold - 0.0)
    data = data.repeat(v, 1, 1) + 0.002 * mu[None, :, None] * s0 + 0.05 * torch.randn(v, 4, t)
    mixing = (ts - ts.mean(0)) / ts.std(0)
    f_t2, f_s0 = f_maps(data, mixing, torch.full((v,), 4), tes)
    assert float(f_t2[:, 0].median()) > 10 * float(f_s0[:, 0].median())
    assert float(f_s0[:, 1].median()) > 10 * float(f_t2[:, 1].median())


def test_loglinear_mean_of_logs_equals_all_timepoint_fit():
    rng = np.random.default_rng(4)
    tes = torch.tensor([14.0, 30.0, 46.0], dtype=torch.float64)
    data = torch.from_numpy(rng.uniform(200, 2000, (30, 3, 40)))
    adaptive = torch.from_numpy(rng.integers(1, 4, 30))
    fast = me.fit_decay(data, tes, adaptive, fit_all_timepoints=True)
    avail = me.availability_weights(adaptive, 3).to(torch.float64)
    y = data.reshape(30, 120)
    slow_t2s, slow_s0 = me.fit_loglinear(
        y, tes.repeat_interleave(40), avail.repeat_interleave(40, 1)
    )
    torch.testing.assert_close(fast["t2s"], slow_t2s)
    torch.testing.assert_close(fast["s0"], slow_s0)


@pytest.mark.parametrize("tree", BUILTIN_TREES)
def test_every_tree_ends_with_accept_or_reject(tree):
    rng = np.random.default_rng(7)
    n = 30
    kappa = np.sort(rng.gamma(2, 20, n))[::-1]
    table = pd.DataFrame(
        {
            "Component": [f"ICA_{i:02d}" for i in range(n)],
            "kappa": kappa,
            "rho": rng.gamma(2, 15, n),
            "countnoise": rng.integers(0, 300, n),
            "countsigFT2": rng.integers(0, 3000, n),
            "countsigFS0": rng.integers(0, 3000, n),
            "dice_FT2": rng.random(n),
            "dice_FS0": rng.random(n),
            "signal-noise_t": rng.normal(0, 3, n),
            "variance explained": rng.dirichlet(np.ones(n)) * 100,
        }
    )
    from fastfuncstuff.micare.metrics import decision_table_score

    table["d_table_score"] = decision_table_score(
        [
            table.kappa.to_numpy(),
            table.dice_FT2.to_numpy(),
            table["signal-noise_t"].to_numpy(),
            table.countsigFT2.to_numpy(float),
        ],
        [table.countnoise.to_numpy(float)],
    )
    sel = Selector(tree, n_echos=4, n_vols=200, n_independent=None).select(table)
    assert set(sel.table.classification) <= {"accepted", "rejected"}
    assert len(sel.accepted) + len(sel.rejected) == n


def _ent_rate_mapca(data: np.ndarray) -> float:
    """mapca's ent_rate_sp, verbatim in structure: direct fftconvolve autocorrelation."""
    from scipy.signal import fftconvolve
    from scipy.signal.windows import parzen

    dims = data.shape
    data = data / np.std(data)
    corr = fftconvolve(data, np.flip(data))
    tri = [np.hstack((np.arange(1, n + 1), np.arange(n - 1, 0, -1))) for n in dims]
    corr /= tri[0][:, None, None] * tri[1][None, :, None] * tri[2][None, None, :]
    win = []
    for n in dims:
        m = int(np.ceil(n / 10))
        w = np.zeros(2 * n - 1)
        w[n - m - 1 : n + m] = parzen(2 * m + 1)
        win.append(w)
    corr *= win[0][:, None, None] * win[1][None, :, None] * win[2][None, None, :]
    p = np.abs(np.fft.fftshift(np.fft.fftn(corr)))
    p[p < 1e-4] = 1e-4
    return 0.5 * np.log(2 * np.pi * np.e) + np.sum(np.log(p)) / 2 / np.sum(p)


def test_entropy_rates_match_mapca_recipe():
    from fastfuncstuff.decomposition.mapca import entropy_rates

    rng = np.random.default_rng(8)
    for shape in [(11, 14, 9), (16, 13, 20)]:
        vols = np.stack([ndi.gaussian_filter(rng.standard_normal(shape), s) for s in (0.0, 1.2)])
        got = entropy_rates(torch.from_numpy(vols))
        ref = [_ent_rate_mapca(v) for v in vols]
        np.testing.assert_allclose(got, ref, rtol=1e-10)
