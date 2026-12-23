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
from fastfuncstuff.micare.ica import sklearn_fastica
from fastfuncstuff.micare.metrics import cluster_min_size, f_maps, threshold_to_match
from fastfuncstuff.micare.selection import BUILTIN_TREES, Selector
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


@pytest.mark.parametrize("batch", [None, 2])
def test_mapca_recovers_planted_order(monkeypatch, batch):
    if batch:
        monkeypatch.setattr("fastfuncstuff.memory.mapca_fft_batch", lambda *args: batch)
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


def _planted_reduced(seed: int, v: int = 6000, t: int = 60, k: int = 6):
    rng = np.random.default_rng(seed)
    src = rng.laplace(size=(v, k)) ** 3  # strongly super-Gaussian spatial maps
    tcs = rng.standard_normal((k, t))
    return torch.from_numpy(src @ tcs + 0.05 * rng.standard_normal((v, t))), tcs


def _best_abs_r(mixing: np.ndarray, tcs: np.ndarray) -> np.ndarray:
    k = tcs.shape[0]
    r = np.abs(np.corrcoef(tcs, mixing.T)[:k, k:])
    return r.max(axis=1)


def test_robustica_clusters_unmixing_rows_like_the_sources():
    # robustica clusters the V-long sources; micare clusters the unmixing rows, which is
    # exact only because every run shares one whitening with orthonormal K X^T rows.
    from sklearn.cluster import DBSCAN

    from fastfuncstuff.micare.ica import _batch_from_seeds, _sklearn_whiten, robustica

    x, tcs = _planted_reduced(3)
    n, runs = 6, 12
    fit = robustica(x, n, seed=7, n_runs=runs)
    assert fit.mixing.shape[1] == n
    assert _best_abs_r(fit.mixing, tcs).min() > 0.99

    x1, _ = _sklearn_whiten(x, n)
    seeds = np.random.RandomState(7).randint(0, runs * 100, size=runs)
    w, _, _ = _batch_from_seeds(x1, n, seeds, "logcosh", 500, 1e-4, False)
    xn = x1.numpy() / np.sqrt(x1.shape[1])
    s_all = np.concatenate([w[r] @ xn for r in range(runs)])  # (R n, V) sources
    signs = np.ones(runs * n)
    for r in range(1, runs):
        c = np.corrcoef(s_all[:n], s_all[r * n : (r + 1) * n])[:n, n:]
        signs[r * n : (r + 1) * n] = np.sign(c[np.abs(c).argmax(0), np.arange(n)])
    labels = DBSCAN(eps=0.5, min_samples=runs // 2).fit(s_all * signs[:, None]).labels_
    np.testing.assert_array_equal(fit.labels, labels)


def test_cluster_iq_from_sums_matches_similarity_matrix():
    from fastfuncstuff.micare.ica import _cluster_iq

    rng = np.random.default_rng(2)
    y = rng.standard_normal((90, 8))
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    labels = rng.integers(-1, 4, size=90)
    cos = y @ y.T
    for lab, iq in _cluster_iq(y, labels).items():
        inn = labels == lab
        ref = cos[np.ix_(inn, inn)].mean() - cos[np.ix_(inn, ~inn)].mean()
        assert iq == pytest.approx(ref, abs=1e-12)


def test_fastica_batch_dropping_converged_runs_changes_nothing():
    from fastfuncstuff.decomposition.ica import fastica_batch

    x, _ = _planted_reduced(4)
    from fastfuncstuff.micare.ica import _sklearn_whiten

    x1, _ = _sklearn_whiten(x, 6)
    w0 = torch.from_numpy(np.random.default_rng(5).standard_normal((5, 6, 6)))
    w, it, conv = fastica_batch(x1, 5, 6, max_iter=300, w_init=w0)
    assert len(set(it.tolist())) > 1  # runs stop at different iterations
    for r in range(5):
        wr, itr, _ = fastica_batch(x1, 1, 6, max_iter=300, w_init=w0[r : r + 1])
        assert int(itr[0]) == int(it[r])
        torch.testing.assert_close(wr[0], w[r], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("method", ["melodic", "infomax"])
def test_ffs_ica_methods_recover_planted_sources(method):
    from fastfuncstuff.micare.ica import ffs_ica

    x, tcs = _planted_reduced(6)
    fit = ffs_ica(x.float(), 6, method, seed=1, max_iter=500)
    assert fit.mixing.shape == (x.shape[1], 6)
    assert _best_abs_r(fit.mixing, tcs).min() > 0.98


def test_constant_voxel_does_not_poison_component_metrics():
    from fastfuncstuff.micare.metrics import generate_metrics

    mask = torch.ones((8, 8, 8), dtype=torch.bool, device=CPU)
    rng = np.random.default_rng(42)
    mixing = rng.normal(size=(64, 4))
    data = torch.tensor(rng.normal(100, 1, (512, 3, 64)), dtype=torch.float32)
    data[0] = 100
    table, _, maps = generate_metrics(
        data, data.mean(1), mixing, torch.full((512,), 3), mask, torch.tensor([10.0, 30.0, 50.0])
    )
    assert torch.count_nonzero(maps.weights[0]) == 0
    assert np.isfinite(table[["kappa", "rho", "normalized variance explained"]]).all().all()


def test_micare_streaming_preserves_global_mask_and_classification(monkeypatch):
    from fastfuncstuff import memory
    from fastfuncstuff.micare.workflow import run_micare

    rng = np.random.default_rng(23)
    mask = torch.ones((10, 10, 10), dtype=torch.bool, device=CPU)
    x = torch.tensor(rng.normal(0, 1, (1000, 3, 80)), dtype=torch.float32)
    x += torch.tensor([110.0, 90.0, 70.0])[:, None]
    x[::13, 2] = 0
    x[::31] = 0
    x[:150] *= 0.25
    tes = torch.tensor([10.0, 30.0, 50.0])
    mix = rng.standard_normal((80, 10))
    ref = run_micare(x, tes, mask, mixing=mix, want_accepted=True)
    monkeypatch.setattr(memory, "micare_voxel_chunk", lambda *args, **kwargs: 77)
    got = run_micare(x, tes, mask, mixing=mix, want_accepted=True)
    for name in ("adaptive", "optcom", "t2s", "s0", "denoised", "accepted_ts"):
        torch.testing.assert_close(getattr(got, name), getattr(ref, name), rtol=1e-5, atol=1e-5)
    assert got.table.classification.equals(ref.table.classification)
    np.testing.assert_allclose(got.table[["kappa", "rho"]], ref.table[["kappa", "rho"]], rtol=1e-5)


def test_micare_budget_accounts_for_echoes_and_components(monkeypatch):
    from fastfuncstuff import memory

    monkeypatch.setattr(memory, "get_available_memory", lambda *a, **kw: 64 * 1024**2)
    dev = torch.device("cuda")
    normal = memory.micare_voxel_chunk(100000, 3, 300, dev)
    assert 0 < memory.micare_voxel_chunk(100000, 6, 300, dev) < normal < 100000
    assert memory.micare_voxel_chunk(100000, 3, 300, dev, n_components=100) < normal
    assert memory.micare_voxel_chunk(100000, 3, 300, dev, curvefit=True) < normal
    assert not memory.micare_decomposition_fits(100000, 300, dev)


_FAKE_TEDANA = """#!{python}
import sys, json, pathlib, numpy as np, nibabel as nib
a = sys.argv[1:]
out = pathlib.Path(a[a.index("--out-dir") + 1])
echoes = [nib.load(p) for p in a[a.index("-d") + 1 : a.index("-e")]]
(out / "said.json").write_text(json.dumps(a))
(out / "tedana_report.html").write_text("report")
nib.save(echoes[0], out / "desc-denoised_bold.nii.gz")
nib.save(echoes[1], out / "desc-optcom_bold.nii.gz")
n = echoes[0].shape[3]
def tsv(name, scale):
    rows = [f"{{scale * i}}\\t{{scale * 100 * i}}\\t{{scale * 7}}" for i in range(n)]
    (out / name).write_text("ICA_00\\tICA_01\\tICA_02\\n" + "\\n".join(rows) + "\\n")
tsv("desc-ICA_mixing.tsv", 1)
if "--tedort" in a:
    tsv("desc-ICAOrth_mixing.tsv", 2)
(out / "desc-tedana_metrics.tsv").write_text(
    "Component\\tkappa\\tclassification\\n"
    "ICA_01\\t9\\trejected\\nICA_00\\t5\\taccepted\\nICA_02\\t1\\taccepted\\n")
"""


@pytest.mark.parametrize("ort", [False, True])
def test_tedana_engine_keeps_our_names_and_picks_components_by_name(tmp_path, monkeypatch, ort):
    """tedana may sort its table (here by kappa), so a rejected component is found by its
    name in the mixing matrix, and it gets seconds, our mask and the run's TR."""
    import json
    import sys

    import nibabel as nib

    from fastfuncstuff.cli.micare import main

    exe = tmp_path / "tedana"
    exe.write_text(_FAKE_TEDANA.format(python=sys.executable))
    exe.chmod(0o755)
    monkeypatch.setenv("FFS_TEDANA", str(exe))
    ball = np.linalg.norm(
        np.indices((16, 16, 12)) - np.array([8, 8, 6])[:, None, None, None], axis=0
    )
    files = []
    for e in range(3):
        img = nib.Nifti1Image(
            np.repeat(((ball < 5) * (900.0 - 200 * e) + 1)[..., None], 8, 3).astype("f4"),
            np.diag([3, 3, 3, 1]),
        )
        img.header.set_zooms((3, 3, 3, 1.7))
        files.append(str(tmp_path / f"e{e}.nii"))
        nib.save(img, files[-1])
    out = tmp_path / "out"
    argv = ["-input", *files, "-tes", "15", "39", "63", "-out_dir", str(out), "-prefix", "r1.",
            "-engine", "tedana", "-out_ext", ".nii", "-seed", "7", "-device", "cpu"]  # fmt: skip
    main(argv + (["-engine_opts=--tedort"] if ort else []))
    said = json.loads((out / "r1.tedana/said.json").read_text())
    assert said[said.index("-e") + 1 : said.index("--mask")] == ["0.015", "0.039", "0.063"]
    assert said[said.index("--seed") + 1] == "7" and "--tree" not in said
    np.testing.assert_allclose(
        np.loadtxt(out / "r1.rejected.1D"), (200 if ort else 100) * np.arange(8)
    )
    got = nib.load(out / "r1.desc-denoised_bold.nii")
    np.testing.assert_allclose(got.get_fdata(), nib.load(files[0]).get_fdata())
    assert got.header.get_zooms()[3] == pytest.approx(1.7)
    assert (out / "r1.tedana/tedana_report.html").exists()
    assert not list((out / "r1.tedana").glob("*bold*"))  # the big ones are not kept twice


def test_tedana_engine_refuses_what_tedana_has_no_word_for(tmp_path):
    from fastfuncstuff.cli.micare import main

    argv = ["-input", "a", "b", "c", "-tes", "1", "2", "3", "-engine", "tedana", "-device", "cpu"]
    with pytest.raises(SystemExit, match="ica_method melodic"):
        main([*argv, "-ica_method", "melodic"])


def test_metrics_run_at_full_float32_precision(monkeypatch):
    """TF32 products moved kappa by up to 7 on a real run and flipped components on CUDA
    that the CPU and tedana agreed on (ds003823, 2026-12-23)."""
    from fastfuncstuff.cli import micare

    seen = []
    monkeypatch.setattr(
        micare, "_run", lambda args, device: seen.append(torch.get_float32_matmul_precision())
    )
    micare.main(["-input", "a.nii", "b.nii", "-tes", "0.01", "0.03", "-device", "cpu"])
    assert seen == ["highest"]
