"""ffs_reml -fout: per-stimulus and per-contrast F sub-bricks.

-fout used to be parsed and never read, so a script asking for 3dREMLfit's
per-stimulus F got only Full_Fstat. The per-stimulus F is the Wald test over the
stimulus's columns; checked here against the reduced-model F it must equal.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest
import torch

from fastfuncstuff.glm.arma import fit_glm_arma11
from fastfuncstuff.glm.core import fit_glm
from fastfuncstuff.glm.outputs import write_glm_bucket_as_nifti
from fastfuncstuff.io.afni import stimulus_column_sets
from fastfuncstuff.io.headers import read_brick_labels, read_brick_stataux

CPU = torch.device("cpu")
STIM_SETS = [[2], [3, 4]]  # A: one column, B: two (a basis)


def _problem(n_t=120, n_vox=8, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(-1, 1, n_t)
    X = np.column_stack([np.ones(n_t), t, rng.standard_normal((n_t, 3))])
    beta = rng.standard_normal((n_vox, 5)) * 0.3
    Y = beta @ X.T + rng.standard_normal((n_vox, n_t))
    return torch.tensor(Y, dtype=torch.float64), torch.tensor(X, dtype=torch.float64)


def _reduced_model_f(Y, X, cols):
    Y, X = Y.numpy(), X.numpy()
    keep = [c for c in range(X.shape[1]) if c not in cols]

    def sse(M):
        b, *_ = np.linalg.lstsq(M, Y.T, rcond=None)
        return ((Y.T - M @ b) ** 2).sum(0)

    full, red = sse(X), sse(X[:, keep])
    dof = X.shape[0] - X.shape[1]
    return ((red - full) / len(cols)) / (full / dof)


def test_stimulus_column_sets():
    assert stimulus_column_sets({"stim_bots": [2, 3], "stim_tops": [2, 4]}) == STIM_SETS
    assert stimulus_column_sets({}) == []


def test_ols_set_f_equals_reduced_model_f():
    Y, X = _problem()
    res = fit_glm(
        Y, X, tr=2.0, max_poly_degree=-1, device=CPU, verbose=False, use_double=True,
        task_indices=[2, 3, 4], column_sets=STIM_SETS,
    )  # fmt: skip
    for k, cols in enumerate(STIM_SETS):
        np.testing.assert_allclose(
            # 1.5e-6 measured: the helper's 1e-8 ridge on an (X'X)^-1 block of ~1/n
            res.set_fstats[:, k].numpy(),
            _reduced_model_f(Y, X, cols),
            rtol=1e-5,
        )


def test_arma_white_noise_set_f_equals_reduced_model_f():
    # (a, b) = (0, 0) is white noise, so the GLS route must give the OLS F exactly
    Y, X = _problem(seed=1)
    res = fit_glm_arma11(
        Y, X, tr=2.0, precomputed_arma_params=torch.zeros(Y.shape[0], 2, dtype=torch.float64),
        device=CPU, use_double=True, task_indices=[2, 3, 4], column_sets=STIM_SETS,
    )  # fmt: skip
    for k, cols in enumerate(STIM_SETS):
        np.testing.assert_allclose(
            res.set_fstats[:, k].numpy(), _reduced_model_f(Y, X, cols), rtol=1e-5
        )


@pytest.mark.parametrize("with_r2", [False, True])
def test_bucket_fout_labels_and_stat_codes(tmp_path, with_r2):
    Y, X = _problem(seed=2)
    glt = np.zeros((1, 5))
    glt[0, 2], glt[0, 3] = 1.0, -1.0
    res = fit_glm(
        Y, X, tr=2.0, max_poly_degree=-1, device=CPU, verbose=False,
        task_indices=[2, 3, 4], column_sets=STIM_SETS,
        glt_labels=["AmB"], glt_matrices=[glt],
    )  # fmt: skip
    res.fout = True
    res.stim_fstat_sets = [("A", 0, 1), ("B", 2, 2)]
    contrasts = {"contrast_betas": res.contrast_betas, "contrast_tstats": res.contrast_tstats}
    if with_r2:
        # an optional brick between the stats: the old positional stat tagging
        # shifted every code after it
        contrasts["contrast_r2_partial"] = res.contrast_tstats**2 / (res.contrast_tstats**2 + 1)
    out = write_glm_bucket_as_nifti(
        res, tmp_path / "b.nii.gz", condition_names=["A#0", "B#0", "B#1"],
        contrast_names=["AmB"], contrast_results=contrasts, volume_shape=(2, 2, 2),
    )  # fmt: skip
    img = nib.load(str(out))
    labels = read_brick_labels(img)
    expected = ["Full_Fstat", "A#0_Coef", "A#0_Tstat", "A_Fstat", "B#0_Coef", "B#0_Tstat",
                "B#1_Coef", "B#1_Tstat", "B_Fstat", "AmB#0_Coef", "AmB#0_Tstat", "AmB_Fstat"]  # fmt: skip
    if with_r2:
        expected.append("AmB#0_R2")
    assert labels == expected

    stat = read_brick_stataux(img)
    dof = float(res.dof)
    fitt, fift = 3, 4
    want = {
        0: (fift, (3.0, dof)),
        labels.index("A#0_Tstat"): (fitt, (dof,)),
        labels.index("A_Fstat"): (fift, (1.0, dof)),
        labels.index("B#0_Tstat"): (fitt, (dof,)),
        labels.index("B#1_Tstat"): (fitt, (dof,)),
        labels.index("B_Fstat"): (fift, (2.0, dof)),
        labels.index("AmB#0_Tstat"): (fitt, (dof,)),
        labels.index("AmB_Fstat"): (fift, (1.0, dof)),
    }
    assert stat == want

    data = np.asarray(img.dataobj).reshape(-1, len(labels))
    np.testing.assert_allclose(
        data[:, labels.index("AmB_Fstat")], data[:, labels.index("AmB#0_Tstat")] ** 2, rtol=1e-5
    )
    np.testing.assert_allclose(
        data[:, labels.index("A_Fstat")], data[:, labels.index("A#0_Tstat")] ** 2, rtol=1e-4
    )


def test_bucket_without_fout_is_unchanged(tmp_path):
    Y, X = _problem(seed=3)
    res = fit_glm(
        Y, X, tr=2.0, max_poly_degree=-1, device=CPU, verbose=False,
        task_indices=[2, 3, 4], column_sets=STIM_SETS,
    )  # fmt: skip
    out = write_glm_bucket_as_nifti(
        res, tmp_path / "b.nii.gz", condition_names=["A#0", "B#0", "B#1"], volume_shape=(2, 2, 2)
    )
    assert not any(lab.endswith("_Fstat") and lab != "Full_Fstat"
                   for lab in read_brick_labels(nib.load(str(out))))  # fmt: skip


def _cli_world(d):
    rng = np.random.default_rng(0)
    shape, n_t, tr = (4, 4, 3), 120, 2.0
    mot = np.cumsum(rng.standard_normal(n_t), 0) * 0.3
    mot -= mot.mean()
    data = 100 + rng.normal(0, 1, (*shape, n_t))
    data[:2] += 4.0 * mot  # motion in the first half only
    img = nib.Nifti1Image(data.astype(np.float32), np.eye(4))
    img.header.set_xyzt_units("mm", "sec")
    img.header["pixdim"][4] = tr
    img.to_filename(str(d / "vol.nii"))
    rows = [
        f"{o}\t4\t{'a' if i % 2 else 'b'}\n" for i, o in enumerate(np.arange(4, n_t * tr - 20, 14))
    ]
    (d / "events.tsv").write_text("onset\tduration\ttrial_type\n" + "".join(rows))
    np.savetxt(d / "mot.1D", mot[:, None], fmt="%.6f")
    return d


def test_cli_fout_with_nuisance_summary(tmp_path, monkeypatch):
    import sys

    from fastfuncstuff.cli import reml

    d = _cli_world(tmp_path)
    monkeypatch.chdir(d)
    monkeypatch.setattr(
        sys, "argv",
        ["ffs_reml", "-input", "vol.nii", "-events", "events.tsv", "-polort", "2",
         "-ortvec", "mot.1D", "mot", "-fout", "-Rbuck", "r.nii", "-Obuck", "o.nii",
         "-nuisance_summary", "ns.nii", "-device", "cpu", "-verb", "0"],
    )  # fmt: skip
    reml.main()
    for name in ("r.nii", "o.nii"):
        img = nib.load(str(d / name))
        labels = read_brick_labels(img)
        assert "a_Fstat" in labels and "b_Fstat" in labels, labels
        v = np.asarray(img.dataobj, np.float64).reshape(-1, len(labels))
        for stim in ("a", "b"):  # one column each, so F = t^2
            t = v[:, labels.index(f"{stim}#0_Tstat")]
            np.testing.assert_allclose(v[:, labels.index(f"{stim}_Fstat")], t**2, rtol=1e-3)
    # the stimulus sets lead column_sets; the nuisance summary must still read its own
    ns = nib.load(str(d / "ns.nii"))
    nl = read_brick_labels(ns)
    F = np.asarray(ns.dataobj, np.float64)[..., nl.index("mot_Fstat")]
    assert F[:2].min() > 50 and np.median(F[2:]) < 3
