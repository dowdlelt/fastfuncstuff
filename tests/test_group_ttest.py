"""Group t-tests (stats/group_ttest.py).

Parametric fits are checked against scipy and an explicit lstsq; parity with
3dttest++ itself (labels, dof, values to 1e-7 on all of one/two-sample,
Welch, paired, covariates DIFF/SAME, -toz) was measured on 2026-11-12 with
AFNI on PATH and is not repeated here.  The null shortcut is checked against
refitting the flipped / permuted data from scratch, which is the bug it
could hide.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy import stats

from fastfuncstuff.stats.group_ttest import (
    OlsNull,
    TtestDesign,
    TToZ,
    main_test,
    ols_contrasts,
    run_ttest,
    t_to_z_np,
)

CPU = torch.device("cpu")


def _data(seed=0, na=9, nb=7, v=50):
    rng = np.random.default_rng(seed)
    ya = rng.standard_normal((na, v)) + 0.4
    yb = rng.standard_normal((nb, v)) * 1.5
    return torch.tensor(ya), torch.tensor(yb)


def _by_label(bricks):
    return {b.label: b for b in bricks}


def test_one_and_two_sample_match_scipy():
    ya, yb = _data()
    one = _by_label(run_ttest(TtestDesign(9, label_a="A"), ya))
    np.testing.assert_allclose(one["A_Tstat"].data, stats.ttest_1samp(ya, 0).statistic, rtol=1e-10)
    assert one["A_Tstat"].stat == (3, (8.0,))
    two = _by_label(run_ttest(TtestDesign(9, 7, "A", "B"), ya, yb))
    np.testing.assert_allclose(two["A-B_Tstat"].data, stats.ttest_ind(ya, yb).statistic, rtol=1e-10)
    assert two["A-B_Tstat"].stat == (3, (14.0,))


def test_welch_and_paired_match_scipy():
    ya, yb = _data()
    w = _by_label(run_ttest(TtestDesign(9, 7, "A", "B", unpooled=True), ya, yb))
    ref = stats.ttest_ind(ya, yb, equal_var=False)
    # Welch is reported as z with the same two-sided p.
    z_from_p = stats.norm.isf(ref.pvalue / 2) * np.sign(ref.statistic)
    np.testing.assert_allclose(w["A-B_Zscr"].data, z_from_p, rtol=1e-8)
    ya8 = ya[:7]
    p = _by_label(run_ttest(TtestDesign(7, 7, "A", "B", paired=True), ya8, yb))
    np.testing.assert_allclose(p["A-B_Tstat"].data, stats.ttest_rel(ya8, yb).statistic, rtol=1e-10)


def test_two_sample_covariates_are_separate_slopes_per_set():
    ya, yb = _data(1)
    rng = np.random.default_rng(2)
    ca, cb = rng.standard_normal((9, 2)), rng.standard_normal((7, 2))
    des = TtestDesign(9, 7, "A", "B", cov_a=ca, cov_b=cb, cov_names=("age", "iq"))
    got = _by_label(run_ttest(des, ya, yb))
    assert [b.label for b in run_ttest(des, ya, yb)][:6] == [
        "A-B_mean", "A-B_Tstat", "A-B_age", "A-B_age_Tstat", "A-B_iq", "A-B_iq_Tstat",
    ]  # fmt: skip
    # Explicit: each set centred on its own mean, own intercept and slopes.
    ca_c, cb_c = ca - ca.mean(0), cb - cb.mean(0)
    x = np.zeros((16, 6))
    x[:9, 0], x[:9, 1:3], x[9:, 3], x[9:, 4:6] = 1, ca_c, 1, cb_c
    y = np.vstack([ya.numpy(), yb.numpy()])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    np.testing.assert_allclose(got["A-B_mean"].data, beta[0] - beta[3], atol=1e-10)
    np.testing.assert_allclose(got["A-B_age"].data, beta[1] - beta[4], atol=1e-10)
    assert got["A-B_Tstat"].stat == (3, (10.0,))
    assert got["A_Tstat"].stat == (3, (6.0,))


def test_center_same_uses_the_pooled_mean():
    rng = np.random.default_rng(3)
    ca, cb = rng.standard_normal((5, 1)) + 3, rng.standard_normal((4, 1))
    des = TtestDesign(5, 4, cov_a=ca, cov_b=cb, cov_names=("c",), center="SAME")
    a, b = des.centered_covariates()
    mu = np.vstack([ca, cb]).mean(0)
    np.testing.assert_allclose(a, ca - mu)
    np.testing.assert_allclose(b, cb - mu)


def test_refusals():
    with pytest.raises(ValueError, match="pooled"):
        TtestDesign(4, 4, unpooled=True, cov_a=np.zeros((4, 1)), cov_b=np.zeros((4, 1)),
                    cov_names=("c",))  # fmt: skip
    with pytest.raises(ValueError, match="equal set sizes"):
        TtestDesign(4, 5, paired=True)
    with pytest.raises(ValueError, match="degrees of freedom"):
        ols_contrasts(torch.zeros(2, 3, dtype=torch.float64), np.ones((2, 2)), np.eye(2))


def test_ttoz_table_matches_scipy():
    toz = TToZ(11, CPU)
    t = torch.linspace(-12, 12, 2001)
    np.testing.assert_allclose(toz(t).numpy(), t_to_z_np(t.numpy(), 11), atol=2e-5)


@pytest.mark.parametrize("kind", ["one", "two_perm", "paired", "two_cov"])
def test_null_shortcut_equals_refitting_the_flipped_data(kind):
    ya, yb = _data(4)
    ya, yb = ya.float(), yb.float()
    rng = np.random.default_rng(5)
    if kind == "one":
        des = TtestDesign(9)
    elif kind == "paired":
        des, yb = TtestDesign(7, 7, paired=True), yb[:7]
        ya = ya[:7]
    elif kind == "two_cov":
        des = TtestDesign(9, 7, cov_a=rng.standard_normal((9, 1)), cov_b=rng.standard_normal((7, 1)),
                          cov_names=("c",))  # fmt: skip
    else:
        des = TtestDesign(9, 7)
    y, x, c = main_test(des, ya, None if not des.two_sets else yb)
    null = OlsNull(y, x, c, n_iter=6, seed=1, permute=(kind == "two_perm"))
    got = null.t_maps(0, 6).numpy()
    # Reference: rebuild each null data set and refit from scratch.
    beta = np.linalg.pinv(x) @ y.numpy()
    r = y.numpy() - x @ beta
    for i in range(6):
        ystar = r * null._signs[i][:, None]
        if null._perm is not None:
            ystar = ystar[null._perm[i]]
        fit = ols_contrasts(torch.tensor(ystar, dtype=torch.float64), x, c[None])
        np.testing.assert_allclose(got[i], fit.t[0].numpy(), rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("center", ["DIFF", "SAME", "NONE"])
def test_permutation_null_moves_covariates_with_their_subjects(center):
    """3dttest++ (March 2020 on) permutes the raw covariate columns with the
    data, re-centres within the new sets, then refits; a fixed X is the old
    behaviour this replaces."""
    from fastfuncstuff.stats.group_ttest import t_tests

    ya, yb = _data(9)
    ya, yb = ya.float(), yb.float()
    rng = np.random.default_rng(10)
    ca, cb = rng.standard_normal((9, 2)) + 2, rng.standard_normal((7, 2))
    des = TtestDesign(9, 7, cov_a=ca, cov_b=cb, cov_names=("a", "b"), center=center)
    sp = t_tests(des, ya, yb)[0]
    assert sp.permute and sp.x_of_perm is not None
    null = OlsNull(sp.y, sp.x, sp.c, n_iter=8, seed=2, permute=True, x_of_perm=sp.x_of_perm)
    got = null.t_maps(0, 8).numpy()
    x0 = sp.x
    r = sp.y.numpy() - x0 @ (np.linalg.pinv(x0) @ sp.y.numpy())
    both = np.vstack([ca, cb])
    for i in range(8):
        pi = null._perm[i]
        nca, ncb = both[pi][:9], both[pi][9:]
        if center == "DIFF":
            nca, ncb = nca - nca.mean(0), ncb - ncb.mean(0)
        elif center == "SAME":
            mu = both.mean(0)
            nca, ncb = nca - mu, ncb - mu
        x = np.zeros((16, 6))
        x[:9, 0], x[:9, 1:3], x[9:, 3], x[9:, 4:6] = 1, nca, 1, ncb
        ystar = (r * null._signs[i][:, None])[pi]
        fit = ols_contrasts(torch.tensor(ystar, dtype=torch.float64), x, sp.c[None])
        np.testing.assert_allclose(got[i], fit.t[0].numpy(), rtol=2e-4, atol=2e-4)


def test_permuted_design_with_a_constant_covariate_drops_it():
    """A binary covariate can land all one level in a permuted set; centring
    zeroes it there, and the A-B intercept must still come out as the fit on
    the design without that column."""
    from fastfuncstuff.stats.group_ttest import _per_design_factors

    rng = np.random.default_rng(11)
    x = np.zeros((10, 4))
    x[:5, 0], x[5:, 2] = 1, 1
    x[5:, 3] = rng.standard_normal(5)  # set A's covariate column stays all zero
    c = np.array([1.0, 0, -1.0, 0])
    q, qw, scale = _per_design_factors(x[None], c)
    y = rng.standard_normal((10, 3))
    xr, cr = x[:, [0, 2, 3]], np.array([1.0, -1.0, 0])
    beta = np.linalg.lstsq(xr, y, rcond=None)[0]
    np.testing.assert_allclose(qw[0] @ y, cr @ beta, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(scale[0], np.sqrt(cr @ np.linalg.solve(xr.T @ xr, cr)), rtol=1e-5)
    np.testing.assert_allclose(q[0] @ (q[0].T @ y), xr @ beta, rtol=1e-4, atol=1e-5)


def test_null_is_independent_of_batching():
    ya, _ = _data(6)
    y, x, c = main_test(TtestDesign(9), ya.float(), None)
    null = OlsNull(y, x, c, n_iter=10, seed=3)
    whole = null(0, 10)
    parts = torch.cat([null(0, 3), null(3, 4), null(7, 3)])
    torch.testing.assert_close(whole, parts, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("kind", ["one_cov", "two_cov", "paired"])
def test_per_brick_specs_reproduce_run_ttest(kind):
    from fastfuncstuff.stats.group_ttest import t_tests

    ya, yb = _data(7)
    rng = np.random.default_rng(8)
    if kind == "one_cov":
        des, yb = TtestDesign(9, cov_a=rng.standard_normal((9, 2)), cov_names=("a", "b")), None
    elif kind == "two_cov":
        des = TtestDesign(9, 7, cov_a=rng.standard_normal((9, 1)), cov_b=rng.standard_normal((7, 1)),
                          cov_names=("a",))  # fmt: skip
    else:
        des, ya, yb = TtestDesign(7, 7, paired=True), ya[:7], yb
    bricks = run_ttest(des, ya, yb)
    specs = t_tests(des, ya, yb)
    assert len(specs) * 2 == len(bricks)
    for sp in specs:
        assert bricks[sp.brick].label == sp.label
        fit = ols_contrasts(sp.y, sp.x, sp.c[None])
        np.testing.assert_allclose(fit.t[0], bricks[sp.brick + 1].data, rtol=1e-10)
    y, x, c = main_test(des, ya, yb)
    np.testing.assert_allclose(specs[0].c, c)


def test_reduced_residuals_flip_the_data_like_randomise():
    """One-sample Freedman-Lane: each null map is the t of the sign-flipped data
    itself (randomise -1), not of the data minus its mean (3dttest++)."""
    from fastfuncstuff.stats.group_ttest import OlsNull

    rng = np.random.default_rng(0)
    y = torch.as_tensor(rng.standard_normal((9, 40)) + 0.8, dtype=torch.float32)
    x = np.ones((9, 1))
    for residuals, centre in (("reduced", 0.0), ("full", y.mean(0))):
        null = OlsNull(y, x, np.array([1.0]), n_iter=5, seed=3, residuals=residuals)
        t = null.t_maps(0, 5).numpy()
        for i in range(5):
            flipped = null._signs[i][:, None] * (y - centre).numpy()
            np.testing.assert_allclose(t[i], stats.ttest_1samp(flipped, 0).statistic,
                                       rtol=2e-4, atol=2e-5)  # fmt: skip


def test_reduced_residuals_keep_the_covariate_fit_out():
    # With a covariate, the reduced model is the covariate alone: its residuals are
    # orthogonal to it but still carry the tested intercept.
    from fastfuncstuff.stats.group_ttest import OlsNull

    rng = np.random.default_rng(1)
    age = rng.standard_normal(12)
    y = torch.as_tensor(
        2.0 + 1.5 * age[:, None] + rng.standard_normal((12, 30)), dtype=torch.float32
    )
    x = np.column_stack([np.ones(12), age - age.mean()])
    r = OlsNull(y, x, np.array([1.0, 0.0]), n_iter=2, residuals="reduced")._r.numpy()
    np.testing.assert_allclose((age - age.mean()) @ r, 0, atol=1e-3)
    assert np.all(np.abs(r.mean(0) - 2.0) < 1.0)
