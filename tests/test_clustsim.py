"""Tests for the 3dClustSim-style Monte-Carlo cluster null (stats/clustsim.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from fastfuncstuff.stats.clustsim import (
    ACF,
    DEFAULT_CS_ATHR,
    DEFAULT_CS_PTHR,
    LOTS_ATHR,
    NullFieldSimulator,
    acf_fwhm,
    acf_rfunc,
    acf_rfunc_inv,
    gumbel_extent_table,
    next_fft_size,
    random_field_grid,
    simulate_cluster_null,
    zthresholds,
)


def _ball_mask(nx=32, ny=32, nz=24):
    g = [(np.arange(n) - (n - 1) / 2) / ((n - 1) / 2) for n in (nx, ny, nz)]
    gx, gy, gz = np.meshgrid(*g, indexing="ij")
    return (gx**2 + gy**2 + gz**2) < 0.85**2


# ---------------------------------------------------------------------------
# ACF model
# ---------------------------------------------------------------------------


def test_acf_rejects_out_of_range_parameters():
    with pytest.raises(ValueError):
        ACF(a=1.5, b=2.0, c=3.0)
    with pytest.raises(ValueError):
        ACF(a=0.5, b=0.0, c=3.0)
    with pytest.raises(ValueError):
        ACF(a=0.5, b=2.0, c=-1.0)


def test_pure_gaussian_acf_fwhm_is_analytic():
    """a=1 reduces to exp(-r²/2b²), whose half-max radius is b·√(2ln2)."""
    acf = ACF(a=1.0, b=3.0, c=1.0)
    assert acf_fwhm(acf) == pytest.approx(2.0 * 3.0 * math.sqrt(2.0 * math.log(2.0)), rel=1e-4)


def test_rfunc_inv_inverts_rfunc():
    acf = ACF(a=0.6, b=3.0, c=5.0)
    for val in (0.8, 0.5, 0.2, 0.02):
        r = acf_rfunc_inv(val, acf)
        assert acf_rfunc(r, acf) == pytest.approx(val, abs=1e-6)


def test_from_fwhm_recovers_the_requested_smoothness():
    """Blurring white noise to FWHM f leaves an ACF of FWHM f·√2."""
    assert acf_fwhm(ACF.from_fwhm(6.0)) == pytest.approx(6.0 * math.sqrt(2.0), rel=1e-4)


# ---------------------------------------------------------------------------
# Simulation grid
# ---------------------------------------------------------------------------


def test_next_fft_size_is_afni_one35():
    for n in range(1, 400):
        v = next_fft_size(n)
        assert v >= n
        m = v
        for f in (3, 5):
            if m % f == 0:
                m //= f  # at most one factor of 3 and one of 5
        assert m & (m - 1) == 0, f"next_fft_size({n})={v} is not 2^p·3^q·5^r with q,r<=1"


def test_grid_matches_afni_reported_padding():
    """3dClustSim on this case prints '64x64x40 pads to 80x80x60'."""
    acf = ACF(a=0.6, b=3.0, c=5.0)
    assert random_field_grid((64, 64, 40), (2.5, 2.5, 2.5), acf) == (80, 80, 60)
    # ... and the ACF's own FWHM, which AFNI prints as 7.03.
    assert acf_fwhm(acf) == pytest.approx(7.03, abs=0.01)


def test_grid_floor_of_16_voxels():
    acf = ACF(a=1.0, b=0.5, c=0.5)
    assert min(random_field_grid((4, 4, 4), (3.0, 3.0, 3.0), acf)) >= 16


# ---------------------------------------------------------------------------
# Field generation
# ---------------------------------------------------------------------------


def test_generated_fields_are_unit_variance_and_zero_mean():
    mask = _ball_mask()
    sim = NullFieldSimulator(
        mask, (3.0, 3.0, 3.0), ACF(0.5, 3.0, 4.0), device=torch.device("cpu"), seed=0
    )
    f = sim.generate(64)
    assert f.shape == (64, int(mask.sum()))
    # Normalisation is over the whole cropped grid, so the in-mask sd only has
    # to be close to 1, not exactly 1.
    assert float(f.std()) == pytest.approx(1.0, abs=0.05)
    assert float(f.mean()) == pytest.approx(0.0, abs=0.05)


def test_generated_field_has_the_requested_acf():
    """Round-trip through our own 3dFWHMx port: ask for an ACF, get it back."""
    from fastfuncstuff.stats.fwhmx import estimate_fwhmx_run

    mask = _ball_mask(48, 48, 32)
    vox = (2.5, 2.5, 2.5)
    truth = ACF(0.6, 3.0, 5.0)
    sim = NullFieldSimulator(mask, vox, truth, device=torch.device("cpu"), seed=3)
    fields = sim.generate(96).T.contiguous()
    est = estimate_fwhmx_run(
        fields,
        torch.from_numpy(mask),
        mask.shape,
        vox,
        device=torch.device("cpu"),
        progress=False,
    )
    assert est.fwhm == pytest.approx(acf_fwhm(truth), rel=0.06)
    assert est.a == pytest.approx(truth.a, abs=0.08)
    assert est.b == pytest.approx(truth.b, rel=0.15)


_UNIT_ACF = ACF(0.963155, 1.5763, 10.1583)  # ds000030 bench unit, 3x3x4 mm, b under a voxel


def _lag_r(fields: np.ndarray, axis: int, lag: int) -> float:
    a = np.take(fields, range(fields.shape[axis] - lag), axis=axis)
    b = np.take(fields, range(lag, fields.shape[axis]), axis=axis)
    return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))


def test_afni_recipe_leaves_the_nyquist_band_unfilled():
    from fastfuncstuff.stats.clustsim import make_radial_weight

    grid = (80, 80, 40)
    cpu = torch.device("cpu")
    exact = make_radial_weight(grid, (3.0, 3.0, 4.0), _UNIT_ACF, device=cpu)
    afni = make_radial_weight(grid, (3.0, 3.0, 4.0), _UNIT_ACF, device=cpu, recipe="afni")
    for ax, n in enumerate(grid):
        h = n // 2
        band = afni.select(ax, h - 1), afni.select(ax, h), afni.select(ax, h + 1)
        assert all(float(p.abs().max()) == 0.0 for p in band)
        assert float(afni.select(ax, h - 2).abs().max()) > 0
        assert float(exact.select(ax, h - 1).abs().max()) > 0
    with pytest.raises(ValueError):
        make_radial_weight(grid, (3.0, 3.0, 4.0), _UNIT_ACF, device=cpu, recipe="spm")


def test_recipes_reproduce_the_acf_and_3dclustsim_fields():
    """ffs fields carry the requested ACF; afni fields carry 3dClustSim's.

    The 3dClustSim numbers were measured on 200 of its own fields (-ssave:blurred) for this
    ACF on a 64x64x34 grid of 3x3x4 mm voxels; they oscillate because of its unfilled band.
    """
    shape, vox = (64, 64, 34), (3.0, 3.0, 4.0)
    full = np.ones(shape, dtype=bool)
    lags = {}
    for recipe in ("ffs", "afni"):
        sim = NullFieldSimulator(
            full, vox, _UNIT_ACF, device=torch.device("cpu"), seed=1, recipe=recipe
        )
        f = sim.generate(200).numpy().reshape(200, *shape)
        lags[recipe] = [_lag_r(f, ax, k) for ax in (1, 3) for k in (1, 2, 3)]
    target = [float(acf_rfunc(k * d, _UNIT_ACF)) for d in (3.0, 4.0) for k in (1, 2, 3)]
    afni_measured = [0.2166, -0.0016, 0.0417, 0.1402, -0.0509, 0.0787]
    assert lags["ffs"] == pytest.approx(target, abs=0.006)
    assert lags["afni"] == pytest.approx(afni_measured, abs=0.006)


def test_odd_field_count_is_supported():
    """Fields come in pairs (real/imag); an odd request must not over-return."""
    mask = _ball_mask(24, 24, 16)
    sim = NullFieldSimulator(
        mask, (3.0, 3.0, 3.0), ACF(1.0, 2.0, 1.0), device=torch.device("cpu"), seed=1
    )
    assert sim.generate(7).shape[0] == 7


def test_paired_fields_are_independent():
    """Real and imaginary halves of one transform must not be correlated."""
    mask = _ball_mask(32, 32, 24)
    sim = NullFieldSimulator(
        mask, (3.0, 3.0, 3.0), ACF(0.5, 3.0, 4.0), device=torch.device("cpu"), seed=5
    )
    f = sim.generate(64).numpy()
    r = [np.corrcoef(f[i], f[i + 1])[0, 1] for i in range(0, 64, 2)]
    assert abs(float(np.mean(r))) < 0.05


# ---------------------------------------------------------------------------
# Thresholds and the alpha table
# ---------------------------------------------------------------------------


def test_zthresholds_split_the_tail_for_two_sided():
    z = zthresholds((0.05, 0.01), ("1-sided", "2-sided", "bi-sided"))
    assert z["1-sided"][0] == pytest.approx(1.6448536, abs=1e-5)
    # 2-sided and bi-sided cut at p/2 — they differ in whether opposite-sign
    # voxels may join a cluster, not in where the threshold sits.
    assert z["2-sided"][0] == pytest.approx(1.959964, abs=1e-5)
    np.testing.assert_allclose(z["2-sided"], z["bi-sided"])


def test_gumbel_table_brackets_the_empirical_survival_function():
    """A null whose max is always exactly 10 must threshold at ~10."""
    n = 1000
    sizes = np.full((n, 1), 10, dtype=np.int64)
    tab = gumbel_extent_table(sizes, (0.05,), n)
    assert 10.0 <= tab[0, 0] <= 11.0


def test_gumbel_table_is_monotone_in_both_axes():
    rng = np.random.default_rng(0)
    # Two pthr columns: the looser one yields systematically larger clusters.
    sizes = np.stack([rng.poisson(60, size=4000), rng.poisson(12, size=4000)], axis=1).astype(
        np.int64
    )
    tab = gumbel_extent_table(sizes, DEFAULT_CS_ATHR, 4000)
    # Stricter alpha => larger required cluster.
    assert np.all(np.diff(tab, axis=1) > 0)
    # Tighter pthr => smaller required cluster.
    assert np.all(tab[0] > tab[1])


def test_gumbel_table_handles_a_null_that_never_survives():
    """No suprathreshold voxel anywhere: any cluster at all is significant."""
    tab = gumbel_extent_table(np.zeros((500, 1), dtype=np.int64), (0.05,), 500)
    assert tab[0, 0] == 1.0


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------


def test_simulate_cluster_null_shapes_and_ordering():
    mask = _ball_mask(32, 32, 24)
    null = simulate_cluster_null(
        mask,
        (3.0, 3.0, 3.0),
        ACF(0.5, 3.0, 4.0),
        n_iter=64,
        nns=(1, 3),
        sideds=("1-sided", "2-sided"),
        device=torch.device("cpu"),
        n_jobs=1,
        seed=2,
        verbose=False,
    )
    for key in (("1-sided", 1), ("1-sided", 3), ("2-sided", 1), ("2-sided", 3)):
        ext = null.max_extent[key]
        assert ext.shape == (64, len(DEFAULT_CS_PTHR))
        # Columns are in the caller's pthr order (loosest first), and a looser
        # threshold can never yield a smaller max cluster.
        assert np.all(np.diff(ext, axis=1) <= 0)
    # NN3 is a superset of NN1's connectivity, so its clusters are never smaller.
    assert np.all(null.max_extent[("1-sided", 3)] >= null.max_extent[("1-sided", 1)])


def test_parallel_and_serial_drivers_agree():
    """The worker pool must not reorder or drop iterations."""
    mask = _ball_mask(24, 24, 16)
    kw = dict(
        n_iter=48,
        nns=(1,),
        sideds=("1-sided",),
        pthr=(0.01, 0.001),
        device=torch.device("cpu"),
        seed=11,
        verbose=False,
    )
    a = simulate_cluster_null(mask, (3.0, 3.0, 3.0), ACF(0.5, 3.0, 4.0), n_jobs=1, **kw)
    b = simulate_cluster_null(mask, (3.0, 3.0, 3.0), ACF(0.5, 3.0, 4.0), n_jobs=3, **kw)
    np.testing.assert_array_equal(a.max_extent[("1-sided", 1)], b.max_extent[("1-sided", 1)])


def test_gumbel_table_is_forced_monotone():
    """Monte-Carlo noise can invert two adjacent cells; AFNI edits those out."""
    rng = np.random.default_rng(3)
    # Deliberately noisy: only 200 iterations over 3 nearly-identical columns.
    sizes = rng.poisson(20, size=(200, 3)).astype(np.int64)
    tab = gumbel_extent_table(sizes, LOTS_ATHR, 200)
    assert np.all(np.diff(tab, axis=1) >= 0), "row must not decrease as athr tightens"
    assert np.all(np.diff(tab, axis=0) <= 0), "column must not increase as pthr tightens"


def test_nodec_rounds_up_before_the_table_is_read():
    """-nodec must reach the NIML table too, not just the .1D formatting."""
    rng = np.random.default_rng(4)
    sizes = rng.poisson(40, size=(2000, 2)).astype(np.int64)
    plain = gumbel_extent_table(sizes, DEFAULT_CS_ATHR, 2000)
    rounded = gumbel_extent_table(sizes, DEFAULT_CS_ATHR, 2000, nodec=True)
    assert np.all(rounded == np.floor(plain + 0.951))
    assert np.all(rounded == np.round(rounded))


@pytest.mark.slow  # 23s
def test_reml_clustsim_attaches_tables_and_survives_adjust_dof(tmp_path):
    """`ffs_reml -clustsim` puts AFNI-readable cluster tables in its own bucket.

    The ordering is the load-bearing part: -adjust_dof rewrites the bucket file
    wholesale and does NOT carry the AFNI_CLUSTSIM_* attributes across, so tables
    injected before it would be written straight back out of existence. This
    asserts both flags together leave the tables in place.
    """
    import re
    import subprocess
    import sys

    import nibabel as nib
    import numpy as np

    rng = np.random.default_rng(3)
    bold = tmp_path / "run1.nii.gz"
    nib.Nifti1Image(
        (rng.normal(0, 1, (16, 16, 12, 60)) + 100).astype(np.float32), np.diag([3, 3, 3, 1])
    ).to_filename(bold)
    mask = tmp_path / "mask.nii.gz"
    m = np.zeros((16, 16, 12), np.uint8)
    m[3:13, 3:13, 2:10] = 1
    nib.Nifti1Image(m, np.diag([3, 3, 3, 1])).to_filename(mask)
    ev = tmp_path / "ev.tsv"
    ev.write_text("onset\tduration\ttrial_type\n6\t3\ta\n30\t3\ta\n54\t3\tb\n78\t3\tb\n")

    def clustsim_attrs(path):
        txt = "".join(
            e.get_content().decode("utf-8", "replace")
            for e in nib.load(str(path)).header.extensions
        )
        return sorted(set(re.findall(r"AFNI_CLUSTSIM_\w+", txt)))

    def run(out, *extra):
        res = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "fastfuncstuff.cli.reml",
                "-input",
                str(bold),
                "-events",
                str(ev),
                "-TR",
                "1.5",
                "-mask",
                str(mask),
                "-Rbuck",
                str(out),
                "-tout",
                "-fout",
                "-do_scale",
                "-clustsim",
                "-clustsim_niter",
                "200",
                "-device",
                "cpu",
                *extra,
            ],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            cwd=tmp_path,
        )
        assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
        return res

    plain = tmp_path / "stats.nii.gz"
    run(plain)
    attrs = clustsim_attrs(plain)
    assert "AFNI_CLUSTSIM_MASK" in attrs
    # Every NN x sidedness the defaults ask for.
    for nn in (1, 2, 3):
        for sided in ("1sided", "2sided", "bisided"):
            assert f"AFNI_CLUSTSIM_NN{nn}_{sided}" in attrs

    # -clustsim needs no -save_acf: it turns the residual ACF path on itself.
    assert not list(tmp_path.glob("*.blur_est_*"))

    # The twenty side files live in their own directory. They share the bucket's
    # stem, so left loose they bury it -- and make it a tab-completion neighbour
    # of theirs, which is how a bucket gets passed to concalc as -rvar.
    side = tmp_path / "stats_clustsim"
    assert side.is_dir()
    assert len(list(side.glob("*.niml"))) == 9  # 3 NN x 3 sidedness
    assert len(list(side.glob("*.1D"))) == 9
    assert (side / "stats.mask").is_file()
    assert not list(tmp_path.glob("*.niml")), "side files must not sit beside the bucket"
    assert sorted(p.name for p in tmp_path.glob("stats*")) == [
        "stats.json",
        "stats.nii.gz",
        "stats_clustsim",
        "stats_ffsremlvar.nii.gz",
    ]

    # ... and the tables outlive the dof rewrite, which is what the ordering buys.
    adjusted = tmp_path / "s2.nii.gz"
    run(adjusted, "-adjust_dof", "5")
    assert clustsim_attrs(adjusted) == attrs


# ---------------------------------------------------------------------------
# The residual null
# ---------------------------------------------------------------------------


def _two_sided_field(rng, shape, mask, n):
    """Null fields rough on one side (sigma 1 voxel) and smooth on the other (3)."""
    from scipy.ndimage import gaussian_filter

    half = shape[0] // 2
    out = []
    for _ in range(n):
        w = rng.normal(size=shape)
        r = gaussian_filter(w, 1.0, mode="wrap")
        s = gaussian_filter(w, 3.0, mode="wrap")
        f = np.concatenate([r[:half] / r[:half].std(), s[half:] / s[half:].std()], 0)
        out.append(f[mask])
    return np.stack(out, 1)


def test_residual_null_has_unit_variance_and_the_residual_correlation():
    from fastfuncstuff.stats.clustsim import ResidualNull

    rng = np.random.default_rng(0)
    shape = (16, 12, 10)
    mask = np.ones(shape, bool)
    e = _two_sided_field(rng, shape, mask, 200) * rng.uniform(0.5, 3.0, size=(mask.sum(), 1))
    null = ResidualNull(mask, e, seed=1)
    f = null.generate(4000).numpy()  # (n, n_mask)
    # whatever each voxel's scale; the worst of 1920 sample variances at n=4000 sits ~4 SD
    np.testing.assert_allclose(f.var(0), 1.0, atol=0.1)
    ec = e - e.mean(1, keepdims=True)
    ec /= np.linalg.norm(ec, axis=1, keepdims=True)
    i, j = 5, 6  # neighbours along the last axis, on the rough side
    np.testing.assert_allclose(np.corrcoef(f[:, i], f[:, j])[0, 1], ec[i] @ ec[j], atol=0.04)
    v = null.sample(3)  # the surface interface: (V, n), zero outside the mask
    assert v.shape == (mask.size, 3)


@pytest.mark.slow
def test_residual_null_table_holds_its_false_positive_rate_where_one_acf_cannot():
    # Measured once at full size: FWER 0.050 (residual) vs 0.171 (global ACF).
    from scipy.ndimage import label

    from fastfuncstuff.stats.clustsim import ResidualNull
    from fastfuncstuff.stats.fwhmx import estimate_fwhmx_run

    rng = np.random.default_rng(0)
    shape, vox = (40, 32, 24), (2.0, 2.0, 2.0)
    mask = np.ones(shape, bool)
    mask[[0, -1]] = mask[:, [0, -1]] = mask[:, :, [0, -1]] = False
    e = _two_sided_field(rng, shape, mask, 300)
    # batch pinned and BOTH simulators seeded, or this test is a lottery: the
    # automatic batch size is read from FREE memory (so it moves with whatever
    # else is on the box), and an unseeded ResidualNull drew from entropy --
    # which is how a 0.0867 FPR got past the 0.085 bound on one parallel run
    # while passing serially. A seed on simulate_cluster_null is NOT enough:
    # it only reaches the simulator it constructs itself, and this call passes
    # its own.
    kw = dict(n_iter=1000, pthr=(0.001,), athr=(0.05,), nns=(1,), sideds=("1-sided",),
              n_jobs=4, batch=250, verbose=False)  # fmt: skip
    null_r = simulate_cluster_null(mask, vox, None, simulator=ResidualNull(mask, e, seed=0), **kw)
    est = estimate_fwhmx_run(
        torch.as_tensor(e.astype(np.float32)), torch.as_tensor(mask), shape, vox,
        unif=True, unif_scale="sd", progress=False,
    )  # fmt: skip
    null_a = simulate_cluster_null(mask, vox, ACF(est.a, est.b, est.c), seed=1, **kw)
    k_r = gumbel_extent_table(null_r.max_extent[("1-sided", 1)], (0.05,), 1000)[0, 0]
    k_a = gumbel_extent_table(null_a.max_extent[("1-sided", 1)], (0.05,), 1000)[0, 0]
    z = zthresholds((0.001,), ("1-sided",))["1-sided"][0]
    fresh = _two_sided_field(rng, shape, mask, 600)
    hits_r = hits_a = 0
    for i in range(fresh.shape[1]):
        vol = np.zeros(shape)
        vol[mask] = fresh[:, i]
        lab, n = label(vol > z)
        big = np.bincount(lab.ravel())[1:].max() if n else 0
        hits_r += big >= k_r
        hits_a += big >= k_a
    assert 0.02 < hits_r / 600 < 0.085
    assert hits_a / 600 > 0.10


def test_mps_null_batches_stay_under_the_verified_size(monkeypatch):
    """Metal returned wrong null maps, silently, for 239k-voxel batches above ~512 maps
    (tables ~50% small); free memory alone planned 2220."""
    import types

    import numpy as np
    import torch

    import fastfuncstuff.memory as M
    from fastfuncstuff.stats.clustsim import MPS_MAX_BATCH_ELEMENTS, _plan_batch

    monkeypatch.setattr(M, "get_available_memory", lambda device: 64 * 1024**3)
    mask = np.ones(238823, bool)
    sim = types.SimpleNamespace(
        device=torch.device("mps"), mask=mask, bytes_per_field=lambda: 40 * mask.size
    )
    n = _plan_batch(sim, 10000)
    assert n * mask.size <= MPS_MAX_BATCH_ELEMENTS and n >= 128
    sim.device = torch.device("cpu")
    on_cpu = _plan_batch(sim, 10000)
    assert on_cpu * sim.bytes_per_field() <= 2**30
    # A seed reproduces a table only at one batch size, so free memory must not set it.
    monkeypatch.setattr(M, "get_available_memory", lambda device: 8 * 1024**3)
    assert _plan_batch(sim, 10000) == on_cpu


def test_ols_null_memory_estimate_covers_t_to_z():
    """The OLS null's peak is ~40 bytes per voxel per map (t, then t->z); 16 sized
    batches 2.5x too big."""
    import numpy as np
    import torch

    from fastfuncstuff.stats.group_ttest import OlsNull

    y = torch.randn(16, 1000)
    nl = OlsNull(y, np.ones((16, 1)), np.ones(1), n_iter=4, seed=0)
    assert nl.bytes_per_map() >= 40 * 1000
