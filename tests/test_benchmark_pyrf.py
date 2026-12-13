"""pyrf check: aperture recipes, voxel groups, and the independent CSS evaluator."""

from __future__ import annotations

import numpy as np
import pytest

from fastfuncstuff.benchmark import census
from fastfuncstuff.benchmark import prf_evaluator as ev
from fastfuncstuff.benchmark.checks.base import NotApplicableError
from fastfuncstuff.benchmark.checks.pyrf import (
    GROUP_CAP,
    GROUPS,
    aperture_rels,
    group_metrics,
    run_aperture_rel,
    sample_groups,
    write_stable_mat,
)


def test_matlab_driver_accepts_symlink_and_rejects_shadow(tmp_path):
    import os
    import subprocess

    from fastfuncstuff.benchmark.checks.pyrf import DRIVER_M

    matlab = os.environ.get("FFS_MATLAB")
    if not matlab:
        pytest.skip("set FFS_MATLAB to exercise the MATLAB path guard")
    toolbox = tmp_path / "analyzePRF"
    (toolbox / "utilities").mkdir(parents=True)
    (toolbox / "analyzePRF.m").touch()
    (toolbox / "utilities/posrect.m").write_text("function y=posrect(x)\ny=x;\nend\n")
    alias = tmp_path / "alias"
    alias.symlink_to(toolbox, target_is_directory=True)
    # Stop at load(), before the driver can launch a parallel pool.
    (tmp_path / "check_paths.m").write_text("""
        addpath(getenv('DRIVER_DIR'));
        try
            run_analyzeprf('missing_sentinel.mat', 'unused.mat', 1);
            error('Expected a missing input');
        catch err
            assert(contains(err.message, 'missing_sentinel.mat'), err.message);
        end
        copyfile(which('posrect'), fullfile(pwd, 'posrect.m'));
        rehash;
        try
            run_analyzeprf('missing_sentinel.mat', 'unused.mat', 1);
            error('Expected a shadowing error');
        catch err
            assert(contains(err.message, 'posrect shadowed:'), err.message);
        end
    """)
    subprocess.run(
        [matlab, "-singleCompThread", "-batch", "check_paths"],
        cwd=tmp_path,
        env={**os.environ, "ANALYZEPRF_DIR": str(alias), "DRIVER_DIR": str(DRIVER_M.parent)},
        check=True,
        timeout=90,
    )


def _bar_apertures(size=24, frames=40, n_runs=2):
    """Different sweeps per run (horizontal, then vertical bars), as in ds004496."""
    runs = []
    for r in range(n_runs):
        a = np.zeros((size, size, frames), np.float32)
        for t in range(frames):
            pos = (t * size) // frames
            if r % 2 == 0:
                a[:, pos : pos + 3, t] = 1
            else:
                a[pos : pos + 3, :, t] = 1
        runs.append(a)
    return runs


def _hrf(n=12):
    t = np.arange(n, dtype=np.float64)
    h = t**5 * np.exp(-t)
    return h / h.sum()


def test_evaluator_scores_the_generating_parameters_best():
    aps = _bar_apertures()
    hrf = _hrf()
    truth = np.array([[8.0, 15.0, 2.5, 0.5], [16.0, 6.0, 4.0, 0.3]])
    pred = ev.css_predict(truth, aps, hrf)
    rng = np.random.default_rng(0)
    drift = np.linspace(0, 1, pred.shape[1])[None] * 3.0
    data = 1000 + 5 * pred + drift + rng.normal(0, 1e-3, pred.shape)
    r2_true = ev.score_params(truth, data, aps, hrf, degree=1)
    assert np.all(r2_true > 99.9)
    moved = truth + np.array([[2.0, -2.0, 0.0, 0.0], [0.0, 0.0, 1.5, 0.0]])
    assert np.all(ev.score_params(moved, data, aps, hrf, degree=1) < r2_true - 1)
    # a non-finite parameter is reported, not silently scored
    bad = truth.copy()
    bad[1, 2] = np.nan
    assert np.isnan(ev.score_params(bad, data, aps, hrf, degree=1)[1])


def test_polydeg_rounds_halves_up_like_matlab():
    # 150 volumes at TR 2 = 2.5 run minutes / 2... analyzePRF's round(300/60/2) = 3, not
    # Python's round(2.5) = 2: a mismatch here hands the two tools different drift models.
    assert ev.analyzeprf_polydeg(150, 2.0) == 3
    assert ev.analyzeprf_polydeg(192, 1.0) == 2
    assert ev.matlab_round(-2.5) == -3


def test_ffs_centre_and_vertical_sign():
    raw = ev.ffs_to_raw(np.array([0.0, 3.0]), np.array([0.0, 2.0]), np.ones(2), np.ones(2), 100)
    assert raw[0, :2].tolist() == [50.5, 50.5]
    # y up in the visual field is toward row 1 (analyzePRF's atan2((1+res)/2 - R, ...))
    assert raw[1, 0] == 48.5 and raw[1, 1] == 53.5


def _name(rel):
    nm = census.parse_name(rel)
    assert nm is not None
    return nm


def test_aperture_recipes(tmp_path):
    nm = _name("sub-01/ses-prf/func/sub-01_ses-prf_task-prf_run-02_bold.nii.gz")
    per_run = {"variable": "stimulus", "file": "derivatives/ap/sub-{sub}_run-{run}_aperture.mat"}
    assert run_aperture_rel(per_run, nm, None) == "derivatives/ap/sub-01_run-02_aperture.mat"
    assert aperture_rels(per_run, [nm]) == ["derivatives/ap/sub-01_run-02_aperture.mat"]

    by_events = {"variable": "stim", "files": ["stimuli/prf/A.mat", "stimuli/prf/B.mat"],
                 "events_column": "condition", "events_prefix": "stimuli/"}  # fmt: skip
    evf = tmp_path / "e.tsv"
    evf.write_text("onset\tduration\tcondition\n0\t75\tprf/B.mat\n75\t150\tprf/B.mat\n")
    assert run_aperture_rel(by_events, nm, evf) == "stimuli/prf/B.mat"
    evf.write_text("onset\tduration\tcondition\n0\t75\tprf/A.mat\n75\t150\tprf/B.mat\n")
    with pytest.raises(NotApplicableError, match="names"):
        run_aperture_rel(by_events, nm, evf)
    with pytest.raises(NotApplicableError, match="events"):
        run_aperture_rel(by_events, nm, None)


def test_groups_follow_screen_bands_inside_the_brain():
    rng = np.random.default_rng(1)
    screen = rng.uniform(-0.3, 0.6, size=(40, 40, 30))
    screen[0, 0, 0] = np.nan
    brain = np.ones(screen.shape, bool)
    brain[:, :, :5] = False
    labels = sample_groups(screen, brain, seed=7)
    assert np.all(labels[~brain] == 0) and labels[0, 0, 0] == 0
    core, edge, null = (labels == GROUPS[g] for g in ("core", "edge", "null"))
    assert np.all(screen[core] > 0.1)
    assert np.all((screen[edge] > -0.05) & (screen[edge] <= 0.1))
    assert np.all(screen[null] <= -0.05)
    for g, m in (("core", core), ("edge", edge), ("null", null)):
        assert m.sum() == GROUP_CAP[g]  # every band here is bigger than its cap
    # edge takes the band's voxels nearest the core threshold, not a random draw
    band = brain & (screen > -0.05) & (screen <= 0.1)
    assert screen[edge].min() >= screen[band & ~edge].max()
    # the same unit draws the same voxels on any host
    assert np.array_equal(labels, sample_groups(screen, brain, seed=7))
    assert not np.array_equal(labels, sample_groups(screen, brain, seed=8))


def test_group_metrics_separate_the_groups():
    labels = np.array([1] * 20 + [2] * 20)
    r2_ref = np.full(40, 50.0)
    r2_ffs = r2_ref.copy()
    r2_ffs[20:30] -= 5  # half the edge group: ffs worse by 5 points
    ang = np.linspace(0, 350, 40)
    pos = np.linspace(1, 20, 40)
    fin = np.ones(40, bool)
    ffs = {"angle": ang, "eccentricity": pos, "rfsize": pos, "finite": fin}
    ref = {"angle": ang, "eccentricity": pos, "rfsize": pos, "finite": fin.copy()}
    ref["finite"][0] = False
    m = group_metrics(labels, r2_ffs, r2_ref, ffs, ref)
    assert m["ffs_worse_core"] == 0 and m["ffs_worse3_edge"] == 0.5
    assert m["ffs_net_worse_edge"] == 0.5  # 5 points is past the 1 + 5% x 50 = 3.5 tie

    assert m["nonfinite_ref_core"] == 1 and m["nonfinite_ffs_core"] == 0
    assert "expt_floor_ffs_core" not in m  # only reported when exponents are given
    ffs["exponent"] = np.r_[np.full(5, 0.001), np.full(35, 0.5)]
    ref["exponent"] = np.r_[np.full(5, 0.001), np.full(35, 0.5)]  # analyzePRF expt, posrect'd
    ffs["converged"] = np.r_[np.zeros(20), np.ones(20)]
    m = group_metrics(labels, r2_ffs, r2_ref, ffs, ref)
    assert m["expt_floor_ffs_core"] == m["expt_floor_ref_core"] == 0.25
    assert m["expt_floor_ffs_edge"] == 0 and m["converged_ffs_core"] == 0
    assert m["converged_ffs_edge"] == 1
    assert m["ang_circ_r_core"] == pytest.approx(1.0)
    assert m["n_null"] == 0 and m["dr2_median_null"] is None


def test_stable_mat_keeps_bytes_only_for_the_same_data(tmp_path):
    p = tmp_path / "in.mat"
    write_stable_mat(p, {"x": np.arange(5.0)})
    first = p.read_bytes()
    write_stable_mat(p, {"x": np.arange(5.0)})
    assert p.read_bytes() == first  # header time would otherwise change the store key
    write_stable_mat(p, {"x": np.arange(6.0)})  # new voxels must reach analyzePRF
    assert p.read_bytes() != first and not (tmp_path / "in.mat.tmp").exists()


def test_net_worse_is_symmetric_and_scales_the_tie():
    labels = np.ones(40, int)
    r2_ref = np.full(40, 40.0)
    r2_ffs = r2_ref.copy()
    r2_ffs[:10] -= 5  # ten losses past the 3-point tie at R2 40
    r2_ffs[10:20] += 5  # ten wins: they cancel
    fin = np.ones(40, bool)
    par = {"angle": np.zeros(40), "eccentricity": np.ones(40), "rfsize": np.ones(40), "finite": fin}
    m = group_metrics(labels, r2_ffs, r2_ref, par, dict(par))
    assert m["ffs_worse_core"] == 0.25 and m["ffs_net_worse_core"] == 0
    r2_ffs[10:20] = 40 - 2.5  # inside the tie at R2 40, though past the old 0.5-point line
    m = group_metrics(labels, r2_ffs, r2_ref, par, dict(par))
    assert m["ffs_net_worse_core"] == 0.25 and m["ffs_worse_core"] == 0.5
