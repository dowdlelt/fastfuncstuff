"""Pure helpers of the nordic, fc and segment benchmark checks (no tools run)."""

from __future__ import annotations

import numpy as np
import pytest


def test_grid_rois_tile_the_mask_and_drop_slivers():
    from fastfuncstuff.benchmark.checks.fc import MIN_ROI_VOXELS, grid_rois

    mask = np.zeros((40, 40, 20), bool)
    mask[5:35, 5:35, 2:18] = True
    rois = grid_rois(mask, (3.0, 3.0, 3.0), cube_mm=15.0)
    assert (rois[~mask] == 0).all()
    ids, counts = np.unique(rois[rois > 0], return_counts=True)
    assert ids.tolist() == list(range(1, ids.size + 1))  # renumbered 1..K
    assert counts.min() >= MIN_ROI_VOXELS
    assert counts.max() <= 5 * 5 * 5  # a 15 mm cube at 3 mm
    assert ids.size > 10


def test_read_netcc_picks_the_named_block(tmp_path):
    from fastfuncstuff.benchmark.checks.fc import matrix_agreement, read_netcc

    p = tmp_path / "x.netcc"
    p.write_text(
        "# 2  # N_ROI\n# 2  # N_NETMATS\n# WITH_ROI_LABELS\n  1  2\n# CC\n"
        " 1.0000 0.2500\n 0.2500 1.0000\n# FZ\n 4.0000 0.2554\n 0.2554 4.0000\n"
    )
    cc, fz = read_netcc(p), read_netcc(p, "FZ")
    assert cc.tolist() == [[1.0, 0.25], [0.25, 1.0]]
    assert abs(fz[0, 1] - 0.2554) < 1e-9
    a = np.array([[1, 0.2, 0.3], [0.2, 1, 0.4], [0.3, 0.4, 1]])
    assert matrix_agreement(a, a)["max_abs_diff"] == 0.0


def test_segment_hard_labels_and_truth_scores():
    from fastfuncstuff.benchmark.checks.segment import TRUTH, hard_labels, truth_scores

    gm = np.array([0.9, 0.1, 0.2, 0.05])
    wm = np.array([0.05, 0.8, 0.1, 0.05])
    csf = np.array([0.0, 0.05, 0.6, 0.1])
    lab = hard_labels([gm, wm, csf])
    assert lab.tolist() == [1, 2, 3, 0]  # last voxel sums to 0.2: none
    manual = np.array([3, 41, 0, 0])
    s = truth_scores(lab, manual, TRUTH["ds005216"])
    assert s["gm_dice"] == 1.0 and s["wm_dice"] == 1.0 and s["in_label_agreement"] == 1.0
    s = truth_scores(lab, np.array([2, 42, 0, 0]), TRUTH["ds005216"])  # swapped
    assert s["in_label_agreement"] == 0.0


def test_nordic_memory_guard_and_tsnr():
    from fastfuncstuff.benchmark.checks.nordic import MATLAB_MAX_GB, matlab_gb, median_tsnr

    assert matlab_gb((96, 96, 60, 300)) < MATLAB_MAX_GB
    assert matlab_gb((256, 256, 160, 600)) > MATLAB_MAX_GB
    rng = np.random.default_rng(0)
    x = 100 + rng.standard_normal((4, 4, 2, 200)).astype(np.float32)
    mask = np.ones((4, 4, 2), bool)
    assert 80 < median_tsnr(x, mask, 200) < 120


def test_warp_mni_plan_spreads_groups_and_cohort_scores(tmp_path):
    import nibabel as nib

    from fastfuncstuff.benchmark.checks.warp_mni import WarpMniCheck, cohort_scores
    from fastfuncstuff.benchmark.checks.warp_pair import deformation_judges

    cohort = [{"id": f"{g}-{i}", "image": "h", "brain": "b", "labels": "l"}
              for g in ("OASIS-TRT-20", "NKI-RS-22", "MMRR-21") for i in range(1, 6)]  # fmt: skip
    units = WarpMniCheck().plan({"dataset_id": "MB", "cohort": cohort}, None, 4)
    groups = [k["subject"].rsplit("-", 1)[0] for k, _ in units]
    assert len(units) == 4 and len(set(groups[:3])) == 3  # one per group before any repeats

    lab = np.zeros((10, 10, 10), np.int16)
    lab[2:5, 2:8, 2:8], lab[5:8, 2:8, 2:8] = 1, 2
    shifted = np.roll(lab, 1, axis=1)
    for i, arr in enumerate((lab, lab, shifted)):
        d = tmp_path / f"unit{i:06d}" / "ants"
        d.mkdir(parents=True)
        nib.save(nib.Nifti1Image(arr, np.eye(4)), d / "labels_mni.nii.gz")
    s = cohort_scores(sorted(tmp_path.glob("unit*")), tools=("ants", "sswarper"))
    assert set(s) == {"ants"} and s["ants"]["n_subjects"] == 3
    shift_dice = s["ants"]["pair_dice_median"]  # two of the three pairs involve the shift
    assert 0.5 < shift_dice < 1.0
    assert abs(s["ants"]["pair_dice_mean"] - (1.0 + 2 * shift_dice) / 3) < 1e-12

    detj = np.array([1.0, 0.5, 2.0, -0.1])
    j = deformation_judges(detj, np.ones(4, bool))
    assert j["fold_frac"] == 0.25 and abs(j["logjac_sd"] - np.log([1, 0.5, 2]).std()) < 1e-12
    # A base-space pullback with det J = 2 draws two source voxels into one: tissue squeezed
    # to half. The judges speak of the tissue, so it counts as shrunk, not grown.
    sq = deformation_judges(np.array([1.0, 1.0, 2.5, 1.0]), np.ones(4, bool))
    assert sq["frac_det_below_half"] == 0.25 and sq["frac_det_above_2"] == 0.0
    assert sq["logjac_p001"] < 0


def test_cohort_scores_match_per_label_dice(tmp_path):
    """The bincount scorer gives the per-label-mask Dice: labels missing from some subjects,
    label ids that are not contiguous, background never counted."""
    import itertools

    import nibabel as nib

    from fastfuncstuff.benchmark.checks.qwarp import _dice_per_label
    from fastfuncstuff.benchmark.checks.warp_mni import cohort_scores
    from fastfuncstuff.benchmark.checks.warp_pair import boundary_distances

    rng = np.random.default_rng(0)
    labs = []
    for i in range(5):
        x = rng.choice(np.array([0, 3, 17, 41, 1002]), size=(12, 11, 10)).astype(np.int32)
        if i == 1:
            x[x == 41] = 0  # one subject lacks a label
        labs.append(x)
        d = tmp_path / f"unit{i:06d}" / "ants"
        d.mkdir(parents=True)
        nib.save(nib.Nifti1Image(x, np.eye(4)), d / "labels_mni.nii.gz")
    s = cohort_scores(sorted(tmp_path.glob("unit*")), tools=("ants",))["ants"]
    want = []
    want_hd, want_msd = [], []
    for a, b in itertools.combinations(labs, 2):
        common = np.intersect1d(np.unique(a), np.unique(b))
        c_nz = common[common != 0]
        want.append(np.nanmean(_dice_per_label(a, b, c_nz)))
        hd, msd = boundary_distances(a, b, c_nz, spacing=(1.0, 1.0, 1.0))
        want_hd.append(np.nanmean(hd))
        want_msd.append(np.nanmean(msd))
    assert abs(s["pair_dice_mean"] - np.mean(want)) < 1e-12
    assert abs(s["pair_dice_p05"] - np.percentile(want, 5)) < 1e-12
    assert abs(s["pair_hd95_mean"] - np.mean(want_hd)) < 1e-4
    assert abs(s["pair_hd95_median"] - np.median(want_hd)) < 1e-4
    assert abs(s["pair_hd95_p95"] - np.percentile(want_hd, 95)) < 1e-4
    assert abs(s["pair_msd_mean"] - np.mean(want_msd)) < 1e-4
    assert s["label_vol_median_by_label"]["41"] == np.median([(x == 41).sum() for x in labs])
    assert "0" not in s["label_vol_median_by_label"]


def test_label_judges_flag_a_lost_label_and_write_a_table():
    from fastfuncstuff.benchmark.checks.warp_pair import deformation_judges, label_judges

    aff = np.zeros((12, 12, 12), np.int32)
    aff[1:6, 1:6, 1:6], aff[6:11, 6:11, 6:11], aff[1:3, 8:10, 8:10] = 1, 2, 3
    warped = aff.copy()
    warped[3:6, 1:6, 1:6] = 0  # label 1 keeps 2/5 of its volume: lost
    warped[aff == 3] = 0  # label 3 vanishes
    detj = np.ones(aff.shape)
    detj[warped == 2] = 2.0
    j, tsv = label_judges(warped, aff, detj, np.array([1, 2, 3]), base=aff)
    assert j["n_labels_lost"] == 2 and j["n_labels_vanished"] == 1
    assert abs(j["label_vol_ratio_min"]) < 1e-12 and j["label_vol_ratio_max"] == 1.0
    assert abs(j["label_logjac_min"] + np.log(2)) < 1e-9  # det J 2 = squeezed to half
    lines = tsv.splitlines()
    assert lines[0].split("\t") == [
        "label",
        "vox_affine",
        "vox_warped",
        "vol_ratio",
        "mean_logjac",
        "dice",
    ]
    assert lines[1].split("\t")[:4] == ["1", "125", "50", "0.4000"] and len(lines) == 4
    d = deformation_judges(np.r_[np.full(98, 1.0), 0.3, 3.0], np.ones(100, bool))
    assert d["frac_det_below_half"] == d["frac_det_above_2"] == 0.01


def test_locomoco_intrinsic_judge_and_hires_qualification():
    """A series that is its median plus noise scores worse than the clean one on every
    intrinsic judge; only voxels under 1.8 mm (isotropic equivalent) qualify."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.locomoco import LocomocoCheck, _intrinsic

    rng = np.random.default_rng(0)
    z, y, x = np.mgrid[0:12, 0:12, 0:12]
    med = (100 + 50 * np.sin(x / 2.0) * np.cos(y / 3.0)).astype(np.float32)
    mask = np.ones(med.shape, bool)
    clean = np.repeat(med[..., None], 20, axis=3) + rng.normal(0, 1, (*med.shape, 20))
    noisy = clean + rng.normal(0, 10, clean.shape)
    a, b = _intrinsic(clean, med, mask), _intrinsic(noisy, med, mask)
    assert a["tsnr_median"] > b["tsnr_median"] and a["vol_r_mean"] > b["vol_r_mean"]
    assert a["vol_r_min"] <= a["vol_r_mean"] <= 1.0

    chk = LocomocoCheck.__new__(LocomocoCheck)
    ds = {"offers": []}
    acq = {"offers": ["epi_2d"], "entities": {}, "n_subjects": 1}
    assert chk.qualifies(ds, {**acq, "voxel_mm": [0.8, 0.8, 0.8]})
    assert not chk.qualifies(ds, {**acq, "voxel_mm": [2.0, 2.0, 2.0]})
    assert not chk.qualifies(ds, {**acq, "voxel_mm": [0.8, 0.8, 0.8], "offers": ["epi_3d"]})


def test_locomoco_agreement_judges():
    import pytest

    """Identical estimates agree perfectly; a sign-flipped one is anti-correlated."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.locomoco import _agreement

    rng = np.random.default_rng(1)
    d = rng.normal(0, 0.3, (500, 12))
    moco = 100 + rng.normal(0, 5, (500, 12))
    fixed = moco + rng.normal(0, 1, (500, 12))
    same = _agreement(d, d.copy(), moco, fixed, fixed.copy())
    assert same["pe_r_vol_median"] == pytest.approx(1.0)
    assert same["correction_r_vol_median"] == pytest.approx(1.0)
    assert same["ts_r_median"] == pytest.approx(1.0) and same["pe_absdiff_median_mm"] == 0
    flip = _agreement(d, -d, moco, fixed, 2 * moco - fixed)
    assert flip["pe_r_vol_median"] < -0.99 and flip["correction_r_vol_median"] < -0.99


def test_locomoco_smoothed_pe_r_ignores_texture():
    """Same smooth field plus independent fine noise: raw r is low, smoothed r is high."""
    from scipy.ndimage import gaussian_filter

    from fastfuncstuff.benchmark.checks.locomoco import _rowwise_r, _smoothed_pe_r

    rng = np.random.default_rng(0)
    shape = (24, 24, 12, 4)
    smooth = gaussian_filter(rng.standard_normal(shape), (4, 4, 4, 0)) * 20
    a = smooth + rng.standard_normal(shape)
    b = smooth + rng.standard_normal(shape)
    mask = np.ones(shape[:3], bool)
    raw = float(np.median(_rowwise_r(a[mask].T, b[mask].T)))
    assert raw < 0.7
    assert _smoothed_pe_r(a, b, mask) > 0.9


def test_physio_reads_bids_na_as_nan(tmp_path):
    import gzip

    from fastfuncstuff.benchmark.checks.physio import _read_physio

    p = tmp_path / "x_physio.tsv.gz"
    with gzip.open(p, "wt") as f:
        f.write("0.1\t2.0\tn/a\n0.2\t2.5\t1.0\n")
    d = _read_physio(p, {"Columns": ["resp", "cardiac", "trigger"]})
    assert np.isnan(d["trigger"][0]) and d["trigger"][1] == 1.0 and d["cardiac"][1] == 2.5


def test_physio_skips_text_columns_including_late_labels(tmp_path):
    """ds006947 mixes 'Inhalation'/'Exhalation' text columns with numeric traces."""
    import gzip

    from fastfuncstuff.benchmark.checks.physio import _read_physio

    p = tmp_path / "ds006947_physio.tsv.gz"
    with gzip.open(p, "wt") as f:
        f.write("0.1\t2.0\tInhalation\n0.2\t2.5\tExhalation\n")
    d = _read_physio(p, {"Columns": ["respiratory", "cardiac", "respiratory_state"]})
    assert set(d) == {"respiratory", "cardiac"}
    assert d["cardiac"].tolist() == [2.0, 2.5]

    # Uppercase N/A must also be treated as NaN (matches _is_numeric_token)
    p_na = tmp_path / "upper_na_physio.tsv.gz"
    with gzip.open(p_na, "wt") as f:
        f.write("0.1\tN/A\tInhalation\n0.2\t2.5\tExhalation\n")
    d_na = _read_physio(p_na, {"Columns": ["resp", "cardiac", "state"]})
    assert set(d_na) == {"resp", "cardiac"}
    assert np.isnan(d_na["cardiac"][0]) and d_na["cardiac"][1] == 2.5

    # A text column whose first >200 rows are n/a triggers the full-scan fallback.
    p_late = tmp_path / "late_text_physio.tsv.gz"
    with gzip.open(p_late, "wt") as f:
        for i in range(210):
            label = "n/a" if i < 205 else "Peak Inhalation"
            f.write(f"{i * 0.1:.1f}\t{label}\t{i * 1.0:.1f}\n")
    d_late = _read_physio(p_late, {"Columns": ["resp", "phase_label", "cardiac"]})
    assert set(d_late) == {"resp", "cardiac"}
    assert d_late["cardiac"].shape == (210,) and d_late["cardiac"][-1] == 209.0


def test_fc_fz_agreement_uses_capped_fz_near_unit_correlation():
    """Near |r|=1, both 3dNetCorr (BOBatanhf) and ffs_fc (fisher_z) cap |z| at 4.0."""
    from fastfuncstuff.benchmark.checks.fc import matrix_agreement
    from fastfuncstuff.connectivity.matrix import FZ_CAP, fisher_z

    r = np.array([[1.0, 0.9998, 0.5], [0.9998, 1.0, 0.4], [0.5, 0.4, 1.0]])
    fz_ref = np.round(fisher_z(r, cap=FZ_CAP), 4)
    fz_ffs = fisher_z(r)
    assert matrix_agreement(fz_ref, fz_ffs)["max_abs_diff"] < 1e-4
    # Recomputing with an uncapped clip (old bug) produced a ~0.6 error at r=0.9998.
    uncapped = np.arctanh(np.clip(r, -0.999999, 0.999999))
    assert matrix_agreement(fz_ref, uncapped)["max_abs_diff"] > 0.5


def test_reml_rest_run_is_not_applicable(tmp_path):
    """A run whose events hold no condition with >= 2 events is excluded, not failed."""
    import pytest

    from fastfuncstuff.benchmark.checks.base import NotApplicableError
    from fastfuncstuff.benchmark.checks.reml import RemlCheck

    ev = tmp_path / "sub-01_task-rest_events.tsv"
    ev.write_text("onset\tduration\ttrial_type\n0\t600\trest\n")
    img = tmp_path / "sub-01_task-rest_bold.nii.gz"
    img.write_bytes(b"")
    chk = RemlCheck()
    chk.curation = {}
    with pytest.raises(NotApplicableError):
        chk.run({}, {"sub-01_task-rest_bold.nii.gz": img, ev.name: ev}, tmp_path / "w", "cpu")
    with pytest.raises(NotApplicableError):
        chk.run({}, {"sub-01_task-rest_bold.nii.gz": img}, tmp_path / "w", "cpu")


def test_boundary_distances_shifted_cube():
    """A cube shifted by 2 voxels along x: identical labels score 0; the shifted one has
    HD95 2 mm (the faces that moved) and a mean below that (the side faces barely moved)."""
    from fastfuncstuff.benchmark.checks.warp_pair import boundary_distances, dice_judges

    a = np.zeros((30, 30, 30), np.int32)
    a[8:20, 8:20, 8:20] = 1
    b = np.roll(a, 2, axis=0)
    hd, msd = boundary_distances(a, a, np.array([1]))
    assert hd[0] == 0 and msd[0] == 0
    hd, msd = boundary_distances(a, b, np.array([1]))
    assert abs(hd[0] - 2.0) < 1e-6 and 0 < msd[0] < 2.0
    hd2, _ = boundary_distances(a, b, np.array([1]), spacing=(2.0, 1.0, 1.0))
    assert abs(hd2[0] - 4.0) < 1e-6  # spacing scales the distance
    hd, _ = boundary_distances(a, b, np.array([1, 7]))
    assert np.isnan(hd[1])  # a label one side lacks
    j = dice_judges(b, a, np.array([1]))
    assert abs(j["hd95_mean"] - 2.0) < 1e-6 and j["dice_mean"] < 1


def test_locomoco_score_without_reference_keeps_intrinsic_only():
    """An ffs-only run (-sides ffs) has no ANTs series: moco and ffs intrinsic judges are
    scored, the ANTs ones and every agreement judge are absent, not zero."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.locomoco import score

    rng = np.random.default_rng(1)
    med = (100 + rng.normal(0, 5, (8, 8, 8))).astype(np.float32)
    mask = np.ones(med.shape, bool)
    series = np.repeat(med[..., None], 12, axis=3) + rng.normal(0, 1, (*med.shape, 12))
    d = rng.normal(0, 0.3, series.shape)
    full, agree = score(series, series, series, med, mask, d, d)
    intr, none = score(series, None, series, med, mask, None, d)
    assert none == {} and agree
    assert not any(k.endswith("_ants") for k in intr) and "same_volumes_r" not in intr
    assert {
        k: v for k, v in full.items() if not k.endswith("_ants") and k != "same_volumes_r"
    } == intr


def test_ffs_only_flag_reaches_only_checks_that_can_skip_their_reference():
    from fastfuncstuff.benchmark.checks import CHECKS

    can = {n for n, c in CHECKS.items() if c.ffs_only_ok}
    assert {
        "warp_mni",
        "warp_pair",
        "locomoco",
        "blipflip",
        "allineate",
        "segment",
    } <= can
    # A reference of about a minute or less is cheaper than the refetch -sides ffs saves.
    assert not can & {"melodic", "moco", "slicetime", "fc", "reml", "fwhm", "deconvolve", "nwarp"}


def test_3dqwarp_blip_arm_moves_only_along_the_phase_encoding_axis():
    from fastfuncstuff.benchmark.checks.blipflip import qwarp_args

    locked = {pe: {a for a in qwarp_args(pe) if a.endswith("dis")} for pe in ("i", "j-", "k")}
    assert locked == {"i": {"-noYdis", "-noZdis"}, "j-": {"-noXdis", "-noZdis"},
                      "k": {"-noXdis", "-noYdis"}}  # fmt: skip


def test_warp_score_sees_a_true_correction_that_plain_images_hide():
    """Distort one head both ways and undo it: the score must return to ~1, and the wrong
    direction must not."""
    from scipy.ndimage import gaussian_filter

    from fastfuncstuff.benchmark.checks.blipflip import pull_along_pe

    rng = np.random.default_rng(0)
    head = gaussian_filter(rng.random((24, 48, 24)), 1.5) - 0.4
    y = np.arange(48)[None, :, None]
    shift = np.broadcast_to(2.0 * np.exp(-((y - 24) ** 2) / 60.0), head.shape)

    def undone(sign):  # invert x + s(x) by iteration, so each scan is a true distortion
        inv = np.zeros_like(shift)
        for _ in range(60):
            inv = -np.interp(y + inv, np.arange(48.0), sign * shift[0, :, 0])
        return pull_along_pe(head, inv, 1)

    up, down = undone(1.0), undone(-1.0)
    c = (slice(4, -4),) * 3
    r = lambda a, b: np.corrcoef(a[c].ravel(), b[c].ravel())[0, 1]  # noqa: E731
    right = r(pull_along_pe(up, shift, 1), pull_along_pe(down, -shift, 1))
    wrong = r(pull_along_pe(up, -shift, 1), pull_along_pe(down, shift, 1))
    assert right > 0.99 and right > r(up, down) + 0.1 > wrong


def test_blipflip_detects_mislabelled_phase_images():
    """ds001499 sub-CSI1 ses-16 run-03 stores wrapped Siemens phase as _epi."""
    from fastfuncstuff.benchmark.checks.blipflip import _is_phase_image

    mag = np.array([0.0, 10.0, 500.0, 1200.0], dtype=np.float32)
    # Magnitude EPI with tiny zero-mean negative ringing in air (~60% of voxels)
    mag_ringing = np.concatenate(
        [np.full(60, -1.0, dtype=np.float32), np.full(40, 1000.0, dtype=np.float32)]
    )
    phase = np.array([-4096.0, -1200.0, 0.0, 1500.0, 4092.0], dtype=np.float32)
    assert not _is_phase_image({"ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"]}, mag)
    assert not _is_phase_image({"ImageType": ["ORIGINAL", "PRIMARY", "M", "ND"]}, phase)
    assert not _is_phase_image({}, mag_ringing)
    assert _is_phase_image({"ImageType": ["ORIGINAL", "PRIMARY", "P", "ND"]}, mag)
    assert _is_phase_image({}, phase)
    assert not _is_phase_image({}, mag)


def test_allineate_partial_axes_raises_clear_error_on_empty_mask():
    import pytest

    from fastfuncstuff.benchmark.checks.allineate import partial_axes

    with pytest.raises(ValueError, match="empty brain mask"):
        partial_axes(np.eye(4), (64, 64, 30), np.eye(4), np.zeros((10, 10, 10), dtype=bool))


def test_moco_cbv_unit_uses_vaso_and_never_no_vaso(tmp_path, monkeypatch):
    """A *_cbv unit must run ffs_moco -vaso (never -no_vaso) and split both contrasts
    identically for 3dvolreg."""
    import torch

    from fastfuncstuff.benchmark.checks import moco as moco_chk
    from fastfuncstuff.processing.io import save_image

    # Synthetic interleaved VASO: even=BOLD (100), odd=nulled (70), plus 2 trailing noise vols
    nz, ny, nx = 6, 8, 8
    nt = 18
    vol = torch.full((nz, ny, nx), 100.0)
    data = torch.empty((nt, nz, ny, nx), dtype=torch.float32)
    data[0::2] = vol
    data[1::2] = 0.7 * vol
    data[-2:] = 10.0
    src = tmp_path / "sub-01_task-stim_run-01_cbv.nii.gz"
    save_image(data, str(src), header_info=None)

    cmds: list[list[str]] = []

    def fake_timed(cmd, cwd, log, **kwargs):
        cmds.append(list(cmd))
        return 0.1

    monkeypatch.setattr(moco_chk, "timed", fake_timed)
    monkeypatch.setattr(
        moco_chk, "timed_ref", lambda cmd, outputs, cwd, log, **kw: fake_timed(cmd, cwd, log)
    )
    monkeypatch.setattr(
        moco_chk,
        "_score_moco_pair",
        lambda *a, **kw: {
            "motion_min_r": 0.99,
            "motion_mean_r": 0.995,
            "aff12_max_trans_mm": 0.05,
            "aff12_max_rot": 0.002,
            "mean_image_r": 0.999,
            **dict.fromkeys(moco_chk.DISPLACEMENT, 0.02),
            "series_nrmsd": 0.01,
            "old_gate_pass": 1.0,
            **{f"motion_r_{n}": 0.99 for n in moco_chk.MOTION_PARAM_NAMES},
        },
    )

    res = moco_chk.MocoCheck().run({}, {src.name: src}, tmp_path / "work", "cpu")

    ffs_cmds = [c for c in cmds if c[0] == "ffs_moco"]
    ref_cmds = [c for c in cmds if c[0] == "3dvolreg"]
    assert len(ffs_cmds) == 1
    assert "-no_vaso" not in ffs_cmds[0]
    assert "-vaso" in ffs_cmds[0]
    assert "-vaso_save_unshifted" in ffs_cmds[0]
    assert ffs_cmds[0][ffs_cmds[0].index("-vaso_first") + 1] == "bold"
    assert len(ref_cmds) == 2  # nulled and bold separately
    assert res.provenance["vaso"]["first"] == "bold"
    assert res.provenance["vaso"]["n_noise"] == 2
    assert "nulled_motion_min_r" in res.metrics["reference"]
    assert "bold_motion_min_r" in res.metrics["reference"]
    assert moco_chk._is_cbv_path("sub-01_acq-0.8mm_run-01_cbv.nii.gz")
    assert not moco_chk._is_cbv_path("sub-01_acq-0.8mm_run-01_bold.nii.gz")


def test_allineate_report_scores_truth_judges_and_gates_rms_when_ref_aligned():
    from fastfuncstuff.benchmark.checks.allineate import AllineateCheck

    metrics = AllineateCheck.report.metrics
    assert metrics[0].key == "truth.aligned_{tool}"
    rms_gated = next(m for m in metrics if m.key == "reference.affine_rms_when_ref_aligned_mm")
    assert rms_gated.better == "lower" and rms_gated.line == 2.0
    rms_ctx = next(m for m in metrics if m.key == "reference.affine_rms_mm")
    assert rms_ctx.better == "none" and rms_ctx.line is None


def test_melodic_short_run_is_not_applicable(tmp_path):
    """A reverse-PE reference saved as _bold (8 volumes) is excluded, not failed."""
    import nibabel as nib
    import pytest

    from fastfuncstuff.benchmark.checks.base import NotApplicableError
    from fastfuncstuff.benchmark.checks.melodic import MelodicCheck

    rng = np.random.default_rng(0)
    img = tmp_path / "sub-01_task-rest_acq-MB3PA_bold.nii.gz"
    data = (1000 + rng.normal(0, 5, (8, 8, 6, 8))).astype(np.float32)
    nib.Nifti1Image(data, np.eye(4)).to_filename(img)
    chk = MelodicCheck()
    chk.curation = {}
    with pytest.raises(NotApplicableError):
        chk.run({}, {img.name: img}, tmp_path / "w", "cpu")


def test_locomoco_select_volume_indices_strides_across_full_run():
    from fastfuncstuff.benchmark.checks.locomoco import select_volume_indices

    # Long run: spans from first steady volume to the very last non-noise volume
    idx = select_volume_indices(start=3, n_total=200, n_volumes=40)
    assert len(idx) == 40
    assert idx[0] == 3 and idx[-1] == 199
    assert idx == sorted(set(idx))
    # Short run (<= n_volumes steady frames): keeps all of them sequentially
    short = select_volume_indices(start=2, n_total=25, n_volumes=40)
    assert short == list(range(2, 25))


def test_core_checks_support_ffs_only(tmp_path, monkeypatch):
    """Core checks allow -sides ffs (with_reference=False) without running slow CPU references."""
    import json

    import nibabel as nib

    from fastfuncstuff.benchmark.checks.allineate import AllineateCheck
    from fastfuncstuff.benchmark.checks.blipflip import BlipflipCheck
    from fastfuncstuff.benchmark.checks.fc import FcCheck
    from fastfuncstuff.benchmark.checks.moco import MocoCheck
    from fastfuncstuff.benchmark.checks.slicetime import SlicetimeCheck

    for cls in (BlipflipCheck, AllineateCheck):
        assert cls.ffs_only_ok is True
    # Slicetime, fc, moco and reml run whole under -sides ffs now; their ffs-only paths,
    # tested below, stay working for a host without the reference tool.

    # 1. SlicetimeCheck with_reference=False
    from fastfuncstuff.benchmark.checks import slicetime as st_mod

    cmds: list[list[str]] = []
    monkeypatch.setattr(st_mod, "timed", lambda cmd, *a, **kw: cmds.append(list(cmd)) or 0.5)
    st_img = tmp_path / "bold.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4, 10), np.float32), np.eye(4)), st_img)
    st_json = tmp_path / "bold.json"
    st_json.write_text(json.dumps({"SliceTiming": [0.0, 0.5, 0.25, 0.75]}))
    chk_st = SlicetimeCheck()
    chk_st.curation = {}
    chk_st.with_reference = False
    monkeypatch.setattr(chk_st, "trim_noise", lambda src, w, l, r: (src, 0))
    res_st = chk_st.run({}, {"bold.nii.gz": st_img, "bold.json": st_json}, tmp_path / "st", "cuda")
    assert all(c[0] != "3dTshift" for c in cmds)
    assert [t[0] for t in res_st.timings] == ["ffs"]
    assert res_st.metrics["reference"]["n_slices"] == 4
    # A 3-volume run (ds003950 wholebrain) is not a failure: 3dTshift refuses it.
    short = tmp_path / "short.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4, 3), np.float32), np.eye(4)), short)
    with pytest.raises(st_mod.NotApplicableError):
        chk_st.run({}, {"short.nii.gz": short, "bold.json": st_json}, tmp_path / "st3", "cuda")

    # 2. FcCheck with_reference=False
    from fastfuncstuff.benchmark.checks import fc as fc_mod

    cmds.clear()

    fc_aff = np.diag([3.0, 3.0, 3.0, 1.0])

    def fake_fc_timed(cmd, *a, **kw):
        cmds.append(list(cmd))
        if cmd[0] == "3dAutomask":
            mask_p = cmd[cmd.index("-prefix") + 1]
            nib.save(nib.Nifti1Image(np.ones((20, 20, 10), np.uint8), fc_aff), mask_p)
        elif cmd[0] == "ffs_fc":
            pref = cmd[cmd.index("-prefix") + 1]
            mat = np.eye(4, dtype=np.float32)
            np.savez(f"{pref}_fc.npz", CC=mat, FZ=mat)
        return 0.4

    monkeypatch.setattr(fc_mod, "timed", fake_fc_timed)
    fc_img = tmp_path / "fc.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((20, 20, 10, 12), np.float32), fc_aff), fc_img)
    chk_fc = FcCheck()
    chk_fc.curation = {}
    chk_fc.with_reference = False
    monkeypatch.setattr(chk_fc, "trim_noise", lambda src, w, l, r: (src, 0))
    res_fc = chk_fc.run({}, {"fc.nii.gz": fc_img}, tmp_path / "fc_w", "cuda")
    assert all(c[0] != "3dNetCorr" for c in cmds)
    assert [t[0] for t in res_fc.timings] == ["ffs", "ffs_default"]
    assert "n_rois" in res_fc.metrics["reference"]

    # 3. MocoCheck with_reference=False
    from fastfuncstuff.benchmark.checks import moco as moco_mod

    cmds.clear()

    def fake_moco_timed(cmd, *a, **kw):
        cmds.append(list(cmd))
        if cmd[0] == "ffs_moco":
            pref = cmd[cmd.index("-prefix") + 1]
            (tmp_path / "moco_w" / "ffs").mkdir(parents=True, exist_ok=True)
            nib.save(
                nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)),
                tmp_path / "moco_w/ffs/mean_moco.nii",
            )
            nib.save(nib.Nifti1Image(np.ones((4, 4, 4, 8), np.float32), np.eye(4)), pref)
        return 0.3

    monkeypatch.setattr(moco_mod, "timed", fake_moco_timed)
    monkeypatch.setattr(
        moco_mod, "timed_ref", lambda cmd, outputs, cwd, log, **kw: fake_moco_timed(cmd, cwd, log)
    )
    monkeypatch.setattr(moco_mod, "volume_means", lambda p: np.ones(8))
    monkeypatch.setattr(moco_mod, "first_steady_volume", lambda m: 0)
    chk_mc = MocoCheck()
    chk_mc.curation = {}
    chk_mc.with_reference = False
    monkeypatch.setattr(chk_mc, "trim_noise", lambda src, w, l, r: (src, 0))
    res_mc = chk_mc.run({}, {"bold.nii.gz": st_img}, tmp_path / "moco_w", "cuda")
    assert all(c[0] != "3dvolreg" for c in cmds)
    assert [t[0] for t in res_mc.timings] == ["ffs"]

    # 4. BlipflipCheck with_reference=False
    from fastfuncstuff.benchmark.checks import blipflip as bf_mod

    cmds.clear()

    def fake_bf_timed(cmd, *a, **kw):
        cmds.append(list(cmd))
        if cmd[0] == "ffs_blipflip":
            pref = cmd[cmd.index("-prefix") + 1]
            nib.save(
                nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), f"{pref}_field.nii.gz"
            )
            nib.save(
                nib.Nifti1Image(np.ones((4, 4, 4, 2), np.float32), np.eye(4)),
                f"{pref}_unwarped.nii.gz",
            )
        return 0.6

    monkeypatch.setattr(bf_mod, "timed", fake_bf_timed)
    ap = tmp_path / "ap.nii.gz"
    pa = tmp_path / "pa.nii.gz"
    rng = np.random.default_rng(1)
    nib.save(nib.Nifti1Image(rng.uniform(50, 100, (4, 4, 4)).astype(np.float32), np.eye(4)), ap)
    nib.save(nib.Nifti1Image(rng.uniform(50, 100, (4, 4, 4)).astype(np.float32), np.eye(4)), pa)
    ap_j = tmp_path / "ap.json"
    pa_j = tmp_path / "pa.json"
    ap_j.write_text(json.dumps({"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05}))
    pa_j.write_text(json.dumps({"PhaseEncodingDirection": "j", "TotalReadoutTime": 0.05}))
    chk_bf = BlipflipCheck()
    chk_bf.curation = {}
    chk_bf.with_reference = False
    res_bf = chk_bf.run(
        {},
        {"ap.nii.gz": ap, "ap.json": ap_j, "pa.nii.gz": pa, "pa.json": pa_j},
        tmp_path / "bf_w",
        "cuda",
    )
    assert all(c[0] != "topup" for c in cmds)
    assert [t[0] for t in res_bf.timings] == ["ffs", "ffs_workhard"]
    assert "updown_r_ffs" in res_bf.metrics["consistency"]
    assert "updown_r_topup" not in res_bf.metrics["consistency"]


def test_tidy_sswarper_compresses_outputs_and_drops_scratch(tmp_path):
    """@SSwarper left ~280 MB of unregistered intermediates per unit (28 GB over 102) and
    its kept 1.1 GB warp uncompressed; the tidy must not lose what -redo reuses."""
    import gzip

    from fastfuncstuff.benchmark.checks.warp_mni import SSWARPER_SCRATCH, tidy_sswarper

    for stem in SSWARPER_SCRATCH:
        (tmp_path / f"{stem}.s.nii").write_bytes(b"x" * 10)
    (tmp_path / "anatQQ.s.nii").write_bytes(b"head")
    (tmp_path / "anatQQ.s_WARP.nii").write_bytes(b"warp")
    (tmp_path / "anatQQ.s.aff12.1D").write_text("1 0 0 0\n")
    tidy_sswarper(tmp_path, "s", 1)
    tidy_sswarper(tmp_path, "s", 1)  # idempotent: the check calls it before and after a fit
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["anatQQ.s.aff12.1D", "anatQQ.s.nii.gz", "anatQQ.s_WARP.nii.gz"]
    assert gzip.decompress((tmp_path / "anatQQ.s_WARP.nii.gz").read_bytes()) == b"warp"


def test_compress_keep_gzips_nii_only(tmp_path):
    import gzip

    from fastfuncstuff.benchmark.checks.base import compress_keep

    nii, txt = tmp_path / "mean.nii", tmp_path / "motion.1D"
    nii.write_bytes(b"vol")
    txt.write_text("0 0 0\n")
    out = compress_keep(nii)
    assert out.name == "mean.nii.gz" and not nii.exists()
    assert gzip.decompress(out.read_bytes()) == b"vol"
    assert compress_keep(txt) == txt and txt.exists()
    assert compress_keep(tmp_path / "gone.nii") == tmp_path / "gone.nii"  # absent: untouched


def test_segment_runs_ffs_only_without_matlab(tmp_path, monkeypatch):
    """The Mac has no MATLAB: segment failed all 3 mac4 units on the hardcoded path."""
    import nibabel as nib
    import numpy as np

    from fastfuncstuff.benchmark.checks import segment as seg

    t1 = tmp_path / "t1.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)), t1)
    calls = []

    def fake_cached(cmd, stamp, outputs, cwd, log, timeout_s=0):
        calls.append(cmd[0])
        for k, o in enumerate(outputs):
            vol = np.zeros((4, 4, 4), np.float32)
            vol[k] = 1.0
            nib.save(nib.Nifti1Image(vol, np.eye(4)), o)
        return 1.0

    monkeypatch.setattr(seg, "timed_cached", fake_cached)
    monkeypatch.setenv("FFS_MATLAB", str(tmp_path / "no_matlab"))
    monkeypatch.setenv("FFS_TPM", str(tmp_path / "TPM.nii"))
    chk = seg.SegmentCheck()
    chk.with_reference = True
    res = chk.run({}, {"anat/t1.nii.gz": t1}, tmp_path / "w", "cpu")
    assert calls == ["ffs_segment"] and chk.with_reference is False
    assert [t[0] for t in res.timings] == ["ffs"] and "reference" not in res.metrics


def _melodic_fake(monkeypatch, *, singular: bool):
    """Fake the AFNI prep, MELODIC and ffs_ica calls of the melodic check; log the calls."""
    from pathlib import Path

    import nibabel as nib

    from fastfuncstuff.benchmark.checks import melodic as mel

    calls: list[list[str]] = []
    rng = np.random.default_rng(1)

    def arg(cmd, flag):
        return cmd[cmd.index(flag) + 1]

    def fake_timed(cmd, cwd, log, **kw):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        shape = (8, 8, 6)
        if cmd[0] in ("3dTcat", "3dTstat", "3dAutomask", "3dBlurInMask"):
            n_t = 120 if cmd[0] in ("3dTcat", "3dBlurInMask") else 1
            data = (np.ones(shape) if cmd[0] == "3dAutomask" else
                    1000 + rng.normal(0, 5, (*shape, n_t)))  # fmt: skip
            nib.Nifti1Image(data.astype(np.float32), np.eye(4)).to_filename(arg(cmd, "-prefix"))
        elif cmd[0] == "melodic":
            out = Path(arg(cmd, "-o"))
            if singular:
                with open(log, "a") as f:
                    f.write("\ninv(): matrix is singular\n")
                return 1.0
            out.mkdir(parents=True, exist_ok=True)
            k = int(arg(cmd, "-d")) if "-d" in cmd else 5
            ic = rng.normal(size=(*shape, k)).astype(np.float32)
            nib.Nifti1Image(ic, np.eye(4)).to_filename(out / "melodic_IC.nii.gz")
            np.savetxt(out / "melodic_mix", rng.normal(size=(120, k)))
        else:  # ffs_ica
            d = Path(arg(cmd, "-prefix")).parent / "ica.ica" / "ffs_outputs"
            d.mkdir(parents=True, exist_ok=True)
            k = int(arg(cmd, "-num_comps")) if "-num_comps" in cmd else 4
            z = rng.normal(size=(*shape, k)).astype(np.float32)
            nib.Nifti1Image(z, np.eye(4)).to_filename(d / "ica_run01_ica_zmaps.nii.gz")
        return 1.0

    monkeypatch.setattr(mel, "timed", fake_timed)
    monkeypatch.setattr(
        mel, "timed_ref", lambda cmd, outputs, cwd, log, **kw: fake_timed(cmd, cwd, log)
    )
    monkeypatch.setattr(mel, "_melodic_version", lambda: "test")
    return calls


def _melodic_input(tmp_path):
    import nibabel as nib

    img = tmp_path / "sub-01_task-rest_bold.nii.gz"
    data = (1000 + np.random.default_rng(0).normal(0, 5, (8, 8, 6, 120))).astype(np.float32)
    nib.Nifti1Image(data, np.eye(4)).to_filename(img)
    return {img.name: img}


def test_melodic_keeps_every_side_compactly(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.checks.melodic import MelodicCheck, maps_from_npz

    _melodic_fake(monkeypatch, singular=False)
    chk = MelodicCheck()
    chk.curation = {}
    res = chk.run({}, _melodic_input(tmp_path), tmp_path / "w", "cpu")
    keep = [p for p, r in res.artifacts if r == "keep"]
    # No 4D NIfTI comes back; the npz holds every side, enough to rescore.
    assert not [p for p in keep if p.name in ("melodic_IC.nii.gz", "ica_run01_ica_zmaps.nii.gz")]
    npz = next(p for p in keep if p.name == "maps.npz")
    assert maps_from_npz(npz, "ref").shape == (5, 8 * 8 * 6)
    assert maps_from_npz(npz, "ref_repeat").shape == (5, 8 * 8 * 6)
    assert maps_from_npz(npz, "ffs").shape == (5, 8 * 8 * 6)
    assert maps_from_npz(npz, "ffs_default").shape == (4, 8 * 8 * 6)
    assert "matched_r_median_ffs" in res.metrics["reference"]


def test_melodic_singular_reference_scores_ffs_alone(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.checks.melodic import MelodicCheck

    calls = _melodic_fake(monkeypatch, singular=True)
    chk = MelodicCheck()
    chk.curation = {}
    res = chk.run({}, _melodic_input(tmp_path), tmp_path / "w", "cpu")
    assert sum(c[0] == "melodic" for c in calls) == 1  # no repeat after a failed first run
    ffs_calls = [c for c in calls if "fastfuncstuff" in " ".join(c) or c[0] == "ffs_ica"]
    assert len(ffs_calls) == 1 and "-num_comps" not in ffs_calls[0]
    assert "reference" not in res.metrics
    assert res.metrics["intrinsic"]["n_comp_ffs_default"] == 4
    assert res.provenance["ref"]["failed"] == "inv(): matrix is singular"
    assert [t[0] for t in res.timings] == ["ffs_default"]


def test_physio_reads_vendor_column_names_and_a_bare_string_columns(tmp_path):
    """Sidecars as published on OpenNeuro: Philips 'ppu'/'resp' (ds007328), BIOPAC-style
    'ecg'/'rsp' (ds003823), and a split recording whose Columns is the string "cardiac"
    (ds001740), which was read one character at a time and found no column."""
    import gzip

    from fastfuncstuff.benchmark.checks.physio import _read_physio, _recording

    p = tmp_path / "x_physio.tsv.gz"
    with gzip.open(p, "wt") as f:
        f.write("".join(f"{i}\t{-i}\t0\n" for i in range(50)))
    for cols, want in (
        (["resp", "ppu", "trigger"], {"cardiac": "ppu", "respiratory": "resp"}),
        (["rsp", "ecg", "eda"], {"cardiac": "ecg", "respiratory": "rsp"}),
    ):
        rec = _recording(_read_physio(p, {"Columns": cols}), {"SamplingFrequency": 10}, every=True)
        assert {k: v[0][0] for k, v in rec.items()} == want

    q = tmp_path / "y_recording-cardiac_physio.tsv.gz"
    with gzip.open(q, "wt") as f:
        f.write("".join(f"{i}\n" for i in range(50)))
    rec = _recording(_read_physio(q, {"Columns": "cardiac"}), {"SamplingFrequency": 10})
    assert list(rec) == ["cardiac"] and rec["cardiac"][1].size == 50


def test_allineate_ffs_only_scores_auto_separately(tmp_path, monkeypatch):
    import nibabel as nib

    from fastfuncstuff.benchmark.checks import allineate as check

    runner = check.AllineateCheck()
    runner.with_reference = False
    monkeypatch.setattr(runner, "trim_noise", lambda epi, *args: (epi, 0))
    monkeypatch.setattr(runner, "reuse_prepared", lambda *args: True)
    monkeypatch.setattr(runner, "reuse_prepared_dir", lambda *args: True)
    seg = tmp_path / "seg"
    seg.mkdir()
    mean = tmp_path / "epi_mean.nii.gz"
    data = np.random.default_rng(42).random((20, 20, 20), dtype=np.float32)
    image = nib.Nifti1Image(data, np.eye(4))
    for path in (mean, seg / "t1_brain.nii.gz", seg / "t1_brainmask.nii.gz", seg / "t1_c2.nii.gz"):
        nib.save(image, path)

    def fake_timed(cmd, cwd, log, **kwargs):
        if cmd[0] == "ffs_allineate":
            assert cmd[cmd.index("-device") + 1] == "cpu,3"
            mat = np.eye(4)
            if cmd[cmd.index("-cost") + 1] == "auto":
                mat[0, 3] = 2
            check.write_aff12(cmd[cmd.index("-1Dmatrix_save") + 1], mat)
            nib.save(image, cmd[cmd.index("-prefix") + 1])
        else:
            log.write_text("lpc = 0.1")
        return 1.0

    monkeypatch.setattr(check, "timed", fake_timed)
    result = runner.run("unit", {"epi": mean, "t1": seg / "t1_brain.nii.gz"}, tmp_path, "cpu,3")
    assert result.metrics["reference"]["header_rms_ffs_auto_mm"] == 2
    assert result.metrics["reference"]["header_rms_ffs_mm"] == 0
    assert "aligned_ffs_auto" in result.metrics["truth"]
    assert {row[0] for row in result.timings} == {"ffs", "ffs_lpa", "ffs_auto"}
    assert "auto" in result.provenance["ffs_auto"]["args"]
    assert (tmp_path / "ffs_auto" / "al.aff12.1D", "keep") in result.artifacts


def test_ffs_timing_honours_explicit_cpu_threads(monkeypatch):
    from fastfuncstuff.benchmark.checks.base import ffs_threads

    monkeypatch.setenv("OMP_NUM_THREADS", "12")
    assert ffs_threads("cpu") == 12
    assert ffs_threads("cpu,3") == 3
    assert ffs_threads("cuda,3") is None


def test_micare_pairs_components_by_time_course_and_counts_relabelled_ones():
    from fastfuncstuff.benchmark.checks.micare import component_agreement, t2star_agreement

    rng = np.random.default_rng(0)
    data = rng.normal(size=(30, 80)).astype(np.float32)
    ref = {
        "t2s": np.linspace(0.02, 0.06, 30),
        "optcom": data,
        "denoised": data,
        "mixing": rng.normal(size=(80, 4)),
        "label": np.array(["accepted", "rejected", "accepted", "rejected"]),
        "varex": np.array([40.0, 30.0, 20.0, 10.0]),
    }
    order = [2, 0, 3, 1]  # the same components, shuffled and sign-flipped
    ffs = {**ref, "mixing": -ref["mixing"][:, order], "label": ref["label"][order]}
    assert component_agreement(ref, ffs)["labels_changed"] == 0
    ffs["label"] = np.where(np.arange(4) == 1, "rejected", ffs["label"])  # component 0
    got = component_agreement(ref, ffs)
    assert got["labels_changed"] == 1 and got["labels_changed_varex"] == 40.0
    fewer = {**ref, "mixing": ref["mixing"][:, :3], "label": ref["label"][:3],
             "varex": ref["varex"][:3]}  # fmt: skip
    assert component_agreement(ref, fewer)["labels_changed"] == 1
    assert component_agreement(fewer, ref)["labels_changed"] == 1
    off = {**ref, "t2s": ref["t2s"] * np.where(np.arange(30) == 5, 1.02, 1.0)}
    tes = [0.015, 0.035, 0.055]
    got = t2star_agreement(ref, off, tes)
    assert abs(got["t2star_max_rel_diff"] - 0.02) < 1e-9 and got["echo_weight_max_diff"] > 1e-3
    # no decay at all: T2* is arbitrary there and the weights do not care
    flat = [{**ref, "t2s": np.where(np.arange(30) == 5, t, ref["t2s"])} for t in (617.0, 610.0)]
    assert t2star_agreement(*flat, tes)["echo_weight_max_diff"] < 1e-5
