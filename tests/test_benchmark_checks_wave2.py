"""CPU-only unit tests for Wave-2 benchmark checks (fwhm, clustsim, localacf, nwarp, bbr, deconvolve, group)."""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest


def test_wave2_checks_registered_with_valid_specs():
    from fastfuncstuff.benchmark.checks import CHECKS

    expected = {"fwhm", "clustsim", "localacf", "nwarp", "bbr", "deconvolve", "group"}
    assert expected <= set(CHECKS)
    for name in expected:
        cls = CHECKS[name]
        assert cls.ffs_only_ok is (name not in {"fwhm", "nwarp", "deconvolve"})
        spec = cls.report
        assert spec is not None and spec.code
        for mod in spec.code:
            importlib.import_module(mod)


def test_fwhm_parsers_and_ffs_only_run(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.checks import fwhm as fwhm_mod
    from fastfuncstuff.benchmark.checks.fwhm import FwhmCheck, parse_acf1d, parse_fwhmx_stdout

    sample_out = (
        "++ 3dFWHMx: AFNI version=AFNI_26.3\n"
        "# old-style FWHM parameters\n"
        " 4.12  4.35  3.90    4.118\n"
        "# ACF model parameters\n"
        " 0.621  2.84  7.15    6.42\n"
    )
    parsed = parse_fwhmx_stdout(sample_out)
    assert parsed["classic_fwhm"] == pytest.approx(4.118)
    assert (parsed["a"], parsed["b"], parsed["c"], parsed["fwhm"]) == pytest.approx(
        (0.621, 2.84, 7.15, 6.42)
    )

    acf_p = tmp_path / "acf.1D"
    acf_p.write_text("# a b c FWHM\n0.610000 2.900000 7.050000 6.380000\n")
    assert parse_acf1d(acf_p) == pytest.approx((0.61, 2.9, 7.05, 6.38))

    bold = tmp_path / "sub-01_task-rest_bold.nii.gz"
    bjson = tmp_path / "sub-01_task-rest_bold.json"
    nib.save(nib.Nifti1Image(np.ones((6, 6, 6, 24), np.float32), np.eye(4)), bold)
    bjson.write_text(json.dumps({"RepetitionTime": 2.0}))

    cmds: list[list[str]] = []

    def fake_timed(cmd, cwd, log, **kw):
        cmds.append(list(cmd))
        prog = cmd[0]
        if "fastfuncstuff.cli.util_tproject" in cmd:  # the residual prep
            out = cmd[cmd.index("-prefix") + 1]
            nib.save(nib.Nifti1Image(np.ones((6, 6, 6, 24), np.float32), np.eye(4)), out)
            mask = cmd[cmd.index("-save_mask") + 1]
            nib.save(nib.Nifti1Image(np.ones((6, 6, 6), np.uint8), np.eye(4)), mask)
        elif prog == "ffs_util_fwhm":
            acf_out = cmd[cmd.index("-acf1D") + 1]
            with open(acf_out, "w") as f:
                f.write("# a b c FWHM\n0.62 2.85 7.10 6.40\n")
            with open(log, "a") as lf:
                lf.write("  4.10  4.30  3.95    4.11\n  0.62  2.85  7.1  6.4\n")
        return 0.25

    monkeypatch.setattr(fwhm_mod, "timed", fake_timed)
    chk = FwhmCheck()
    chk.curation = {}
    chk.with_reference = False
    monkeypatch.setattr(chk, "noise_count", lambda img, r: (0, 24))
    res = chk.run({}, {"sub-01_task-rest_bold.nii.gz": bold, "sub-01_task-rest_bold.json": bjson},
                  tmp_path / "w", "cpu")  # fmt: skip
    assert all(c[0] != "3dFWHMx" for c in cmds)
    assert not any(c[0] in ("3dDeconvolve", "3dcalc", "3dTstat") for c in cmds)  # rest: no design
    assert [t[0] for t in res.timings] == ["ffs"]
    assert res.metrics["reference"]["acf_fwhm_ffs"] == pytest.approx(6.4)


def test_clustsim_compare_tables_and_ffs_only_run(tmp_path, monkeypatch):
    from pathlib import Path

    from fastfuncstuff.benchmark.checks import clustsim as cs_mod
    from fastfuncstuff.benchmark.checks.clustsim import ClustsimCheck, compare_clustsim_tables
    from fastfuncstuff.stats.clustsim import ClustSimTable
    from fastfuncstuff.stats.niml import write_clustsim_niml

    pthr = (0.01, 0.001, 0.0005)
    athr = (0.05, 0.01)
    ref_t = {
        (1, "bi-sided"): ClustSimTable(
            1, "bi-sided", pthr, athr, np.array([[100.0, 140.0], [20.0, 30.0], [10.0, 15.0]]), 10000
        ),
        (2, "bi-sided"): ClustSimTable(
            2, "bi-sided", pthr, athr, np.array([[110.0, 150.0], [22.0, 32.0], [12.0, 18.0]]), 10000
        ),
    }
    ffs_t = {
        (1, "bi-sided"): ClustSimTable(
            1, "bi-sided", pthr, athr, np.array([[102.0, 140.0], [21.0, 30.0], [10.0, 15.0]]), 10000
        ),
        (2, "bi-sided"): ClustSimTable(
            2, "bi-sided", pthr, athr, np.array([[110.0, 150.0], [22.0, 32.0], [12.0, 18.0]]), 10000
        ),
    }
    cmp = compare_clustsim_tables(ref_t, ffs_t)
    assert cmp["p001_a05_nn1_bisided_abs_diff"] == pytest.approx(1.0)
    assert cmp["nn2_bisided_rel_diff_med"] == pytest.approx(0.0)
    assert cmp["max_rel_diff"] == pytest.approx(0.05)

    mask_p = tmp_path / "mask.nii.gz"
    resid_p = tmp_path / "resid.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((10, 10, 10), np.uint8), np.eye(4)), mask_p)
    nib.save(nib.Nifti1Image(np.ones((10, 10, 10, 20), np.float32), np.eye(4)), resid_p)

    monkeypatch.setattr(
        cs_mod, "prepare_residuals", lambda *a, **kw: (resid_p, mask_p, "rest_polort")
    )

    def fake_timed(cmd, cwd, log, **kw):
        if cmd[0] == "3dFWHMx":
            log.write_text(" 4.0 4.0 4.0 4.0\n 0.6 2.5 5.0 6.1\n")
        elif cmd[0] == "ffs_clustsim":
            pref = cmd[cmd.index("-prefix") + 1]
            for nn in (1, 2, 3):
                for tag, sd in (
                    ("1sided", "1-sided"),
                    ("2sided", "2-sided"),
                    ("bisided", "bi-sided"),
                ):
                    write_clustsim_niml(
                        Path(f"{pref}.NN{nn}_{tag}.niml"),
                        np.full((5, 2), 15.0),
                        nn=nn,
                        sidedness=sd,
                        commandline="test",
                        nxyz=(10, 10, 10),
                        dxyz=(2.0, 2.0, 2.0),
                        pthr=(0.01, 0.005, 0.002, 0.001, 0.0005),
                        athr=(0.05, 0.01),
                        n_perms=10000,
                    )
        return 0.5

    monkeypatch.setattr(cs_mod, "timed", fake_timed)
    chk = ClustsimCheck()
    chk.curation = {}
    chk.with_reference = False
    res = chk.run({}, {}, tmp_path / "cs_w", "cpu")
    assert [t[0] for t in res.timings] == ["ffs"]
    assert res.metrics["reference"]["n_mask_voxels"] == pytest.approx(1000.0)


def test_localacf_mask_cap_and_ffs_only(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.checks import localacf as la_mod
    from fastfuncstuff.benchmark.checks.base import NotApplicableError
    from fastfuncstuff.benchmark.checks.localacf import MAX_MASK_VOXELS, LocalAcfCheck

    huge_mask = tmp_path / "huge.nii.gz"
    resid = tmp_path / "r.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((100, 100, 50), np.uint8), np.eye(4)), huge_mask)
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4, 20), np.float32), np.eye(4)), resid)
    monkeypatch.setattr(
        la_mod, "prepare_residuals", lambda *a, **kw: (resid, huge_mask, "rest_polort")
    )

    chk = LocalAcfCheck()
    chk.curation = {}
    chk.with_reference = False
    with pytest.raises(NotApplicableError, match=str(MAX_MASK_VOXELS)):
        chk.run({}, {}, tmp_path / "la_fail", "cpu")

    small_mask = tmp_path / "small.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.uint8), np.eye(4)), small_mask)
    monkeypatch.setattr(
        la_mod, "prepare_residuals", lambda *a, **kw: (resid, small_mask, "rest_polort")
    )
    monkeypatch.setattr(la_mod, "timed", lambda *a, **kw: 0.4)
    res = chk.run({}, {}, tmp_path / "la_ok", "cpu")
    assert [t[0] for t in res.timings] == ["ffs"]
    assert res.metrics["reference"]["n_mask_voxels"] == pytest.approx(512.0)
    # 3dLocalACF refuses < 39 volumes (Forest mb3R2, 27): not applicable, not a failure.
    chk.with_reference = True
    with pytest.raises(NotApplicableError, match="3dLocalACF minimum"):
        chk.run({}, {}, tmp_path / "la_short", "cpu")


def test_nwarp_label_dice_and_ffs_only_run(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.checks import nwarp as nw_mod
    from fastfuncstuff.benchmark.checks.nwarp import NwarpCheck, label_dice_micro

    a = np.array([[[0, 1, 2], [3, 4, 0]]], dtype=np.int16)
    b = np.array([[[0, 1, 2], [3, 0, 0]]], dtype=np.int16)
    dice, exact = label_dice_micro(a, b)
    assert dice == pytest.approx(2 * 3 / 7)
    assert exact == pytest.approx(3 / 4)

    epi = tmp_path / "bold.nii.gz"
    t1 = tmp_path / "t1.nii.gz"
    tpl = tmp_path / "MNI152_2009_template_SSW.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8, 10), np.float32), np.eye(4)), epi)
    nib.save(nib.Nifti1Image(np.ones((10, 10, 10), np.float32), np.eye(4)), t1)
    nib.save(nib.Nifti1Image(np.ones((10, 10, 10, 4), np.float32), np.eye(4)), tpl)

    cmds: list[list[str]] = []

    def fake_timed(cmd, cwd, log, **kw):
        cmds.append(list(cmd))
        prog = cmd[0]
        if "-prefix" in cmd:
            pref = cmd[cmd.index("-prefix") + 1]
            if prog in ("3dTcat", "3dvolreg"):
                nib.save(nib.Nifti1Image(np.ones((8, 8, 8, 10), np.float32), np.eye(4)), pref)
            elif prog == "3dQwarp":
                nib.save(
                    nib.Nifti1Image(np.zeros((10, 10, 10, 3), np.float32), np.eye(4)),
                    pref.replace(".nii.gz", "_WARP.nii.gz"),
                )
                nib.save(
                    nib.Nifti1Image(np.zeros((10, 10, 10, 3), np.float32), np.eye(4)),
                    pref.replace(".nii.gz", "_WARPINV.nii.gz"),
                )
            elif prog in ("3dbucket", "3dresample"):
                nib.save(nib.Nifti1Image(np.ones((10, 10, 10), np.float32), np.eye(4)), pref)
            else:
                nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.float32), np.eye(4)), pref)
        if "-1Dmatrix_save" in cmd:
            n_rows = 10 if prog == "3dvolreg" else 1
            with open(cmd[cmd.index("-1Dmatrix_save") + 1], "w") as f:
                for _ in range(n_rows):
                    f.write("1 0 0 0 0 1 0 0 0 0 1 0\n")
        return 0.3

    monkeypatch.setattr(nw_mod, "template_path", lambda: tpl)
    monkeypatch.setattr(nw_mod, "timed", fake_timed)
    chk = NwarpCheck()
    chk.curation = {}
    chk.with_reference = False
    monkeypatch.setattr(chk, "trim_noise", lambda img, w, l, r: (img, ()))
    res = chk.run({}, {"bold.nii.gz": epi, "t1.nii.gz": t1}, tmp_path / "nw", "cpu")
    assert all(c[0] != "3dNwarpApply" for c in cmds)
    assert [t[0] for t in res.timings] == ["ffs"]
    assert res.metrics["reference"]["n_bold40_voxels"] == pytest.approx(10000.0)
    nw_chains = [c[c.index("-nwarp") + 1] for c in cmds if c[0] == "ffs_nwarp"]
    assert len(nw_chains) == 4
    assert [s.rsplit("/", 1)[-1] for s in nw_chains[0].split()] == [
        "mni_qw_WARP.nii.gz",
        "t12mni.aff12.1D",
        "epi2t1.aff12.1D",
        "motion.aff12.1D",
    ]
    inv_tokens = nw_chains[2].split()
    assert inv_tokens[0].startswith("INV(") and inv_tokens[0].endswith("epi2t1.aff12.1D)")
    assert inv_tokens[1].startswith("INV(") and inv_tokens[1].endswith("t12mni.aff12.1D)")
    assert inv_tokens[2].endswith("mni_qw_WARPINV.nii.gz")


def test_nwarp_boundary_distances_with_reference(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.checks import nwarp as nw_mod
    from fastfuncstuff.benchmark.checks.nwarp import NwarpCheck
    from fastfuncstuff.benchmark.checks.warp_pair import boundary_distances

    lbl_a = np.zeros((10, 10, 10), dtype=np.int32)
    lbl_a[3:7, 3:7, 3:7] = 1
    hd_id, msd_id = boundary_distances(
        lbl_a, lbl_a, np.array([1], dtype=np.int32), spacing=(2.0, 2.0, 2.0)
    )
    assert hd_id[0] == pytest.approx(0.0)
    assert msd_id[0] == pytest.approx(0.0)

    lbl_b = np.zeros((10, 10, 10), dtype=np.int32)
    lbl_b[4:8, 3:7, 3:7] = 1
    hd_sh, msd_sh = boundary_distances(
        lbl_a, lbl_b, np.array([1], dtype=np.int32), spacing=(2.0, 2.0, 2.0)
    )
    assert hd_sh[0] >= 2.0
    assert msd_sh[0] > 0.0

    epi = tmp_path / "bold.nii.gz"
    t1 = tmp_path / "t1.nii.gz"
    tpl = tmp_path / "MNI152_2009_template_SSW.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8, 6), np.float32), np.eye(4)), epi)
    aff_2mm = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(np.ones((10, 10, 10), np.float32), aff_2mm), t1)
    nib.save(nib.Nifti1Image(np.ones((10, 10, 10, 4), np.float32), aff_2mm), tpl)

    def fake_timed(cmd, cwd, log, **kw):
        prog = cmd[0]
        if "-prefix" in cmd:
            pref = cmd[cmd.index("-prefix") + 1]
            if prog in ("3dTcat", "3dvolreg"):
                nib.save(nib.Nifti1Image(np.ones((8, 8, 8, 6), np.float32), np.eye(4)), pref)
            elif prog == "3dQwarp":
                nib.save(
                    nib.Nifti1Image(np.zeros((10, 10, 10, 3), np.float32), aff_2mm),
                    pref.replace(".nii.gz", "_WARP.nii.gz"),
                )
                nib.save(
                    nib.Nifti1Image(np.zeros((10, 10, 10, 3), np.float32), aff_2mm),
                    pref.replace(".nii.gz", "_WARPINV.nii.gz"),
                )
            elif prog in ("3dbucket", "3dresample"):
                nib.save(nib.Nifti1Image(np.ones((10, 10, 10), np.float32), aff_2mm), pref)
            elif prog in ("3dNwarpApply", "ffs_nwarp"):
                interp = cmd[cmd.index("-interp") + 1]
                if interp == "NN":
                    arr = lbl_a if prog == "3dNwarpApply" else lbl_b
                    nib.save(nib.Nifti1Image(arr[..., None].astype(np.int16), aff_2mm), pref)
                elif "bold40" in pref:
                    nib.save(nib.Nifti1Image(np.ones((10, 10, 10, 6), np.float32), aff_2mm), pref)
                elif "inv_wsinc5" in pref:
                    nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.float32), np.eye(4)), pref)
                else:
                    nib.save(nib.Nifti1Image(np.ones((10, 10, 10), np.float32), aff_2mm), pref)
            else:
                nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.float32), np.eye(4)), pref)
        if "-1Dmatrix_save" in cmd:
            n_rows = 6 if prog == "3dvolreg" else 1
            with open(cmd[cmd.index("-1Dmatrix_save") + 1], "w") as f:
                for _ in range(n_rows):
                    f.write("1 0 0 0 0 1 0 0 0 0 1 0\n")
        return 0.25

    def fake_timed_cached(cmd, stamp, outputs, cwd, log, **kw):
        return fake_timed(cmd, cwd, log, **kw)

    monkeypatch.setattr(nw_mod, "template_path", lambda: tpl)
    monkeypatch.setattr(nw_mod, "timed", fake_timed)
    monkeypatch.setattr(nw_mod, "timed_cached", fake_timed_cached)
    monkeypatch.setattr(nw_mod, "afni_version", lambda *a: "test")
    chk = NwarpCheck()
    chk.curation = {}
    chk.with_reference = True
    monkeypatch.setattr(chk, "trim_noise", lambda img, w, l, r: (img, ()))
    res = chk.run({}, {"bold.nii.gz": epi, "t1.nii.gz": t1}, tmp_path / "nw_ref", "cpu")
    m = res.metrics["reference"]
    assert m["nn_label_hd95_mm"] == pytest.approx(float(hd_sh[0]))
    assert m["nn_label_msd_mm"] == pytest.approx(float(msd_sh[0]))
    assert m["nn_label_hd95_mm"] >= 2.0


def test_bbr_ffs_only_run(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.checks import bbr as bbr_mod
    from fastfuncstuff.benchmark.checks.bbr import BbrCheck

    epi = tmp_path / "epi.nii.gz"
    t1 = tmp_path / "t1.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((16, 16, 16, 6), np.float32), np.eye(4)), epi)
    nib.save(nib.Nifti1Image(np.ones((16, 16, 16), np.float32), np.eye(4)), t1)

    mask = np.zeros((16, 16, 16), np.uint8)
    mask[1:15, 1:15, 1:15] = 1
    wm = np.zeros((16, 16, 16), np.float32)
    wm[3:13, 3:13, 3:13] = 0.5
    wm[5:11, 5:11, 5:11] = 1.0
    epi_good = np.where(wm > 0.7, 50.0, np.where(mask > 0, 120.0, 0.0)).astype(np.float32)

    cmds: list[list[str]] = []

    def fake_timed(cmd, cwd, log, **kw):
        cmds.append(list(cmd))
        prog = cmd[0]
        pref = cmd[cmd.index("-prefix") + 1] if "-prefix" in cmd else ""
        if prog == "3dTstat":
            nib.save(nib.Nifti1Image(epi_good, np.eye(4)), pref)
        elif prog == "ffs_segment":
            nib.save(
                nib.Nifti1Image(np.ones((16, 16, 16), np.float32), np.eye(4)),
                f"{pref}_brain.nii.gz",
            )
            nib.save(nib.Nifti1Image(mask, np.eye(4)), f"{pref}_brainmask.nii.gz")
            nib.save(nib.Nifti1Image(1.0 - wm, np.eye(4)), f"{pref}_c1.nii.gz")
            nib.save(nib.Nifti1Image(wm, np.eye(4)), f"{pref}_c2.nii.gz")
            nib.save(nib.Nifti1Image(np.zeros_like(wm), np.eye(4)), f"{pref}_c3.nii.gz")
        elif prog == "ffs_allineate":
            nib.save(nib.Nifti1Image(epi_good, np.eye(4)), pref)
            with open(cmd[cmd.index("-1Dmatrix_save") + 1], "w") as f:
                f.write("1 0 0 0 0 1 0 0 0 0 1 0\n")
        elif prog == "ffs_bbr":
            nib.save(nib.Nifti1Image(epi_good, np.eye(4)), f"{pref}_epi_in_anat.nii.gz")
            with open(f"{pref}_epi2anat.aff12.1D", "w") as f:
                f.write("1 0 0 0 0 1 0 0 0 0 1 0\n")
        return 0.2

    monkeypatch.setenv("FFS_TPM", str(tmp_path / "TPM.nii"))
    monkeypatch.setattr(bbr_mod, "timed", fake_timed)
    chk = BbrCheck()
    chk.curation = {}
    chk.with_reference = False
    monkeypatch.setattr(chk, "trim_noise", lambda img, w, l, r: (img, ()))
    res = chk.run({}, {"epi.nii.gz": epi, "t1.nii.gz": t1}, tmp_path / "bbr_w", "cpu")
    assert all(c[0] != "epi_reg" for c in cmds)
    assert [t[0] for t in res.timings] == ["ffs", "ffs_tissue"]
    assert res.metrics["truth"]["aligned_ffs"] == 1.0
    assert res.metrics["truth"]["delta_wm_contrast_ffs"] == pytest.approx(0.0)


def test_deconvolve_design_gate_and_ffs_only(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.checks import deconvolve as dec_mod
    from fastfuncstuff.benchmark.checks.base import NotApplicableError
    from fastfuncstuff.benchmark.checks.deconvolve import DeconvolveCheck, select_deconv_design

    ev_block = tmp_path / "block_events.tsv"
    ev_block.write_text(
        "onset\tduration\ttrial_type\n10\t20\tA\n50\t20\tA\n90\t20\tA\n130\t20\tA\n"
    )
    with pytest.raises(NotApplicableError):
        select_deconv_design(ev_block, tr=2.0, nt=120)

    ev_few = tmp_path / "few_events.tsv"
    ev_few.write_text("onset\tduration\ttrial_type\n10\t1.0\tA\n30\t1.0\tA\n50\t1.0\tA\n")
    with pytest.raises(NotApplicableError):
        select_deconv_design(ev_few, tr=2.0, nt=100)

    ev_good = tmp_path / "good_events.tsv"
    rows = ["onset\tduration\ttrial_type"]
    for i in range(6):
        rows.append(f"{10 + i * 24}\t1.0\tface")
        rows.append(f"{22 + i * 24}\t1.0\thouse")
    ev_good.write_text("\n".join(rows) + "\n")

    with pytest.raises(NotApplicableError):
        select_deconv_design(ev_good, tr=5.0, nt=120)

    d = select_deconv_design(ev_good, tr=2.0, nt=100)
    assert d.labels == ["face", "house"]
    assert d.window_s == pytest.approx(12.0)  # round((1.0 + 12.0) / 2.0) = 6 -> 6*2.0 = 12.0s
    assert d.n_knots == round(d.window_s / 2.0) + 1
    assert d.polort == 2

    bold = tmp_path / "bold.nii.gz"
    bjson = tmp_path / "bold.json"
    nib.save(nib.Nifti1Image(np.ones((6, 6, 6, 100), np.float32), np.eye(4)), bold)
    bjson.write_text(json.dumps({"RepetitionTime": 2.0}))
    cmds: list[list[str]] = []

    def fake_timed(cmd, cwd, log, **kw):
        cmds.append(list(cmd))
        pref = cmd[cmd.index("-prefix") + 1]
        if cmd[0] == "ffs_deconvolve":
            for lbl in ("face", "house"):
                nib.save(
                    nib.Nifti1Image(np.ones((6, 6, 6, d.n_knots), np.float32), np.eye(4)),
                    f"{pref}_iresp_{lbl}.nii.gz",
                )
        else:
            nib.save(nib.Nifti1Image(np.ones((6, 6, 6), np.float32), np.eye(4)), pref)
        return 0.35

    monkeypatch.setattr(dec_mod, "timed", fake_timed)
    chk = DeconvolveCheck()
    chk.curation = {}
    chk.with_reference = False
    monkeypatch.setattr(chk, "trim_noise", lambda img, w, l, r: (img, ()))
    res = chk.run({}, {"bold.nii.gz": bold, "bold.json": bjson, "good_events.tsv": ev_good},
                  tmp_path / "dec_w", "cpu")  # fmt: skip
    assert all(c[0] != "3dDeconvolve" for c in cmds)
    assert [t[0] for t in res.timings] == ["ffs"]
    assert res.metrics["reference"]["n_conditions"] == 2.0


def test_group_plan_and_ffs_only_run(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark.checks import group as grp_mod
    from fastfuncstuff.benchmark.checks.group import GROUP_SIZE, GroupCheck

    chk = GroupCheck()
    small_man = {
        "dataset_id": "SMALL",
        "cohort": [{"id": f"s{i}", "image": f"s{i}.nii.gz"} for i in range(10)],
    }
    assert chk.plan(small_man, None, 4) == []

    big_man = {
        "dataset_id": "BIG",
        "cohort": [{"id": f"s{i}", "image": f"s{i}.nii.gz"} for i in range(35)],
    }
    units = chk.plan(big_man, None, 5)
    assert len(units) == 2 and all(len(u[1]) == GROUP_SIZE for u in units)

    bids_names = [
        SimpleNamespace(
            datatype="anat",
            suffix="T1w",
            ext=".nii.gz",
            ent={"sub": f"{i:02d}"},
            entities={},
            rel=f"sub-{i:02d}/anat/sub-{i:02d}_T1w.nii.gz",
        )
        for i in range(20)
    ]
    bids_units = chk.plan({"dataset_id": "DS_BIDS"}, SimpleNamespace(names=bids_names), 4)
    assert len(bids_units) == 1 and len(bids_units[0][1]) == GROUP_SIZE

    tpl = tmp_path / "tpl.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((6, 6, 6), np.float32), np.eye(4)), tpl)
    inputs = {}
    for i in range(GROUP_SIZE):
        p = tmp_path / f"sub{i:02d}.nii.gz"
        nib.save(nib.Nifti1Image(np.ones((6, 6, 6), np.float32), np.eye(4)), p)
        inputs[f"sub{i:02d}.nii.gz"] = p

    cmds: list[list[str]] = []

    def fake_timed(cmd, cwd, log, **kw):
        from pathlib import Path

        cmds.append(list(cmd))
        pref = Path(cmd[cmd.index("-prefix") + 1])
        out_p = pref if pref.is_absolute() else cwd / pref
        nib.save(nib.Nifti1Image(np.ones((6, 6, 6), np.float32), np.eye(4)), out_p)
        return 0.2

    monkeypatch.setattr(grp_mod, "template_path", lambda: tpl)
    monkeypatch.setattr(grp_mod, "timed", fake_timed)
    chk.curation = {}
    chk.with_reference = False
    res = chk.run({}, inputs, tmp_path / "grp_w", "cpu")
    assert all(c[0] != "3dttest++" for c in cmds)
    assert [t[0] for t in res.timings] == ["ffs", "ffs_clustsim"]
    assert res.metrics["reference"]["n_subjects"] == float(GROUP_SIZE)


def test_group_parse_clustsim_1d_and_fallback(tmp_path):
    from fastfuncstuff.benchmark.checks.clustsim import compare_clustsim_tables
    from fastfuncstuff.benchmark.checks.group import _read_ttest_clustsim
    from fastfuncstuff.stats.clustsim import ClustSimTable, parse_clustsim_1d

    sample_1d = (
        "# 3dClustSim -prefix cs_sim.CSimA\n"
        "# bi-sided thresholding\n"
        "# CLUSTER SIZE THRESHOLD(pthr,alpha) in Voxels\n"
        "# -NN 1  | alpha = Prob(Cluster >= given size)\n"
        "#  pthr  | .10000 .05000 .02000 .01000\n"
        "# ------ | ------ ------ ------ ------\n"
        " 0.010000    466    666   1087   1683\n"
        " 0.005000    257    376    611    939\n"
        " 0.001000     77    111    192    265\n"
    )
    tab = parse_clustsim_1d(sample_1d, nn=1, sidedness="bi-sided")
    assert tab is not None
    assert tab.pthr == pytest.approx((0.01, 0.005, 0.001))
    assert tab.athr == pytest.approx((0.1, 0.05, 0.02, 0.01))
    assert tab.min_size(0.001, 0.05) == pytest.approx(111.0)

    dset = tmp_path / "cs.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), dset)
    sim_pref = tmp_path / "cs_sim"
    (tmp_path / "cs_sim.CSimA.NN1_bisided.1D").write_text(sample_1d)
    tabs = _read_ttest_clustsim(dset, sim_pref)
    assert (1, "bi-sided") in tabs
    ffs_tab = {
        (1, "bi-sided"): ClustSimTable(
            1,
            "bi-sided",
            (0.01, 0.005, 0.001),
            (0.05, 0.01),
            np.array([[700.0, 1586.0], [385.5, 868.0], [114.3, 259.0]]),
            10000,
        )
    }
    cmp = compare_clustsim_tables(tabs, ffs_tab)
    assert cmp["nn1_bisided_rel_diff_med"] is not None
    assert cmp["p001_a05_nn1_bisided_abs_diff"] == pytest.approx(3.3)


def test_physio_judge_takes_the_most_regular_ecg_series():
    """A raw ECG whose dominant upright wave wanders in latency reads as an irregular beat
    series; inverted, its sharp deflection is a regular train. The judge keeps the regular
    one (ds006947: CV .2 upright, .04 inverted)."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.physio import regular_beats
    from fastfuncstuff.processing.physio import CARDIAC_BAND

    fs, rate = 400.0, 1.2
    t = np.arange(0, 120, 1 / fs)
    beats = np.arange(0.5, 119, 1 / rate)
    rng = np.random.default_rng(0)
    x = np.zeros_like(t)
    for b in beats:
        x -= 3.0 * np.exp(-0.5 * ((t - b) / 0.06) ** 2)  # the regular deflection
        x += 1.2 * np.exp(-0.5 * ((t - b - 0.3 - rng.uniform(-0.2, 0.2)) / 0.06) ** 2)
    upright = regular_beats([("PULSE", t, x)], CARDIAC_BAND, 0, 120)  # one polarity only
    peaks, used, cv = regular_beats([("ECG1", t, x)], CARDIAC_BAND, 0, 120)
    assert used in ("ECG1 (inverted)", "ECG1 (QRS)")
    assert cv < 0.06 < upright[2]  # measured <= .040 against .106
    assert abs(len(peaks) - len(beats)) <= 1


def test_physio_judge_aas_removes_tr_gradient_artifact_on_ecg():
    """In-scanner ECG dominated by a TR-periodic gradient artifact (ds006926: 1/TR = 75/min
    at TR 0.8 s) must have averaged-artifact subtraction applied before beat detection so
    the scanner's 1/TR comb does not impersonate low-CV heartbeats."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.physio import regular_beats
    from fastfuncstuff.processing.physio import CARDIAC_BAND

    fs, tr, hr = 500.0, 0.8, 62.0 / 60.0  # 1/TR = 75/min, true HR = 62/min
    t = np.arange(0, 120, 1 / fs)
    beats = np.arange(0.4, 119.5, 1 / hr)
    ecg = np.zeros_like(t)
    for b in beats:
        ecg += 1.0 * np.exp(-0.5 * ((t - b) / 0.015) ** 2)
    # Strong TR-periodic gradient artifact (10x ECG amplitude)
    grad = 10.0 * np.sin(2 * np.pi * t / tr) + 5.0 * np.sin(4 * np.pi * t / tr)
    peaks, used, cv = regular_beats([("ECG", t, ecg + grad)], CARDIAC_BAND, 0, 120, tr=tr)
    assert "[AAS]" in used
    assert cv < 0.05
    assert abs(60.0 / np.median(np.diff(peaks)) - 62.0) < 1.0


def test_physio_start_contradicting_a_scan_length_recording_is_ignored():
    from fastfuncstuff.benchmark.checks.physio import recording_start

    meta = {"SamplingFrequency": 50.0, "StartTime": -192.0}
    assert recording_start(meta, 30000, 600.0, 2.5)[0] == 0.0  # 600 s log, 600 s scan
    # A curated StartTime override is always honoured even on a scan-length recording
    t0, rule = recording_start({"SamplingFrequency": 400.0, "StartTime": -5.5}, 240000, 600.0, 0.556, curated=True)
    assert t0 == -5.5 and "curated" in rule
    meta["StartTime"] = -1.0  # a small lead on a slightly longer log stays as declared
    assert recording_start(meta, 30050, 600.0, 2.5)[0] == -1.0
    meta["StartTime"] = -192.0  # a log long enough to cover the scan from -192 s stays
    assert recording_start(meta, 39600, 600.0, 2.5)[0] == -192.0


def _pulse(t, beats, width=0.08):
    """A smooth pulse-oximeter wave: one rounded bump per beat."""
    import numpy as np

    x = np.zeros_like(t)
    for b in beats:
        x += np.exp(-0.5 * ((t - b - 0.15) / width) ** 2)
    return x


def test_physio_fundamental_is_a_spectral_peak_not_half_the_rate():
    """A smooth 82/min pulse has little power at 2f and 3f; a harmonic sum alone settled
    on 41/min there (unit 3003). The fundamental must itself be a spectral peak."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.physio import fundamental_rate
    from fastfuncstuff.processing.physio import CARDIAC_BAND

    t = np.arange(0, 300, 1 / 100.0)
    rng = np.random.default_rng(1)
    beats = np.cumsum(60 / 82 + rng.normal(0, 0.02, 420))
    x = _pulse(t, beats[beats < 300], width=0.18) + 0.05 * rng.normal(size=t.size)
    assert abs(fundamental_rate(t, x, CARDIAC_BAND, 3) - 82) < 3


def test_physio_judge_reads_r_peaks_not_r_and_t_waves():
    """An ECG whose T wave is as tall as its R peak reads at twice the rate by a plain
    peak picker (3082: 104/min); the judge keeps the reader whose rate agrees with the
    trace's own fundamental, the R-R train."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.physio import read_beats
    from fastfuncstuff.processing.physio import CARDIAC_BAND

    fs = 250.0
    t = np.arange(0, 240, 1 / fs)
    rng = np.random.default_rng(2)
    beats = np.cumsum(60 / 52 + rng.normal(0, 0.02, 220))
    beats = beats[beats < 239]
    x = np.zeros_like(t)
    for b in beats:
        x += 2.0 * np.exp(-0.5 * ((t - b) / 0.012) ** 2)  # R
        x += 1.6 * np.exp(-0.5 * ((t - b - 0.55) / 0.06) ** 2)  # broad T, half a cycle later
    x += 0.05 * rng.normal(size=t.size)
    r = read_beats([("ECG", t, x)], "cardiac", CARDIAC_BAND, 0, 240)
    assert r["verdict"] != "unreadable"
    assert abs(r["rate"] - 52) < 3


def test_physio_judge_scores_a_heart_rate_that_changes_mid_scan():
    """A clean pulse that speeds from 60 to 95/min (2899) is irregular against one
    global rate but regular beat to beat; it must stay scorable."""
    import numpy as np

    from fastfuncstuff.benchmark.checks.physio import read_beats
    from fastfuncstuff.processing.physio import CARDIAC_BAND

    t = np.arange(0, 480, 1 / 100.0)
    rate = np.where(t < 240, 60.0, 95.0)
    phase = np.cumsum(rate / 60.0) / 100.0
    beats = np.interp(np.arange(1, int(phase[-1])), phase, t)
    x = _pulse(t, beats, width=0.07) + 0.03 * np.random.default_rng(3).normal(size=t.size)
    r = read_beats([("PULSE", t, x)], "cardiac", CARDIAC_BAND, 0, 480)
    assert r["verdict"] in ("clean", "messy")
    assert abs(len(r["peaks"]) - len(beats)) <= 3
