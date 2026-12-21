"""The distance-over-the-brain score, scores added to old runs, and the accuracy table."""

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from fastfuncstuff.benchmark import paper, rescore
from fastfuncstuff.benchmark.report_spec import Metric, ReportSpec
from fastfuncstuff.benchmark.validation import brain_displacement


def _aff12(path, *mats):
    np.savetxt(path, np.array([np.asarray(m)[:3].ravel() for m in mats]))
    return path


def test_brain_displacement_ignores_where_the_scanner_origin_is(tmp_path):
    """The same small rotation about the head's own centre is the same disagreement wherever
    the head sits; the translation column it replaces grows with the distance."""
    th = np.deg2rad(0.5)
    rot = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    got, column = [], []
    for offset in (0.0, 150.0):
        aff = np.diag([3.0, 3.0, 3.0, 1.0])
        aff[:3, 3] = offset - 30.0
        img = tmp_path / f"m{offset}.nii"
        nib.save(nib.Nifti1Image(np.ones((21, 21, 21), np.float32), aff), img)
        c = np.array([-offset, -offset, offset])  # the centre, in AFNI's RAI mm
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = rot, c - rot @ c
        a = _aff12(tmp_path / "a.1D", np.eye(4), np.eye(4))
        b = _aff12(tmp_path / "b.1D", np.eye(4), m)
        got.append(brain_displacement(a, b, img))
        column.append(np.abs(m[:3, 3]).max())
    assert got[0]["disp_rms_max_mm"] > 0.1
    assert got[1]["disp_rms_max_mm"] == pytest.approx(got[0]["disp_rms_max_mm"], rel=1e-3)
    assert got[0]["disp_rms_median_mm"] == pytest.approx(got[0]["disp_rms_max_mm"] / 2, rel=1e-3)
    assert column[1] > 1.0 > column[0]


def test_rescore_fills_only_what_the_run_did_not_record(tmp_path):
    runs = pd.DataFrame({"host": ["new", "old", "older"], "unit_id": [1, 1, 1],
                         "finished_at": [30.0, 20.0, 10.0], "stale": [False, False, True]})  # fmt: skip
    df = pd.DataFrame({"host": ["new", "new"], "unit_id": [1, 2], "finished_at": [30.0, 31.0],
                       "x.r": [np.nan, 0.5]})  # fmt: skip
    p = rescore.table_path(tmp_path, "c")
    p.parent.mkdir()
    pd.DataFrame({"host": ["old", "older", "new"], "unit_id": [1, 1, 2],
                  "finished_at": [20.0, 10.0, 31.0], "x.r": [0.9, 0.1, 0.7]}).to_csv(p, index=False)  # fmt: skip
    # unit 1: the latest run kept no file, so its newest run that still stands; unit 2 keeps its own
    assert rescore.merge(tmp_path, "c", df, runs)["x.r"].tolist() == [0.9, 0.5]


def test_accuracy_keeps_every_unit_and_grades_only_gated_measures():
    spec = ReportSpec(
        summary="", tools={"ffs": "ffs_x", "ref": "refx"}, timing={"ffs": "ffs_x", "ref": "refx"},
        references=("ref",),
        metrics=(Metric("reference.mm", "distance", line=0.5, headline=True),
                 Metric("truth.dice_{tool}", "Dice", better="higher", line=0.9)),
        info=(("truth.dice_{tool}", "ffs", "ref"),),
    )  # fmt: skip
    df = pd.DataFrame({"host": "h", "unit_id": [1, 2, 3], "dataset": "d",
                       "reference.mm": [0.1, 0.2, 0.9],
                       "truth.dice_ffs": [0.8, 0.8, 0.8], "truth.dice_ref": [0.7, 0.8, 0.9]})  # fmt: skip
    # timed through the warm daemon, and one unit with no timing at all
    tim = pd.DataFrame({"host": "h", "unit_id": [1, 2], "side": "ffs_warm", "arch": "A (CPU)"})
    acc = paper.accuracy_table({"x": (spec, df, tim)})
    assert acc.groupby("paired").size().to_dict() == {False: 3, True: 3}
    assert acc.ffs_arch.tolist()[:3] == ["A (CPU)", "A (CPU)", paper.OTHER]
    g = paper.gate_table(acc).set_index("measure")
    assert g.loc["distance", "inside"] == pytest.approx(2 / 3)
    diff = g.loc["Dice: ffs_x minus refx"]
    assert np.isnan(diff.gate) and np.isnan(diff.inside)
    assert diff["median"] == pytest.approx(0)
