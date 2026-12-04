"""reml check: which events are modelled, and betas/t/F paired by label, not position."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from fastfuncstuff.benchmark.checks.reml import _conditions, event_columns, is_baseline
from fastfuncstuff.benchmark.validation import compare_glm_buckets
from fastfuncstuff.io.afni import _set_afni_brick_labels


@pytest.mark.parametrize(
    ("name", "baseline"),
    [("rest", True), ("Fixation", True), ("fixation_cross", True), ("REST block", True),
     ("null-trial", True), ("ITI", True), ("restaurant", False), ("congruent_correct", False),
     ("offset_task", False), ("face", False)],
)  # fmt: skip
def test_baseline_rows_are_not_conditions(name, baseline):
    assert is_baseline(name) is baseline


def test_events_keep_conditions_and_drop_baseline(tmp_path):
    ev = tmp_path / "ev.tsv"
    rows = ["onset\tduration\tCondition"]  # capitalised, as ds000210 writes it
    rows += [f"{10 * i}\t2\t{'face' if i % 2 else 'house'}" for i in range(8)]
    rows += [f"{10 * i + 5}\t3\tfixation" for i in range(8)]
    ev.write_text("\n".join(rows) + "\n")
    assert event_columns(rows[0].split("\t"))[2] == "Condition"
    assert sorted(_conditions(ev)) == ["face", "house"]


def _bucket(path, labels, data):
    img = nib.Nifti1Image(np.stack(data, axis=-1).astype(np.float32), np.eye(4))
    _set_afni_brick_labels(img.header, labels)
    nib.save(img, path)


def test_buckets_pair_by_label_and_report_beta_scale(tmp_path):
    rng = np.random.default_rng(0)
    shape = (8, 8, 6)
    beta, t = rng.standard_normal(shape), rng.standard_normal(shape) * 4
    f = t**2
    mask = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.ones(shape, np.uint8), np.eye(4)), mask)
    _bucket(tmp_path / "ref.nii.gz", ["Full_Fstat", "a#0_Coef", "a#0_Tstat"], [f, beta, t])
    # other order, and betas on a design scaled by 2: r is 1 everywhere, the slope says 2
    _bucket(tmp_path / "ffs.nii.gz", ["a#0_Tstat", "a#0_Coef", "Full_Fstat"], [t, 2 * beta, f])
    st = compare_glm_buckets(tmp_path / "ref.nii.gz", tmp_path / "ffs.nii.gz", mask)
    assert st["coef_min_r"] == pytest.approx(1.0)
    assert st["tstat_min_r"] == pytest.approx(1.0)
    assert st["fstat_full_r"] == pytest.approx(1.0)
    assert st["coef_slope"] == pytest.approx(2.0)
    assert st["tstat_dice"] == pytest.approx(1.0)
    assert st["n_labels"] == 3
