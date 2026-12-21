"""crossrun's planning (which runs pair up) and its image judge."""

import numpy as np
import pytest

from fastfuncstuff.benchmark.census import parse_name
from fastfuncstuff.benchmark.checks.crossrun import common_mask, pair_runs, scaled_nrms


def _names(*rels):
    return [parse_name(f"{r}_bold.nii.gz") for r in rels]


def test_pairs_keep_to_one_subject_and_name_their_scope():
    names = _names(*(f"sub-{s}/ses-{e}/func/sub-{s}_ses-{e}_task-x_run-{r}_echo-{k}"
                     for s in "12" for e in "ab" for r in "12" for k in "12"))  # fmt: skip
    pairs = pair_runs(names, "ds", 2)
    assert [p[0] for p in pairs] == ["within"] * 2 + ["across"] * 2
    for scope, a, b in pairs:
        assert a[0] == b[0] and a[:3] != b[:3]
        assert (a[1] == b[1]) == (scope == "within")
        assert "echo-1" in a[3].rel and "echo-1" in b[3].rel
    assert {a[0] for s, a, _ in pairs if s == "within"} == {"1", "2"}  # subjects first


def test_a_pair_is_not_planned_twice_in_opposite_directions():
    names = _names(*(f"sub-1/func/sub-1_task-x_run-{r}" for r in "12"))
    assert len(pair_runs(names, "ds", 5)) == 1


def test_nrms_forgives_gain_but_not_a_shift_and_lost_brain_counts():
    rng = np.random.default_rng(0)
    base = np.zeros((24, 24, 24))
    base[4:20, 4:20, 4:20] = 100 + 20 * rng.random((16, 16, 16))
    gone = base.copy()
    gone[:, :, 12:] = 0
    moved = {"a": base * 1.7, "b": np.roll(base, 1, 0), "lost": gone}
    m = common_mask(base, moved)
    nrms = {k: scaled_nrms(base, v, m)[0] for k, v in moved.items()}
    assert nrms["a"] == pytest.approx(0, abs=1e-9)
    assert nrms["b"] > 0.02 and nrms["lost"] > nrms["b"]
