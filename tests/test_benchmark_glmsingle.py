"""glmsingle check: which sessions are GLMsingle designs, and how sessions are planned."""

from __future__ import annotations

import pytest

from fastfuncstuff.benchmark import census
from fastfuncstuff.benchmark.checks.base import NotApplicableError
from fastfuncstuff.benchmark.checks.glmsingle import (
    GlmsingleCheck,
    glmsingle_polydeg,
    select_design,
)


def _events(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("onset\tduration\ttrial_type\n" + "".join(f"{o}\t{d}\t{c}\n" for o, d, c in rows))
    return p


def test_design_snaps_onsets_and_needs_repeats(tmp_path):
    a = _events(tmp_path, "a.tsv", [(4.05, 4, "face"), (8, 4, "house"), (300, 4, "face")])
    b = _events(tmp_path, "b.tsv", [(6, 4, "face"), (10, 4, "car")])
    d = select_design([a, b], 2.0, [100, 100], {})
    assert d.runs[0] == [(4.0, "face"), (8.0, "house")]  # 300 s is past the run's end
    assert d.stimdur == 4.0 and d.conditions == ["car", "face", "house"]

    c = _events(tmp_path, "c.tsv", [(6, 4, "car")])
    e = _events(tmp_path, "e.tsv", [(6, 4, "bike")])
    with pytest.raises(NotApplicableError, match="repeats"):
        select_design([c, e], 2.0, [100, 100], {})


def test_design_rejects_off_grid_onsets_and_mixed_durations(tmp_path):
    off = [
        _events(tmp_path, f"o{i}.tsv", [(k * 4 + 1.0, 4, "x") for k in range(10)]) for i in range(2)
    ]
    with pytest.raises(NotApplicableError, match="TR-locked"):
        select_design(off, 2.0, [100, 100], {})
    mixed = [
        _events(tmp_path, f"m{i}.tsv", [(k * 4, 2 + k % 2, "x") for k in range(10)])
        for i in range(2)
    ]
    with pytest.raises(NotApplicableError, match="durations"):
        select_design(mixed, 2.0, [100, 100], {})


def test_design_rejects_two_trials_on_one_tr(tmp_path):
    runs = [
        _events(tmp_path, f"f{i}.tsv", [(4, 1, "a"), (4.1, 1, "b"), (8, 1, "a")]) for i in range(2)
    ]
    with pytest.raises(NotApplicableError, match="one TR"):
        select_design(runs, 2.0, [100, 100], {})


def test_polydeg_matches_glmsingle():
    # GLMsingle: round(run minutes / 2), half up: 5 min -> 3, 3 min -> 2, 7 min -> 4
    assert [glmsingle_polydeg(n, 2.0) for n in (150, 90, 210)] == [3, 2, 4]


def test_plan_groups_runs_by_session():
    names = []
    for sub, runs in (("01", 3), ("02", 1)):
        for r in range(1, runs + 1):
            stem = f"sub-{sub}/func/sub-{sub}_task-loc_run-{r}"
            names += [f"{stem}_bold.nii.gz", f"{stem}_events.tsv"]
    index = census.Index({n: 1 for n in names + ["task-loc_bold.json"]})
    man = {
        "dataset_id": "dsX",
        "acquisitions": [{"id": "task-loc_bold", "offers": ["events", "epi_2d"]}],
    }
    chk = GlmsingleCheck()
    chk.qualifies = lambda m, a: True  # type: ignore[method-assign]
    units = chk.plan(man, index, 5)
    assert len(units) == 1  # sub-02 has one run
    key, inputs = units[0]
    assert key["sub"] == "01" and key["n_runs"] == 3
    assert sum(i.endswith("_bold.nii.gz") for i in inputs) == 3
    assert sum(i.endswith("_events.tsv") for i in inputs) == 3


def test_grid_factor_finds_the_coarsest_locking_grid(tmp_path):
    from fastfuncstuff.benchmark.checks.glmsingle import grid_factor

    on_tr = [
        _events(tmp_path, f"a{i}.tsv", [(k * 4.0, 1, "x") for k in range(10)]) for i in range(2)
    ]
    half = [
        _events(tmp_path, f"h{i}.tsv", [(k * 4.0 + 1.0, 1, "x") for k in range(10)])
        for i in range(2)
    ]
    odd = [
        _events(tmp_path, f"o{i}.tsv", [(k * 4.0 + 0.37, 1, "x") for k in range(10)])
        for i in range(2)
    ]
    assert grid_factor(on_tr, 2.0) == 1
    assert grid_factor(half, 2.0) == 2  # onsets at TR/2: resample to 1 s
    with pytest.raises(NotApplicableError, match="no grid"):
        grid_factor(odd, 2.0)


def test_design_rejects_a_run_without_trials(tmp_path):
    a = _events(tmp_path, "a.tsv", [(4, 1, "x"), (8, 1, "y"), (12, 1, "x")])
    late = _events(tmp_path, "b.tsv", [(300, 1, "x")])  # past the run's end: no trials here
    with pytest.raises(NotApplicableError, match="no trials"):
        select_design([a, late], 2.0, [100, 100], {})
