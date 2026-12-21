"""work -revalidate: sample unverified runs by code version, rerun, compare, record."""

from __future__ import annotations

import json
import math

import pytest

from fastfuncstuff import tool_versions
from fastfuncstuff.benchmark import report as R
from fastfuncstuff.benchmark import revalidate as V
from fastfuncstuff.benchmark.checks.moco import MocoCheck
from fastfuncstuff.benchmark.worklist import Worklist

pytest.importorskip("pandas")


def test_scores_agree_within_summation_noise_and_never_across_a_verdict():
    old = {"truth.rms": 1.234567, "truth.ok": 1.0, "truth.nan": math.nan}
    assert V.scores_agree(old, {**old, "truth.rms": 1.234567 * (1 + 1e-7)})[0]
    ok, n, worst = V.scores_agree(old, {**old, "truth.rms": 1.25})
    assert not ok and n == 2 and list(worst) == ["truth.rms"]
    assert not V.scores_agree(old, {**old, "truth.ok": 0.0})[0]
    assert not V.scores_agree(old, {**old, "truth.nan": 0.5})[0]  # a score appearing is a change
    # a difference score (ffs minus reference) moves on the scale of its pass line
    diff = {"reference.a_abs_diff": 4.6e-4}
    assert not V.scores_agree(diff, {"reference.a_abs_diff": 3.7e-4})[0]
    assert V.scores_agree(diff, {"reference.a_abs_diff": 3.7e-4}, {"reference.a_abs_diff": 0.05})[0]
    assert not V.scores_agree(diff, {"reference.a_abs_diff": 0.02}, {"reference.a_abs_diff": 0.05})[
        0
    ]


@pytest.fixture(autouse=True)
def _toy_runs_are_current(monkeypatch):
    """The toy runs record no version, which reads as 1.0.0."""
    monkeypatch.setitem(tool_versions.TOOL_VERSIONS, "ffs_moco", "1.0.0")


def _unit(wl, uid, sha, rms, device="cpu"):
    wl.record_metrics(uid, "reference", {"rms_ffs": rms, "rms_ref": 9.0})
    wl.record_timing(uid, "ffs", device, 1.0, 1)
    wl.record_provenance(uid, "ffs", {"ffs_sha": sha})
    wl.finish(uid, "done")


def test_pick_one_group_per_code_version_then_compare_records_agreement(tmp_path, monkeypatch):
    root = tmp_path / "bench"
    (root / "manifests").mkdir(parents=True)
    wl = Worklist(root / "worklist.sqlite")
    keys = [({"sub": f"{i:02d}"}, [f"x{i}"]) for i in range(6)]
    wl.add_units("moco", "dsA", keys[:3])
    wl.add_units("moco", "dsB", keys[3:])
    ids = [wl.claim_next()["id"] for _ in range(6)]
    # a and a2 share tool code (one group); b is another version; head is current
    for uid, sha in zip(ids, ("a", "a2", "b", "a", "b", "head"), strict=True):
        _unit(wl, uid, sha, 1.0)
    wl.record_timing(ids[0], "ffs", "mps", 1.0, 1)  # an MPS run: not rerunnable here
    wl.db.execute("DELETE FROM timings WHERE unit_id=? AND device='cpu'", (ids[0],))
    monkeypatch.setattr(R, "repo_head", lambda: "head")
    same = {frozenset({"a", "a2"})}
    monkeypatch.setattr(R, "code_changed", lambda x, y, f: x != y and frozenset({x, y}) not in same)
    picked = V.pick_units(root, "moco", MocoCheck.report, n=1, devices=("cpu", "cuda"))
    groups = {"a" if p["from_sha"] in ("a", "a2") else p["from_sha"] for p in picked}
    assert len(picked) == 2 and groups == {"a", "b"}  # head's run is fresh, not picked
    assert ids[0] not in {p["unit_id"] for p in picked}  # stored on MPS

    for ds in ("dsA", "dsB"):
        (root / "manifests" / f"{ds}.yaml").write_text("dataset_id: x\n")
    out = V.export_set(wl, root, root / "manifests", "moco", picked, "cpu")
    hs = Worklist(out / "worklist.sqlite")
    moved = picked[1]["unit_id"]
    for p in picked:
        hs.db.execute("UPDATE units SET status='running' WHERE id=?", (p["unit_id"],))
        _unit(hs, p["unit_id"], "head", 1.5 if p["unit_id"] == moved else 1.0 + 1e-9)
    hs.close()
    rows = {r["unit_id"]: r for r in V.compare_and_record(wl, root, out, "moco", MocoCheck.report)}
    assert rows[picked[0]["unit_id"]]["agree"] and not rows[moved]["agree"]
    assert "reference.rms_ffs" in rows[moved]["worst"]  # the reference's own score is not compared
    assert "reference.rms_ref" not in rows[moved]["worst"] and rows[moved]["n"] == 1
    stored = wl.db.execute("SELECT unit_id, agree, worst FROM revalidations").fetchall()
    assert {(u, a) for u, a, _ in stored} == {(picked[0]["unit_id"], 1), (moved, 0)}
    assert json.loads(next(w for u, _, w in stored if u == moved))["reference.rms_ffs"] == [
        1.0,
        1.5,
    ]
    wl.close()


def test_rerun_matches_the_stored_runs_sides(tmp_path, monkeypatch):
    """An ffs-only stored run is rerun ffs-only: judges such as blipflip's mask change with
    the reference, so a full rerun 'disagreed' with no code change (2026-12-16)."""
    from fastfuncstuff.benchmark import hostset, work

    root = tmp_path / "bench"
    (root / "manifests").mkdir(parents=True)
    (root / "manifests" / "dsA.yaml").write_text("dataset_id: x\n")
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("moco", "dsA", [({"sub": f"{i:02d}"}, [f"x{i}"]) for i in range(2)])
    ids = [wl.claim_next()["id"] for _ in range(2)]
    for uid in ids:
        _unit(wl, uid, "old", 1.0)
    wl.record_provenance(ids[0], "run", {"sides": "ffs"})
    wl.record_provenance(ids[1], "run", {"sides": "all"})
    monkeypatch.setattr(R, "repo_head", lambda: "head")
    monkeypatch.setattr(R, "code_changed", lambda x, y, f: x != y)
    calls = []
    monkeypatch.setattr(work, "run", lambda hs, out, *a, ffs_only, **k: calls.append(
        ({u for (u,) in hs.db.execute("SELECT id FROM units")}, ffs_only)))  # fmt: skip
    monkeypatch.setattr(hostset, "ingest", lambda *a: None)
    V.revalidate(wl, root, root / "manifests", "moco", 2, {"ffs_only": False}, ("cpu",))
    assert sorted(calls, key=lambda c: c[1]) == [({ids[1]}, False), ({ids[0]}, True)]
    wl.close()


def test_query_units_rebuilds_a_set_from_the_central_worklist(monkeypatch):
    """A host set is a view on the worklist: -from_host rebuilds a lost one, -stale picks
    units with no current run, -unverified units whose current runs are all unverified."""
    import pandas as pd

    from fastfuncstuff.benchmark import hostset

    runs = pd.DataFrame(
        [  # unit, host, stale, unverified
            (1, "epyc16", True, False), (1, "local", False, False),  # rerun here: current
            (2, "epyc16", True, False),  # only an aged run
            (3, "epyc16", False, True),  # current but unverified
            (4, "mac", False, True), (4, "local", False, False),  # verified elsewhere
            (5, "mac", True, False),
        ],
        columns=["unit_id", "host", "stale", "unverified"],
    )  # fmt: skip
    monkeypatch.setattr(R, "load_check", lambda *a, **k: (runs, None, None))
    q = lambda **k: hostset.query_units(None, ["moco"], **k).get("moco", set())  # noqa: E731
    assert q(from_hosts=("epyc16",)) == {1, 2, 3}
    assert q(stale=True) == {2, 5}
    assert q(unverified=True) == {3}
    assert q(stale=True, unverified=True, from_hosts=("epyc16",)) == {2, 3}
