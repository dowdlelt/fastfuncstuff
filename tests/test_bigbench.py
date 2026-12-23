"""Integration boundaries for the ordered benchmark launcher."""

import json

import pytest

from fastfuncstuff.benchmark import bigbench as bb
from fastfuncstuff.benchmark.worklist import Worklist
from fastfuncstuff.cli.bigbench import main


def host(root, checks=("moco", "allineate")):
    (root / "manifests").mkdir(parents=True)
    wl = Worklist(root / bb.WORKLIST)
    wl.set_meta(hostset=root.name, checks=json.dumps(checks))
    for c in checks:
        wl.add_units(c, "demo", [({"sub": "1"}, [])])
    wl.close()
    return root


def test_plan_preserves_export_order_and_pool(tmp_path, capsys):
    roots = [host(tmp_path / name) for name in ("z", "a")]
    assert main([*map(str, roots), "-plan", "-device", "cpu,4", "-until", "08:00"]) == 0
    log = capsys.readouterr().out
    runs = [line for line in log.splitlines() if " -run " in line]
    assert [line.split("-check ")[1].split()[0] for line in runs] == ["moco", "allineate"] * 2
    assert str(roots[0]) in runs[0] and str(roots[1]) in runs[2]
    assert all("-workers 0 -threads 4" in line for line in runs)
    assert len({line.split("-until ")[1] for line in runs}) == 1
    assert not list(tmp_path.glob("*-submit-*"))
    assert not list(tmp_path.glob("*/.bigbench.lock"))


def test_bounded_queue_and_submit(tmp_path, monkeypatch):
    a = host(tmp_path / "a", ("moco",))
    b = host(tmp_path / "b")
    calls = []

    def fake(cmd, root, log, jobs, check):
        assert "-workers 1" in " ".join(cmd)
        assert cmd[-2:] == ["-max_units", "1"]
        calls.append((root, check))
        w = Worklist(root / bb.WORKLIST)
        w.finish(w.claim_next(check=check)["id"])
        w.close()
        bb.refresh(jobs)

    monkeypatch.setattr(bb, "launch", fake)
    assert (
        main([str(a), str(b), "-checks", "allineate", "moco", "-device", "cpu", "-max_units", "2"])
        == 0
    )
    assert calls == [(a, "moco"), (b, "allineate")]
    sub = next(tmp_path.glob("b-submit-*"))
    assert bb.snapshot(sub)[1]["allineate"]["done"] == 1
    assert bb.snapshot(b)[1]["moco"]["pending"] == 1
    with pytest.raises(ValueError):
        bb.queue([sub], None)


def test_refuse_active_or_duplicate_roots_before_any_worker(tmp_path, monkeypatch):
    a, b = host(tmp_path / "a"), host(tmp_path / "b")
    w = Worklist(b / bb.WORKLIST)
    w.claim_next()
    w.close()
    monkeypatch.setattr(bb, "launch", lambda *a: pytest.fail("launched a worker"))
    for args in ([str(a), str(b)], [str(a), str(a)], [str(a), "-checks", "typo"]):
        with pytest.raises(SystemExit):
            main([*args, "-device", "cpu"])
    assert bb.snapshot(b)[1]["moco"]["running"] == 1


def test_failure_exit_and_retry(tmp_path, monkeypatch):
    root = host(tmp_path / "demo", ("moco",))
    w = Worklist(root / bb.WORKLIST)
    w.finish(w.claim_next()["id"], "failed", "bad input")
    w.close()
    actions = []

    def fail(cmd, root, log, jobs, check):
        w = Worklist(root / bb.WORKLIST)
        if "-retry_failed" in cmd:
            actions.append("reset")
            w.reset("failed", check)
        else:
            actions.append("run")
            w.finish(w.claim_next()["id"], "failed", "bad input")
        w.close()
        bb.refresh(jobs)

    monkeypatch.setattr(bb, "launch", fail)
    args = [str(root), "-no_submit", "-device", "cpu"]
    main(args)
    assert not actions
    assert main([*args, "-retry_failed"]) == 1
    assert actions == ["reset", "run"]


def test_expired_deadline_does_not_reopen_or_submit(tmp_path):
    root = host(tmp_path / "demo")
    assert main([str(root), "-device", "cpu", "-until", "2000-01-01T00:00"]) == 0
    assert not list(tmp_path.glob("*-submit-*"))
    assert bb.snapshot(root)[1]["moco"]["pending"] == 1


def test_terminal_shows_active_tool_and_next_check(tmp_path, monkeypatch):
    root = host(tmp_path / "local")
    w = Worklist(root / bb.WORKLIST)
    unit = w.claim_next(check="moco")
    w.close()
    folder = root / "units" / "moco" / "demo" / f"unit{unit['id']:06d}"
    folder.mkdir(parents=True)
    (folder / "commands.log").write_text("$ /env/bin/ffs_moco -device cpu\nLoading data\n")
    jobs = bb.queue([root], None)
    monkeypatch.setenv("NO_COLOR", "1")
    view = bb.render(jobs, live=True)
    assert "ffs_moco" in view and "1 active" in view and "1 queued" in view
    assert view.index("ffs_moco") < view.index("allineate")
    assert "\033" not in view


def test_smoke_limits_claims_even_when_curation_excludes(tmp_path, capsys):
    root = host(tmp_path / "local", ("moco",))
    w = Worklist(root / bb.WORKLIST)
    w.add_units("moco", "demo", [({"sub": "2"}, [])])
    w.close()
    assert main([str(root), "-device", "cpu", "-max_units", "1", "-plan"]) == 0
    assert "-unit_ids 1 -max_units 1" in capsys.readouterr().out


def test_recovery_requires_exclusive_lock(tmp_path, monkeypatch):
    import fcntl

    root = host(tmp_path / "local", ("moco",))
    w = Worklist(root / bb.WORKLIST)
    w.claim_next()
    w.close()
    calls = []

    def recover(cmd, root, log, jobs, check):
        w = Worklist(root / bb.WORKLIST)
        if "-reset_running" in cmd:
            calls.append("recover")
            w.reset("running", check)
        else:
            calls.append("run")
            w.finish(w.claim_next()["id"])
        w.close()
        bb.refresh(jobs)

    monkeypatch.setattr(bb, "launch", recover)
    args = [str(root), "-device", "cpu", "-no_submit", "-reset_running"]
    with (root / ".bigbench.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        assert bb.locked(root)
        with pytest.raises(SystemExit):
            main(args)
        assert not calls
    assert main(args) == 0
    assert calls == ["recover", "run"]


def test_watch_exits_when_launcher_releases_queue_with_pending(tmp_path, monkeypatch):
    root = host(tmp_path / "local")
    state = iter([True, True, False])
    monkeypatch.setattr(bb, "locked", lambda root: next(state))
    monkeypatch.setattr(bb.time, "sleep", lambda s: None)
    assert main([str(root), "-watch"]) == 0


def test_summary_separates_overlapping_pipeline_times():
    from fastfuncstuff.benchmark.work import timing_summary

    text = timing_summary(
        [
            ("ffs_affine", "cuda", 20, 1),
            ("ffs_formwarp", "cuda", 28, 1),
            ("ffs_qwarp", "cuda", 43, 1),
            ("ref_fireants", "cuda", 44, 1),
        ],
        148,
    )
    assert "wall 148.0 s" in text and "ffs_formwarp (cuda) 28.0 s" in text
    assert "ref_fireants (cuda) 44.0 s" in text
    assert "ref 0.0" not in text and "91.0" not in text


def test_stop_packages_completed_work_without_launching_next_check(tmp_path, monkeypatch):
    import signal

    root = host(tmp_path / "demo")
    calls = []

    def drain(cmd, root, log, jobs, check):
        calls.append(check)
        w = Worklist(root / bb.WORKLIST)
        unit = w.claim_next(check=check)
        signal.raise_signal(signal.SIGINT)
        assert bb.stop_requested()
        w.finish(unit["id"])
        w.close()
        bb.refresh(jobs)

    monkeypatch.setattr(bb, "launch", drain)
    assert main([str(root), "-device", "cpu"]) == 130
    assert calls == ["moco"] and not bb.stop_requested() and not bb.locked(root)
    rows = bb.snapshot(next(tmp_path.glob("demo-submit-*")))[1]
    assert rows["moco"]["done"] == 1 and rows["allineate"]["pending"] == 1


def test_queue_budget_limits_retry_reset(tmp_path, capsys):
    root = host(tmp_path / "local", ("moco",))
    w = Worklist(root / bb.WORKLIST)
    w.add_units("moco", "demo", [({"sub": "2"}, [])])
    for _ in range(2):
        w.finish(w.claim_next()["id"], "failed", "bad input")
    assert main([str(root), "-device", "cpu", "-retry_failed", "-max_units", "1", "-plan"]) == 0
    assert "-retry_failed -check moco -unit_ids 1" in capsys.readouterr().out
    assert w.reset("failed", "moco", [1]) == 1
    assert w.status()[0]["n"] == 1
    w.close()


@pytest.mark.parametrize("old_state", ["failed", "running"])
def test_bounded_recovery_only_reports_failures_in_selected_units(
    tmp_path, monkeypatch, capsys, old_state
):
    root = host(tmp_path / "demo", ("moco",))
    w = Worklist(root / bb.WORKLIST)
    w.add_units("moco", "demo", [({"sub": "2"}, [])])
    for _ in range(2):
        unit = w.claim_next()
        if old_state == "failed":
            w.finish(unit["id"], "failed", "bad input")

    def succeed(cmd, root, log, jobs, check):
        if "-run" in cmd:
            w.finish(w.claim_next()["id"])
        else:
            assert cmd[-2:] == ["-unit_ids", "1"]
            w.reset(old_state, check, [1])
        bb.refresh(jobs)

    monkeypatch.setattr(bb, "launch", succeed)
    flag = "-retry_failed" if old_state == "failed" else "-reset_running"
    assert main([str(root), "-device", "cpu", flag, "-max_units", "1", "-no_submit"]) == 0
    assert "failed in moco" not in capsys.readouterr().out
    row = bb.snapshot(root)[1]["moco"]
    assert row["done"] == row[old_state] == 1
    w.close()


def test_deadline_crossed_during_gpu_probe_leaves_unit_pending(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark import work

    root = host(tmp_path / "local", ("moco",))
    w = Worklist(root / bb.WORKLIST)
    monkeypatch.setattr(work, "_load_checks", lambda previous: {"moco": object})
    monkeypatch.setattr(work, "disk_low", lambda root: None)
    marker = tmp_path / "stop"
    monkeypatch.setenv("FFS_BENCH_STOP_FILE", str(marker))
    monkeypatch.setattr(work, "gpu_busy", lambda device: marker.touch())
    assert work.run(w, root, root / "manifests", None, 1, "cuda", True) == 0
    assert bb.snapshot(root)[1]["moco"]["pending"] == 1
    marker.unlink()
    w.finish(w.claim_next()["id"])
    monkeypatch.setattr(work, "gpu_busy", lambda device: pytest.fail("waiting on an empty queue"))
    assert work.run(w, root, root / "manifests", None, 1, "cuda", True) == 0
    w.close()


def test_manifest_error_fails_claim_instead_of_stranding_it(tmp_path, monkeypatch):
    from fastfuncstuff.benchmark import work

    root = host(tmp_path / "demo", ("moco",))
    w = Worklist(root / bb.WORKLIST)
    monkeypatch.setattr(work, "_load_checks", lambda previous: {"moco": object})
    monkeypatch.setattr(work, "disk_low", lambda root: None)
    assert work.run(w, root, root / "manifests", None, 1, "cpu", True) == 1
    assert bb.snapshot(root)[1]["moco"]["failed"] == 1
    w.close()


def test_plan_quotes_environment_and_paths(tmp_path, monkeypatch, capsys):
    import shlex

    monkeypatch.delenv("FFS_TPM", raising=False)
    (tmp_path / "TPM.nii").touch()
    root = host(tmp_path / "space and ' quote", ("moco",))
    assert main([str(root), "-plan", "-device", "cpu"]) == 0
    cmd = next(line for line in capsys.readouterr().out.splitlines() if " -run " in line)
    words = shlex.split(cmd)
    assert words[:2] == [f"FFS_BENCH_ROOT={root}", f"FFS_TPM={tmp_path}/TPM.nii"]
    assert words[words.index("-root") + 1] == str(root)


def _run_for(wl, unit, seconds, status="done"):
    wl.db.execute(
        "UPDATE units SET status=?, claimed_at=1000, finished_at=? WHERE id=?",
        (status, 1000 + seconds, unit["id"]),
    )


def test_balance_shares_time_not_units(tmp_path):
    """An hour-long tool and a ten-minute one: six of the short for each of the long."""
    wl = Worklist(tmp_path / bb.WORKLIST)
    cost = {"glmsingle": 3600.0, "moco": 600.0}
    for c in cost:
        wl.add_units(c, "demo", [({"sub": str(i)}, []) for i in range(100)])
    spent = dict.fromkeys(cost, 0.0)
    for _ in range(35):
        u = wl.claim_next(balance=True)
        _run_for(wl, u, cost[u["check_name"]])
        spent[u["check_name"]] += cost[u["check_name"]]
    assert abs(spent["glmsingle"] - spent["moco"]) <= 3600


def test_balance_counts_units_until_times_are_known(tmp_path):
    """Workers claiming at once, nothing finished yet: they spread over the checks."""
    wl = Worklist(tmp_path / bb.WORKLIST)
    for c in ("a", "b", "c"):
        wl.add_units(c, "demo", [({"sub": str(i)}, []) for i in range(9)])
    got = [wl.claim_next(balance=True)["check_name"] for _ in range(9)]
    assert sorted(got) == sorted("abc" * 3)


def test_a_check_that_only_fails_is_noticed(tmp_path):
    wl = Worklist(tmp_path / bb.WORKLIST)
    for c in ("broken", "fine"):
        wl.add_units(c, "demo", [({"sub": str(i)}, []) for i in range(4)])
    for u in wl.db.execute("SELECT * FROM units").fetchall():
        ok = u["check_name"] == "fine" and u["id"] % 2
        _run_for(wl, u, 10, "done" if ok else "failed")
    assert wl.failing_checks(0, 3) == {"broken"}
    assert wl.failing_checks(5000, 3) == set()  # failures of an earlier run


def test_endless_keeps_scores_and_files_of_the_first_units_only(tmp_path):
    from fastfuncstuff.benchmark import work
    from fastfuncstuff.benchmark.hostset import submit

    root = host(tmp_path / "a", ("moco",))
    wl = Worklist(root / bb.WORKLIST)
    wl.set_meta(keep="scores")
    wl.add_units("moco", "demo", [({"sub": str(i)}, []) for i in range(2, 8)])
    for i in range(5):
        u = wl.claim_next()
        d = root / "units" / "moco" / "demo" / f"unit{u['id']:06d}"
        d.mkdir(parents=True)
        (d / "params.1D").write_text("0 1 2")
        (d / "series.nii").write_bytes(b"0" * 2_000_000)
        wl.record_artifact(u["id"], d / "params.1D", "keep")
        wl.record_artifact(u["id"], d / "series.nii", "regenerable")
        wl.record_metrics(u["id"], "truth", {"err": float(i)})
        wl.finish(u["id"])
        assert work.keep_scores_only(wl, u["id"], "moco", d) >= 2_000_000
    assert len(list(root.rglob("params.1D"))) == work.SAMPLE_UNITS
    assert not list(root.rglob("series.nii"))
    out = submit(root, tmp_path / "sent")
    sent = Worklist(out / bb.WORKLIST)
    assert sent.db.execute("SELECT COUNT(*) FROM metrics").fetchone()[0] == 5
    assert sent.db.execute("SELECT COUNT(*) FROM units").fetchone()[0] == 5  # not the queued two
    assert sent.db.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0] == work.SAMPLE_UNITS
    assert len(list(out.rglob("params.1D"))) == work.SAMPLE_UNITS
    assert wl.db.execute("SELECT COUNT(*) FROM units WHERE status='pending'").fetchone()[0] == 2


def test_endless_runs_every_check_in_one_pool(tmp_path, monkeypatch):
    a = host(tmp_path / "a")
    seen = []

    def fake(cmd, root, log, jobs, check, every=None):
        seen.append(cmd)
        assert every[0] > 0 and bb.os.environ["FFS_BENCH_REFSTORE"] == "off"
        w = Worklist(root / bb.WORKLIST)
        w.finish(w.claim_next(balance=True)["id"])
        w.close()
        bb.refresh(jobs)

    monkeypatch.setenv("FFS_BENCH_REFSTORE", "")
    monkeypatch.setenv("FFS_BENCH_CACHE_GB", "1")
    monkeypatch.setattr(bb, "launch", fake)
    assert main([str(a), "-endless", "-device", "cpu", "-max_units", "1"]) == 0
    assert len(seen) == 1 and "-balance" in seen[0] and "-check" not in seen[0]
    sub = next(tmp_path.glob("a-submit-*"))
    assert sum(r["done"] for r in bb.snapshot(sub)[1].values()) == 1
