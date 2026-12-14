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
