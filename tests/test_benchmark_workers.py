"""benchmark.workers: core grouping and slots for parallel workers; shared-cache pruning."""

from __future__ import annotations

from pathlib import Path

import pytest

from fastfuncstuff.benchmark.workers import (
    core_slots,
    cpu_cores,
    default_workers,
    ram_workers,
    thread_env,
)
from fastfuncstuff.benchmark.worklist import Worklist


def _sysfs(tmp_path, n_cores, smt):
    """Linux numbering: logical c and c + n_cores are siblings of physical core c."""
    for core in range(n_cores):
        sibs = ",".join(str(core + k * n_cores) for k in range(smt))
        for k in range(smt):
            d = tmp_path / f"cpu{core + k * n_cores}" / "topology"
            d.mkdir(parents=True)
            (d / "thread_siblings_list").write_text(sibs + "\n")
    return str(tmp_path)


def test_cores_group_smt_siblings_and_slots_are_disjoint(tmp_path):
    sysfs = _sysfs(tmp_path, n_cores=8, smt=2)
    cores = cpu_cores(set(range(16)), sysfs)
    assert cores[:2] == [[0, 8], [1, 9]] and len(cores) == 8
    slots = core_slots(cores, workers=2, threads=3)
    assert slots == [[0, 1, 2, 8, 9, 10], [3, 4, 5, 11, 12, 13]]
    with pytest.raises(ValueError, match="physical cores"):
        core_slots(cores, workers=3, threads=3)


def test_restricted_affinity_and_missing_topology(tmp_path):
    from fastfuncstuff.benchmark.workers import full_cpu_cores

    sysfs = _sysfs(tmp_path, n_cores=4, smt=2)
    assert cpu_cores({0, 4, 1}, sysfs) == [[0, 4], [1]]  # only allowed CPUs are handed out
    # A split SMT half-core (4 without sibling 0) sorts after whole cores and is dropped
    # by full_cpu_cores so a worker never runs 6 threads on 5.5 cores (epyc4 worker 0/10).
    assert cpu_cores({4, 1, 5, 2, 6}, sysfs) == [[1, 5], [2, 6], [4]]
    assert full_cpu_cores({4, 1, 5, 2, 6}, sysfs) == [[1, 5], [2, 6]]
    assert cpu_cores({0, 1}, str(tmp_path / "nowhere")) == [[0], [1]]

    # Hybrid CPU: 2-thread P-cores (0,1 and 2,3) + 1-thread whole E-cores (4, 5).
    # Dropping a split P-core (only 0 of {0,1}) must NOT drop the whole 1-thread E-cores.
    hybrid = tmp_path / "hybrid"
    for c, sibs in ((0, "0,1"), (1, "0,1"), (2, "2,3"), (3, "2,3"), (4, "4"), (5, "5")):
        d = hybrid / f"cpu{c}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(sibs + "\n")
    assert full_cpu_cores({0, 2, 3, 4, 5}, str(hybrid)) == [[2, 3], [4], [5]]


def test_default_workers_respects_the_cpu_quota():
    cores = [[i] for i in range(128)]  # a k8s node shows every core...
    assert default_workers(cores, 6, quota=32.0) == 4  # ...but the pod gets 32 CPUs of time,
    assert default_workers(cores, 4, quota=64.0) == 14  # with headroom (epyc7: 16 x 4 throttled)
    assert default_workers(cores, 6, quota=None) == 21
    assert default_workers(cores[:4], 6, quota=None) == 1
    assert thread_env(6)["OMP_NUM_THREADS"] == thread_env(6)["FFS_NUM_THREADS"] == "6"


def test_prune_spares_cache_files_another_running_unit_reads(tmp_path):
    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("moco", "dsX", [({"sub": "01"}, ["sub-01/func/bold.nii.gz"])])
    wl.add_units("slicetime", "dsX", [({"sub": "01"}, ["sub-01/func/bold.nii.gz"])])
    a, b = wl.claim_next(), wl.claim_next()
    f = tmp_path / "cache" / "dsX" / "sub-01" / "func" / "bold.nii.gz"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x" * 100)
    for u in (a, b):
        wl.record_artifact(u["id"], f, "regenerable")
    wl.finish(a["id"], "done")
    assert wl.prune(a["id"]) == 0 and f.exists()  # b still reads it
    wl.finish(b["id"], "done")
    assert wl.prune(b["id"]) == 100 and not f.exists()  # the last user removes it


def _manifest(d, ds, kind):
    import yaml

    uri = f"s3://openneuro.org/{ds}" if kind == "s3" else "/private/tree"
    (d / f"{ds}.yaml").write_text(
        yaml.safe_dump({"dataset_id": ds, "source": {"kind": kind, "uri": uri}, "acquisitions": []})
    )


def test_hostset_export_run_ingest_round_trip(tmp_path, capsys):
    from fastfuncstuff.benchmark.hostset import export_hostset, hostsets, ingest

    root, man = tmp_path / "bench", tmp_path / "bench" / "manifests"
    man.mkdir(parents=True)
    for ds, kind in (("dsA", "s3"), ("dsB", "s3"), ("Private", "local")):
        _manifest(man, ds, kind)
    wl = Worklist(root / "worklist.sqlite")
    for ds in ("dsA", "dsB", "Private"):
        wl.add_units("moco", ds, [({"sub": s}, [f"sub-{s}/bold.nii.gz"]) for s in ("01", "02")])
    while (u := wl.claim_next()) is not None:
        wl.finish(u["id"], "done")
    wl.add_units("moco", "dsA", [({"sub": "03"}, ["x"])])  # pending: not exported

    out = export_hostset(wl, man, tmp_path / "hs", ["moco"], 3, "epyc")
    hs = Worklist(out / "worklist.sqlite")
    rows = hs.db.execute("SELECT id, dataset, status FROM units ORDER BY id").fetchall()
    assert [r["dataset"] for r in rows].count("dsA") == 2 and len(rows) == 3  # spread, no Private
    assert all(r["status"] == "pending" for r in rows)
    assert sorted(p.name for p in (out / "manifests").iterdir()) == ["dsA.yaml", "dsB.yaml"]
    assert "Private" in capsys.readouterr().out

    # "the server": run one unit, keep its output, drop its downloaded input
    u = hs.claim_next()
    unit_out = Path("/server/bench/units/moco") / u["dataset"] / "unit1" / "ffs" / "moco.nii"
    hs.record_timing(u["id"], "ffs", "cpu", 12.5, 6)
    hs.record_artifact(u["id"], unit_out, "regenerable")
    hs.record_provenance(u["id"], "worker", {"hostname": "epyc01"})
    cached = out / "cache" / u["dataset"] / "bold.nii.gz"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"x")
    hs.record_artifact(u["id"], cached, "regenerable")
    hs.finish(u["id"], "done")
    hs.prune(u["id"], under=out / "cache")
    assert not cached.exists()
    hs.close()
    # a link left dangling by pruning (melodic_IC.nii.gz -> pruned zmaps) must not stop ingest
    ica = out / "units" / "moco" / u["dataset"] / "unit1" / "ica.ica"
    ica.mkdir(parents=True)
    (ica / "melodic_IC.nii.gz").symlink_to("ffs_outputs/zmaps.nii.gz")

    for _ in range(2):  # re-ingest replaces, never duplicates
        dest = ingest(wl, root, out)
    (h,) = hostsets(wl)
    assert (h["label"], h["hostname"], h["n_done"]) == ("epyc", "epyc01", 1)
    got = Worklist(dest / "worklist.sqlite")
    paths = [r["path"] for r in got.db.execute("SELECT path FROM artifacts")]
    assert str(dest / "units/moco" / u["dataset"] / "unit1/ffs/moco.nii") in paths
    (res,) = got.results("moco")
    assert res["unit_id"] == u["id"] and res["seconds.ffs.cpu"] == 12.5
    got.close()
    # outputs are linked, not duplicated; the worklist is a real copy, so the synced set's
    # own paths are untouched by ingest's rewrite
    linked = [f for f in out.rglob("*") if f.is_file() and "cache" not in f.parts
              and not f.name.startswith("worklist.sqlite")]  # fmt: skip
    assert linked and all(f.samefile(dest / f.relative_to(out)) for f in linked)
    assert not (out / "worklist.sqlite").samefile(dest / "worklist.sqlite")
    src_paths = [
        r["path"]
        for r in Worklist(out / "worklist.sqlite").db.execute("SELECT path FROM artifacts")
    ]
    assert not any(x.startswith(str(dest)) for x in src_paths)

    # the next set leaves out what the server already finished
    out2 = export_hostset(wl, man, tmp_path / "hs2", ["moco"], 3, "epyc")
    ids2 = {r[0] for r in Worklist(out2 / "worklist.sqlite").db.execute("SELECT id FROM units")}
    assert u["id"] not in ids2 and len(ids2) == 3
    # ...unless the next host is a new architecture, where repeating them is the point
    out3 = export_hostset(wl, man, tmp_path / "hs3", ["moco"], 4, "mac", repeat_elsewhere=True)
    ids3 = {r[0] for r in Worklist(out3 / "worklist.sqlite").db.execute("SELECT id FROM units")}
    assert u["id"] in ids3
    # a selected list (work -from_host / -stale) is taken whole, a pending unit included,
    # and what another host already ran is not left out: rerunning it is the point
    pending = wl.db.execute("SELECT id FROM units WHERE status='pending'").fetchone()[0]
    want = {u["id"], pending}
    out4 = export_hostset(wl, man, tmp_path / "hs4", ["moco"], 10**9, "epyc", only_ids=want)
    ids4 = {r[0] for r in Worklist(out4 / "worklist.sqlite").db.execute("SELECT id FROM units")}
    assert ids4 == want
    # one set for everything: the selected units first by priority, then new coverage
    wl.add_units("moco", "dsB", [({"sub": "09"}, ["y"])])
    prio = {pending: 0, u["id"]: 1}
    out5 = export_hostset(wl, man, tmp_path / "hs5", ["moco"], 10**9, "epyc",
                          include_pending=True, only_ids=want, priority=prio)  # fmt: skip
    hs5 = Worklist(out5 / "worklist.sqlite")
    order = [hs5.claim_next()["id"] for _ in range(3)]
    assert order[:2] == [pending, u["id"]] and hs5.claim_next() is None
    assert hs5.db.execute("SELECT priority FROM units WHERE id=?", (order[2],)).fetchone()[0] == 2
    out6 = export_hostset(wl, man, tmp_path / "hs6", ["moco"], 10**9, "epyc",
                          only_ids=want, calibrate=1)  # fmt: skip
    cal = Worklist(out6 / "worklist.sqlite").db.execute("SELECT SUM(calibrate) FROM units")
    assert cal.fetchone()[0] == 1  # one per check


def test_hostset_bundles_local_inputs_and_pending_units(tmp_path, monkeypatch):
    import yaml

    from fastfuncstuff.benchmark.fetch import fetch
    from fastfuncstuff.benchmark.hostset import export_hostset

    tree = tmp_path / "private"
    (tree / "sub-01").mkdir(parents=True)
    (tree / "sub-01" / "t1.nii.gz").write_bytes(b"img")
    (tree / "sub-01" / "t1.json").write_text("{}")
    (tree / "sub-01" / "other.nii.gz").write_bytes(b"not an input")
    root, man = tmp_path / "bench", tmp_path / "bench" / "manifests"
    man.mkdir(parents=True)
    (man / "Coh.yaml").write_text(yaml.safe_dump(
        {"dataset_id": "Coh", "source": {"kind": "local", "uri": str(tree)}, "acquisitions": []}))  # fmt: skip
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("warp_mni", "Coh", [({"subject": "01"}, ["sub-01/t1.nii.gz"])])  # pending

    out = export_hostset(wl, man, tmp_path / "hs", ["warp_mni"], 2, "srv", bundle_local=True,
                         include_pending=True)  # fmt: skip
    assert Worklist(out / "worklist.sqlite").meta("prune_outputs") == "yes"  # the default
    assert sorted(p.name for p in (out / "data" / "Coh" / "sub-01").iterdir()) == [
        "t1.json",
        "t1.nii.gz",
    ]
    m = yaml.safe_load((out / "manifests" / "Coh.yaml").read_text())
    assert m["source"]["uri"] == "${FFS_BENCH_ROOT}/data/Coh"
    monkeypatch.setenv("FFS_BENCH_ROOT", str(out))  # as -run sets it on the other host
    paths, downloaded = fetch(m, ["sub-01/t1.nii.gz"], out / "cache")
    assert paths["sub-01/t1.nii.gz"].read_bytes() == b"img" and downloaded == []


def test_redo_refits_only_the_named_tool(tmp_path):
    from fastfuncstuff.benchmark.checks.base import timed_cached
    from fastfuncstuff.benchmark.work import main, redo

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("warp_mni", "Coh", [({"subject": "01"}, ["t1.nii.gz"])])
    u = wl.claim_next()
    work = root / "units/warp_mni/Coh" / f"unit{u['id']:06d}"
    log = work / "commands.log"
    stamps = {}
    for tool in ("sswarper", "ffs_formwarp"):
        d = work / tool
        d.mkdir(parents=True)
        out = d / "out.txt"
        cmd = ["sh", "-c", f"echo fit >> {out}"]
        timed_cached(cmd, d / "fit.timing.json", [out], work, log)
        stamps[tool] = (cmd, d / "fit.timing.json", out)
    wl.finish(u["id"], "done")

    with pytest.raises(ValueError, match="optiwarp"):
        redo(wl, root, "warp_mni", ["optiwarp"])
    assert redo(wl, root, "warp_mni", ["formwarp"]) == 1
    assert wl.db.execute("SELECT status FROM units").fetchone()[0] == "pending"
    for cmd, stamp, out in stamps.values():
        timed_cached(cmd, stamp, [out], work, log)
    assert stamps["sswarper"][2].read_text() == "fit\n"  # reference reused
    assert stamps["ffs_formwarp"][2].read_text() == "fit\nfit\n"  # changed tool refit
    # no tools: back to pending, every fit reused (only a tool added since would run)
    wl.finish(u["id"], "done")
    assert redo(wl, root, "warp_mni", []) == 1
    assert wl.db.execute("SELECT status FROM units").fetchone()[0] == "pending"
    for cmd, stamp, out in stamps.values():
        timed_cached(cmd, stamp, [out], work, log)
    assert stamps["sswarper"][2].read_text() == "fit\n"
    assert stamps["ffs_formwarp"][2].read_text() == "fit\nfit\n"
    wl.close()

    wl = Worklist(root / "worklist.sqlite")
    wl.claim_next()  # a killed run leaves it 'running'
    wl.close()
    assert main(["-root", str(root), "-reset_running"]) == 0
    wl = Worklist(root / "worklist.sqlite")
    assert wl.db.execute("SELECT status FROM units").fetchone()[0] == "pending"


def test_cohort_units_gathers_hosts_latest_run_wins(tmp_path):
    """-cohort scores a cohort spread over ingested host sets: each unit from wherever it
    finished last, here or on a host, and an excluded host's units left out."""
    from fastfuncstuff.benchmark.checks.warp_mni import cohort_units

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("warp_mni", "MB", [({"subject": s}, ["x"]) for s in ("a", "b", "c", "d")])
    ids = [r["id"] for r in wl.db.execute("SELECT id FROM units ORDER BY id")]
    hosts = {}
    for label, done_at in (("old", {ids[0]: 1.0, ids[1]: 1.0}), ("new", {ids[1]: 2.0, ids[2]: 2.0}),
                           ("skip", {ids[3]: 3.0})):  # fmt: skip
        hosts[label] = tmp_path / label
        hs = Worklist(hosts[label] / "worklist.sqlite")
        for uid, t in done_at.items():
            row = wl.db.execute("SELECT * FROM units WHERE id=?", (uid,)).fetchone()
            cols = row.keys()
            hs.db.execute(f"INSERT INTO units ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                          tuple(row))  # fmt: skip
            hs.db.execute("UPDATE units SET status='done', finished_at=? WHERE id=?", (t, uid))
        hs.db.commit()
        hs.close()
        wl.db.execute(
            "INSERT INTO hostsets (uuid, label, path, ingested_at) VALUES (?, ?, ?, ?)",
            (label, label, str(hosts[label]), len(hosts)),
        )
    wl.db.commit()
    got = cohort_units(wl, root, "MB", exclude_hosts=("skip",))
    unit = lambda r, i: r / "units" / "warp_mni" / "MB" / f"unit{i:06d}"  # noqa: E731
    assert got == [
        unit(hosts["old"], ids[0]),
        unit(hosts["new"], ids[1]),
        unit(hosts["new"], ids[2]),
    ]


def test_until_accepts_hhmm_and_an_iso_datetime():
    import datetime as dt

    from fastfuncstuff.benchmark.work import deadline_from

    assert deadline_from(None) is None
    t = deadline_from("07:00")
    assert t is not None and 0 < t - dt.datetime.now().timestamp() <= 86400
    assert deadline_from("2026-11-30T07:00") == dt.datetime(2026, 11, 30, 7, 0).timestamp()


def test_cpu_helpers_work_without_an_affinity_mask(monkeypatch):
    """macOS has no os.sched_getaffinity / sched_setaffinity: the runner must still count
    CPUs and skip pinning rather than crash (the Mac host sets)."""
    import os

    from fastfuncstuff.benchmark import workers
    from fastfuncstuff.benchmark.checks.base import cpu_threads

    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert workers.allowed_cpus() == set(range(os.cpu_count() or 1))
    workers.pin_to([0])  # no-op, no AttributeError
    assert cpu_threads() == (os.cpu_count() or 1)
    assert len(workers.cpu_cores(sysfs="/nonexistent")) == (os.cpu_count() or 1)


def test_runner_excludes_not_applicable_raised_from_a_reloaded_base(tmp_path, monkeypatch):
    """The runner reloads checks.base between units, so a check raises a NotApplicableError
    class other than the one the runner started with; it must still be an exclusion."""
    from fastfuncstuff.benchmark import fetch, work

    class NotApplicableError(Exception):  # stands in for the reloaded class
        pass

    class RestCheck:
        def run(self, key, paths, work_dir, device):
            raise NotApplicableError("no events file among the inputs")

    root, man = tmp_path / "bench", tmp_path / "bench" / "manifests"
    man.mkdir(parents=True)
    _manifest(man, "dsA", "s3")
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("reml", "dsA", [({"sub": "01"}, ["sub-01/bold.nii.gz"])])
    monkeypatch.setattr(work, "_load_checks", lambda prev: {"reml": RestCheck})
    monkeypatch.setattr(fetch, "fetch", lambda m, inputs, cache: ({}, None))
    assert work.run(wl, root, man, None, 5, "cpu", keep=True) == 1
    (row,) = wl.db.execute("SELECT status, error FROM units").fetchall()
    assert row["status"] == "excluded" and "no events file" in row["error"]


def test_scorer_version_hashes_the_check_source():
    from fastfuncstuff.benchmark.checks.base import scorer_version
    from fastfuncstuff.benchmark.checks.slicetime import SlicetimeCheck

    v = scorer_version(SlicetimeCheck())
    assert v["check"] == "slicetime" and len(v["check_hash"]) == 12


def test_redo_of_a_check_without_tool_folders_reruns_whole_units(tmp_path):
    """slicetime writes ffs_tshift.nii flat in the unit (no ffs/ folder, no fit stamps):
    stage 4 of the Mac queue (-redo slicetime -tools ffs) raised instead of rerunning."""
    from fastfuncstuff.benchmark.work import redo

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("slicetime", "dsA", [({"sub": "01"}, ["bold.nii.gz"])])
    u = wl.claim_next()
    work = root / "units/slicetime/dsA" / f"unit{u['id']:06d}"
    work.mkdir(parents=True)
    (work / "ffs_tshift.nii").write_bytes(b"x")
    wl.finish(u["id"], "done")
    assert redo(wl, root, "slicetime", ["ffs"]) == 1
    assert wl.db.execute("SELECT status FROM units").fetchone()[0] == "pending"


def test_redo_with_unit_ids_sends_back_only_those_units(tmp_path):
    """-redo allineate -unit_ids 3400 once sent all 67 finished units back to pending."""
    from fastfuncstuff.benchmark.work import redo

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("slicetime", "dsA", [({"sub": s}, ["bold.nii.gz"]) for s in ("01", "02")])
    ids = [wl.claim_next()["id"] for _ in range(2)]
    for i in ids:
        wl.finish(i, "done")
    assert redo(wl, root, "slicetime", [], (ids[1],)) == 1
    st = dict(wl.db.execute("SELECT id, status FROM units").fetchall())
    assert st == {ids[0]: "done", ids[1]: "pending"}


def test_submit_sends_keep_files_and_leaves_host_outputs(tmp_path):
    """A host syncs back its scores plus the small keep set; warp fields (host) stay there,
    and ingest reads the slim bundle like a full host set."""
    from fastfuncstuff.benchmark.hostset import export_hostset, ingest, submit

    root, man = tmp_path / "bench", tmp_path / "bench" / "manifests"
    man.mkdir(parents=True)
    _manifest(man, "dsA", "s3")
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("warp_pair", "dsA", [({"sub": "01"}, ["x"])])
    out = export_hostset(wl, man, tmp_path / "hs", ["warp_pair"], 1, "srv", include_pending=True)
    hs = Worklist(out / "worklist.sqlite")
    u = hs.claim_next()
    unit = out / "units/warp_pair/dsA" / f"unit{u['id']:06d}"
    unit.mkdir(parents=True)
    for name, ret in (("lab.nii.gz", "keep"), ("WARP.nii.gz", "host")):
        (unit / name).write_bytes(b"x" * 100)
        hs.record_artifact(u["id"], unit / name, ret)
    hs.record_metrics(u["id"], "truth", {"dice_mean_ants": 0.7})
    hs.finish(u["id"], "done")
    hs.close()

    bundle = submit(out, tmp_path / "submit")
    sent = bundle / unit.relative_to(out)
    assert (sent / "lab.nii.gz").exists() and not (sent / "WARP.nii.gz").exists()
    assert (bundle / "manifests" / "dsA.yaml").exists()
    dest = ingest(wl, root, bundle)
    (res,) = Worklist(dest / "worklist.sqlite").results("warp_pair")
    assert res["truth.dice_mean_ants"] == 0.7


def test_submit_of_one_check_keeps_the_others_on_reingest(tmp_path):
    """A rerun of one check resent the whole set (epyc7-submit4: 24 GB for 31 MB of fwhm).
    -submit -checks sends only that check's files, and ingest merges, so the other
    checks' files from the earlier submit survive."""
    from fastfuncstuff.benchmark.hostset import export_hostset, ingest, submit

    root, man = tmp_path / "bench", tmp_path / "bench" / "manifests"
    man.mkdir(parents=True)
    _manifest(man, "dsA", "s3")
    wl = Worklist(root / "worklist.sqlite")
    for c in ("fwhm", "melodic"):
        wl.add_units(c, "dsA", [({"sub": "01"}, ["x"])])
    out = export_hostset(
        wl, man, tmp_path / "hs", ["fwhm", "melodic"], 1, "srv", include_pending=True
    )
    hs = Worklist(out / "worklist.sqlite")
    files = {}
    while (u := hs.claim_next()) is not None:
        unit = out / "units" / u["check_name"] / "dsA" / f"unit{u['id']:06d}"
        unit.mkdir(parents=True)
        (unit / "keep.txt").write_text("x")
        hs.record_artifact(u["id"], unit / "keep.txt", "keep")
        hs.finish(u["id"], "done")
        files[u["check_name"]] = (unit / "keep.txt").relative_to(out)
    hs.close()

    dest = ingest(wl, root, submit(out, tmp_path / "submit1"))
    slim = submit(out, tmp_path / "submit2", ("fwhm",))
    assert (slim / files["fwhm"]).exists() and not (slim / files["melodic"]).exists()
    ingest(wl, root, slim)
    assert (dest / files["melodic"]).exists() and (dest / files["fwhm"]).exists()


def _l3_sysfs(tmp_path, n_cores, per_l3):
    """1-thread cores, ``per_l3`` to an L3 (an EPYC CCD), with an L2 index to skip past."""
    for c in range(n_cores):
        lo = c // per_l3 * per_l3
        for idx, level, shared in ((2, 2, str(c)), (3, 3, f"{lo}-{lo + per_l3 - 1}")):
            d = tmp_path / f"cpu{c}" / "cache" / f"index{idx}"
            d.mkdir(parents=True)
            (d / "level").write_text(f"{level}\n")
            (d / "shared_cpu_list").write_text(shared + "\n")
    return str(tmp_path)


def test_slots_stay_inside_one_l3_domain(tmp_path):
    """epyc4-6 handed workers 6 cores from a pod cpuset starting at 9: 15-20, 21-26 ... all
    straddled two 8-core CCDs, and ffs timed 10-25x slow on them (blipflip timeouts)."""
    from fastfuncstuff.benchmark.workers import l3_domains, straddles

    sysfs = _l3_sysfs(tmp_path, n_cores=32, per_l3=8)
    cores = [[c] for c in range(9, 32)]  # pod cpuset starts mid-CCD
    domains = l3_domains(cores, sysfs)
    assert [len(d) for d in domains] == [7, 8, 8]
    assert default_workers(cores, 6, None, domains) == 3  # one per domain
    assert default_workers(cores, 4, None, domains) == 5  # 1 + 2 + 2
    assert default_workers(cores, 3, None, domains) == 6  # 2 + 2 + 2, where 23 // 3 = 7
    slots = core_slots(cores, 3, 6, domains)
    assert slots == [list(range(9, 15)), list(range(16, 22)), list(range(24, 30))]
    assert not any(straddles(s, domains) for s in slots)
    # More workers than aligned slots: still placed, but the overflow straddles.
    over = core_slots(cores, 7, 3, domains)
    assert sum(straddles(s, domains) for s in over) >= 1
    # Wider than any domain: plain core count, no crash.
    assert default_workers(cores, 12, None, domains) == 1
    assert l3_domains(cores, str(tmp_path / "nowhere")) == [cores]


def test_ram_workers_fits_the_pool_to_memory(monkeypatch):
    monkeypatch.delenv("FFS_BENCH_GB_PER_WORKER", raising=False)
    assert ram_workers(128 * 7 / 8) == 11  # the 128 GB pod: 14 workers x 4 OOM'd
    assert ram_workers(5.0) == 1
    monkeypatch.setenv("FFS_BENCH_GB_PER_WORKER", "8")
    assert ram_workers(112.0) == 14


def test_pool_workers_keep_the_dataset_filter(tmp_path, monkeypatch):
    """-run -workers N -datasets X: every worker gets -datasets (12-07 the pool dropped
    it, so a step meant for small sessions claimed four big ones together and the pod died)."""
    from fastfuncstuff.benchmark import work, workers

    Worklist(tmp_path / "worklist.sqlite").close()
    seen = {}
    monkeypatch.setattr(
        workers, "launch", lambda argv, *a, **k: seen.setdefault("argv", argv) and 0
    )
    work.main(["-root", str(tmp_path), "-run", "-device", "cpu", "-workers", "2",
               "-threads", "1", "-datasets", "dsA", "dsB"])  # fmt: skip
    argv = seen["argv"]
    assert argv[argv.index("-datasets") + 1 :][:2] == ["dsA", "dsB"]


def test_claim_by_unit_ids(tmp_path):
    wl = Worklist(tmp_path / "w.sqlite")
    wl.add_units("glmsingle", "dsA", [({"sub": f"{i}"}, []) for i in range(4)])
    assert wl.claim_next(ids=[3])["id"] == 3
    assert wl.claim_next(ids=[3]) is None


def test_governor_stops_the_biggest_worker_and_sets_its_unit_aside(tmp_path, monkeypatch):
    import subprocess
    import sys

    from fastfuncstuff.benchmark import workers
    from fastfuncstuff.benchmark.worklist import worker_id

    path = tmp_path / "w.sqlite"
    wl = Worklist(path)
    wl.add_units("glmsingle", "dsA", [({"sub": f"{i}"}, []) for i in range(2)])
    host = worker_id().split(":")[0]
    sleepers = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                for _ in range(2)]  # fmt: skip
    for unit, p in zip((1, 2), sleepers, strict=True):
        wl.db.execute("UPDATE units SET status='running', claimed_by=? WHERE id=?",
                      (f"{host}:{p.pid}", unit))  # fmt: skip
    gb = {sleepers[0].pid: 30.0, sleepers[1].pid: 50.0}
    monkeypatch.setattr(workers, "tree_rss_gb", lambda pid: gb[pid])
    pool = workers._Pool([], 1, 60.0, path)
    respawned = []
    monkeypatch.setattr(pool, "spawn", lambda i, *a, **k: respawned.append(i))
    for i, p in enumerate(sleepers):
        t = workers.threading.Thread(target=lambda: None)
        t.start()
        pool.procs[p.pid] = (p, t, [i], 1, 30.0, 2)
        pool.slot[p.pid] = i
    try:
        pool._govern()  # 80 GB > 60: the 50 GB worker goes, and only it
        assert sleepers[1].poll() is not None and sleepers[0].poll() is None
        row = wl.db.execute("SELECT status, error FROM units WHERE id=2").fetchone()
        assert row[0] == "failed" and row[1].startswith("memory:") and "rerun alone" in row[1]
        assert pool.set_aside == {2} and respawned == [1]
        pool._govern()  # 30 GB now fits: nothing more stopped
        assert sleepers[0].poll() is None
        pool.reopen([2])
        assert wl.claim_next(ids=[2])["id"] == 2
    finally:
        for p in sleepers:
            p.kill()
            p.wait()


def test_report_finds_host_sets_ingested_with_a_relative_path(tmp_path, monkeypatch):
    """Bug of record (12-10): 7 host sets (epyc7, epyc16, mac8-11) were stored with a
    path relative to the bench root and the report, run from elsewhere, skipped them all."""
    from fastfuncstuff.benchmark.report import worklist_files

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    Worklist(root / "hosts" / "epyc16-x" / "worklist.sqlite").close()
    wl.db.execute(
        "INSERT INTO hostsets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("x", "epyc16", "hosts/epyc16-x", None, None, 0, 0, 0.0),
    )
    wl.db.commit()
    monkeypatch.chdir(tmp_path)
    assert [h for h, _ in worklist_files(root)] == ["local", "epyc16"]


def test_export_refs_on_keeps_units_whose_references_that_machine_stored(tmp_path):
    # Chronos spent a night refitting analyzePRF and GLMsingle references the pod had
    # stored: -refs_on sends a machine only the store-using units it can restore.
    from fastfuncstuff.benchmark.hostset import export_hostset, ingest, units_with_refs

    root, man = tmp_path / "bench", tmp_path / "bench" / "manifests"
    man.mkdir(parents=True)
    _manifest(man, "dsA", "s3")
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("glmsingle", "dsA", [({"sub": s}, [f"sub-{s}/bold.nii.gz"]) for s in "1234"])
    wl.add_units("physio", "dsA", [({"sub": "1"}, ["sub-1/bold.nii.gz"])])  # stores nothing
    ids = [r[0] for r in wl.db.execute("SELECT id FROM units WHERE check_name='glmsingle'")]
    xeon = {"cpu_model": "Intel(R) Xeon(R) W-2133 CPU"}
    # central runs on the Xeon: unit 0 stored, unit 1's fit too cheap to keep
    for i, how in ((ids[0], "miss"), (ids[1], "miss, not kept (cheap for its size)")):
        wl.record_provenance(i, "host", xeon)
        wl.record_provenance(i, "ref", {"store": how})
    # a pod set ran unit 2 on the EPYC
    out = export_hostset(wl, man, tmp_path / "hs", ["glmsingle"], 10**9, "epyc",
                         include_pending=True, only_ids={ids[2]})  # fmt: skip
    hs = Worklist(out / "worklist.sqlite")
    hs.record_provenance(ids[2], "host", {"cpu_model": "AMD EPYC 9555 64-Core Processor"})
    hs.record_provenance(ids[2], "ref", {"store": "hit"})
    hs.finish(ids[2], "done")
    hs.close()
    ingest(wl, root, out)

    assert units_with_refs(wl, "epyc") == ({ids[2]}, {"glmsingle"})
    refs = units_with_refs(wl, "Xeon")
    assert refs[0] == {ids[0]}
    sel = export_hostset(wl, man, tmp_path / "hs2", ["glmsingle", "physio"], 10**9, "chronos",
                         include_pending=True, repeat_elsewhere=True, refs=refs)  # fmt: skip
    got = Worklist(sel / "worklist.sqlite").db.execute("SELECT id, check_name FROM units")
    assert {(r[0], r[1]) for r in got} == {
        (ids[0], "glmsingle"),
        *(
            (r[0], "physio")
            for r in wl.db.execute("SELECT id FROM units WHERE check_name='physio'")
        ),
    }


def test_a_unit_ruled_out_on_one_host_is_not_sent_to_another(tmp_path):
    """Half of a small export were files already known to be broken (2026-12-23)."""
    from fastfuncstuff.benchmark.hostset import export_hostset, ingest

    root, man = tmp_path / "bench", tmp_path / "bench" / "manifests"
    man.mkdir(parents=True)
    _manifest(man, "dsA", "s3")
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("moco", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02", "03")])
    kw = {"include_pending": True}
    a = export_hostset(wl, man, tmp_path / "a", ["moco"], 2, "epyc", **kw)
    hs = Worklist(a / "worklist.sqlite")
    done, bad = hs.claim_next()["id"], hs.claim_next()["id"]
    hs.finish(done, "done")
    hs.finish(bad, "excluded", "truncated upstream")
    hs.close()
    ingest(wl, root, a)

    def sent(name, **more):
        out = export_hostset(wl, man, tmp_path / name, ["moco"], 9, "mac", **kw, **more)
        rows = Worklist(out / "worklist.sqlite").db.execute("SELECT id FROM units")
        return {r[0] for r in rows}

    new = {1, 2, 3} - {done, bad}
    assert sent("b") == new
    assert sent("c", repeat_elsewhere=True) == new | {done}
