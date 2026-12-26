"""benchmark.report: figures and page rebuilt from the worklist plus ingested host sets."""

from __future__ import annotations

import time

import numpy as np
import pytest

from fastfuncstuff.benchmark import report
from fastfuncstuff.benchmark.report import (
    arch_label,
    build_section,
    load_check,
    speedups,
)
from fastfuncstuff.benchmark.report_spec import Metric, ReportSpec
from fastfuncstuff.benchmark.worklist import Worklist

pytest.importorskip("seaborn")

SPEC = ReportSpec(
    summary="toy",
    tools={"ref": "reftool", "ffs": "ffstool"},
    timing={"ref": "reftool", "ffs_a": "ffs a", "ffs_b": "ffs b"},
    references=("ref",),
    metrics=(
        Metric("truth.err_{tool}", "error", line=1.0),
        Metric("reference.dist", "distance", log=True),
        Metric("truth.ok_{tool}", "ok", better="higher", kind="rate"),
    ),
    speedup=(("ffs_a+ffs_b", "ref"),),
    difficulty=("data.size", "size"),
)


def _run(wl, uid, sha, err_ffs, device, cpu, ffs_s=(2.0, 3.0)):
    wl.record_metrics(uid, "truth", {"err_ref": 0.5, "err_ffs": err_ffs, "ok_ref": 1, "ok_ffs": 1})
    wl.record_metrics(uid, "reference", {"dist": 0.3 + uid})
    wl.record_metrics(uid, "data", {"size": 10.0 * uid})
    wl.record_timing(uid, "ref", "cpu", 50.0, 6)
    wl.record_timing(uid, "ffs_a", device, ffs_s[0], None)
    wl.record_timing(uid, "ffs_b", device, ffs_s[1], None)
    wl.record_provenance(uid, "host", {"cpu_model": cpu, "gpu": "NVIDIA GeForce RTX 9999"})
    wl.record_provenance(uid, "ffs", {"ffs_sha": sha})
    wl.finish(uid, "done")


def test_report_latest_run_per_unit_and_chain_speedup(tmp_path):
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02", "03")])
    ids = [wl.claim_next()["id"] for _ in range(3)]
    for uid in ids:
        _run(wl, uid, "oldsha00", 5.0, "cuda", "Intel(R) Xeon(R) W-2133 CPU @ 3.60GHz")
    # unit 1 again on another host, later, on newer code
    hs_dir = tmp_path / "hs"
    hs = Worklist(hs_dir / "worklist.sqlite")
    hs.db.execute(
        "INSERT INTO units (id, check_name, dataset, unit_key, inputs, added_at)"
        " SELECT id, check_name, dataset, unit_key, inputs, added_at FROM units WHERE 0"
    )
    hs.db.execute(
        "INSERT INTO units (id, check_name, dataset, unit_key, inputs, added_at)"
        " VALUES (?, 'toy', 'dsA', '{\"sub\": \"01\"}', '[\"x\"]', ?)",
        (ids[0], time.time()),
    )
    hs.db.commit()
    hs.claim_next()
    time.sleep(0.01)
    _run(hs, ids[0], "newsha00", 0.2, "cpu", "AMD EPYC 9555 64-Core Processor", (10.0, 15.0))
    hs.close()
    wl.db.execute(
        "INSERT INTO hostsets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("abc", "epyc", str(hs_dir), "srv", "AMD EPYC 9555", 1, 0, time.time()),
    )
    wl.db.commit()
    wl.close()

    allruns, df, tim = load_check(root, "toy", include_stale=True)
    assert len(allruns) == 4 and len(df) == 3
    one = df.set_index("unit_id").loc[ids[0]]
    assert one["truth.err_ffs"] == 0.2 and one["host"] == "epyc"  # the latest run counts
    assert one["stale"] == False and df["stale"].sum() == 2  # noqa: E712

    sp = speedups(tim, SPEC)
    # a chain is timed in full: 50 / (2 + 3) on the GPU host, 50 / (10 + 15) on the CPU one
    assert sorted(sp.speedup.round(3)) == [2.0, 10.0, 10.0, 10.0]
    assert set(sp.ffs_arch) == {"RTX 9999 (CUDA)", "EPYC 9555 (CPU)"}

    out = tmp_path / "report"
    out.mkdir()
    import matplotlib

    matplotlib.use("Agg")
    s = build_section(root, "toy", SPEC, out, include_stale=True)
    assert s is not None and s["mixed"]
    for stem in [f["stem"] for f in s["acc"] + s["tim"]]:
        for ext in ("svg", "pdf", "csv"):
            assert (out / f"{stem}.{ext}").stat().st_size > 0
    assert len(s["acc"]) == 4  # three metrics + difficulty
    err = s["acc"][0]
    assert err["nfail"] == 2 and "the 2 units" in err["caption"]  # two units past the line
    assert "agree" in s and "truth.err_ffs" in s["agree"]  # unit 1 ran on two hosts


def test_revalidation_sets_sharing_a_label_are_not_added_up(tmp_path):
    """Every -revalidate set is labelled reval-<check>. Merged as one host, two reruns of a
    unit multiplied each other's timings in the (host, unit) joins and the chain sum added
    them up: fwhm on Chronos read 0.49x for a tie (12-11)."""
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": "01"}, ["x"])])
    uid = wl.claim_next()["id"]
    _run(wl, uid, "sha00000", 0.2, "cuda", "Intel(R) Xeon(R) W-2133 CPU @ 3.60GHz")
    for i in range(2):
        hs_dir = tmp_path / f"reval-toy-{i:08d}"
        hs = Worklist(hs_dir / "worklist.sqlite")
        hs.db.execute(
            "INSERT INTO units (id, check_name, dataset, unit_key, inputs, added_at)"
            " VALUES (?, 'toy', 'dsA', '{\"sub\": \"01\"}', '[\"x\"]', ?)",
            (uid, time.time()),
        )
        hs.db.commit()
        hs.claim_next()
        _run(hs, uid, "sha00000", 0.2, "cpu", "Intel(R) Xeon(R) W-2133 CPU @ 3.60GHz")
        hs.close()
        wl.db.execute(
            "INSERT INTO hostsets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (f"u{i}", "reval-toy", str(hs_dir), "c", "Xeon", 1, 0, time.time() + i),
        )
    wl.db.commit()
    wl.close()
    _, _, tim = load_check(root, "toy")
    assert not tim.duplicated(["host", "unit_id", "side", "device"]).any()
    sp = speedups(tim, SPEC)
    cpu = sp[sp.ffs_arch == "Xeon W-2133 (CPU)"]
    # 50 / (2 + 3), once: the newer rerun on that machine replaces the older
    assert len(cpu) == 1 and (cpu.speedup == 10.0).all()


def test_arch_labels_are_short():
    assert arch_label("cpu", "Intel(R) Xeon(R) W-2133 CPU @ 3.60GHz", None) == "Xeon W-2133 (CPU)"
    assert arch_label("cpu", "AMD EPYC 9555 64-Core Processor", None) == "EPYC 9555 (CPU)"
    assert arch_label("cuda", None, "NVIDIA GeForce RTX 5070 Ti") == "RTX 5070 Ti (CUDA)"


def test_estimated_speedup_from_calibration_units():
    """Chronos ran the reference on 3 units (twice the server's time), ffs on all 5: units
    4 and 5 get the server's time x 2, flagged as estimated; 1-3 are not re-estimated."""
    import pandas as pd

    from fastfuncstuff.benchmark.report import estimated_speedups

    rows = []
    for uid in range(1, 6):
        rows.append(("epyc", uid, "ref", "cpu", 100.0, "EPYC", "EPYC 9555 (CPU)"))
        rows.append(("local", uid, "ffs_a", "cuda", 4.0, "Xeon", "RTX 9999 (CUDA)"))
        rows.append(("local", uid, "ffs_b", "cuda", 6.0, "Xeon", "RTX 9999 (CUDA)"))
        if uid <= 3:
            rows.append(("local", uid, "ref", "cpu", 200.0, "Xeon", "W-2133 (CPU)"))
    tim = pd.DataFrame(rows, columns=["host", "unit_id", "side", "device", "seconds",
                                      "host.cpu_model", "arch"]).assign(dataset="dsA")  # fmt: skip
    est = estimated_speedups(tim, SPEC)
    assert sorted(est.unit_id) == [4, 5]
    assert (est.speedup == 20.0).all() and (est.calib_n == 3).all()
    assert set(est.ref_arch) == {"W-2133 (CPU)"} and set(est.calib_from) == {"EPYC 9555 (CPU)"}
    # with two calibration units the ratio is not trusted
    assert estimated_speedups(
        tim[~((tim.unit_id == 3) & (tim.side == "ref") & (tim.host == "local"))], SPEC
    ).empty


def test_accuracy_prefers_a_complete_run_over_a_later_ffs_only_one(tmp_path):
    """The server ran the unit whole; Chronos later ran it ffs-only (no reference judges).
    Accuracy keeps the server's row; both runs feed the timings."""
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": "01"}, ["x"])])
    uid = wl.claim_next()["id"]
    _run(wl, uid, "sha00000", 0.2, "cpu", "AMD EPYC 9555 64-Core Processor")
    hs_dir = tmp_path / "hs"
    hs = Worklist(hs_dir / "worklist.sqlite")
    hs.db.execute(
        "INSERT INTO units (id, check_name, dataset, unit_key, inputs, added_at)"
        " VALUES (?, 'toy', 'dsA', '{\"sub\": \"01\"}', '[\"x\"]', ?)",
        (uid, time.time()),
    )
    hs.db.commit()
    hs.claim_next()
    time.sleep(0.01)
    hs.record_metrics(uid, "truth", {"err_ffs": 9.0})
    hs.record_timing(uid, "ffs_a", "cuda", 1.0, None)
    hs.record_timing(uid, "ffs_b", "cuda", 1.0, None)
    hs.record_provenance(uid, "run", {"sides": "ffs"})
    hs.finish(uid, "done")
    hs.close()
    wl.db.execute(
        "INSERT INTO hostsets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("abc", "chronos", str(hs_dir), "c", "Xeon", 1, 0, time.time()),
    )
    wl.db.commit()
    wl.close()
    allruns, df, tim = load_check(root, "toy", include_stale=True)
    assert len(allruns) == 2 and df.iloc[0]["truth.err_ffs"] == 0.2
    assert set(tim.device) == {"cpu", "cuda"}


def test_stale_marker_ignores_benchmark_check_modules(tmp_path, monkeypatch):
    """Editing a benchmark check or report spec must not mark units stale; only changes
    to the tool's own code should."""
    from fastfuncstuff.benchmark import report as R
    from fastfuncstuff.benchmark.checks.moco import MocoCheck

    # tool_code strips fastfuncstuff.benchmark.* so code_files contains only tool code
    entries = R.tool_code(MocoCheck.report.code)
    assert entries == ("fastfuncstuff.cli.moco",)
    files = R.code_files(entries)
    assert files and not any(f.startswith("fastfuncstuff/benchmark/") for f in files)

    from fastfuncstuff import tool_versions as TV

    monkeypatch.setitem(TV.TOOL_VERSIONS, "ffs_moco", "1.0.0")  # toy runs record none
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("moco", "dsA", [({"sub": "01"}, ["x"]), ({"sub": "02"}, ["y"])])
    u1, u2 = wl.claim_next()["id"], wl.claim_next()["id"]
    _run(wl, u1, "sha_old", 0.1, "cpu", "EPYC")
    time.sleep(0.01)
    _run(wl, u2, "sha_new", 0.1, "cpu", "EPYC")
    wl.close()

    seen_files: list[tuple[str, ...]] = []

    def fake_changed(old, new, f):
        seen_files.append(f)
        if old == new:
            return False
        # Pretend only fastfuncstuff/benchmark/checks/moco.py changed between sha_old and sha_new
        return any(p.startswith("fastfuncstuff/benchmark/") for p in f)

    monkeypatch.setattr(R, "code_changed", fake_changed)
    monkeypatch.setattr(R, "commit_time", lambda s: 2.0 if s == "sha_new" else 1.0)
    _, df, _ = R.load_check(root, "moco", MocoCheck.report.code)
    assert not df["stale"].any()
    assert seen_files and all(
        not any(p.startswith("fastfuncstuff/benchmark/") for p in f) for f in seen_files
    )


def test_new_synthesis_figures_and_ecdf(tmp_path):
    """Cover >12-dataset ECDF+caterpillar, paired,
    pareto, warp_mni cohort figure, and fresh percentage in build_section."""
    import json

    import matplotlib
    import pandas as pd

    from fastfuncstuff.benchmark.report import (
        fig_metric,
        fig_paired,
        fig_pareto,
        fig_warp_mni_cohort,
    )

    matplotlib.use("Agg")
    out = tmp_path / "figs"
    out.mkdir()

    # 1. High-dataset-count (>12) pair metric -> ECDF + caterpillar
    rows_d = [
        {
            "unit_id": i,
            "dataset": f"ds{i:02d}",
            "tool": "",
            "suffix": "",
            "value": 0.01 * (i + 1),
            "stale": False,
        }
        for i in range(15)
    ]
    d15 = pd.DataFrame(rows_d)
    stem = fig_metric(d15, SPEC.metrics[1], SPEC, {}, out, "ecdf_test")
    assert stem == "ecdf_test"
    for ext in ("svg", "pdf", "csv"):
        assert (out / f"ecdf_test.{ext}").stat().st_size > 0

    # 2. build_section on a toy worklist
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02", "03")])
    for _ in range(3):
        uid = wl.claim_next()["id"]
        _run(wl, uid, "same0000", 0.2, "cuda", "AMD EPYC 9555", (0.5, 0.5))  # 50x speedup
    wl.close()
    s = build_section(root, "toy", SPEC, out)
    assert s is not None
    assert s["row"]["fresh"] == "100%"

    # 3. Paired + Pareto on toy multi-tool spec
    _, df, tim = load_check(root, "toy")
    paired_spec = ReportSpec(
        summary="p",
        tools={"ref": "reftool", "ffs": "ffstool"},
        timing={"ref": "reftool", "ffs_a": "ffs a"},
        references=("ref",),
        metrics=(Metric("truth.err_{tool}", "error"),),
    )
    # remap timing side ffs_a -> ffs for pareto matching
    tim_p = tim.replace({"ffs_a": "ffs"})
    p_spec = ReportSpec(
        summary="p",
        tools={"ref": "reftool", "ffs": "ffstool"},
        timing={"ref": "reftool", "ffs": "ffstool"},
        references=("ref",),
        metrics=(Metric("truth.err_{tool}", "error"),),
    )
    assert fig_paired(df, paired_spec, {"dsA": "#1f5a9e"}, out, "paired_test") is not None
    assert fig_pareto(df, tim_p, p_spec, out, "pareto_test") is not None

    # 4. warp_mni cohort figure from temporary cohort_*.json
    coh_dir = root / "units/warp_mni/Mindboggle101"
    coh_dir.mkdir(parents=True)
    (coh_dir / "cohort_20261129-0000.json").write_text(
        json.dumps(
            {
                "scores": {
                    "ants": {
                        "n_subjects": 10,
                        "pair_dice_median": 0.54,
                        "pair_dice_p05": 0.50,
                        "pair_hd95_median": 4.2,
                        "pair_hd95_p95": 5.1,
                        "pair_msd_median": 1.4,
                        "label_vol_cv_median": 0.16,
                    },
                    "fireants": {
                        "n_subjects": 10,
                        "pair_dice_median": 0.57,
                        "pair_dice_p05": 0.54,
                        "pair_hd95_median": 3.8,
                        "pair_hd95_p95": 4.7,
                        "pair_msd_median": 1.2,
                        "label_vol_cv_median": 0.17,
                    },
                    "optiwarp_hs": {
                        "n_subjects": 10,
                        "pair_dice_median": 0.58,
                        "pair_dice_p05": 0.55,
                        "pair_hd95_median": 3.5,
                        "pair_hd95_p95": 4.4,
                        "pair_msd_median": 1.1,
                        "label_vol_cv_median": 0.16,
                    },
                }
            }
        )
    )
    w_tim = pd.DataFrame(
        [
            {"side": "ref_ants", "arch": "EPYC 9555 (CPU)", "seconds": 600.0},
            {"side": "ref_fireants", "arch": "RTX 5070 Ti (CUDA)", "seconds": 45.0},
            {"side": "ffs_optiwarp_hs", "arch": "RTX 5070 Ti (CUDA)", "seconds": 33.0},
        ]
    )
    w_spec = ReportSpec(
        summary="w",
        tools={"ants": "ANTs", "fireants": "FireANTs", "optiwarp_hs": "ffs_optiwarp (hs)"},
        timing={
            "ref_ants": "ANTs",
            "ref_fireants": "FireANTs",
            "ffs_optiwarp_hs": "ffs_optiwarp (hs)",
        },
        references=("ants", "fireants"),
    )
    coh_info = fig_warp_mni_cohort(root, w_tim, w_spec, out, "coh_test")
    assert coh_info is not None
    for ext in ("svg", "pdf", "csv"):
        assert (out / f"coh_test.{ext}").stat().st_size > 0
    coh_csv = pd.read_csv(out / "coh_test.csv")
    assert "pair_hd95_med" in coh_csv.columns and coh_csv["pair_hd95_med"].notna().all()


def test_default_report_shows_current_code_only_and_drops_split_worker_timings(tmp_path):
    """The report is the evidence the code works: runs on older tool code, and timings
    from a worker straddling two EPYC CCDs (10-25x slow on epyc4-6), must not appear."""
    from fastfuncstuff.benchmark.report import l3_split

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02", "03")])
    ids = [wl.claim_next()["id"] for _ in range(3)]
    epyc = "AMD EPYC 9555 64-Core Processor"
    _run(wl, ids[0], "oldsha00", 5.0, "cpu", epyc)  # old code, gone from the report
    for uid, cpus in ((ids[1], "9,10,11,12,13,14"), (ids[2], "15,16,17,18,19,20")):
        _run(wl, uid, "newsha00", 0.2, "cpu", epyc)
        wl.record_provenance(uid, "worker", {"cpus": cpus})
        wl.record_provenance(uid, "host", {"n_physical_cores": 128})
    wl.db.execute("UPDATE units SET finished_at = finished_at + 1 WHERE id != ?", (ids[0],))
    wl.db.commit()
    wl.close()
    allruns, df, tim = load_check(root, "toy")
    assert sorted(df.unit_id) == ids[1:] and not df.stale.any()
    assert set(tim.unit_id) == {ids[1]}  # 15-20 spans cores 8-15 and 16-23
    assert l3_split("9,10,11,137,138,139", epyc, 128) is False  # siblings above 128
    assert l3_split("15,16", "Intel Xeon", None) is False  # unknown topology: kept
    assert l3_split("15,16", epyc, 128, recorded="False") is False  # a recorded flag wins


def test_ffs_only_fresh_run_keeps_reference_results_from_an_older_complete_run(tmp_path):
    """-sides ffs re-times ffs on new code; @SSwarper / ANTs / topup results of the older
    complete run stay valid (their code is not ours) and must stay in the report."""
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": "01"}, ["x"])])
    uid = wl.claim_next()["id"]
    _run(wl, uid, "oldsha00", 5.0, "cpu", "Intel Xeon")  # complete run, old ffs code
    hs_dir = tmp_path / "hs"
    hs = Worklist(hs_dir / "worklist.sqlite")
    hs.db.execute(
        "INSERT INTO units (id, check_name, dataset, unit_key, inputs, added_at)"
        " VALUES (?, 'toy', 'dsA', '{\"sub\": \"01\"}', '[\"x\"]', ?)",
        (uid, time.time()),
    )
    hs.db.commit()
    hs.claim_next()
    time.sleep(0.01)
    hs.record_metrics(uid, "truth", {"err_ffs": 0.2, "ok_ffs": 1})
    hs.record_timing(uid, "ffs_a", "cuda", 1.0, None)
    hs.record_timing(uid, "ffs_b", "cuda", 1.0, None)
    hs.record_provenance(uid, "ffs", {"ffs_sha": "newsha00"})
    hs.record_provenance(uid, "run", {"sides": "ffs"})
    hs.finish(uid, "done")
    hs.close()
    wl.db.execute(
        "INSERT INTO hostsets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("abc", "chronos", str(hs_dir), "c", "Xeon", 1, 0, time.time()),
    )
    wl.db.commit()
    wl.close()
    _, df, tim = load_check(root, "toy", ref_tools=("ref",))
    row = df.iloc[0]
    assert row["truth.err_ffs"] == 0.2 and row["truth.err_ref"] == 0.5  # ffs new, ref carried
    assert row.get("reference.dist") != row.get(
        "reference.dist"
    )  # NaN: a pair metric from old ffs code is not
    assert set(tim.side) == {"ref", "ffs_a", "ffs_b"} and set(tim[tim.side == "ref"].host) == {
        "local"
    }


def test_since_ages_runs_before_a_check_argument_change(tmp_path, monkeypatch):
    """A changed check argument (allineate -cost lpc+ZZ back to lpc) is invisible to the
    tool-code diff, so ``since`` drops runs on commits without that change."""
    import fastfuncstuff.benchmark.report as R

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02")])
    ids = [wl.claim_next()["id"] for _ in range(2)]
    _run(wl, ids[0], "beforefix", 5.0, "cuda", "x")
    _run(wl, ids[1], "afterfix", 0.2, "cuda", "x")
    wl.close()
    monkeypatch.setattr(R, "code_changed", lambda old, new, files: False)
    monkeypatch.setattr(R, "contains", lambda sha, since: sha == "afterfix")
    from fastfuncstuff import tool_versions as TV

    # Pin the version so only ``since`` ages runs: these toy runs record none (1.0.0).
    monkeypatch.setitem(TV.TOOL_VERSIONS, "ffs_allineate", "1.0.0")
    code = ("fastfuncstuff.cli.allineate",)
    _, df, tim = load_check(root, "toy", code, since="fixsha")
    assert list(df.unit_id) == [ids[1]] and set(tim.unit_id) == {ids[1]}
    _, df, _ = load_check(root, "toy", code)
    assert len(df) == 2


def test_full_build_removes_figures_from_the_last_build(tmp_path):
    from fastfuncstuff.benchmark.report import build_report

    out = tmp_path / "report"
    out.mkdir()
    (out / "gone_acc00_old.svg").write_text("<svg/>")
    (out / "notes").mkdir()
    Worklist(tmp_path / "bench" / "worklist.sqlite").close()
    build_report(tmp_path / "bench", out, checks=None)
    assert not (out / "gone_acc00_old.svg").exists() and (out / "notes").is_dir()


def test_only_a_major_version_bump_ages_runs_and_revalidation_clears_the_flag(
    tmp_path, monkeypatch
):
    """Changed tool code alone leaves a run counted but unverified; a different MAJOR
    results version makes it stale; a revalidation whose reruns agreed makes runs on that
    code fresh again. A shared-module cleanup must never age every check at once."""
    from fastfuncstuff import tool_versions as TV
    from fastfuncstuff.benchmark import report as R
    from fastfuncstuff.benchmark.checks.moco import MocoCheck

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("moco", "dsA", [({"sub": s}, [s]) for s in ("01", "02", "03")])
    ids = [wl.claim_next()["id"] for _ in range(3)]
    for uid, sha, ver in zip(ids, ("old", "old", "head"), ("1.0.0", None, "1.0.0"), strict=True):
        _run(wl, uid, sha, 0.1, "cpu", "EPYC")
        if ver:
            wl.record_provenance(uid, "versions", {"ffs_moco": ver})
    wl.close()
    monkeypatch.setitem(TV.TOOL_VERSIONS, "ffs_moco", "1.0.0")
    monkeypatch.setattr(R, "code_changed", lambda a, b, f: a != b)
    monkeypatch.setattr(R, "repo_head", lambda: "head")
    load = lambda: R.load_check(root, "moco", MocoCheck.report.code, include_stale=True)[1]  # noqa: E731

    df = load().set_index("unit_id")
    assert not df.stale.any()  # 1.0.0 recorded, and a legacy run without a version
    assert df.unverified.tolist() == [True, True, False]

    monkeypatch.setitem(TV.TOOL_VERSIONS, "ffs_moco", "2.0.0")
    df = load().set_index("unit_id")
    assert df.stale.tolist() == [True, True, True]  # head's run recorded 1.0.0 too
    monkeypatch.setitem(TV.TOOL_VERSIONS, "ffs_moco", "1.3.7")

    wl = Worklist(root / "worklist.sqlite")
    wl.db.execute(
        "INSERT INTO revalidations VALUES ('moco', ?, 'local', 'old', 'head', 1, 5, '{}', 0)",
        (ids[0],),
    )
    wl.close()
    df = load().set_index("unit_id")
    assert not df.stale.any() and not df.unverified.any()


def test_since_device_ages_only_that_devices_runs(tmp_path, monkeypatch):
    """A Metal-only speed fix (warp tools routed off slow MPS ops) leaves CPU runs on older
    commits valid; only MPS runs without the fix drop (old Mac optiwarp read 0.5x)."""
    import fastfuncstuff.benchmark.report as R

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02", "03")])
    ids = [wl.claim_next()["id"] for _ in range(3)]
    for uid, sha, dev in ((ids[0], "beforefix", "mps"), (ids[1], "beforefix", "cpu"),
                          (ids[2], "afterfix", "mps")):  # fmt: skip
        _run(wl, uid, sha, 0.2, dev, "x")
        wl.record_provenance(uid, "ffs", {"device": dev})
    wl.close()
    monkeypatch.setattr(R, "code_changed", lambda old, new, files: False)
    monkeypatch.setattr(R, "contains", lambda sha, since: sha == "afterfix")
    from fastfuncstuff import tool_versions as TV

    monkeypatch.setitem(TV.TOOL_VERSIONS, "ffs_allineate", "1.0.0")
    code = ("fastfuncstuff.cli.allineate",)
    _, df, tim = load_check(root, "toy", code, since_device=(("mps", "fixsha"),))
    assert sorted(df.unit_id) == ids[1:] and set(tim.unit_id) == set(ids[1:])


def test_a_unit_queued_for_rerun_keeps_its_last_result(tmp_path):
    """A redo used to drop units from the report until they reran (pyrf: 30 -> 1)."""
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02", "03")])
    ids = [wl.claim_next()["id"] for _ in range(3)]
    for uid in ids[:2]:
        _run(wl, uid, "sha00000", 0.2, "cpu", "AMD EPYC 9555 64-Core Processor")
    wl.reset("done", "toy", [ids[0]])  # queued for a rerun; ids[2] never finished
    wl.close()
    _, df, _ = load_check(root, "toy", include_stale=True)
    assert sorted(df.unit_id) == sorted(ids[:2])
    assert df.set_index("unit_id").rerunning.astype(bool).to_dict() == {ids[0]: True, ids[1]: False}


def test_a_unit_excluded_locally_leaves_the_report_from_every_host(tmp_path):
    """deconvolve 4546 was dropped here but stayed 'done' in two ingested host sets."""
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02")])
    ids = [wl.claim_next()["id"] for _ in range(2)]
    hs_dir = tmp_path / "hs"
    hs = Worklist(hs_dir / "worklist.sqlite")
    for uid in ids:
        hs.db.execute(
            "INSERT INTO units (id, check_name, dataset, unit_key, inputs, added_at)"
            " VALUES (?, 'toy', 'dsA', ?, '[\"x\"]', ?)",
            (uid, f'{{"sub": "{uid}"}}', time.time()),
        )
    hs.db.commit()
    for _ in ids:
        _run(hs, hs.claim_next()["id"], "sha00000", 0.2, "cpu", "AMD EPYC 9555 64-Core Processor")
    hs.close()
    wl.db.execute("UPDATE units SET status='excluded' WHERE id=?", (ids[0],))
    wl.db.execute(
        "INSERT INTO hostsets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("abc", "epyc", str(hs_dir), "srv", "AMD EPYC 9555", 1, 0, time.time()),
    )
    wl.db.commit()
    wl.close()
    _, df, tim = load_check(root, "toy", include_stale=True)
    assert list(df.unit_id) == [ids[1]] and set(tim.unit_id) == {ids[1]}


def test_split_check_carries_old_units_until_replaced(tmp_path):
    """group_clustsim was split out of group: the clustsim results of old group units
    count for it until a group_clustsim unit with the same key replaces them, and old
    units without a clustsim timing (or a later quick-only group run) do not."""
    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    keys = [({"acq": "T1w-head", "group": f"g{i:02d}"}, ["x"]) for i in range(3)]
    wl.add_units("group", "dsA", keys)
    old = [wl.claim_next()["id"] for _ in range(3)]
    for i, uid in enumerate(old):
        wl.record_metrics(uid, "reference", {"twosamp_t_max_diff": 1e-6})
        wl.record_timing(uid, "ffs", "cuda", 1.0, None)
        if i < 2:  # the third unit is a post-split quick-only group run
            wl.record_metrics(uid, "reference", {"clustsim_nn1_bisided_rel_diff_med": 0.5})
            wl.record_timing(uid, "ffs_clustsim", "cuda", 9.0, None)
            wl.record_timing(uid, "ref_clustsim", "cpu", 600.0, 6)
        wl.record_provenance(uid, "ffs", {"ffs_sha": "sha00000"})
        wl.finish(uid, "done")
    wl.add_units("group_clustsim", "dsA", keys[:1])
    new = wl.claim_next()["id"]
    wl.record_metrics(new, "reference", {"clustsim_nn1_bisided_rel_diff_med": 0.01})
    wl.record_timing(new, "ffs_clustsim", "cuda", 8.0, None)
    wl.record_timing(new, "ref_clustsim", "cpu", 600.0, 6)
    wl.record_provenance(new, "ffs", {"ffs_sha": "sha00000"})
    wl.finish(new, "done")
    wl.close()

    _, df, tim = load_check(root, "group_clustsim")
    got = dict(zip(df.unit_id, df["reference.clustsim_nn1_bisided_rel_diff_med"], strict=True))
    assert got == {new: 0.01, old[1]: 0.5}  # g00 replaced, g01 carried, g02 has no clustsim
    assert set(tim.side) == {"ffs_clustsim", "ref_clustsim"}
    _, quick, _ = load_check(root, "group")
    assert set(quick.unit_id) == set(old)  # the split leaves the t-test units alone


def test_a_warm_time_stands_in_for_the_cold_one_where_a_unit_has_it():
    """ffs_daemon is the intended usage: unit 1's warm time replaces its cold one under the
    same pair name; unit 2, not yet rerun warm, keeps its cold time until it is."""
    import pandas as pd

    from fastfuncstuff.benchmark import paper
    from fastfuncstuff.benchmark.report import speedups

    spec = ReportSpec(summary="t", tools={}, timing={"ref": "reftool", "ffs": "ffstool"},
                      references=("ref",), speedup=(("ffs", "ref"),))  # fmt: skip
    rows = [(1, "ref", "cpu", 30.0), (1, "ffs", "cuda", 3.0), (1, "ffs_warm", "cuda", 1.5),
            (2, "ref", "cpu", 30.0), (2, "ffs", "cuda", 3.0)]  # fmt: skip
    tim = pd.DataFrame(
        [{"host": "h", "unit_id": u, "dataset": "d", "side": s, "device": dev, "seconds": sec,
          "arch": "x86", "host.cpu_model": "cpu"} for u, s, dev, sec in rows]
    )  # fmt: skip
    sp = speedups(tim, spec).set_index("unit_id")
    assert sp.loc[1, "speedup"] == 20.0 and bool(sp.loc[1, "warm"])
    assert sp.loc[2, "speedup"] == 10.0 and not bool(sp.loc[2, "warm"])
    assert set(sp.pair) == {"ffstool vs reftool"}
    table = paper.speed_table({"toy": (spec, None, tim.assign(arch=next(iter(paper.ARCH))))})
    assert table.headline.all() and len(table) == 2


def test_a_check_with_only_warm_times_has_speedups():
    """moco 2.0's first runs were all warm, and the report crashed on them (2026-12-23)."""
    import pandas as pd

    spec = ReportSpec(summary="t", tools={}, timing={"ref": "reftool", "ffs": "ffstool"},
                      references=("ref",), speedup=(("ffs", "ref"),))  # fmt: skip
    tim = pd.DataFrame(
        [{"host": "h", "unit_id": 1, "dataset": "d", "side": s, "device": dev, "seconds": sec,
          "arch": "x86", "host.cpu_model": "cpu"}
         for s, dev, sec in (("ref", "cpu", 30.0), ("ffs_warm", "mps", 1.5))]
    )  # fmt: skip
    sp = report.speedups(tim, spec)
    assert list(sp.speedup) == [20.0] and sp.warm.all() and list(sp.pair) == ["ffstool vs reftool"]


def test_a_rerun_on_a_machine_replaces_its_earlier_time():
    """The Mac ran slow units, got speed-ups and ran them again as another host set."""
    import pandas as pd

    spec = ReportSpec(summary="t", tools={}, timing={"ref": "reftool", "ffs": "ffstool"},
                      references=("ref",), speedup=(("ffs", "ref"),))  # fmt: skip
    rows = [("mac1", "M4", 1, "ref", 10.0, 1), ("mac1", "M4", 1, "ffs", 20.0, 2),
            ("mac2", "M4", 1, "ffs", 5.0, 3),  # ours alone, against mac1's reference
            ("mac1", "M4", 2, "ref", 10.0, 1), ("mac1", "M4", 2, "ffs", 10.0, 2),
            ("epyc", "EPYC", 1, "ref", 8.0, 1), ("epyc", "EPYC", 1, "ffs", 8.0, 2)]  # fmt: skip
    tim = pd.DataFrame(
        [{"host": h, "host.cpu_model": m, "unit_id": u, "side": s, "device": "cpu", "seconds": sec,
          "recorded_at": at, "dataset": "d", "arch": m} for h, m, u, s, sec, at in rows]
    )  # fmt: skip
    sp = report.speedups(report.newest_timings(tim), spec)
    got = {(r.ffs_arch, r.unit_id): r.speedup for r in sp.itertuples()}
    assert got == {("M4", 1): 2.0, ("M4", 2): 1.0, ("EPYC", 1): 1.0}


def test_run_on_a_rebased_commit_is_not_unknown_code(monkeypatch):
    """mac12 2026-12-20: 80 runs named a commit that was rebased before its push."""
    head = report.repo_head()
    if head is None:
        pytest.skip("needs the git checkout")
    gone = "0" * 39 + "1"
    assert not report.contains(gone, head)
    report.contains.cache_clear()
    report.code_changed.cache_clear()
    monkeypatch.setitem(report.REBASED, gone, head)
    try:
        assert report.contains(gone, head)
        assert not report.code_changed(gone, head, ("fastfuncstuff/benchmark/report.py",))
    finally:
        report.contains.cache_clear()
        report.code_changed.cache_clear()


def test_reference_times_taken_on_one_core_are_left_out():
    """3dDeconvolve ran without -jobs until 12-23: its old times would flatter ffs."""
    import pandas as pd

    from fastfuncstuff.benchmark.report import fair_timings

    tim = pd.DataFrame(
        {
            "side": ["ref", "ref", "ffs", "ref_x"],
            "seconds": [90.0, 20.0, 5.0, 7.0],
            "protocol": [None, "gz-after-clock jobs", None, None],
        }
    )
    kept = fair_timings(tim, (("ref", "jobs"),))
    assert sorted(kept.seconds) == [5.0, 7.0, 20.0]
    assert len(fair_timings(tim, ())) == 4


def test_moco_distance_is_judged_against_the_run_s_own_voxel(tmp_path):
    """0.1 mm passed or failed a run whatever its resolution (Logan, 12-26)."""
    import pandas as pd

    from fastfuncstuff.benchmark.report import add_voxel_distances

    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "dsA.yaml").write_text(
        "acquisitions:\n- {id: fine_bold, voxel_mm: [0.8, 0.8, 0.8]}\n"
        "- {id: coarse_bold, voxel_mm: [3.0, 3.0, 3.0]}\n- {id: unknown_bold}\n"
    )
    df = pd.DataFrame(
        {
            "dataset": "dsA",
            "unit_key": [f'{{"acq": "{a}_bold"}}' for a in ("fine", "coarse", "unknown")],
            "reference.disp_rms_max_mm": [0.1, 0.1, 0.1],
        }
    )
    got = add_voxel_distances(tmp_path, df)["reference.disp_rms_max_pct_voxel"]
    assert got[0] == pytest.approx(12.5) and got[1] == pytest.approx(3.333, rel=1e-3)
    assert got.isna().tolist() == [False, False, True]


def test_one_changed_method_ages_alone(tmp_path, monkeypatch):
    """-cost auto changed and lpc did not: older runs keep lpc's scores and times."""
    from fastfuncstuff.benchmark import report as R

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02")])
    for sha in ("before", "after"):
        uid = wl.claim_next()["id"]
        wl.record_metrics(
            uid,
            "truth",
            {
                "ok_ffs": 1,
                "ok_ffs_auto": 1,
                "ok_ref": 1,
                "auto_weight_ffs": 3,
                "mm_auto_when_ok": 2,
            },
        )
        for side in ("ffs_warm", "ffs_auto", "ffs_auto_warm", "ref"):
            wl.record_timing(uid, side, "cpu", 5.0, 6)
        wl.record_provenance(uid, "host", {"cpu_model": "EPYC"})
        wl.record_provenance(uid, "ffs", {"ffs_sha": sha})
        wl.finish(uid, "done")
    wl.close()
    monkeypatch.setattr(R, "contains", lambda sha, since: sha == "after")
    monkeypatch.setattr(R, "version_state", lambda *a: (False, False))  # same major version
    kw = {"code": ("fastfuncstuff.cli.allineate",), "since_arm": (("ffs_auto", "c0ffee"),)}
    _, df, tim = load_check(root, "toy", **kw)
    old, new = df.iloc[0], df.iloc[1]
    assert old["truth.ok_ffs"] == old["truth.ok_ref"] == 1 and old["truth.auto_weight_ffs"] == 3
    assert np.isnan(old["truth.ok_ffs_auto"]) and np.isnan(old["truth.mm_auto_when_ok"])
    assert new["truth.ok_ffs_auto"] == 1 and new["truth.mm_auto_when_ok"] == 2
    assert df.aged_arm.tolist() == [True, False]
    sides = tim.groupby("unit_id").side.apply(set).tolist()
    assert sides == [{"ffs_warm", "ref"}, {"ffs_warm", "ffs_auto", "ffs_auto_warm", "ref"}]
    runs, *_ = load_check(root, "toy", include_stale=True, **kw)
    assert runs["truth.ok_ffs_auto"].notna().all() and runs.aged_arm.sum() == 1


def test_since_device_finds_a_numbered_device_and_an_unrecorded_one(tmp_path, monkeypatch):
    """Runs say "mps,0", and allineate_mni records no device at all: neither aged."""
    from fastfuncstuff.benchmark import report as R

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": s}, ["x"]) for s in ("01", "02", "03")])
    for said, timed in (("mps,0", "mps,0"), (None, "mps"), ("cpu", "cpu")):
        uid = wl.claim_next()["id"]
        wl.record_metrics(uid, "truth", {"ok_ffs": 1})
        wl.record_timing(uid, "ffs", timed, 5.0, 6)
        wl.record_provenance(uid, "host", {"cpu_model": "M4"})
        wl.record_provenance(
            uid, "ffs", {"ffs_sha": "before", **({"device": said} if said else {})}
        )
        wl.finish(uid, "done")
    wl.close()
    monkeypatch.setattr(R, "contains", lambda sha, since: False)
    monkeypatch.setattr(R, "version_state", lambda *a: (False, False))
    kw = {"code": ("fastfuncstuff.cli.allineate",), "since_device": (("mps", "c0ffee"),)}
    runs, *_ = load_check(root, "toy", include_stale=True, **kw)
    assert runs.sort_values("unit_id").stale.tolist() == [True, True, False]
