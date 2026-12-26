"""The short report's tallies read the specs: a tie is within the judged tolerance, wins
follow the metric's ``better``, and the headline share is ``failures()`` against ``line``."""

import pandas as pd
import pytest

from fastfuncstuff.benchmark import paper
from fastfuncstuff.benchmark.report_spec import Metric, ReportSpec


def _units(**cols):
    n = len(next(iter(cols.values())))
    return pd.DataFrame(
        {"unit_id": range(n), "dataset": "a", "stale": False, "unverified": False, **cols}
    )


def test_judged_lower_is_better_with_ties():
    spec = ReportSpec(
        summary="", tools={"ffs": "ffs_moco", "volreg": "3dvolreg"}, timing={},
        metrics=(Metric("realdata.motion_r2_{tool}", "variance left", better="lower"),),
        judged=(("realdata.motion_r2_{tool}", "ffs", "volreg", 0.002),),
    )  # fmt: skip
    df = _units(**{
        "realdata.motion_r2_ffs": [0.10, 0.10, 0.20, 0.101],
        "realdata.motion_r2_volreg": [0.20, 0.05, 0.20, 0.10],
    })  # fmt: skip
    t = paper.judged_table({"moco": (spec, df, None)}).iloc[0]
    assert (t.win, t.tie, t.loss) == pytest.approx((0.25, 0.5, 0.25))
    assert list(t.losers.unit_id) == [1]


def test_headline_share_against_line_and_lower_is_better_rate():
    spec = ReportSpec(
        summary="", tools={}, timing={"ffs": "ffs_x", "ref": "refx"},
        metrics=(Metric("reference.trans_mm", "translation", line=0.5, headline=True),
                 Metric("truth.wrong", "wrong", kind="rate", better="lower", headline=True)),
    )  # fmt: skip
    df = _units(**{"reference.trans_mm": [0.1, 0.5, 0.6, None], "truth.wrong": [0, 0, 1, 0]})
    t = paper.parity_table({"x": (spec, df, None)}).set_index("label")
    trans = t.loc["ffs_x vs refx: translation ≤ 0.5"]
    assert trans.n == 3  # a missing score is neither a pass nor a fail
    assert trans.share == pytest.approx(2 / 3)
    # a lower-is-better rate fails only where it is 1 (the old report counted every 0)
    assert t.loc["ffs_x vs refx: wrong"].share == pytest.approx(3 / 4)


def test_mni_tool_time_counts_shared_affine_once_per_run():
    t = pd.DataFrame(
        [
            ("a", 9, "cuda", "ffs_affine", 20),
            ("a", 9, "cuda", "ffs_qwarp", 46),
            ("a", 9, "cuda", "ref_fireants", 43),
            ("a", 9, "cpu", "ref", 100),
            ("b", 9, "cuda", "ffs_affine", 12),
            ("b", 9, "cuda", "ffs_formwarp", 21),
        ],
        columns=["host", "unit_id", "device", "side", "seconds"],
    )
    assert paper.recorded_seconds("warp_mni", t) == 20 + 26 + 23 + 100 + 12 + 9
    assert t.seconds.tolist() == [20, 46, 43, 100, 12, 21]


def test_a_count_with_a_zero_gate_is_drawn_at_zero(monkeypatch, tmp_path):
    """78 of 79 tedana runs had no component labelled differently and were drawn at 7, the
    one run's count: the log axis lifted every 0 to the smallest value above it."""
    acc = pd.DataFrame(
        dict(check="micare", label="Components labelled differently", value=[0.0] * 9 + [7.0],
             gate=0.0, better="lower", paired=False, ffs_arch=next(iter(paper.ARCH)))
    )  # fmt: skip
    figs = []
    monkeypatch.setattr(paper.R, "_save", lambda fig, *a: figs.append(fig))
    paper.fig_accuracy(acc, tmp_path, "x")
    ax = figs[0].axes[0]
    assert ax.get_xscale() == "linear"
    assert ax.get_xlim()[0] <= 0


def test_the_paper_draws_a_rerun_instead_of_the_time_it_replaced(monkeypatch, tmp_path):
    spec = ReportSpec(summary="", tools={}, timing={"ref": "ANTs", "ffs": "ffs_formwarp"},
                      references=("ref",), speedup=(("ffs", "ref"),))  # fmt: skip
    rows = [("epyc1", "ref", 600.0, 1), ("epyc1", "ffs", 150.0, 1), ("epyc2", "ffs", 20.0, 2)]
    tim = pd.DataFrame(
        [{"host": h, "host.cpu_model": "EPYC", "unit_id": 1, "side": s, "device": "cpu",
          "seconds": sec, "recorded_at": at, "dataset": "d", "arch": "e"} for h, s, sec, at in rows]
    )  # fmt: skip
    df = pd.DataFrame({"unit_id": [1]})
    check = type("C", (), {"report": spec})()
    monkeypatch.setattr("fastfuncstuff.benchmark.checks.CHECKS", {"warp_pair": check})
    monkeypatch.setattr(paper.R, "load_check", lambda *a, **k: (df, df, tim))
    monkeypatch.setattr(paper.rescore, "merge", lambda root, name, df, runs: df)
    sp = paper.speed_table(paper.load_all(tmp_path))
    assert sp.speedup.tolist() == [30.0]
