"""ffs_demo: the item list agrees with the code it names, and the summary numbers are right."""

from __future__ import annotations

import math
from types import SimpleNamespace

from fastfuncstuff.benchmark.checks import CHECKS
from fastfuncstuff.benchmark.report_spec import Metric
from fastfuncstuff.demo import figures, runner, tools


def test_every_item_names_things_that_exist():
    """A typo in items.yaml would otherwise surface half an hour into someone's demo."""
    datasets, items = runner.load_items()
    makers = {"generic", "moco", "allineate", "locomoco", "pair"}
    assert len({it.name for it in items}) == len(items)
    for it in items:
        assert it.check in CHECKS, it.name
        assert it.dataset in datasets, it.name
        assert set(it.needs) <= set(tools.BY_KEY), it.name
        assert it.figure in makers, it.name
        assert not it.movie or it.movie in figures.MOVIE_RECIPES, it.name
        assert not it.ffs_only or it.bench_ref, f"{it.name}: ffs-only needs a quoted reference time"
        if it.figure == "pair":
            assert {"ref", "ffs"} <= set(it.pair), it.name
        for k in it.options:  # a misspelt option would set an attribute nothing reads
            assert hasattr(CHECKS[it.check], k), (it.name, k)
    assert any(it.quick for it in items)


def _spec(**kw):
    base = {"tools": {"ref": "3dvolreg", "ffs": "ffs_moco"}, "metrics": (),
            "timing": {"ref": "3dvolreg", "ffs": "ffs_moco"}, "speedup": (("ffs", "ref"),)}  # fmt: skip
    return SimpleNamespace(**(base | kw))


def test_speedups_sum_chained_sides_and_skip_missing_ones():
    spec = _spec(speedup=(("ffs", "ref"), ("ffs_a+ffs_b", "ref"), ("ffs", "ref_missing")))
    got = runner._speedups(spec, {"ref": 60.0, "ffs": 6.0, "ffs_a": 2.0, "ffs_b": 4.0})
    assert [round(s["x"], 6) for s in got] == [10.0, 10.0]


def test_headline_prefers_the_parity_metric_and_skips_nan():
    spec = _spec(metrics=(
        Metric("reference.other", "other", line=1.0),
        Metric("reference.max_mm", "max mm", better="lower", line=0.5, headline=True),
    ))  # fmt: skip
    got = runner._headline(spec, {"reference": {"max_mm": 0.02, "other": 3.0}})
    assert [(h["key"], h["ok"]) for h in got] == [("reference.max_mm", True)]
    # an unscored parity metric is not swapped for a lesser one: nothing is claimed
    assert runner._headline(spec, {"reference": {"max_mm": math.nan, "other": 3.0}}) == []


def test_values_near_one_keep_their_digits():
    assert figures.fmt_value({"label": "r", "value": 0.999962}) == "0.99996"
    assert figures.fmt_value({"label": "gain (%)", "value": 12.58}) == "+12.6%"
