"""ffs_demo: the item list agrees with the code it names, and the summary numbers are right."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from fastfuncstuff.benchmark.report_spec import Metric
from fastfuncstuff.demo import all_checks, figures, runner, tools


def test_every_item_names_things_that_exist():
    """A typo in items.yaml would otherwise surface half an hour into someone's demo."""
    CHECKS = all_checks()  # noqa: N806
    datasets, items = runner.load_items()
    assert len({it.name for it in items}) == len(items)
    for it in items:
        assert it.check in CHECKS, it.name
        assert it.dataset in datasets, it.name
        assert set(it.needs) <= set(tools.BY_KEY), it.name
        assert set(it.requires) <= set(tools.BY_KEY), it.name
        for u in it.cohort:
            assert set(u) == {"key", "inputs"}, it.name
        assert it.figure in figures.MAKERS, it.name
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


def test_archive_dataset_unpacks_only_what_is_asked_once(tmp_path):
    import io
    import tarfile

    import pytest

    arc = tmp_path / "src" / "set.tar.gz"
    arc.parent.mkdir()
    with tarfile.open(arc, "w:gz") as tf:
        for name, body in [("set/s1/t1.nii.gz", b"one"), ("set/s2/t1.nii.gz", b"two"),
                           ("../escape.txt", b"x")]:  # fmt: skip
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
    ds = {"X": {"archive": {"url": arc.as_uri(), "bytes": arc.stat().st_size}}}
    cache = tmp_path / "cache"

    paths, got = runner.fetch_inputs(ds, "X", ["set/s1/t1.nii.gz"], cache)
    assert paths["set/s1/t1.nii.gz"].read_bytes() == b"one"
    assert not (cache / "X" / "set/s2").exists()
    again, got2 = runner.fetch_inputs(ds, "X", ["set/s1/t1.nii.gz"], cache)
    assert got2 == [] and again == paths
    with pytest.raises(tarfile.OutsideDestinationError):
        runner.fetch_inputs(ds, "X", ["../escape.txt"], cache)
    assert not (tmp_path / "escape.txt").exists()


def test_difference_scale_rounds_up_to_a_readable_limit():
    from fastfuncstuff.demo.figures import nice_limit

    assert [nice_limit(v) for v in (0.0021, 1.0, 1.3, 58.0)] == pytest.approx([0.005, 1, 2, 100])
    assert nice_limit(0.0) == 1.0  # identical outputs still need a scale


def test_rms_difference_does_not_cancel_opposite_misses():
    from fastfuncstuff.demo.figures import rms_difference

    ref = np.full((2, 2, 1, 2), 100.0, np.float32)
    ffs = ref + np.array([5.0, -5.0], np.float32)  # the means agree; no volume does
    np.testing.assert_allclose(rms_difference(ffs, ref, 100.0), 5.0)


def test_labels_paint_in_their_colour_and_leave_background_alone():
    from fastfuncstuff.demo.figures import paint_labels

    grey = np.full((1, 3, 3), 80, np.uint8)
    out = paint_labels(grey, np.array([[0, 7, 9]]), {7: (200, 0, 0)}, alpha=1.0)
    assert out.tolist() == [[[80] * 3, [200, 0, 0], [150] * 3]]
