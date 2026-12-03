"""Reference store: a reference command runs once per (version, command, input bytes)."""

from __future__ import annotations

import os
import stat
import sys

import pytest

from fastfuncstuff.benchmark import refstore
from fastfuncstuff.benchmark.checks.base import timed

TOOL = """import os, sys, pathlib
src, dst = map(pathlib.Path, sys.argv[1:3])
counter = pathlib.Path(os.environ["REFSTORE_TEST_COUNTER"])
dst.write_text(src.read_text().upper())
counter.write_text(str(int(counter.read_text() or 0) + 1) if counter.exists() else "1")
"""


@pytest.fixture
def unit(tmp_path, monkeypatch):
    monkeypatch.delenv(refstore.ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    work = tmp_path / "bench" / "units" / "moco" / "dsX" / "unit000001"
    (work / "ref").mkdir(parents=True)
    tool = tmp_path / "tool.py"
    tool.write_text(TOOL)
    src = tmp_path / "in.txt"
    src.write_text("abc")
    counter = tmp_path / "runs"  # counts real fits; passed by env so it stays out of the key
    monkeypatch.setenv("REFSTORE_TEST_COUNTER", str(counter))
    return work, tool, src, counter


def _run(work, tool, src, counter, threads=4, prov=None):
    out = work / "ref" / "out.txt"
    cmd = [sys.executable, str(tool), str(src), str(out)]
    return refstore.timed_ref(
        cmd, [out], work, work / "commands.log", version="v1", threads=threads, provenance=prov
    ), out


def _runs(counter):
    return int(counter.read_text()) if counter.exists() else 0


def test_second_call_is_served_from_the_store(unit):
    work, tool, src, counter = unit
    prov: dict = {}
    t1, out = _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "miss" and _runs(counter) == 1
    out.unlink()
    prov = {}
    t2, out = _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "hit" and _runs(counter) == 1
    assert out.read_text() == "ABC" and t2 == pytest.approx(t1)
    root = work.parents[3] / "refstore"
    stored = next(root.rglob("out0_out.txt"))
    assert not stored.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_another_unit_with_the_same_input_reuses_the_fit(unit):
    work, tool, src, counter = unit
    _run(work, tool, src, counter)
    other = work.parent / "unit000002"
    (other / "ref").mkdir(parents=True)
    _, out = _run(other, tool, src, counter)
    assert _runs(counter) == 1 and out.read_text() == "ABC"


def test_changed_input_bytes_refit(unit):
    work, tool, src, counter = unit
    _run(work, tool, src, counter)
    src.write_text("xyz")
    _, out = _run(work, tool, src, counter)
    assert _runs(counter) == 2 and out.read_text() == "XYZ"


def test_other_machine_class_gets_no_reference_time(unit):
    work, tool, src, counter = unit
    _run(work, tool, src, counter, threads=4)
    t, _ = _run(work, tool, src, counter, threads=16)
    assert t is None and _runs(counter) == 1


def test_an_earlier_logged_run_is_adopted_without_refitting(unit):
    work, tool, src, counter = unit
    out = work / "ref" / "out.txt"
    cmd = [sys.executable, str(tool), str(src), str(out)]
    t_old = timed(cmd, work, work / "commands.log")  # a pre-store run of the unit
    prov: dict = {}
    t, _ = _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "adopted" and _runs(counter) == 1
    assert t == pytest.approx(t_old, abs=1e-3)


def test_input_newer_than_outputs_is_not_adopted(unit):
    work, tool, src, counter = unit
    out = work / "ref" / "out.txt"
    timed([sys.executable, str(tool), str(src), str(out)], work, work / "commands.log")
    later = out.stat().st_mtime + 10
    os.utime(src, (later, later))
    prov: dict = {}
    _run(work, tool, src, counter, prov=prov)
    assert prov["store"] == "miss" and _runs(counter) == 2


def test_store_off_always_fits(unit, monkeypatch):
    work, tool, src, counter = unit
    monkeypatch.setenv(refstore.ENV, "off")
    _run(work, tool, src, counter)
    _run(work, tool, src, counter)
    assert _runs(counter) == 2


def test_key_ignores_where_the_unit_lives_but_not_the_version(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    f = tmp_path / "in.nii"
    f.write_bytes(b"\0" * 10)
    keys = []
    for name, ver in (("a", "v1"), ("b", "v1"), ("c", "v2")):
        w = tmp_path / name
        w.mkdir()
        keys.append(
            refstore.ref_key(
                ["3dTshift", "-prefix", str(w / "o.nii"), "-tpattern", f"@{f}", f"{f}[2..$]"],
                [w / "o.nii"],
                w,
                ver,
            )
        )
    assert keys[0][0] == keys[1][0] != keys[2][0]
    assert keys[0][1][2] == "<out0>" and keys[0][1][4].startswith("@<in:")
    assert keys[0][1][5].endswith("[2..$]")
