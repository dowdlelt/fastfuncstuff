"""Thread sweep: catches a thread-dependent output, tells it from run-to-run noise, and
reads the plateau off the timings."""

from __future__ import annotations

import os

import numpy as np
import pytest

from fastfuncstuff.benchmark.checks.base import Check, UnitResult
from fastfuncstuff.benchmark.checks.thread_sweep import (
    compare_arrays,
    scaling_summary,
    sweep_check,
    thread_ladder,
)


def test_ladder_caps_at_cores_and_keeps_the_core_count(monkeypatch):
    monkeypatch.delenv("FFS_BENCH_THREAD_LADDER", raising=False)
    assert thread_ladder(10) == [1, 2, 3, 4, 6, 8, 10]
    monkeypatch.setenv("FFS_BENCH_THREAD_LADDER", "4,1,2")
    assert thread_ladder(10) == [1, 2, 4]


def test_compare_counts_moved_elements_and_nonfinite():
    a = np.array([1.0, 2.0, 4.0, np.nan])
    b = np.array([1.0, 2.0 + 1e-3, 4.0, 0.5])
    c = compare_arrays(a, b)
    assert c["max_abs"] == pytest.approx(1e-3)
    assert c["max_rel"] == pytest.approx(1e-3 / 4)
    assert c["frac_changed"] == pytest.approx(2 / 4)  # one moved, one became finite
    assert compare_arrays(a, a.copy())["frac_changed"] == 0.0


def test_plateau_is_fewest_threads_near_the_best():
    s = scaling_summary({1: 100.0, 2: 52.0, 4: 30.0, 8: 28.0, 16: 29.0})
    assert s["threads_best"] == 8
    assert s["plateau_threads"] == 4  # 30 <= 1.1 * 28
    assert s["speedup_best"] == pytest.approx(100 / 28)


class _FakeCheck(Check):
    """Writes an output whose last bits depend on the thread count when ``leaky``."""

    name = "fake"
    leaky = False
    noisy = False
    calls = 0

    def run(self, key, inputs, work, device):
        n = int(os.environ["FFS_NUM_THREADS"])
        assert device == f"cpu,{n}"
        assert not self.with_reference
        type(self).calls += 1
        work.mkdir(parents=True)
        x = np.linspace(1, 2, 50)
        if self.leaky and n > 1:
            x = x + 1e-7 * (n % 3)
        if self.noisy:
            x = x + 1e-6 * type(self).calls
        out = work / "params.1D"
        np.savetxt(out, x)
        (work / "log.txt").write_text(f"threads {n}\n")
        r = UnitResult()
        r.timings.append(("ffs", "cpu", 10.0 / n + 1.0, n))
        r.artifacts += [(out, "keep"), (work / "log.txt", "keep")]
        return r


@pytest.mark.parametrize(("leaky", "noisy"), [(False, False), (True, False), (False, True)])
def test_sweep_separates_thread_effects_from_run_noise(tmp_path, monkeypatch, leaky, noisy):
    monkeypatch.setenv("FFS_BENCH_THREAD_LADDER", "1,2,3,4")
    inner = type("Fake", (_FakeCheck,), {"leaky": leaky, "noisy": noisy, "calls": 0})
    chk = sweep_check(inner)()
    assert chk.name == "fake_threads"
    res = chk.run({}, {}, tmp_path, "cuda")
    m = res.metrics["threads"]
    if leaky:
        assert m["bit_identical"] == 0.0
        assert m["n_distinct"] == 3  # 1 thread, n%3 == 1, n%3 == 2
        assert m["repeat_max_rel_diff"] == 0.0
    elif noisy:
        assert m["repeat_max_rel_diff"] > 0.0
    else:
        assert m["bit_identical"] == 1.0
        assert m["n_distinct"] == 1
    assert m["plateau_threads"] == 4  # 3.5 s at 4 is within 10% of nothing slower
    # only the 1-thread run's outputs are kept; the rest are pruned once scored
    kept = {p.parent.name for p, ret in res.artifacts if ret == "keep" and p.suffix == ".1D"}
    assert kept == {"t001"}
