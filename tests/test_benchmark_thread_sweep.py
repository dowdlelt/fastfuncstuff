"""Thread sweep: catches a thread-dependent output, tells it from run-to-run noise, and
reads the plateau off the timings."""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np
import pytest

from fastfuncstuff.benchmark.checks.base import Check, UnitResult
from fastfuncstuff.benchmark.checks import thread_sweep
from fastfuncstuff.benchmark.checks.thread_sweep import (
    compare_arrays,
    packing_summary,
    scaling_summary,
    sweep_check,
    thread_ladder,
)


def test_ladder_caps_at_cores_and_keeps_the_core_count(monkeypatch):
    monkeypatch.delenv("FFS_BENCH_THREAD_LADDER", raising=False)
    monkeypatch.delenv("FFS_BENCH_THREAD_MAX", raising=False)
    assert thread_ladder(10) == [1, 2, 3, 4, 6, 8, 10]
    monkeypatch.setenv("FFS_BENCH_THREAD_LADDER", "4,1,2")
    assert thread_ladder(10) == [1, 2, 4]


def test_ladder_stops_at_32_and_at_the_cpu_quota(monkeypatch):
    """A pod shows every core of the node (119 on the EPYC) but grants a quota; threads
    past it freeze the process. The ladder must stop at both."""
    monkeypatch.delenv("FFS_BENCH_THREAD_LADDER", raising=False)
    monkeypatch.delenv("FFS_BENCH_THREAD_MAX", raising=False)
    assert thread_ladder(119)[-1] == 32
    assert thread_ladder(119, quota=20.0)[-1] == 17  # 20 x QUOTA_SHARE
    monkeypatch.setenv("FFS_BENCH_THREAD_LADDER", "1,8,64")
    assert thread_ladder(119, quota=20.0) == [1, 8, 17]


def test_packing_picks_the_widest_job_that_keeps_throughput():
    # 1 thread 100 s, perfect to 4, then flat: 8 one-thread copies do 288 jobs/h,
    # 2 x 4 threads the same, 1 x 8 threads half that.
    p = packing_summary({1: 100.0, 2: 50.0, 4: 25.0, 8: 25.0}, budget=8)
    assert p["jobs_per_hour_t1"] == pytest.approx(288.0)
    assert p["threads_pack"] == 4
    assert p["pack_efficiency_t8"] == pytest.approx(0.5)
    # contention: one-thread copies slow each other down, so wider jobs win outright
    p = packing_summary({1: 300.0, 2: 120.0, 4: 70.0, 8: 60.0}, budget=8)
    assert p["threads_best_throughput"] == 2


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


_CALLS_LOCK = threading.Lock()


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
        # Copies run concurrently: take this call's number under the lock, or two
        # copies can both read the counter after both increments and write equal noise.
        with _CALLS_LOCK:
            type(self).calls += 1
            call_no = type(self).calls
        work.mkdir(parents=True)
        x = np.linspace(1, 2, 50)
        if self.leaky and n > 1:
            x = x + 1e-7 * (n % 3)
        if self.noisy:
            x = x + 1e-6 * call_no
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
    monkeypatch.setenv("FFS_MAX_RAM_GB", "1000")
    monkeypatch.setattr(thread_sweep, "sweep_cores", lambda *a: 4)
    monkeypatch.setattr(thread_sweep, "_copy_slots", lambda n, k: None)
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
    # the cores are filled at every count: 4 one-thread copies, 2 two-thread, then one
    assert [m[f"copies_t{n}"] for n in (1, 2, 3, 4)] == [4, 2, 1, 1]
    assert type(chk).calls == 1 + 4 + 2 + 1 + 1  # the solo base, then the packed copies
    # only the 1-thread run's outputs are kept; the rest are pruned once scored
    kept = {p.parent.name for p, ret in res.artifacts if ret == "keep" and p.suffix == ".1D"}
    assert kept == {"t001"}


@pytest.mark.parametrize(("leaky", "noisy"), [(False, False), (True, False), (False, True)])
def test_unpacked_sweep_still_tells_thread_effects_from_noise(tmp_path, monkeypatch, leaky, noisy):
    """FFS_BENCH_THREAD_PACK=0: the solo run is the 1-thread result, one copy per count and a
    second copy at the first count with room for it, which is the run-to-run repeat."""
    monkeypatch.setenv("FFS_BENCH_THREAD_LADDER", "1,2,3,4")
    monkeypatch.setenv("FFS_BENCH_THREAD_PACK", "0")
    monkeypatch.setenv("FFS_MAX_RAM_GB", "1000")
    monkeypatch.setattr(thread_sweep, "sweep_cores", lambda *a: 4)
    monkeypatch.setattr(thread_sweep, "_copy_slots", lambda n, k: None)
    inner = type("Fake", (_FakeCheck,), {"leaky": leaky, "noisy": noisy, "calls": 0})
    chk = sweep_check(inner)()
    m = chk.run({}, {}, tmp_path, "cuda").metrics["threads"]
    assert "copies_t1" not in m and [m[f"copies_t{n}"] for n in (2, 3, 4)] == [2, 1, 1]
    assert type(chk).calls == 1 + 2 + 1 + 1  # solo, then two at 2 threads, one at 3 and 4
    if leaky:
        assert m["bit_identical"] == 0.0 and m["repeat_max_rel_diff"] == 0.0
    elif noisy:
        assert m["repeat_max_rel_diff"] > 0.0
    else:
        assert m["bit_identical"] == 1.0
    assert m["seconds_t1"] == 11.0 and m["plateau_threads"] == 4  # solo time joins the curve
    assert not any(k.startswith("jobs_per_hour") for k in m)  # no throughput without packing


def test_byte_identical_outputs_are_decoded_once(tmp_path, monkeypatch):
    """A kept input that every copy reproduces byte for byte (deconvolve's scaled run)
    must not be decoded per copy: it held EPYC in one Python thread for most of a sweep.
    A differing output is still measured."""
    a, b, c = (tmp_path / x for x in "abc")
    for d, vals in ((a, [1.0, 2.0]), (b, [1.0, 2.0]), (c, [1.0, 2.5])):
        d.mkdir()
        np.savetxt(d / "same.1D", [5.0, 6.0])
        np.savetxt(d / "out.1D", vals)
    calls = []
    real = thread_sweep.load_numeric
    monkeypatch.setattr(thread_sweep, "load_numeric", lambda p: calls.append(p.name) or real(p))
    thread_sweep._ARRAY_DIGESTS.clear()
    r1 = thread_sweep.compare_runs(a, b, ["same.1D", "out.1D"])
    r2 = thread_sweep.compare_runs(a, c, ["same.1D", "out.1D"])
    assert calls.count("same.1D") == 1
    assert r1["out.1D"]["max_rel"] == 0.0 and r2["out.1D"]["max_rel"] > 0.1
    assert r1["same.1D"]["digest"] == r2["same.1D"]["digest"]
    assert r2["out.1D"]["digest"] != r2["out.1D"]["digest_base"]


class _PrepCheck(_FakeCheck):
    """Prepares an input (counted) the way reml/deconvolve make scaled.nii.gz."""

    preps = 0

    def run(self, key, inputs, work, device):
        r = super().run(key, inputs, work, device)
        prep = work / "scaled.1D"
        if not self.reuse_prepared(work, prep):
            type(self).preps += 1
            np.savetxt(prep, np.arange(5.0))
        r.artifacts.append((prep, "regenerable"))
        return r


def test_sweep_copies_reuse_the_solo_runs_prepared_inputs(tmp_path, monkeypatch):
    """Only the solo run prepares; every packed copy links its files, and the next unit
    (a fresh solo run) prepares its own rather than inheriting the last unit's."""
    monkeypatch.setenv("FFS_BENCH_THREAD_LADDER", "1,2,4")
    monkeypatch.setenv("FFS_MAX_RAM_GB", "1000")
    monkeypatch.setattr(thread_sweep, "sweep_cores", lambda *a: 4)
    monkeypatch.setattr(thread_sweep, "_copy_slots", lambda n, k: None)
    chk = sweep_check(type("Prep", (_PrepCheck,), {"calls": 0, "preps": 0}))()
    m = chk.run({}, {}, tmp_path / "u1", "cpu").metrics["threads"]
    assert type(chk).preps == 1 and type(chk).calls == 1 + 4 + 2 + 1
    assert m["bit_identical"] == 1.0
    assert chk.prep_from is None
    chk.run({}, {}, tmp_path / "u2", "cpu")
    assert type(chk).preps == 2


class _PrepDirCheck(_FakeCheck):
    """Prepares a folder (a segmentation, a registration chain) the way allineate/nwarp do."""

    preps = 0

    def run(self, key, inputs, work, device):
        r = super().run(key, inputs, work, device)
        seg = work / "seg"
        if not self.reuse_prepared_dir(work, "seg"):
            type(self).preps += 1
            (seg / "sub").mkdir(parents=True, exist_ok=True)
            np.savetxt(seg / "t1_brain.1D", np.arange(5.0))
            np.savetxt(seg / "sub" / "c1.1D", np.arange(3.0))
        assert (seg / "sub" / "c1.1D").is_file()
        r.artifacts.append((seg / "t1_brain.1D", "regenerable"))
        return r


def test_sweep_copies_reuse_the_solo_runs_prepared_folder(tmp_path, monkeypatch):
    """A prep folder is prepared once per unit, nested files included, so prep tools'
    own thread leaks never reach the swept tool."""
    monkeypatch.setenv("FFS_BENCH_THREAD_LADDER", "1,2,4")
    monkeypatch.setenv("FFS_MAX_RAM_GB", "1000")
    monkeypatch.setattr(thread_sweep, "sweep_cores", lambda *a: 4)
    monkeypatch.setattr(thread_sweep, "_copy_slots", lambda n, k: None)
    chk = sweep_check(type("PrepDir", (_PrepDirCheck,), {"calls": 0, "preps": 0}))()
    chk.run({}, {}, tmp_path / "u1", "cpu")
    assert type(chk).preps == 1
    chk.run({}, {}, tmp_path / "u2", "cpu")
    assert type(chk).preps == 2


def test_ram_guard_kills_the_copy_that_outgrows_the_budget():
    """A tool that passes the worker's RAM budget is killed (its copy fails) instead of
    taking the host down with every other copy."""
    import subprocess
    import sys
    import threading

    hog = subprocess.Popen(
        [sys.executable, "-c", "import time; b = bytearray(400 * 2**20); time.sleep(60)"]
    )
    import psutil

    limit = thread_sweep._private_gb(psutil.Process()) + 0.2  # the parent counts too
    stop, killed = threading.Event(), []
    guard = threading.Thread(target=thread_sweep._ram_guard, args=(stop, limit, killed))
    guard.start()
    try:
        assert hog.wait(timeout=20) != 0
    finally:
        stop.set()
        guard.join()
        hog.kill()
    assert killed and killed[0]["gb"] > 0.3 and killed[0]["total_gb"] > limit


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PSS is Linux-only")
def test_ram_guard_counts_copy_on_write_pages_once():
    """Forked children share the parent's pages until they write; the guard's per-process
    sizes must sum to about one copy, not one per child (a forked pool read as 920 GB)."""
    import psutil

    from fastfuncstuff.benchmark.checks.thread_sweep import _private_gb

    big = np.ones(256 * 1024**2 // 8)  # 256 MB, touched, so resident
    alone = _private_gb(psutil.Process())
    r, w = os.pipe()
    kids = []
    for _ in range(4):
        pid = os.fork()
        if pid == 0:  # child: hold the shared pages until the parent has measured
            os.close(w)
            os.read(r, 1)
            os._exit(0)
        kids.append(pid)
    try:
        time.sleep(0.5)
        total = sum(_private_gb(psutil.Process(k)) for k in kids) + _private_gb(psutil.Process())
    finally:
        os.close(w)
        for k in kids:
            os.waitpid(k, 0)
    assert big[0] == 1.0
    # Four children add their stacks and little else; per-copy counting added ~3 GB here.
    assert total - alone < 0.2, f"{total - alone:.2f} GB added by 4 forked children"
