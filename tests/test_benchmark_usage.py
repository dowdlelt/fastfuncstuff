"""Cores and memory of each benchmark command, from the kernel's own accounting."""

from __future__ import annotations

import sys

import pytest

from fastfuncstuff.benchmark.checks import base

SPIN = "import time\nt=time.time()\nwhile time.time()-t<0.6: pass"


def test_usage_counts_busy_cores_through_children(tmp_path):
    base.USAGE.clear()
    one = [sys.executable, "-c", SPIN]
    base.timed(one, tmp_path, tmp_path / "log")
    # A script that starts two busy children, as AFNI's wrappers do: they count too.
    two = f"import subprocess,sys\nps=[subprocess.Popen([sys.executable,'-c',{SPIN!r}]) for _ in 'ab']\n[p.wait() for p in ps]"
    base.timed([sys.executable, "-c", two], tmp_path, tmp_path / "log")
    base.timed(["sleep", "0.3"], tmp_path, tmp_path / "log")
    spin, pair, idle = (u["cores"] for u in base.USAGE)
    assert idle < 0.2 < spin < 1.2 and pair > 1.3 * spin
    assert "cores" in (tmp_path / "log").read_text()


def test_a_command_past_its_time_is_still_killed(tmp_path):
    with pytest.raises(TimeoutError):
        base.timed(["sleep", "30"], tmp_path, tmp_path / "log", timeout_s=0.3)
    with pytest.raises(RuntimeError, match="exited 3"):
        base.timed(["sh", "-c", "exit 3"], tmp_path, tmp_path / "log")
