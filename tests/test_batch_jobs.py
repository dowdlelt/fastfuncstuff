"""-batch_jobs: choosing the split, and running a batch as several workers."""

from __future__ import annotations

import sys
import textwrap

import pytest

from fastfuncstuff import batch_jobs as bj

PLENTY = 1e15


@pytest.mark.parametrize("bad", ["0", "x3", "2x0", "many", "-1", "2x"])
def test_bad_specs_are_refused(bad):
    with pytest.raises(ValueError):
        bj.parse_jobs(bad)


def test_a_tool_that_does_not_thread_gets_one_core_per_job():
    plan = bj.plan_jobs(12, 10, PLENTY, 1.0, bj.SCALING["3dvolreg"])
    assert plan.jobs >= 6 and plan.jobs * plan.threads <= 10  # 6 to 10 at once: two rounds


def test_ram_limits_the_automatic_split_but_not_an_explicit_one():
    assert bj.plan_jobs(12, 32, ram=10, bytes_per_job=4).jobs <= 2
    assert bj.plan_jobs(12, 32, ram=10, bytes_per_job=4, spec="6") == bj.JobPlan(6, 5)
    assert bj.plan_jobs(12, 10, ram=10, bytes_per_job=4, spec="2x5") == bj.JobPlan(2, 5)


@pytest.mark.parametrize("cores", [1, 6, 10, 32, 96])
@pytest.mark.parametrize("n", [1, 2, 5, 12, 40])
@pytest.mark.parametrize("share", [0.05, 0.2, 0.97])
def test_auto_never_oversubscribes_and_never_loses_to_one_by_one(cores, n, share):
    plan = bj.plan_jobs(n, cores, PLENTY, 1.0, (share, 0.0))
    assert plan.jobs <= n and plan.jobs * plan.threads <= cores

    def wall(j, t):
        return -(-n // j) * (share + (1 - share) / t)

    assert wall(plan.jobs, plan.threads) <= wall(1, min(cores, bj.MAX_THREADS)) + 1e-12


def test_two_short_runs_are_not_worth_starting_workers_for():
    assert bj.plan_jobs(2, 6, PLENTY, 1.0, (0.15, 0.30)).jobs == 1
    assert bj.plan_jobs(12, 6, PLENTY, 1.0, (0.15, 0.30)).jobs > 1


# A stand-in tool: the runner's own code path without torch-sized work
TOOL = """
import argparse, os, signal, sys, time
from pathlib import Path
import torch
from fastfuncstuff.cli_utils import add_batch_args, collect_batch_jobs, run_batch_jobs

def parse_args(argv, ns=None):
    p = argparse.ArgumentParser()
    p.add_argument("-prefix"); p.add_argument("-mode", default="ok"); p.add_argument("-device")
    add_batch_args(p, tool="toy", what="runs", example="", skip_note="-prefix")
    return p.parse_args(argv, ns)

def run(a, device):
    if a.mode == "bad":
        raise ValueError("no such thing")
    once = Path(a.prefix + ".tried")
    if a.mode == "killed_once" and not once.exists():
        once.write_text(""); os.kill(os.getpid(), signal.SIGKILL)
    if a.mode == "killed":
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(0.05)
    end = time.time() + 60
    while a.mode == "wait" and time.time() < end and not Path(a.prefix).with_name("o1").exists():
        time.sleep(0.05)
    with open(a.prefix, "a") as f:
        f.write(f"{os.getpid()} {torch.get_num_threads()} {a.device}\\n")

def main(argv=None):
    a = parse_args(argv)
    run_batch_jobs(tool="toy", jobs=collect_batch_jobs(a.batch, a.batch_run),
        device=torch.device("cpu"), parse_line=lambda l, b: parse_args(l.split(), b),
        dispatch=run, defaults=a, expected_outputs=lambda r: [r.prefix],
        is_nested=lambda r: r.batch is not None, skip_existing=a.batch_skip)

if __name__ == "__main__":
    main()
"""


@pytest.fixture
def toy(tmp_path, monkeypatch):
    (tmp_path / "toytool.py").write_text(textwrap.dedent(TOOL))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", ":".join(p for p in sys.path if p))
    sys.modules.pop("toytool", None)
    import toytool

    def go(modes, *extra):
        manifest = tmp_path / "jobs.txt"
        manifest.write_text(
            "".join(f"-prefix {tmp_path}/o{i} -mode {m}\n" for i, m in enumerate(modes))
        )
        argv = ["-batch", str(manifest), "-batch_jobs", "2x1", *extra]
        monkeypatch.setattr(sys, "argv", ["toy", *argv])
        toytool.main(argv)

    return tmp_path, go


def test_every_run_happens_exactly_once_across_the_workers(toy, capsys):
    out, go = toy
    # The first run holds its worker until the second is done, so a slow-starting worker
    # cannot find the queue already empty.
    go(["wait"] + ["ok"] * 5)
    rows = [(out / f"o{i}").read_text().splitlines() for i in range(6)]
    assert all(len(r) == 1 for r in rows)
    assert len({r[0].split()[0] for r in rows}) == 2, "both workers should have taken runs"
    assert all(r[0].split()[1] == "1" for r in rows), "one thread each was asked for"
    assert "6/6 succeeded" in capsys.readouterr().out


def test_a_bad_run_fails_the_batch_and_names_itself(toy, capsys):
    out, go = toy
    with pytest.raises(SystemExit):
        go(["ok", "bad", "ok"])
    assert (out / "o0").exists() and (out / "o2").exists()
    assert "no such thing" in capsys.readouterr().err


def test_a_run_whose_worker_was_killed_gets_a_second_try_alone(toy, capsys):
    out, go = toy
    go(["ok", "killed_once", "ok", "ok"])
    assert [len((out / f"o{i}").read_text().splitlines()) for i in range(4)] == [1] * 4


def test_a_run_that_always_kills_its_worker_is_reported_not_lost(toy, capsys):
    out, go = toy
    with pytest.raises(SystemExit):
        go(["ok", "killed", "ok", "killed", "ok", "ok"])
    err = capsys.readouterr().err
    assert "2 batch run(s) failed" in err and "killed" in err
    assert all((out / f"o{i}").exists() for i in (0, 2, 4, 5))


def test_skip_works_across_workers(toy, capsys):
    out, go = toy
    (out / "o1").write_text("mine\n")
    go(["ok"] * 3, "-batch_skip")
    assert (out / "o1").read_text() == "mine\n"
    assert "2/3 succeeded, 1 skipped" in capsys.readouterr().out


def test_a_network_of_fixed_size_is_not_run_wider_than_memory_holds(monkeypatch):
    """Its RAM does not show in the image headers: 14 GB for any pair."""
    from fastfuncstuff import batch_jobs, utils

    monkeypatch.setattr(utils, "host_memory_available", lambda: 40 * batch_jobs.GB)
    lines = ["-base a.nii -source b.nii"] * 6
    assert batch_jobs.plan_batch("synthmorph", lines, "auto", 12).jobs <= 2
    assert batch_jobs.plan_batch("3dAllineate", lines, "auto", 12).jobs > 2
