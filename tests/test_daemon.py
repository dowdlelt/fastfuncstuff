"""Tests for the opt-in fork-server daemon (``ffs_daemon``).

Verifies:
  1. SCRIPT_TO_MODULE stays in sync with pyproject.toml [project.scripts].
  2. Opt-in & transparent fallback when no daemon is running.
  3. Warm (daemon) vs cold exact parity on stdout, stderr, exit codes, and
     NIfTI outputs across real CLI tools (ffs_info, ffs_moco, ffs_slicetime,
     ffs_util_automask, ffs_util_3dmath).
  4. True parallel execution: concurrent requests fork simultaneously without
     blocking one another.
  5. Process isolation: cwd, env, and exit codes never leak between jobs.
  6. Idle auto-shutdown and clean socket removal.
  7. ffs_autoproc -use_daemon emits plain CLI commands plus scoped daemon hooks.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from fastfuncstuff.daemon import (
    EXCLUDED_SCRIPTS,
    SCRIPT_TO_MODULE,
    query_daemon,
    start_background,
    stop_daemon,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not hasattr(os, "fork"),
    reason="ffs_daemon fork server requires POSIX os.fork()",
)


def _bin(name: str) -> str:
    """Resolve an installed console script next to sys.executable."""
    cand = Path(sys.executable).parent / name
    if cand.exists():
        return str(cand)
    found = shutil.which(name)
    if found:
        return found
    pytest.skip(f"console script {name} not installed in {Path(sys.executable).parent}")


def _write_synth_4d(path: Path, shape: tuple[int, int, int, int] = (20, 20, 14, 16)) -> None:
    rng = np.random.default_rng(42)
    nx, ny, nz, nt = shape
    xx, yy, zz = np.mgrid[:nx, :ny, :nz]
    mask = ((xx - nx / 2) / (nx * 0.35)) ** 2 + ((yy - ny / 2) / (ny * 0.35)) ** 2 + (
        (zz - nz / 2) / (nz * 0.35)
    ) ** 2 < 1.0
    base = np.zeros((nx, ny, nz), dtype=np.float32)
    base[mask] = 1000.0 + 150.0 * np.sin(xx[mask] / 2.5) * np.cos(yy[mask] / 3.0)
    data = base[..., None] + rng.normal(0.0, 10.0, shape).astype(np.float32)
    img = nib.Nifti1Image(data, np.diag([2.5, 2.5, 2.5, 1.0]))
    img.header.set_zooms((2.5, 2.5, 2.5, 1.0))
    nib.save(img, str(path))


@pytest.fixture(scope="module")
def running_daemon():
    """Start one scoped fork server for the module and shut it down afterwards."""
    td = tempfile.mkdtemp(prefix="ffs_daemon_scoped_")
    sock = os.path.join(td, "daemon.sock")
    info = start_background(sock, idle_timeout=120.0)
    assert info["pid"] > 0
    yield sock
    stop_daemon(sock)
    shutil.rmtree(td, ignore_errors=True)


def test_script_registry_matches_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    txt = pyproject.read_text(encoding="utf-8")
    sec = txt.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    found: dict[str, str] = {}
    for line in sec.splitlines():
        m = re.match(r'^\s*([A-Za-z0-9_]+)\s*=\s*"([^"]+)"', line)
        if m:
            name, target = m.group(1), m.group(2)
            if name in EXCLUDED_SCRIPTS:
                continue
            mod, fn = target.split(":")
            assert fn == "main"
            found[name] = mod
    assert SCRIPT_TO_MODULE == found


def test_fallback_when_no_daemon_running(tmp_path: Path) -> None:
    """FFS_DAEMON=1 with a non-existent socket falls back silently to cold execution."""
    dset = tmp_path / "vol.nii.gz"
    _write_synth_4d(dset, (12, 12, 8, 6))
    missing_sock = str(tmp_path / "does_not_exist.sock")
    env = dict(os.environ, FFS_DAEMON="1", FFS_DAEMON_SOCK=missing_sock)
    res = subprocess.run(
        [_bin("ffs_info"), "-n4", str(dset)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "12\t12\t8\t6"
    assert res.stderr == ""


@pytest.mark.parametrize("tool", ["ffs_info", "ffs_moco", "ffs_slicetime", "ffs_ica", "ffs_reml"])
def test_help_cold_vs_warm_identical(running_daemon: str, tool: str) -> None:
    exe = _bin(tool)
    env_cold = dict(os.environ, FFS_DAEMON="0")
    env_warm = dict(os.environ, FFS_DAEMON="1", FFS_DAEMON_SOCK=running_daemon)
    cold = subprocess.run([exe, "-help"], env=env_cold, capture_output=True, text=True)
    warm = subprocess.run([exe, "-help"], env=env_warm, capture_output=True, text=True)
    assert warm.returncode == cold.returncode == 0
    assert warm.stdout == cold.stdout
    assert warm.stderr == cold.stderr


def test_python_dash_m_launch_goes_through_the_daemon(running_daemon: str) -> None:
    """The bench runs tools as `python -m fastfuncstuff.cli.X`; those must be served warm
    (argv[0] is "-m" during the package import, not a script name) and print the same."""
    from fastfuncstuff.daemon import query_daemon

    cmd = [sys.executable, "-m", "fastfuncstuff.cli.util_tproject", "-help"]
    env_warm = dict(os.environ, FFS_DAEMON="1", FFS_DAEMON_SOCK=running_daemon)
    cold = subprocess.run(cmd, env=dict(os.environ, FFS_DAEMON="0"), capture_output=True, text=True)
    before = (query_daemon("status", sock_path=running_daemon) or {})["requests"]
    warm = subprocess.run(cmd, env=env_warm, capture_output=True, text=True)
    after = (query_daemon("status", sock_path=running_daemon) or {})["requests"]
    assert after == before + 1
    assert warm.returncode == cold.returncode == 0
    assert warm.stdout == cold.stdout


def test_warm_run_leaves_no_semaphore_warning(running_daemon: str, tmp_path: Path) -> None:
    """A forked child exits through os._exit; tqdm's lock must still be released."""
    dset = tmp_path / "bold.nii.gz"
    _write_synth_4d(dset)
    env_warm = dict(os.environ, FFS_DAEMON="1", FFS_DAEMON_SOCK=running_daemon)
    res = subprocess.run(
        [
            _bin("ffs_moco"),
            "-input",
            str(dset),
            "-prefix",
            str(tmp_path / "mc.nii.gz"),
            "-device",
            "cpu,1",
        ],
        env=env_warm,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "leaked semaphore" not in res.stderr


def test_cold_vs_warm_real_tools_parity(running_daemon: str, tmp_path: Path) -> None:
    """Warm fork-daemon runs match cold runs bit-for-bit across real CLI tools."""
    dset = tmp_path / "bold.nii.gz"
    _write_synth_4d(dset)

    env_cold = dict(os.environ, FFS_DAEMON="0")
    env_warm = dict(os.environ, FFS_DAEMON="1", FFS_DAEMON_SOCK=running_daemon)

    # 1. ffs_info
    c = subprocess.run(
        [_bin("ffs_info"), "-ni", "-nj", "-nk", "-nv", "-tr", str(dset)],
        env=env_cold,
        capture_output=True,
        text=True,
        check=True,
    )
    w = subprocess.run(
        [_bin("ffs_info"), "-ni", "-nj", "-nk", "-nv", "-tr", str(dset)],
        env=env_warm,
        capture_output=True,
        text=True,
        check=True,
    )
    assert w.stdout == c.stdout

    # 2. ffs_util_automask
    mc, mw = tmp_path / "mask_cold.nii.gz", tmp_path / "mask_warm.nii.gz"
    subprocess.run(
        [_bin("ffs_util_automask"), "-input", str(dset), "-prefix", str(mc), "-device", "cpu,1"],
        env=env_cold,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [_bin("ffs_util_automask"), "-input", str(dset), "-prefix", str(mw), "-device", "cpu,1"],
        env=env_warm,
        check=True,
        capture_output=True,
    )
    np.testing.assert_array_equal(
        np.asarray(nib.load(str(mc)).dataobj),
        np.asarray(nib.load(str(mw)).dataobj),
    )

    # 3. ffs_slicetime
    sc, sw = tmp_path / "st_cold.nii.gz", tmp_path / "st_warm.nii.gz"
    tpat = tmp_path / "slices.txt"
    tpat.write_text("\n".join(f"{i / 14.0:.4f}" for i in range(14)) + "\n")
    subprocess.run(
        [
            _bin("ffs_slicetime"),
            "-input",
            str(dset),
            "-prefix",
            str(sc),
            "-tpattern",
            str(tpat),
            "-TR",
            "1.0",
            "-device",
            "cpu,1",
        ],
        env=env_cold,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            _bin("ffs_slicetime"),
            "-input",
            str(dset),
            "-prefix",
            str(sw),
            "-tpattern",
            str(tpat),
            "-TR",
            "1.0",
            "-device",
            "cpu,1",
        ],
        env=env_warm,
        check=True,
        capture_output=True,
    )
    np.testing.assert_allclose(
        np.asarray(nib.load(str(sc)).dataobj),
        np.asarray(nib.load(str(sw)).dataobj),
        rtol=0.0,
        atol=0.0,
    )

    # 4. ffs_moco
    moc, mow = tmp_path / "moco_cold.nii.gz", tmp_path / "moco_warm.nii.gz"
    subprocess.run(
        [_bin("ffs_moco"), "-input", str(dset), "-prefix", str(moc), "-device", "cpu,1"],
        env=env_cold,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [_bin("ffs_moco"), "-input", str(dset), "-prefix", str(mow), "-device", "cpu,1"],
        env=env_warm,
        check=True,
        capture_output=True,
    )
    np.testing.assert_allclose(
        np.asarray(nib.load(str(moc)).dataobj),
        np.asarray(nib.load(str(mow)).dataobj),
        rtol=0.0,
        atol=0.0,
    )

    # 5. ffs_util_3dmath
    ac, aw = tmp_path / "math_cold.nii.gz", tmp_path / "math_warm.nii.gz"
    subprocess.run(
        [
            _bin("ffs_util_3dmath"),
            "-input",
            str(dset),
            "-mean",
            "-prefix",
            str(ac),
            "-device",
            "cpu,1",
        ],
        env=env_cold,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            _bin("ffs_util_3dmath"),
            "-input",
            str(dset),
            "-mean",
            "-prefix",
            str(aw),
            "-device",
            "cpu,1",
        ],
        env=env_warm,
        check=True,
        capture_output=True,
    )
    np.testing.assert_allclose(
        np.asarray(nib.load(str(ac)).dataobj),
        np.asarray(nib.load(str(aw)).dataobj),
        rtol=0.0,
        atol=0.0,
    )


def test_parallel_concurrent_requests_do_not_block(running_daemon: str, tmp_path: Path) -> None:
    """Multiple simultaneous CLI calls fork independently and run in parallel."""
    dsets = []
    for i in range(4):
        p = tmp_path / f"run_{i}.nii.gz"
        _write_synth_4d(p, (16, 16, 10, 12))
        dsets.append(p)

    env_warm = dict(os.environ, FFS_DAEMON="1", FFS_DAEMON_SOCK=running_daemon)
    exe = _bin("ffs_moco")

    def _run_one(idx: int) -> tuple[int, Path]:
        out = tmp_path / f"out_{idx}.nii.gz"
        res = subprocess.run(
            [exe, "-input", str(dsets[idx]), "-prefix", str(out), "-device", "cpu,1"],
            env=env_warm,
            capture_output=True,
            text=True,
        )
        return res.returncode, out

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_run_one, range(4)))

    for rc, out in results:
        assert rc == 0
        assert out.exists()


def test_isolation_cwd_and_exit_codes(running_daemon: str, tmp_path: Path) -> None:
    """CWD changes and non-zero exits stay isolated to each forked child."""
    d1, d2 = tmp_path / "dir_a", tmp_path / "dir_b"
    d1.mkdir()
    d2.mkdir()
    _write_synth_4d(d1 / "x.nii.gz", (10, 10, 8, 4))
    _write_synth_4d(d2 / "x.nii.gz", (14, 12, 8, 6))

    env_warm = dict(os.environ, FFS_DAEMON="1", FFS_DAEMON_SOCK=running_daemon)
    exe = _bin("ffs_info")

    # Bad flag -> exit code 2, must not affect subsequent calls
    bad = subprocess.run(
        [exe, "-definitely_not_a_flag"], env=env_warm, capture_output=True, text=True
    )
    assert bad.returncode == 2

    # Relative path resolved against each client's own cwd
    r1 = subprocess.run(
        [exe, "-n4", "x.nii.gz"], cwd=d1, env=env_warm, capture_output=True, text=True, check=True
    )
    r2 = subprocess.run(
        [exe, "-n4", "x.nii.gz"], cwd=d2, env=env_warm, capture_output=True, text=True, check=True
    )
    assert r1.stdout.strip() == "10\t10\t8\t4"
    assert r2.stdout.strip() == "14\t12\t8\t6"


def test_idle_timeout_stops_daemon() -> None:
    td = tempfile.mkdtemp(prefix="ffs_daemon_scoped_")
    sock = os.path.join(td, "daemon.sock")
    try:
        info = start_background(sock, idle_timeout=0.4)
        assert info["pid"] > 0
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if not os.path.exists(sock):
                break
            time.sleep(0.05)
        assert not os.path.exists(sock)
        assert query_daemon("status", sock_path=sock) is None
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_autoproc_use_daemon_option(tmp_path: Path) -> None:
    from fastfuncstuff.autoproc.bids import BoldRun, Session, Subject
    from fastfuncstuff.autoproc.emit import write_script
    from fastfuncstuff.autoproc.plan import Options, build_plan

    bold_path = tmp_path / "sub-01" / "func" / "sub-01_task-rest_bold.nii.gz"
    bold_path.parent.mkdir(parents=True)
    bold_path.write_bytes(b"")
    run = BoldRun(
        subject="01",
        session=None,
        task="rest",
        run="",
        mag_path=bold_path,
        json={"PhaseEncodingDirection": "j-", "RepetitionTime": 1.0},
    )
    subj = Subject("01", [Session(None, [run])])

    plain = write_script(build_plan(subj, Options(use_daemon=False)), str(tmp_path / "out1"))
    assert "ffs_daemon" not in plain

    with_d = write_script(build_plan(subj, Options(use_daemon=True)), str(tmp_path / "out2"))
    assert 'eval "$(ffs_daemon start -scoped)"' in with_d
    assert "ffs_daemon stop" in with_d


def test_bench_run_decides_cold_or_warm_whatever_the_shell_says(tmp_path, monkeypatch):
    """A user with FFS_DAEMON=1 in their shell must still get cold bench timings, and
    -warm must time through the worker's own daemon, recording <side>_warm while the
    reference side keeps its name."""
    import os

    from fastfuncstuff.benchmark import census, fetch, work
    from fastfuncstuff.benchmark.checks.base import Check, UnitResult, timed
    from fastfuncstuff.benchmark.report_spec import ReportSpec
    from fastfuncstuff.benchmark.worklist import Worklist

    seen = []

    class Toy(Check):
        name = "toy"
        report = ReportSpec(summary="toy", tools={}, timing={"ref": "r", "ffs": "f"},
                            references=("ref",), speedup=(("ffs", "ref"),))  # fmt: skip

        def run(self, key, inputs, work_dir, device):
            seen.append(os.environ.get("FFS_DAEMON"))
            work_dir.mkdir(parents=True, exist_ok=True)
            dt = timed(["ffs_util_tproject", "-help"], work_dir, work_dir / "log")
            res = UnitResult()
            res.timings += [("ref", "cpu", 1.0, 1), ("ffs", "cpu", dt, 1)]
            return res

    monkeypatch.setattr(work, "_load_checks", lambda prev: {"toy": Toy})
    monkeypatch.setattr(work, "_manifest", lambda m, d: {"source": {"uri": "x"}})
    monkeypatch.setattr(fetch, "fetch", lambda m, inputs, cache: ({}, None))
    monkeypatch.setattr(census, "unit_exclusion", lambda *a: None)
    monkeypatch.setattr(census, "unit_curation", lambda *a: {
        "sidecar": None, "noise_volumes": None, "events_columns": None})  # fmt: skip
    monkeypatch.setenv("FFS_DAEMON", "1")  # the user's shell
    # Not tmp_path: macOS caps a socket path at 104 bytes and pytest's is longer.
    runtime = tempfile.TemporaryDirectory(prefix="ffs_", dir="/tmp")
    monkeypatch.setenv("XDG_RUNTIME_DIR", runtime.name)

    root = tmp_path / "bench"
    wl = Worklist(root / "worklist.sqlite")
    wl.add_units("toy", "dsA", [({"sub": "01"}, [])])

    def sides_and_start(warm):
        work.run(wl, root, root / "manifests", None, 1, "cpu", True, warm=warm)
        rows = wl.db.execute("SELECT side FROM timings ORDER BY side").fetchall()
        prov = wl.db.execute(
            "SELECT value FROM provenance WHERE side='run' AND key='start'"
        ).fetchone()
        wl.db.execute("UPDATE units SET status='pending'")
        wl.db.commit()
        return [r[0] for r in rows], prov[0] if prov else None

    sides, start = sides_and_start(warm=False)
    assert seen == ["0"] and sides == ["ffs", "ref"] and start == "cold"
    sides, start = sides_and_start(warm=True)
    assert seen[-1] == "1" and start == "warm"
    assert sides == ["ffs", "ffs_warm", "ref"]  # ref re-recorded under its own name
    assert os.environ["FFS_DAEMON"] == "1"  # the shell's setting is back
    assert not list(Path(runtime.name).glob("ffs_daemon/bench-*.sock"))  # the daemon was stopped
    runtime.cleanup()
    wl.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="only the macOS pool reuses workers")
def test_reml_reuses_a_worker_and_leaves_nothing_behind(tmp_path: Path) -> None:
    """A-B-A on one interpreter equals three cold runs.

    B is what could leak into A: ``-afni_mode`` switches the likelihood for the rest of a
    process. The last cold run shows A's data would notice.
    """
    rng = np.random.default_rng(3)
    for name, shape in (("a", (8, 7, 5, 90)), ("b", (6, 9, 4, 70))):
        _write_synth_4d(tmp_path / f"{name}.nii.gz", shape)
        img = nib.load(str(tmp_path / f"{name}.nii.gz"))
        noise = rng.normal(0, 20, shape)
        for t in range(1, shape[3]):
            noise[..., t] += 0.6 * noise[..., t - 1]
        nib.save(
            nib.Nifti1Image((img.get_fdata() + noise + 500).astype(np.float32), img.affine),
            str(tmp_path / f"{name}.nii.gz"),
        )
    (tmp_path / "events.tsv").write_text(
        "onset\tduration\ttrial_type\n" + "".join(f"{o}\t8\ttask\n" for o in range(4, 60, 20))
    )

    def reml(name: str, out: str, *extra: str, **env: str) -> tuple[list, dict[str, bytes]]:
        folder = tmp_path / out
        folder.mkdir()
        argv = ["-input", f"../{name}.nii.gz", "-events", "../events.tsv", "-TR", "1"]
        run = subprocess.run(
            [_bin("ffs_reml"), *argv, "-Rbuck", "r.nii", "-Rvar", "v.nii", "-tout", *extra]
            + ["-device", "cpu", "-verb", "0"],
            cwd=folder, env=dict(os.environ, **env), capture_output=True, text=True, check=True,
        )  # fmt: skip
        lines = re.split(r"[\r\n]+", re.sub(r"[\d.]+s\)", "s)", run.stderr))
        said = [
            line for line in lines if not re.search(r"/s[],]", line)
        ]  # not the progress bars' speeds
        # every AFNI header gets a new random id, and the time of the run in its history
        own = rb'self_idcode="[^"]*"|\w{3} \w{3} +\d+ [\d:]{8} \d{4}'
        files = {p.name: re.sub(own, b"", p.read_bytes()) for p in folder.glob("*.nii")}
        return said, files

    cold = {"FFS_DAEMON": "0"}
    a, b = reml("a", "a_cold", **cold), reml("b", "b_cold", "-afni_mode", **cold)
    assert set(a[1]) == {"r.nii", "v.nii"}
    assert reml("a", "a_afni", "-afni_mode", **cold)[1]["v.nii"] != a[1]["v.nii"]

    folder = tempfile.mkdtemp(prefix="ffs_daemon_scoped_", dir="/tmp")
    sock = os.path.join(folder, "daemon.sock")
    start_background(sock, idle_timeout=60.0)
    try:
        warm = {"FFS_DAEMON": "1", "FFS_DAEMON_SOCK": sock}
        assert reml("a", "a1", **warm) == a
        assert reml("b", "b1", "-afni_mode", **warm) == b
        assert reml("a", "a2", **warm) == a
        status = query_daemon("status", sock)
        assert (status["requests"], status["single_use"], status["recycled"]) == (3, 0, 0)
    finally:
        stop_daemon(sock)
        shutil.rmtree(folder, ignore_errors=True)


def test_worker_cleanup_ends_lanes_and_afni_mode(monkeypatch) -> None:
    import threading

    import torch

    from fastfuncstuff import _daemon_worker, policy_linalg
    from fastfuncstuff.glm import arma

    monkeypatch.setattr(torch, "get_num_threads", lambda: 2)
    arma.set_afni_mode(True, corcut=0.01)
    assert policy_linalg.map_lanes(lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
    _daemon_worker._cleanup()
    assert not [t for t in threading.enumerate() if t.name.startswith("ffs-linalg")]
    assert (arma._REML_MODE.afni_faithful, arma._REML_MODE.corcut) == (False, 1e-4)
    assert policy_linalg.map_lanes(lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
    policy_linalg.close_lanes()
