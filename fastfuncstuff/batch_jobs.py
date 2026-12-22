"""How many jobs of a batch to run side by side on the CPU, and running them.

One process with every core is the right shape on a GPU. On a CPU it is not: past a few
threads our tools stop scaling, so a batch finishes sooner as several narrow jobs than as
one wide one (thread sweeps, wiki: Friendly autoproc). ``-batch_jobs`` picks the split;
:func:`plan_jobs` chooses it when it is ``auto``.

The parent starts ``jobs`` copies of its own command, each on its own cores with its share
of RAM. Every copy reads the same manifest and claims runs one at a time, so a long run does
not hold up the others. Threads would not do: torch's thread count is process-wide.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

GB = 1024**3
CLAIM_ENV = "FFS_BATCH_CLAIM_DIR"
ALONE_ENV = "FFS_BATCH_CLAIM_LEFT"  # the second pass: take what a dead worker left behind
MAX_THREADS = 16  # utils.AUTO_THREAD_CEILING; repeated so this module stays torch-free

# (serial, start) per program, in units of one run on one thread. serial: the share more
# threads do not speed up; start: what a new worker spends before its first run (imports,
# compiled kernels). From the benchmark's thread sweeps (2026-12), whose start-up is taken off
# `serial` because a batch pays it once. 3dvolreg is 5.6 s on 6 threads, 5.8 s on one.
SCALING = {
    "ffs_moco": (0.15, 0.30),
    "ffs_allineate": (0.10, 0.05),
    "ffs_nwarp": (0.05, 0.25),
    "ffs_locomoco": (0.25, 0.05),
    "ffs_blipflip": (0.30, 0.05),
    "ffs_qwarp": (0.10, 0.03),
    "ffs_optiwarp": (0.15, 0.10),
    "ffs_formwarp": (0.15, 0.10),
    "3dvolreg": (0.90, 0.30),
    "3dAllineate": (0.10, 0.05),
    "3dQwarp": (0.10, 0.05),
    "ants": (0.10, 0.05),
    "niimath": (0.10, 0.40),
    "synthmorph": (0.30, 0.30),  # 226 s on 4 threads for 667 s of work; loads TensorFlow
    "tedana": (1.0, 0.10),  # one thread, by its own default
}
DEFAULT_SCALING = (0.20, 0.20)

# Programs that hold this much whatever the images: a network of fixed size.
FIXED_BYTES = {"synthmorph": 16 * GB}

# Another worker costs RAM, so a wider split has to be worth this much
MIN_GAIN = 0.10


@dataclass(frozen=True)
class JobPlan:
    jobs: int
    threads: int  # per job

    def __str__(self) -> str:
        return f"{self.jobs} at a time x {self.threads} thread{'s' * (self.threads != 1)}"


def parse_jobs(spec: str | int | None) -> tuple[int | None, int | None]:
    """``auto`` | ``N`` | ``NxT`` -> (jobs, threads), None where the planner decides."""
    text = str(spec if spec is not None else "1").strip().lower()
    if text == "auto":
        return None, None
    m = re.fullmatch(r"([1-9]\d*)(?:x([1-9]\d*))?", text)
    if m is None:
        raise ValueError(f"expected auto, N, or NxT (jobs x threads each), got {spec!r}")
    return int(m[1]), int(m[2]) if m[2] else None


def plan_jobs(
    n_runs: int,
    cores: int,
    ram: float,
    bytes_per_job: float,
    scaling: tuple[float, float] = DEFAULT_SCALING,
    spec: str | int | None = "auto",
) -> JobPlan:
    """The split that finishes ``n_runs`` equal runs soonest.

    A run on T threads takes ``s + (1 - s) / T`` of its one-thread time, and ``jobs`` at a
    time need ``ceil(n_runs / jobs)`` rounds, plus starting the workers. An explicit count is honoured past the RAM
    estimate (the caller knows their data) but never past the number of runs."""
    n_runs, cores = max(1, n_runs), max(1, cores)
    jobs, threads = parse_jobs(spec)

    def width(j: int) -> int:
        return threads or max(1, min(cores // j, MAX_THREADS))

    if jobs is not None:
        jobs = min(jobs, n_runs)
        return JobPlan(jobs, width(jobs))
    fit = min(n_runs, cores, max(1, int(ram // max(bytes_per_job, 1))))

    serial, start = scaling

    def wall(j: int) -> float:
        return (j > 1) * start + math.ceil(n_runs / j) * (serial + (1 - serial) / width(j))

    best = 1
    for j in range(2, fit + 1):
        if wall(j) < wall(best) * (1 - MIN_GAIN):
            best = j
    return JobPlan(best, width(best))


def job_bytes(lines: list[str]) -> float:
    """RAM one run may need: the largest over the manifest, from the image headers alone.

    1.5 GB + 6x the input as float32 covers every tool swept (ffs_moco, the hungriest, held
    4.3 GB on a 0.7 GB run); the per-volume term is the warp tools, ~6 GB on a 193^3 pair."""
    import shlex

    from .io.dsetinfo import read_info

    seen: dict[str, tuple[float, float]] = {}

    def size(tok: str) -> tuple[float, float]:
        if tok not in seen:
            try:
                shape = read_info(tok).shape
                seen[tok] = (4.0 * math.prod(shape), 4.0 * math.prod(shape[:3]))
            except Exception:  # an output yet to be written, or not an image
                seen[tok] = (0.0, 0.0)
        return seen[tok]

    worst = 0.0
    for line in lines:
        try:
            toks = [t for t in shlex.split(line) if ".nii" in t or ".HEAD" in t or "+orig" in t]
        except ValueError:
            continue
        sizes = [size(t) for t in toks]
        total, volume = sum(s[0] for s in sizes), max((s[1] for s in sizes), default=0.0)
        worst = max(worst, 6 * total + 100 * volume)
    return 1.5 * GB + worst


def available_cores(requested: int | None = None) -> int:
    """Physical cores a batch may fill: ``-device cpu,N`` or the environment, else the
    machine's, without the per-process thread ceiling (this is where the rest get used)."""
    if requested:
        return requested
    for var in ("FFS_NUM_THREADS", "OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        raw = os.environ.get(var, "")
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
    from .benchmark.workers import QUOTA_SHARE, full_cpu_cores
    from .utils import cgroup_cpu_quota

    n = len(full_cpu_cores())
    quota = cgroup_cpu_quota()
    return max(1, n if quota is None else min(n, math.floor(quota * QUOTA_SHARE)))


def plan_batch(tool: str, lines: list[str], spec, cores: int | None = None) -> JobPlan:
    """:func:`plan_jobs` for a manifest on this machine, as it is right now."""
    from .utils import host_memory_available

    return plan_jobs(
        len(lines),
        available_cores(cores),
        host_memory_available() * 7 / 8,
        max(job_bytes(lines), FIXED_BYTES.get(tool, 0)),
        SCALING.get(tool, DEFAULT_SCALING),
        spec,
    )


# ---------------------------------------------------------------- the claim directory


class Claims:
    """The runs of one batch, shared by its workers through a folder.

    ``N.claim`` is made with O_EXCL, so exactly one worker gets run N. ``N.done`` holds how
    it ended; a claim without one is a run whose worker died."""

    def __init__(self, folder: str | Path):
        self.dir = Path(folder)

    @classmethod
    def from_env(cls) -> Claims | None:
        folder = os.environ.get(CLAIM_ENV)
        return cls(folder) if folder else None

    def write_jobs(self, jobs: list[tuple[str, str]]) -> None:
        (self.dir / "jobs.json").write_text(json.dumps(jobs))

    def read_jobs(self) -> list[tuple[str, str]]:
        return [(a, b) for a, b in json.loads((self.dir / "jobs.json").read_text())]

    def take(self, i: int) -> bool:
        if os.environ.get(ALONE_ENV):
            return self.result(i) is None
        try:
            os.close(os.open(self.dir / f"{i}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            return False
        return True

    def finish(self, i: int, status: str, detail: str = "") -> None:
        tmp = self.dir / f"{i}.tmp{os.getpid()}"
        tmp.write_text(json.dumps([status, detail]))
        tmp.replace(self.dir / f"{i}.done")

    def result(self, i: int) -> tuple[str, str] | None:
        try:
            status, detail = json.loads((self.dir / f"{i}.done").read_text())
        except FileNotFoundError:
            return None
        return status, detail


def _module_of(parse_line) -> str:
    """The CLI module to start again. Run as ``-m``, its name in sys.modules is __main__."""
    name = parse_line.__module__
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return spec.name if name == "__main__" and spec is not None else name


def run_side_by_side(
    tool: str,
    jobs: list[tuple[str, str]],
    parse_line,
    plan: JobPlan,
    verb: int = 1,
    argv: list[str] | None = None,
) -> list[tuple[str, str] | None]:
    """Run the batch as ``plan.jobs`` copies of this command; one (status, detail) per run.

    A run whose worker was killed (out of memory, usually) is tried once more with nothing
    beside it before it is called failed."""
    from tqdm import tqdm

    from .benchmark.workers import core_slots, full_cpu_cores, l3_domains, thread_env
    from .utils import host_memory_available

    folder = tempfile.mkdtemp(prefix=f"{tool}_batch_")
    claims = Claims(folder)
    claims.write_jobs(jobs)
    module = _module_of(parse_line)
    code = (
        f"import sys; sys.argv[0] = {tool!r}; "
        f"from {module} import main; sys.exit(main(sys.argv[1:]))"
    )
    # The last -device wins: the caller's own (cpu,8) sized the whole batch, not one worker.
    base = [sys.executable, "-c", code, *(sys.argv[1:] if argv is None else argv), "-device"]
    cores = full_cpu_cores()
    slots = (
        core_slots(cores, plan.jobs, plan.threads, l3_domains(cores))
        if plan.jobs * plan.threads <= len(cores)
        else [None] * plan.jobs  # more threads than cores was asked for: let the OS place them
    )
    ram_gb = host_memory_available() * 7 / 8 / GB
    procs: list[subprocess.Popen] = []
    relays: list[threading.Thread] = []
    extra_pass = False

    def start(i: int, share: int, extra: dict[str, str]) -> None:
        env = {
            **os.environ,
            **thread_env(plan.threads),
            CLAIM_ENV: folder,
            "FFS_MAX_RAM_GB": f"{ram_gb / share:.2f}",
            "FFS_DAEMON": "0",
            "TQDM_DISABLE": "1",
            "PYTHONUNBUFFERED": "1",
            **extra,
        }
        p = subprocess.Popen(
            [*base, f"cpu,{plan.threads}"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        slot = slots[i]
        if slot is not None and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(p.pid, slot)
            except OSError:
                pass
        t = threading.Thread(target=_relay, args=(p, f"[job {i + 1}] ", verb), daemon=True)
        t.start()
        procs.append(p)
        relays.append(t)

    def wait(bar) -> None:
        shown = bar.n
        while True:
            alive = [p for p in procs if p.poll() is None]
            done = sum((Path(folder) / f"{i}.done").exists() for i in range(len(jobs)))
            bar.update(done - shown)
            shown = done
            if not alive:
                break
            try:
                alive[0].wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        for t in relays:
            t.join()

    try:
        with tqdm(total=len(jobs), desc=f"{tool.removeprefix('ffs_')} batch", unit="run") as bar:
            for i in range(plan.jobs):
                start(i, plan.jobs, {})
            wait(bar)
            while any((p.returncode or 0) < 0 for p in procs):
                left = [i for i in range(len(jobs)) if claims.result(i) is None]
                if not left:
                    break
                if extra_pass:  # it takes them in order, so the first left is what killed it
                    claims.finish(left.pop(0), "fail", "its worker was killed (out of memory?)")
                    if not left:
                        break
                extra_pass = True
                tqdm.write(f"{tool}: {len(left)} run(s) left by a killed worker; again, alone")
                procs.clear()
                relays.clear()
                start(0, 1, {ALONE_ENV: "1"})
                wait(bar)
        return [claims.result(i) for i in range(len(jobs))]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        shutil.rmtree(folder, ignore_errors=True)


def _relay(p: subprocess.Popen, tag: str, verb: int) -> None:
    from tqdm import tqdm

    assert p.stdout is not None
    for line in p.stdout:
        if verb >= 1 and line.strip():
            tqdm.write(tag + line.rstrip())
