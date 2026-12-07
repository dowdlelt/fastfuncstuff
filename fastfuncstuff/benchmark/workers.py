"""Run several benchmark workers side by side, each pinned to its own cores.

On a core-rich host (a 32-CPU server) one worker at a time leaves most of the machine idle,
but letting every tool see every core makes timings depend on whatever else is running.
Instead each worker gets ``threads`` physical cores of its own (with their SMT siblings, so
no other worker lands on them) and every tool it starts — AFNI, ffs, MATLAB, FSL — is told
to use exactly that many threads. All workers share the one worklist: claiming a unit is an
atomic transaction, so two workers never take the same unit.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# Every thread-count knob a reference or ffs reads. FFS_NUM_THREADS outranks OMP_NUM_THREADS
# inside ffs (utils.thread_budget), so both are set to the same value.
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "FFS_NUM_THREADS",
    "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",  # ANTs
)

# RAM per parallel worker. Reference tools (AFNI, FSL, 3dQwarp) take what they need
# regardless of any budget, so the worker count itself has to fit the machine: 14 workers
# on a 128 GB EPYC pod were OOM-killed (2026-12-01). Override with FFS_BENCH_GB_PER_WORKER.
GB_PER_WORKER = 10.0
RAM_SHARE = 7 / 8  # leave the rest for the parent, page cache and the OS


def ram_budget_gb() -> float:
    """Host RAM the whole pool may use: ``FFS_BENCH_RAM_GB`` if set (a pod whose limit
    the cgroup files do not show), else what ``utils.host_memory_available`` sees now."""
    if gb := os.environ.get("FFS_BENCH_RAM_GB"):
        return float(gb) * RAM_SHARE
    from ..utils import host_memory_available

    return host_memory_available() / 1024**3 * RAM_SHARE


def ram_workers(ram_gb: float, gb_per_worker: float | None = None) -> int:
    """How many workers ``ram_gb`` holds at ``gb_per_worker`` each (at least one)."""
    per = gb_per_worker or float(os.environ.get("FFS_BENCH_GB_PER_WORKER") or GB_PER_WORKER)
    return max(1, int(ram_gb // per))


def allowed_cpus() -> set[int]:
    """Logical CPUs this process may run on. macOS has no affinity mask (and Apple Silicon
    no SMT), so there it is every CPU."""
    if hasattr(os, "sched_getaffinity"):
        return set(os.sched_getaffinity(0))
    return set(range(os.cpu_count() or 1))


def pin_to(cpus: list[int]) -> None:
    """Pin this process to ``cpus`` where the OS allows it (not macOS: there the thread
    variables alone bound each worker)."""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)


def _partition_cpu_cores(
    cpus: set[int] | None = None, sysfs: str = "/sys/devices/system/cpu"
) -> tuple[list[list[int]], list[list[int]]]:
    """Partition allowed CPUs into ``(whole_cores, split_half_cores)`` in core order."""
    allowed = sorted(cpus if cpus is not None else allowed_cpus())
    groups: dict[int, list[int]] = {}
    full_size: dict[int, int] = {}
    for c in allowed:
        sib = [c]
        for name in ("core_cpus_list", "thread_siblings_list"):
            try:
                sib = _parse_cpu_list(Path(f"{sysfs}/cpu{c}/topology/{name}").read_text())
                break
            except OSError:
                continue
        key = min(sib)
        groups.setdefault(key, []).append(c)
        full_size[key] = max(full_size.get(key, 1), len(sib))
    whole = [groups[k] for k in sorted(groups) if len(groups[k]) >= full_size[k]]
    split = [groups[k] for k in sorted(groups) if len(groups[k]) < full_size[k]]
    return whole, split


def cpu_cores(
    cpus: set[int] | None = None, sysfs: str = "/sys/devices/system/cpu"
) -> list[list[int]]:
    """Allowed logical CPUs grouped by physical core, in core order.

    Reads each CPU's SMT siblings from sysfs; a CPU whose topology cannot be read is its
    own core. Whole cores (all hardware siblings present in ``allowed``) come before any
    split half-cores whose sibling lies outside the container's cpuset, so worker slots
    do not silently inherit a half-core shared with another workload."""
    whole, split = _partition_cpu_cores(cpus, sysfs)
    return whole + split


def full_cpu_cores(
    cpus: set[int] | None = None, sysfs: str = "/sys/devices/system/cpu"
) -> list[list[int]]:
    """Whole physical cores only (drops split SMT half-cores when whole cores exist).

    Uses each core's hardware sibling count rather than ``max(len(c))`` so 1-thread whole
    E-cores on hybrid CPUs are kept alongside 2-thread P-cores."""
    whole, split = _partition_cpu_cores(cpus, sysfs)
    return whole or split


def _parse_cpu_list(text: str) -> list[int]:
    out: list[int] = []
    for part in text.strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def l3_domains(
    cores: list[list[int]], sysfs: str = "/sys/devices/system/cpu"
) -> list[list[list[int]]]:
    """``cores`` grouped by the last-level (L3) cache they share, in core order.

    An EPYC 9555 has one 8-core L3 per CCD. A worker whose cores straddle two of them ran
    ffs 10-25x slower on blipflip and 5-8x on allineate (epyc4-6), while AFNI and FSL
    barely noticed: torch's many small parallel regions pay a cross-CCD barrier each time.
    Without readable cache topology (macOS, some containers) every core is one domain."""
    groups: dict[int, list[list[int]]] = {}
    for core in cores:
        key = -1
        for idx in Path(f"{sysfs}/cpu{core[0]}/cache").glob("index*"):
            try:
                if (idx / "level").read_text().strip() == "3":
                    key = min(_parse_cpu_list((idx / "shared_cpu_list").read_text()))
                    break
            except (OSError, ValueError):
                continue
        groups.setdefault(key, []).append(core)
    return [groups[k] for k in sorted(groups, key=lambda k: min(groups[k][0]))]


def _aligned_slots(domains: list[list[list[int]]], threads: int) -> list[list[list[int]]]:
    return [d[i * threads : (i + 1) * threads] for d in domains for i in range(len(d) // threads)]


# Share of the container's CPU quota the workers' compute threads may fill. Each worker
# also runs Python, I/O, pigz and the reference tools' extra threads; epyc7 packed
# 16 x 4 = 64 threads into a 64-CPU quota and the pod spent ~91 h throttled by 11-30.
QUOTA_SHARE = 0.875


def default_workers(
    cores: list[list[int]],
    threads: int,
    quota: float | None,
    domains: list[list[list[int]]] | None = None,
) -> int:
    """How many ``threads``-wide workers fit in the cores and the container's CPU quota,
    each inside one L3 domain when ``threads`` fits in one (otherwise by core count)."""
    fit = len(_aligned_slots(domains or [cores], threads)) or len(cores) // threads
    if quota is not None:
        fit = min(fit, math.floor(quota * QUOTA_SHARE) // threads)
    return max(1, fit)


def core_slots(
    cores: list[list[int]],
    workers: int,
    threads: int,
    domains: list[list[list[int]]] | None = None,
) -> list[list[int]]:
    """Disjoint logical-CPU sets, ``threads`` physical cores (plus siblings) per worker,
    each within one L3 domain while enough such slots exist; past that, consecutive cores
    in domain order (some slots then straddle a cache boundary, see ``straddles``)."""
    if workers * threads > len(cores):
        raise ValueError(
            f"{workers} workers x {threads} threads needs {workers * threads} physical cores; "
            f"{len(cores)} are available"
        )
    domains = domains or [cores]
    aligned = _aligned_slots(domains, threads)
    if workers > len(aligned):
        flat = [core for d in domains for core in d]
        aligned = [flat[i * threads : (i + 1) * threads] for i in range(workers)]
    return [sorted(c for core in slot for c in core) for slot in aligned[:workers]]


def straddles(slot: list[int], domains: list[list[list[int]]]) -> bool:
    """Whether a slot's CPUs come from more than one L3 domain."""
    owner = {c: i for i, d in enumerate(domains) for core in d for c in core}
    return len({owner.get(c) for c in slot}) > 1


def thread_env(threads: int) -> dict[str, str]:
    return {v: str(threads) for v in THREAD_VARS}


def launch(
    argv: list[str],
    workers: int | None,
    threads: int,
    device: str,
    max_units: int,
    worklist: Path | None = None,
) -> int:
    """Start the workers as child processes of this one and wait for them all.

    ``argv`` is the ``-run`` command line minus the pool flags; each child gets it back with
    ``-workers 1`` and its share of ``max_units``. Output lines are prefixed ``wN``.

    With ``worklist`` the pool also governs memory: when its workers together pass the RAM
    budget, the biggest one is stopped before the host's OOM killer takes the whole pod,
    its unit is set aside, and a fresh worker takes the slot. Units set aside are rerun one
    at a time once the pool is done; one that is too big even alone is left failed."""
    from ..utils import cgroup_cpu_quota

    if device.startswith(("cuda", "mps")) and (workers or 0) > 1:
        raise SystemExit(
            "-workers > 1 needs -device cpu: workers sharing one GPU would time each other"
        )
    cores = full_cpu_cores()
    quota = cgroup_cpu_quota()
    domains = l3_domains(cores)
    ram_gb = ram_budget_gb()
    n = workers or min(default_workers(cores, threads, quota, domains), ram_workers(ram_gb))
    if quota is not None and n * threads > quota:
        raise SystemExit(f"{n} x {threads} threads exceeds the CPU quota of {quota:g}")
    slots = core_slots(cores, n, threads, domains)
    if split := sum(straddles(s, domains) for s in slots):
        print(
            f"warning: {split} of {n} workers straddle an L3 cache boundary and will time ffs "
            f"slow; L3 domains here hold {sorted({len(d) for d in domains})} cores, so pick "
            "-threads dividing that, or fewer -workers",
            flush=True,
        )
    share = math.ceil(max_units / n) if max_units < 10**9 else max_units
    # The MATLAB guard and ffs's chunk sizing (FFS_MAX_RAM_GB) are per process; split the
    # pool's RAM between workers so n of them cannot together outgrow the machine.
    worker_gb = ram_gb / n
    print(
        f"{n} workers x {threads} threads, {worker_gb:.1f} GB each (quota {quota or 'none'}, "
        f"{len(cores)} cores in {len(domains)} L3 domains, {ram_gb:.0f} GB for the pool)",
        flush=True,
    )
    pool = _Pool(argv, threads, ram_gb, worklist)
    for i, cpus in enumerate(slots):
        pool.spawn(i, cpus, share, worker_gb, n)
    rc = pool.wait()
    if pool.set_aside:
        ids = sorted(pool.set_aside)
        print(f"rerunning {len(ids)} unit(s) stopped for memory, one at a time: {ids}", flush=True)
        pool.reopen(ids)
        pool.spawn(0, slots[0], len(ids), ram_gb, 1, ["-unit_ids", *map(str, ids)], alone=True)
        rc = pool.wait() or rc
    return rc


GOVERN_EVERY_S = 2.0


class _Pool:
    """The running workers and the memory governor over them."""

    def __init__(self, argv: list[str], threads: int, ram_gb: float, worklist: Path | None):
        self.argv, self.threads, self.ram_gb, self.worklist = argv, threads, ram_gb, worklist
        self.procs: dict[int, tuple[subprocess.Popen, threading.Thread, list, int, float, int]] = {}
        self.set_aside: set[int] = set()
        self.slot: dict[int, int] = {}  # worker pid -> its wN
        self.alone = False

    def spawn(self, i, cpus, share, worker_gb, n, extra=(), alone=False) -> None:
        self.alone = alone
        matlab_gb = min(float(os.environ.get("FFS_MATLAB_MAX_GB") or 160) / n, worker_gb)
        env = {
            **os.environ,
            **thread_env(self.threads),
            "FFS_MATLAB_MAX_GB": f"{matlab_gb:g}",
            "FFS_MAX_RAM_GB": f"{worker_gb:.1f}",
            "FFS_BENCH_WORKER": f"{i}/{n}",
            "FFS_BENCH_CPUS": ",".join(map(str, cpus)),
            "PYTHONUNBUFFERED": "1",
        }
        cmd = [sys.executable, "-m", "fastfuncstuff.benchmark.work", *self.argv, *extra,
               "-workers", "1", "-threads", str(self.threads), "-max_units", str(share)]  # fmt: skip
        p = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )  # the child pins itself to FFS_BENCH_CPUS (preexec_fn is unsafe beside threads)
        print(f"w{i}: pid {p.pid} cpus {env['FFS_BENCH_CPUS']}", flush=True)
        t = threading.Thread(target=_relay, args=(p, f"w{i} "), daemon=True)
        t.start()
        self.procs[p.pid] = (p, t, cpus, share, worker_gb, n)
        self.slot[p.pid] = i

    def wait(self) -> int:
        rc = 0
        while self.procs:
            for pid, (p, t, *_rest) in list(self.procs.items()):
                if p.poll() is not None:
                    t.join()
                    rc = p.returncode or rc
                    del self.procs[pid]
            if self.procs and self.worklist is not None:
                self._govern()
            time.sleep(GOVERN_EVERY_S)
        return rc

    def _govern(self) -> None:
        use = {pid: tree_rss_gb(pid) for pid in self.procs}
        total = sum(use.values())
        if total <= self.ram_gb:
            return
        pid = max(use, key=lambda k: use[k])
        p, t, cpus, share, worker_gb, n = self.procs.pop(pid)
        unit = self._running_unit(p.pid)
        stop_tree(pid)
        p.wait()
        t.join()
        i = self.slot[pid]
        others = len(self.procs)
        if unit is not None:
            if others and not self.alone:
                self.set_aside.add(unit)
                why = (f"memory: stopped by the pool at {total:.0f} GB (this unit {use[pid]:.0f} GB, "
                       f"{others} others running; budget {self.ram_gb:.0f} GB); rerun alone")  # fmt: skip
            else:
                why = (f"memory: {use[pid]:.0f} GB alone, over the pool's {self.ram_gb:.0f} GB "
                       "budget (FFS_BENCH_RAM_GB)")  # fmt: skip
            self._finish(unit, why)
            print(f"w{i} STOPPED unit {unit}: {why}", flush=True)
        if not self.alone:  # a fresh worker in the slot; a stopped unit is never re-claimed
            self.spawn(i, cpus, share, worker_gb, n)

    def _db(self):
        import sqlite3

        return sqlite3.connect(self.worklist, timeout=30, isolation_level=None)

    def _running_unit(self, pid: int) -> int | None:
        from .worklist import worker_id

        host = worker_id().split(":")[0]
        db = self._db()
        try:
            row = db.execute(
                "SELECT id FROM units WHERE status='running' AND claimed_by=?", (f"{host}:{pid}",)
            ).fetchone()
        finally:
            db.close()
        return row[0] if row else None

    def _finish(self, unit: int, why: str) -> None:
        db = self._db()
        try:
            db.execute(
                "UPDATE units SET status='failed', finished_at=?, error=? WHERE id=?",
                (time.time(), why, unit),
            )
        finally:
            db.close()

    def reopen(self, ids: list[int]) -> None:
        db = self._db()
        try:
            db.executemany(
                "UPDATE units SET status='pending', claimed_by=NULL WHERE id=? AND status='failed'",
                [(i,) for i in ids],
            )
        finally:
            db.close()


def _tree(pid: int) -> list:
    import psutil

    try:
        root = psutil.Process(pid)
        return [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def tree_rss_gb(pid: int) -> float:
    """Resident memory of a process and all its descendants (the tools a worker runs)."""
    import psutil

    total = 0
    for q in _tree(pid):
        try:
            total += q.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 1024**3


def stop_tree(pid: int) -> None:
    """SIGKILL a worker and every process under it, by PID (never a process group: the
    pool's group is the user's shell session on some hosts)."""
    import psutil

    procs = _tree(pid)
    for q in reversed(procs):  # leaves first, so nothing is re-parented and missed
        try:
            q.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=10)


def _relay(p: subprocess.Popen, prefix: str) -> None:
    assert p.stdout is not None
    for line in p.stdout:
        sys.stdout.write(prefix + line)
        sys.stdout.flush()
