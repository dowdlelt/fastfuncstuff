"""What every check shares: dataset qualification, unit sampling, timed commands, provenance."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from ... import site_config
from .. import census


class NotApplicableError(Exception):
    """The unit cannot be judged by this check (a rest run planned for a GLM check, say).

    Only the data decides it, so planning from file names cannot rule it out; the runner
    records the unit as excluded with this reason instead of failed."""


@dataclass
class UnitResult:
    metrics: dict[str, dict[str, float | None]] = field(default_factory=dict)  # judge -> {m: v}
    timings: list[tuple[str, str, float, int | None]] = field(default_factory=list)
    # (path, retention). keep: small files a new judge would need (label maps, motion
    # parameters, aff12, ROI series); they travel with a host set's submit bundle.
    # host: big outputs worth keeping where they were made (warp fields, so -redo reuses an
    # hour-long reference fit) but not worth syncing. regenerable: pruned after scoring.
    artifacts: list[tuple[Path, str]] = field(default_factory=list)
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)  # side -> {k: v}


def _stable_rank(*parts: str) -> str:
    """Order that does not reshuffle when the dataset grows (a rank cut would)."""
    return hashlib.sha1("|".join(parts).encode()).hexdigest()


# Flags whose next argument names an output file (AFNI, ffs, FSL, ANTs).
_OUT_FLAGS = frozenset({"-prefix", "-o", "-out", "-output", "--output", "--out"})


def _fsl_tool(exe: str) -> bool:
    import shutil

    fsldir = os.environ.get("FSLDIR")
    path = shutil.which(exe)
    return bool(fsldir and path and Path(path).resolve().is_relative_to(Path(fsldir).resolve()))


def plain_outputs(
    cmd: list[str], env: dict[str, str] | None = None
) -> tuple[list[str], dict[str, str], list[str], bool]:
    """The command to time with compression taken out of it: ``(cmd, env, gz, fsl)``.

    Compression is never part of a timing, for either side: AFNI and FSL gzip on one
    thread, ffs through ISA-L on all of them, so a ``.nii.gz`` output turns a fit's speed-up
    into a compressor's. Each ``.nii.gz`` named after an output flag (or inside an ANTs
    ``[a,b]`` list there) is written as ``.nii``; ``gz`` lists those names, gzipped back
    after the clock. An FSL tool told ``FSLOUTPUTTYPE=NIFTI_GZ`` is told ``NIFTI`` and
    ``fsl`` is True: its new ``.nii`` files are gzipped after. ffs tools that name their
    own outputs from a stem still gzip inside the clock (ISA-L: ~0.3 s for 334 MB)."""
    out, gz = list(cmd), []
    for i in range(1, len(out)):
        if out[i - 1] not in _OUT_FLAGS:
            continue
        tok = out[i]
        parts = tok[1:-1].split(",") if tok.startswith("[") and tok.endswith("]") else [tok]
        new = [p[:-3] if p.endswith(".nii.gz") else p for p in parts]
        gz += [p for p in parts if p.endswith(".nii.gz")]
        out[i] = f"[{','.join(new)}]" if len(parts) > 1 or tok.startswith("[") else new[0]
    env = dict(env or {})
    fsl = (env.get("FSLOUTPUTTYPE") or os.environ.get("FSLOUTPUTTYPE") or "NIFTI_GZ") == "NIFTI_GZ"
    fsl = fsl and _fsl_tool(cmd[0])
    if fsl:
        env["FSLOUTPUTTYPE"] = "NIFTI"
    return out, env, gz, fsl


def _gzip_after(paths: list[Path]) -> None:
    from ...io.afni import _compress_gz

    for p in paths:
        _compress_gz(p, p.with_name(p.name + ".gz"), remove_original=True)


# Told each command before it runs (seconds None) and after it succeeds (its wall seconds).
# None in the bench; ffs_demo prints the commands live through it.
# What each command of the current unit used, for the runner to file (see ``timed``).
USAGE: list[dict[str, Any]] = []

COMMAND_HOOK: Callable[[list[str], float | None], None] | None = None


def timed(
    cmd: list[str],
    cwd: Path,
    log: Path,
    env: dict[str, str] | None = None,
    timeout_s: float = 3600.0,
) -> float:
    """Run ``cmd``, send output to ``log``, return wall seconds; raise with the log tail.

    The command gets its own process group and is killed as a group at ``timeout_s``:
    MATLAB (and AFNI scripts) fork helpers, and a hung child holding the parent open is
    exactly how an unattended night stalls on one unit.

    Outputs are written uncompressed and gzipped after the clock (:func:`plain_outputs`);
    the log keeps the command as given, so reference-store adoption still matches it.
    """
    run_cmd, env, gz, fsl = plain_outputs(cmd, env)
    before = _nii_mtimes(Path(cwd)) if fsl else {}
    # Tools name sidecar outputs from the prefix (optiwarp/3dQwarp nl -> nl_WARP): told
    # nl.nii, they write nl_WARP.nii where the check expects nl_WARP.nii.gz.
    stems = [Path(cwd, g[:-7]) for g in gz]
    sib_before = {q: m for s_ in stems for q, m in _stem_mtimes(s_).items()}
    if COMMAND_HOOK is not None:
        COMMAND_HOOK(cmd, None)
    t = time.monotonic()
    with open(log, "a") as f:
        f.write(f"$ {shlex.join(cmd)}\n")
        f.flush()
        proc = subprocess.Popen(
            run_cmd,
            cwd=cwd,
            stdout=f,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env={**os.environ, **env},
            start_new_session=True,
        )
        try:
            rc, used = _wait_usage(proc, timeout_s)
        except subprocess.TimeoutExpired:
            kill_group(proc)
            f.write(f"!! killed after {timeout_s:.0f} s\n")
            raise TimeoutError(
                f"{cmd[0]} exceeded {timeout_s:.0f} s (process group killed)"
            ) from None
        except BaseException:
            kill_group(proc)
            raise
    dt = time.monotonic() - t
    if rc != 0:
        tail = "".join(open(log).readlines()[-15:])
        raise RuntimeError(f"{cmd[0]} exited {rc}:\n{tail}")
    with open(log, "a") as f:
        f.write(f"# wall {dt:.3f} s\n")
        if used is not None:
            cores, gb = used.ru_utime + used.ru_stime, used.ru_maxrss * RSS_UNIT / 1e9
            cores /= max(dt, 1e-3)
            f.write(f"# used {cores:.2f} cores, {gb:.2f} GB in its largest process\n")
            USAGE.append(
                {"tool": Path(cmd[0]).name, "seconds": round(dt, 2),
                 "cores": round(cores, 2), "gb": round(gb, 2)}
            )  # fmt: skip
    if COMMAND_HOOK is not None:
        COMMAND_HOOK(cmd, dt)
    plain = [Path(cwd, g[:-3]) for g in gz]
    if fsl:
        plain += [p for p, m in _nii_mtimes(Path(cwd)).items() if before.get(p) != m]
    for s_ in stems:
        plain += [q for q, m in _stem_mtimes(s_).items() if sib_before.get(q) != m]
    plain = [p for p in dict.fromkeys(plain) if p.is_file()]
    if plain:
        t = time.monotonic()
        _gzip_after(plain)
        with open(log, "a") as f:
            f.write(
                f"# gzipped {len(plain)} outputs after the clock in {time.monotonic() - t:.1f} s\n"
            )
    return dt


RSS_UNIT = 1 if sys.platform == "darwin" else 1024  # ru_maxrss: bytes on macOS, KB on Linux


def _wait_usage(proc: subprocess.Popen, timeout_s: float):
    """``(exit code, rusage)`` of ``proc`` and every child it waited for.

    CPU seconds over wall seconds is how many cores a tool really kept busy, whatever it
    was allowed. A process already reaped elsewhere has no usage: ``None``."""
    done = threading.Event()
    late = threading.Event()

    def expire() -> None:
        if not done.wait(timeout_s):
            late.set()
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            if not done.wait(10.0):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)

    threading.Thread(target=expire, daemon=True).start()
    try:
        _, status, used = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
    except ChildProcessError:
        used = None
        proc.wait()
    finally:
        done.set()
    if late.is_set():
        raise subprocess.TimeoutExpired(proc.args, timeout_s)
    return proc.returncode, used


def _nii_mtimes(cwd: Path) -> dict[Path, int]:
    return {p: p.stat().st_mtime_ns for p in cwd.rglob("*.nii") if p.is_file()}


def _stem_mtimes(stem: Path) -> dict[Path, int]:
    """Plain .nii files beside ``stem`` whose names start with it."""
    if not stem.parent.is_dir():
        return {}
    return {p: p.stat().st_mtime_ns for p in stem.parent.glob(stem.name + "*.nii") if p.is_file()}


def compress_keep(p: Path) -> Path:
    """Gzip a kept .nii in place once it has been scored; returns the path to record.

    Keep files outlive the unit (and are synced back from hosts), so they are stored lean;
    compressing after scoring keeps gzip out of every tool's timing."""
    import gzip
    import shutil

    if p.suffix != ".nii" or not p.exists():
        return p
    gz = p.with_name(p.name + ".gz")
    with open(p, "rb") as src, gzip.open(gz, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    p.unlink()
    return gz


def timed_cached(
    cmd: list[str],
    stamp: Path,
    outputs: list[Path],
    cwd: Path,
    log: Path,
    timeout_s: float = 3600.0,
    env: dict[str, str] | None = None,
) -> float:
    """``timed``, but a rerun whose ``stamp`` records this exact command and whose
    ``outputs`` exist returns the recorded seconds instead of fitting again.

    For fits that take hours (3dQwarp at minpatch 9): a unit that fails while scoring
    should not pay for the fit twice, and the timing must be the fit's, not a cache hit.
    """
    import json

    if stamp.exists() and all(o.exists() for o in outputs):
        rec = json.loads(stamp.read_text())
        if rec.get("cmd") == cmd:
            with open(log, "a") as f:
                f.write(f"$ (reused, {rec['seconds']:.1f} s recorded) {shlex.join(cmd)}\n")
            return float(rec["seconds"])
    dt = timed(cmd, cwd, log, env=env, timeout_s=timeout_s)
    stamp.write_text(json.dumps({"cmd": cmd, "seconds": dt}))
    return dt


NOISE_FRAC = 0.25


def _means_cache(image: Path) -> Path | None:
    try:
        st = Path(image).stat()
    except OSError:
        return None
    key = f"{Path(image).resolve()}|{st.st_size}|{st.st_mtime_ns}"
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return (
        base
        / "fastfuncstuff"
        / "bench_volume_means"
        / f"{hashlib.sha1(key.encode()).hexdigest()}.json"
    )


def volume_means(image: Path) -> list[float]:
    """Whole-volume mean of every volume (3dmaskave streams it: ~4 s for 353 volumes).

    Remembered per file (path, size, mtime): a unit asked twice (noise trim, then the base
    volume) and every check of the same run asked again, ~8 s each on a 723 MB run."""

    memo = _means_cache(image)
    if memo is not None and memo.is_file():
        try:
            return [float(v) for v in json.loads(memo.read_text())]
        except (OSError, ValueError):
            pass
    out = subprocess.run(["3dmaskave", "-quiet", str(image)], capture_output=True, text=True,
                         check=True, timeout=1800).stdout  # fmt: skip
    means = [float(ln.split()[0]) for ln in out.splitlines() if ln.strip()]
    if memo is not None:
        try:
            memo.parent.mkdir(parents=True, exist_ok=True)
            tmp = memo.with_name(f"{memo.name}.{os.getpid()}")
            tmp.write_text(json.dumps(means))
            tmp.replace(memo)
        except OSError:
            pass
    return means


def trailing_noise_count(means: list[float], frac: float = NOISE_FRAC) -> int:
    if len(means) < 4:
        return 0
    med = sorted(means)[len(means) // 2]
    k = 0
    while k < len(means) - 1 and means[-1 - k] < frac * med:
        k += 1
    return k


def cpu_threads() -> int:
    """Threads a CPU tool was given: the worker's budget, else the CPUs this process may use."""
    from ..workers import allowed_cpus

    return int(os.environ.get("OMP_NUM_THREADS") or 0) or len(allowed_cpus())


def ffs_threads(device: str) -> int | None:
    """Threads behind an ffs timing: the CPU budget on -device cpu, None on a GPU."""
    if not device.startswith("cpu"):
        return None
    if "," in device:
        from ...cli_utils import parse_device_arg

        _, override, _ = parse_device_arg(device)
        if override is not None:
            return override
    return cpu_threads()


STEADY_FRAC = 0.05


def first_steady_volume(means: list[float], frac: float = STEADY_FRAC) -> int:
    """Index of the first volume whose mean is within ``frac`` of the run median.

    Runs kept without dummy scans start bright (ds004645 at 7T: vol 0 is 33-44% over steady
    state and still settling at vol 12). Registering to such a base leaves a constant offset
    that each tool resolves differently, so a check comparing tools should not use it. Capped
    at a quarter of the run, so a slowly drifting series still gets an early base."""
    if len(means) < 4:
        return 0
    med = sorted(means)[len(means) // 2]
    for i, m in enumerate(means[: max(1, len(means) // 4)]):
        if abs(m - med) <= frac * med:
            return i
    return len(means) // 4


def kill_group(proc: subprocess.Popen, grace_s: float = 10.0) -> None:
    """SIGTERM the process group, then SIGKILL whatever is left after ``grace_s``."""
    import signal

    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=grace_s)
            return
        except subprocess.TimeoutExpired:
            continue


def scorer_version(check_obj: object) -> dict[str, str]:
    """Which scoring code produced a unit's metrics: a hash of the check's module and of
    this one. Hosts score on site, so a section can mix scorers as well as ffs code."""
    import hashlib
    import inspect

    h = hashlib.sha256()
    for src in (inspect.getsourcefile(type(check_obj)), __file__):
        if src:
            h.update(Path(src).read_bytes())
    return {
        "check": type(check_obj).__module__.rsplit(".", 1)[-1],
        "check_hash": h.hexdigest()[:12],
    }


@lru_cache(maxsize=1)
def ffs_version() -> dict[str, str]:
    repo = Path(__file__).resolve().parents[3]
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError:
        sha, dirty = "", ""
    return {"ffs_sha": sha, "ffs_dirty": "yes" if dirty else "no"}


@lru_cache(maxsize=8)
def afni_version(prog: str = "3dvolreg") -> str:
    try:
        out = subprocess.run([prog, "-ver"], capture_output=True, text=True).stdout
    except OSError:
        return ""
    return out.split("version=")[-1].split()[0] if "version=" in out else out.strip()[:80]


def matlab_exe() -> str:
    """The MATLAB to run, or plain ``matlab`` when there is none, so a check can test for it
    or fail naming it."""
    return site_config.get("matlab") or "matlab"


def spm_dir() -> Path:
    return Path(site_config.get("spm") or "spm")


def spm_tpm() -> str | None:
    """SPM's tissue priors, TPM.nii."""
    return site_config.get("tpm")


class Check:
    name = ""
    description = ""
    needs: list[list[str]] = [[]]  # alternatives; tags as in census.CORE_NEEDS
    sampling = "breadth"  # breadth | depth | session
    reference = ""  # the reference tool, for reports
    timeout_s = 3600.0  # per command; a hung tool is killed and the unit marked failed
    # ffs-only runs (work -run -sides ffs): a check whose reference is slow can skip it on a
    # machine that is only there to time ffs. Such a run records its timings and the
    # judges that need no reference output; the report takes accuracy from a complete run.
    # Checks that cannot skip theirs run whole.
    ffs_only_ok = False
    with_reference = True  # set per unit by the runner
    prep_from: Path | None = None  # a thread sweep's solo run, whose prepared inputs copies reuse
    # Set by the runner per unit from the manifest's curated block (census.unit_curation):
    # {"sidecar": {BIDS key: value}, "noise_volumes": int | None, "source": str}.
    curation: dict = {}

    # -- inputs ------------------------------------------------------------

    def read_meta(self, inputs: dict[str, Path], exclude: tuple[str, ...] = ("_physio",)) -> dict:
        """The run's sidecars merged shallowest first (BIDS inheritance), then the curated
        overrides: a private tree whose sidecar is wrong (MassedEvents: RepetitionTime is
        the 3D shot TR) is corrected in the manifest, never in the data."""
        meta: dict = {}
        for rel, p in inputs.items():
            if rel.endswith(".json") and not any(x in rel for x in exclude):
                meta.update(json.loads(p.read_text()))
        meta.update(self.curation.get("sidecar") or {})
        return meta

    def file_overrides(self, rel: str) -> dict:
        """Curated ``sidecar_files`` rules matching this image's BIDS entities (``dir-AP``)
        or suffix; later rules win."""
        name = Path(rel).name.split(".")[0]
        parts = name.split("_")
        ents = dict(p.split("-", 1) for p in parts[:-1] if "-" in p)
        ents["suffix"] = parts[-1]
        out: dict = {}
        for rule in self.curation.get("sidecar_files") or []:
            if all(ents.get(k) == str(v) for k, v in (rule.get("match") or {}).items()):
                out.update(rule.get("set") or {})
        return out

    def noise_count(self, image: Path, res: UnitResult) -> tuple[int, int]:
        """``(trailing noise volumes, volumes)`` of ``image``, recorded in the provenance.

        A curated count wins; otherwise trailing volumes under NOISE_FRAC of the median
        volume mean are taken as noise. For a caller that can read a sub-brick selector
        (``image[0..n-k-1]``) instead of writing a trimmed copy with :meth:`trim_noise`.
        """
        curated = self.curation.get("noise_volumes")
        means = volume_means(image)
        detected = trailing_noise_count(means)
        k = int(curated) if curated is not None else detected
        res.provenance["noise_volumes"] = {
            "dropped": k, "detected": detected, "curated": curated, "n_volumes": len(means),
            "rule": f"trailing volume mean < {NOISE_FRAC} x median (when not curated)",
        }  # fmt: skip
        if k > 0 and k >= len(means) - 2:
            raise ValueError(f"{k} noise volumes of {len(means)}: nothing left to compare")
        return max(k, 0), len(means)

    def reuse_prepared(self, work: Path, *paths: Path) -> bool:
        """Hardlink ``paths`` (inside ``work``) from :attr:`prep_from` when it has them all.

        A thread sweep's copies get the same input, so they take the solo run's prepared
        files (trimmed run, mean, mask, scaled) instead of 32 copies rebuilding a 1769-volume
        run at every count. Only the ffs side is swept; its input stays the one scored."""
        src = self.prep_from
        if src is None:
            return False
        pairs = [(src / p.relative_to(work), p) for p in paths]
        if not all(s.is_file() for s, _ in pairs):
            return False
        for s, d in pairs:
            d.unlink(missing_ok=True)
            os.link(s, d)
        return True

    def reuse_prepared_dir(self, work: Path, rel: str) -> bool:
        """:meth:`reuse_prepared` for a whole folder of prep (a segmentation, a registration
        chain), so a sweep times and scores the swept tool alone, not prep tools re-run at
        each thread count (their own thread leaks reached the swept tool's outputs)."""
        src = self.prep_from
        if src is None or not (src / rel).is_dir():
            return False
        files = [p for p in (src / rel).rglob("*") if p.is_file()]
        if not files:
            return False
        for s in files:
            d = work / rel / s.relative_to(src / rel)
            d.parent.mkdir(parents=True, exist_ok=True)
            d.unlink(missing_ok=True)
            os.link(s, d)
        return True

    def trim_noise(
        self, image: Path, work: Path, log: Path, res: UnitResult, also: tuple[Path, ...] = ()
    ) -> tuple[Path, tuple[Path, ...]]:
        """Drop trailing noise volumes (RF-off scans some private protocols append: HiHiFaces
        3, at ~8% of the run's mean) from ``image`` and the same count from ``also`` (its
        phase). Both tools then get the trimmed copy."""
        k, n = self.noise_count(image, res)
        if k <= 0:
            return image, also
        out = []
        for i, src in enumerate((image, *also)):
            # Uncompressed: gzip was the whole cost (HiHiFaces run, 12-03: 117 s as .nii.gz,
            # 4.8 s as .nii); the copy is regenerable and pruned once scored.
            dst = work / f"input{i}_trim{k}.nii"
            if not self.reuse_prepared(work, dst):
                timed(["3dTcat", "-overwrite", "-prefix", str(dst),
                       f"{src}[0..{n - k - 1}]"], work, log)  # fmt: skip
            res.artifacts.append((dst, "regenerable"))
            out.append(dst)
        return out[0], tuple(out[1:])

    def align_runs(
        self, images: list[Path], prep: Path, work: Path, log: Path, res: UnitResult, device: str
    ) -> list[Path]:
        """Motion correct every run with ffs_moco to one steady volume of the first, so a
        session's runs line up voxel for voxel; both tools then fit the aligned copies."""
        base = prep / "base.nii"  # artifact of the caller, with its other prep files
        b0 = first_steady_volume(volume_means(images[0]))
        timed(["3dbucket", "-overwrite", "-prefix", str(base), f"{images[0]}[{b0}]"], work, log)
        runs = []
        for i, p in enumerate(images, 1):
            out = prep / f"run-{i:02d}.nii"
            timed(["ffs_moco", "-input", str(p), "-base", str(base), "-prefix", str(out),
                   "-device", device], work, log, timeout_s=self.timeout_s)  # fmt: skip
            runs.append(out)
            res.artifacts.append((out, "regenerable"))
        return runs

    # -- planning ----------------------------------------------------------

    def qualifies(self, manifest: dict, acq: dict) -> bool:
        return any(census._qualifies(acq, manifest, need) for need in self.needs)

    def unit_inputs(self, files: list[census.BidsName], index: census.Index) -> list[str]:
        """Dataset-relative inputs for one run, given every image of that run."""
        raise NotImplementedError

    def plan(self, manifest: dict, index: census.Index, n: int) -> list[tuple[dict, list[str]]]:
        """Breadth sampling: up to ``n`` runs per qualifying acquisition, distinct subjects
        first, in a hash order that is stable as the dataset grows."""
        wanted = {a["id"] for a in manifest["acquisitions"] if self.qualifies(manifest, a)}
        runs: dict[str, dict[tuple, list[census.BidsName]]] = {}
        for nm in index.names:
            if nm.ext not in census._IMAGE_EXT or nm.datatype != "func":
                continue
            aid = census.acquisition_id(nm)
            if aid not in wanted:
                continue
            rk = tuple(nm.ent.get(k) for k in ("sub", "ses", "run"))
            runs.setdefault(aid, {}).setdefault(rk, []).append(nm)
        units = []
        ds = manifest["dataset_id"]
        for aid, by_run in sorted(runs.items()):
            order = sorted(by_run, key=lambda rk: _stable_rank(ds, aid, *map(str, rk)))
            picked, seen_sub = [], set()
            for rk in order:  # first pass: one run per subject
                if len(picked) < n and rk[0] not in seen_sub:
                    picked.append(rk)
                    seen_sub.add(rk[0])
            for rk in order:  # then fill with further runs
                if len(picked) < n and rk not in picked:
                    picked.append(rk)
            for rk in picked:
                files = by_run[rk]
                rep = files[0]
                key = {
                    "acq": aid,
                    "sub": rep.ent.get("sub"),
                    "ses": rep.ent.get("ses"),
                    "run": rep.ent.get("run"),
                }
                units.append((key, self.unit_inputs(files, index)))
        return units

    # -- running -----------------------------------------------------------

    def run(self, key: dict, inputs: dict[str, Path], work: Path, device: str) -> UnitResult:
        raise NotImplementedError
