"""Reference store: a reference fit runs once per (tool version, command, input bytes), ever.

References (AFNI, FSL, ANTs, niimath, MATLAB) do not change between ffs commits, so a
unit rerun for an ffs change should not pay for them again, and neither should another
host given the same unit. ``timed_ref`` looks the fit up by a key made of

- the tool's version string,
- the command with every path normalised: a listed output becomes ``<outN>``, an existing
  file becomes ``<in:sha256>`` (so a changed input, an upstream ffs step included, misses),
  a path inside the unit's work dir becomes ``<work>/rel``,
- the extra environment the command is given;

and on a hit hard-links (or copies) the stored outputs into place. Stored files are
read-only, and outputs are unlinked before a fresh fit, so a tool rewriting a path in
place can never reach into the store.

Timing: a stored wall time is reused only on the machine class that measured it (CPU
model and thread count), since a speed-up computed against another machine's reference
time is not a speed-up. On any other class the hit returns ``None`` for the time and the
unit records accuracy without a reference timing.

Disk space: a stored ``.nii`` may be gzipped in place and a hit unpacks it. ffs_bigbench
does so between checks (:func:`compact`); ``pigz`` by hand works too.

Adopting old runs: on a miss whose outputs already exist, the unit's own commands.log
is read. When the same command (after normalisation) finished there, newer than every
input, those outputs are taken into the store with the logged time instead of fitting
again, so switching to the store costs no refits.

Location: ``FFS_BENCH_REFSTORE`` (a path, or ``off``), else ``<bench root>/refstore`` for
work dirs under ``<bench root>/units``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import time
from collections.abc import Callable
from pathlib import Path

ENV = "FFS_BENCH_REFSTORE"
_SELECTOR = re.compile(r"(\[[^\]]*\]|\{[^}]*\}|<[^>]*>)+$")  # AFNI sub-brick/row selectors


def machine_root(root: Path) -> Path:
    """Where a bench root's per-machine stores live: a host set at BASE/hostsets/NAME shares
    BASE's refstore and input cache with the machine's other sets and its central runs,
    since neither ever moves between machines."""
    root = Path(root)
    return root.parent.parent if root.parent.name == "hostsets" else root


def cache_dir(root: Path) -> Path:
    """Input downloads for ``root``: its own ``cache`` when it has one (a set that already
    downloaded there), else the machine's (:func:`machine_root`)."""
    own = Path(root) / "cache"
    return own if own.exists() else machine_root(root) / "cache"


def store_root(work: Path) -> Path | None:
    env = os.environ.get(ENV, "").strip()
    if env:
        return None if env.lower() == "off" else Path(env)
    w = Path(work).resolve()
    for p in (w, *w.parents):
        if p.name == "units":
            return machine_root(p.parent) / "refstore"
    return None


# Timing-protocol mark on the machine class of a reference whose outputs are now written
# uncompressed and gzipped after the clock (checks/base.py:plain_outputs).
UNZIPPED = "gz-after-clock"


def machine_class(threads: int | None) -> str:
    from .arch import _get_cpu_model

    return f"{_get_cpu_model()} x{threads or 0}"


def _hash_memo_path(p: Path) -> Path:
    st = p.stat()
    k = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "fastfuncstuff" / "bench_content_sha256" / hashlib.sha1(k.encode()).hexdigest()


def _nifti_digest(p: Path) -> str | None:
    """sha256 of what a NIfTI image is: shape, dtype, affine, scaling and the voxel bytes.

    Not the file's bytes: an image regenerated identically (3dTstat's mean, ffs_segment's
    stripped T1) differs there by the gzip header's timestamp and AFNI's history extension,
    and every reference fed from such an input would miss the store."""
    import gzip

    import nibabel as nib
    import numpy as np

    try:
        img = nib.load(str(p))
        hdr = img.header
        shape = tuple(int(n) for n in img.shape)
        dtype = np.dtype(hdr.get_data_dtype())
        slope, inter = hdr.get_slope_inter()
        h = hashlib.sha256()
        h.update(repr((shape, dtype.str, slope, inter)).encode())
        h.update(np.round(np.asarray(img.affine, dtype=np.float64), 6).tobytes())
        left = int(np.prod(shape)) * dtype.itemsize
        opener = gzip.open if p.name.endswith(".gz") else open
        with opener(p, "rb") as f:
            f.read(int(getattr(img.dataobj, "offset", hdr.get_data_offset())))
            while left > 0 and (b := f.read(min(1 << 22, left))):
                h.update(b)
                left -= len(b)
        return None if left else h.hexdigest()
    except Exception:  # not readable as NIfTI: fall back to the file's bytes
        return None


def file_sha256(p: Path) -> str:
    """Content hash of a file, remembered per (path, size, mtime): bench inputs are
    re-hashed often. NIfTI images are hashed by content (see _nifti_digest)."""
    p = Path(p).resolve()
    memo = _hash_memo_path(p)
    try:
        return memo.read_text().strip()
    except OSError:
        pass
    digest = _nifti_digest(p) if p.name.endswith((".nii", ".nii.gz")) else None
    if digest is None:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while b := f.read(1 << 22):
                h.update(b)
        digest = h.hexdigest()
    try:
        memo.parent.mkdir(parents=True, exist_ok=True)
        tmp = memo.with_name(f"{memo.name}.{os.getpid()}")
        tmp.write_text(digest)
        tmp.replace(memo)
    except OSError:
        pass
    return digest


def _norm_token(tok: str, outs: dict[Path, int], work: Path, cwd: Path) -> str:
    lead = ""
    body = tok
    if body.startswith("@"):  # 3dTshift -tpattern @file
        lead, body = "@", body[1:]
    sel = ""
    m = _SELECTOR.search(body)
    if m and m.start() > 0:
        body, sel = body[: m.start()], body[m.start() :]
    if not body or body.startswith("-") or ("/" not in body and "." not in body):
        return tok
    p = Path(body)
    rp = (p if p.is_absolute() else cwd / p).resolve()
    if rp in outs:
        return f"{lead}<out{outs[rp]}>{sel}"
    if rp.is_file():
        return f"{lead}<in:{file_sha256(rp)}>{sel}"
    if rp == work or work in rp.parents:
        return f"{lead}<work>/{rp.relative_to(work)}{sel}"
    return tok


def ref_key(
    cmd: list[str],
    outputs: list[Path],
    work: Path,
    version: str,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """(key, normalised command). Every output the command writes must be listed: an
    unlisted one that exists from an earlier run would be hashed as an input."""
    work = Path(work).resolve()
    outs = {Path(o).resolve(): i for i, o in enumerate(outputs)}
    norm = [_norm_token(t, outs, work, Path(cwd or work).resolve()) for t in cmd]
    payload = json.dumps({"version": version, "cmd": norm, "env": sorted((env or {}).items())})
    return hashlib.sha256(payload.encode()).hexdigest(), norm


def _place(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _stored(f: Path) -> Path | None:
    """The file an entry holds as ``f``: itself, or ``f.gz`` for a ``.nii`` gzipped since
    (:func:`compact`, or ``pigz`` by hand). The plain file wins: beside it, a ``.gz`` may
    still be being written."""
    if f.is_file():
        return f
    gz = f.with_name(f.name + ".gz")
    return gz if f.name.endswith(".nii") and gz.is_file() else None


def _unpack(src: Path, dst: Path) -> None:
    """``src`` (.nii.gz) decompressed to ``dst``, whole or not at all."""
    import gzip

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp{os.getpid()}")
    try:
        with gzip.open(src, "rb") as fi, open(tmp, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 22)
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def compact(root: Path) -> int:
    """Gzip the plain ``.nii`` files in a store; returns the bytes freed. It takes every
    thread, so call it only while nothing is being timed. A file a unit still hard-links is
    left alone: its bytes would stay, and the ``.gz`` would come on top."""
    from ..io.afni import _compress_gz

    freed = 0
    for f in sorted(Path(root).glob("??/*/*.nii")):
        st = f.stat()
        if st.st_nlink > 1:
            continue
        gz = f.with_name(f.name + ".gz")
        gz.unlink(missing_ok=True)  # left by an interrupted pass, perhaps partial
        _compress_gz(f, gz, remove_original=False)
        os.chmod(gz, 0o444)
        f.unlink()
        freed += st.st_size - gz.stat().st_size
    return freed


def _entry(root: Path, key: str) -> Path:
    return root / key[:2] / key


def lookup(root: Path, key: str) -> dict | None:
    d = _entry(root, key)
    try:
        meta = json.loads((d / "meta.json").read_text())
    except (OSError, ValueError):
        return None
    if not all(_stored(d / f) for f in meta["files"]):
        return None
    return meta


def _slots(meta: dict) -> list[str]:
    """Where each stored file goes: ``o<i>`` (the command's output i) or ``d<j>`` (derived
    file j). Entries from before by-value storage hold every output, in order."""
    return meta.get("slots") or [f"o{i}" for i in range(len(meta["files"]))]


def restore(
    root: Path,
    key: str,
    meta: dict,
    outputs: list[Path],
    derived: list[Path] = (),  # type: ignore[assignment]
) -> None:
    d = _entry(root, key)
    dest = {f"o{i}": o for i, o in enumerate(outputs)} | {f"d{j}": p for j, p in enumerate(derived)}
    for f, slot in zip(meta["files"], _slots(meta), strict=True):
        if slot not in dest:
            continue
        src = _stored(d / f) or d / f
        if src.name == f:
            _place(src, Path(dest[slot]))
        else:
            _unpack(src, Path(dest[slot]))


def _write_entry(root: Path, key: str, meta: dict, files: dict[str, Path], replace: bool) -> None:
    """Write an entry from ``files`` ({slot: path}) atomically; ``replace`` swaps out an
    existing one (slimming an entry that still holds a big output)."""
    d = _entry(root, key)
    tmp = d.with_name(f"{key}.tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    names = []
    for slot, src in files.items():
        name = f"{'out' if slot[0] == 'o' else 'derived'}{slot[1:]}_{Path(src).name}"
        _place(Path(src), tmp / name)
        os.chmod(tmp / name, 0o444)
        names.append(name)
    (tmp / "meta.json").write_text(
        json.dumps({**meta, "files": names, "slots": list(files)}, indent=1)
    )
    if replace and d.exists():
        old = d.with_name(f"{key}.old{os.getpid()}")
        d.rename(old)
        tmp.rename(d)
        shutil.rmtree(old, ignore_errors=True)
        return
    try:
        tmp.rename(d)
    except OSError:  # another worker stored it first
        shutil.rmtree(tmp, ignore_errors=True)


def get_values(root: Path | None, key: str | None, name: str) -> dict | None:
    """Scores stored on an entry by :func:`put_values`, or None."""
    if root is None or key is None:
        return None
    try:
        meta = json.loads((_entry(root, key) / "meta.json").read_text())
    except (OSError, ValueError):
        return None
    return meta.get("values", {}).get(name)


def put_values(root: Path | None, key: str | None, name: str, values: dict) -> None:
    """Keep scores of a big output that the entry does not hold (a by-value reference: the
    motion-corrected series' own scores), so a hit can score without the series. ``name``
    should carry what the scores depend on beyond the entry's key (scorer version,
    regressors)."""
    if root is None or key is None:
        return
    f = _entry(root, key) / "meta.json"
    try:
        meta = json.loads(f.read_text())
    except (OSError, ValueError):
        return
    meta.setdefault("values", {})[name] = values
    tmp = f.with_name(f"meta.json.{os.getpid()}")
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(f)


SMALL_BYTES = 64 * 1024**2
"""Outputs up to this size are always stored: a matrix or a mean volume costs nothing."""
SECONDS_PER_GB = 120.0
"""Above SMALL_BYTES an entry is kept only when its fit took this long per GB stored.

The store had no eviction and filled the 1.5 TB EPYC volume (2026-12-05): ~95% of it was
uncompressed motion-corrected series (3dvolreg / mcflirt / niimath ``moco.nii``, ~0.7 GB
each) that refit in seconds. A reference that cheap is refit on a rerun instead."""


def worth_storing(outputs: list[Path], seconds: float | None) -> bool:
    size = sum(Path(o).stat().st_size for o in outputs)
    if size <= SMALL_BYTES:
        return True
    return seconds is not None and seconds >= SECONDS_PER_GB * size / 1024**3


def put(
    root: Path,
    key: str,
    outputs: list[Path],
    meta: dict,
) -> bool:
    """Store ``outputs`` under ``key`` (atomic; a concurrent writer that wins is kept).
    Returns False when the fit was too cheap for its size to keep (:func:`worth_storing`)."""
    d = _entry(root, key)
    if (d / "meta.json").exists() and lookup(root, key) is None:
        # files deleted by hand (a disk cleanup): replace the entry, or it is never refilled
        shutil.rmtree(d, ignore_errors=True)
    if (d / "meta.json").exists():
        old = json.loads((d / "meta.json").read_text())
        old["timings"] = {**meta.get("timings", {}), **old.get("timings", {})}
        tmp = d / f"meta.json.{os.getpid()}"
        tmp.write_text(json.dumps(old, indent=1))
        tmp.replace(d / "meta.json")
        return True
    if not worth_storing(outputs, max(meta.get("timings", {}).values(), default=None)):
        return False
    tmp = d.with_name(f"{key}.tmp{os.getpid()}")
    tmp.mkdir(parents=True, exist_ok=True)
    files = []
    for i, o in enumerate(outputs):
        name = f"out{i}_{Path(o).name}"
        _place(Path(o), tmp / name)
        os.chmod(tmp / name, 0o444)
        files.append(name)
    (tmp / "meta.json").write_text(json.dumps({**meta, "files": files}, indent=1))
    try:
        tmp.rename(d)
    except OSError:  # another worker stored it first
        shutil.rmtree(tmp, ignore_errors=True)
    return True


def _by_value(outputs, keep, derived) -> dict[str, Path]:
    keep_set = {Path(k) for k in keep}
    files = {f"o{i}": Path(o) for i, o in enumerate(outputs) if Path(o) in keep_set}
    return files | {f"d{j}": Path(p) for j, p in enumerate(derived)}


def _input_files(cmd: list[str], outputs, cwd: Path) -> list[Path]:
    outs = {Path(o).resolve() for o in outputs}
    found = []
    for tok in cmd:
        body = tok[1:] if tok.startswith("@") else tok
        m = _SELECTOR.search(body)
        if m and m.start() > 0:
            body = body[: m.start()]
        if not body or body.startswith("-"):
            continue
        rp = (Path(body) if Path(body).is_absolute() else cwd / body).resolve()
        if rp not in outs and rp.is_file():
            found.append(rp)
    return found


def _adoptable_seconds(log: Path, cmd, norm, outputs, work, version, cwd, env) -> float | None:
    """Wall time of an earlier identical run in this unit's log whose outputs still stand:
    the same normalised command finished there, and every output is newer than every input."""
    if not log.is_file() or not all(Path(o).is_file() for o in outputs):
        return None
    oldest_out = min(Path(o).stat().st_mtime for o in outputs)
    if any(p.stat().st_mtime > oldest_out for p in _input_files(cmd, outputs, Path(cwd))):
        return None
    last, found = None, None
    for line in open(log, errors="replace"):
        if line.startswith("$ "):
            last = line[2:].strip()
        elif line.startswith("# wall") and last is not None:
            try:
                past = shlex.split(last)
            except ValueError:
                past = []
            if (
                len(past) == len(norm)
                and ref_key(past, outputs, work, version, cwd, env)[1] == norm
            ):
                found = float(line.split()[2])
            last = None
    return found


def timed_ref(
    cmd: list[str],
    outputs: list[Path],
    cwd: Path,
    log: Path,
    *,
    version: str,
    threads: int | None,
    provenance: dict | None = None,
    timeout_s: float = 3600.0,
    env: dict[str, str] | None = None,
    keep: list[Path] | None = None,
    derive: tuple[list[Path], Callable[[], None]] | None = None,
    refit: bool = False,
) -> float | None:
    """Run a reference command through the store; returns wall seconds, or ``None`` when
    the fit came from the store but was timed on another machine class.

    By value: with ``keep``, only those outputs enter the store (motion parameters, not
    the ~1 GB corrected series a reference refits in seconds), plus the ``derive`` files
    (paths, and a maker run untimed once the full outputs exist: the series mean). A hit
    then restores just those; the rest is absent and the caller scores from values it kept
    with :func:`put_values`. An entry from before that still holds everything is slimmed
    on its first hit. ``refit`` fits again even when stored (scores missing for a series
    the store no longer has)."""
    from .checks.base import plain_outputs, timed

    work = Path(cwd)
    root = store_root(work)
    cls = machine_class(threads)
    _, _, gz, fsl = plain_outputs(cmd, env)
    if gz or fsl:
        # times stored before compression left the clock include it: never reuse them
        cls += f" {UNZIPPED}"
    derived, maker = derive if derive is not None else ([], None)
    refit = refit or os.environ.get("FFS_BENCH_REFIT") == "1"

    def make() -> None:
        # a restored file is a hard link into the read-only store: never write through it
        for p in map(Path, derived):
            if p.exists() or p.is_symlink():
                p.unlink()
        if maker is not None:
            maker()

    if root is None:
        sec = timed(cmd, cwd, log, env=env, timeout_s=timeout_s)
        if all(Path(o).is_file() for o in outputs):
            make()  # the caller scores from the derived files, store or not
        return sec
    key, norm = ref_key(cmd, outputs, work, version, cwd, env)
    meta = None if refit else lookup(root, key)
    if meta is not None:
        restore(root, key, meta, outputs, derived)
        if keep is not None and "slots" not in meta and all(Path(o).is_file() for o in outputs):
            make()
            _write_entry(root, key, meta, _by_value(outputs, keep, derived), replace=True)
        sec = meta.get("timings", {}).get(cls)
        with open(log, "a") as f:
            when = f"{sec:.1f} s here" if sec is not None else "timed on another machine"
            f.write(f"$ (reference store {key[:12]}, {when}) {shlex.join(cmd)}\n")
        if provenance is not None:
            provenance.update(store="hit", store_key=key, store_host=meta.get("host"))
        return sec
    adopted = (
        None
        if refit
        else _adoptable_seconds(Path(log), cmd, norm, outputs, work, version, cwd, env)
    )
    if adopted is not None:
        sec = adopted
        with open(log, "a") as f:
            f.write(f"$ (adopted earlier run into reference store {key[:12]}) {shlex.join(cmd)}\n")
        how = "adopted"
    else:
        for o in outputs:
            p = Path(o)
            if p.exists() or p.is_symlink():
                p.unlink()
        sec = timed(cmd, cwd, log, env=env, timeout_s=timeout_s)
        how = "miss"
        if not all(Path(o).is_file() for o in outputs):
            # exited 0 without its outputs (MELODIC's singular-matrix failure): the caller
            # reports it; nothing is stored, so the next run tries again
            return sec
    meta = {
        "cmd": norm, "version": version, "host": socket.gethostname(),
        "created": time.time(), "timings": {cls: sec},
    }  # fmt: skip
    if keep is None:
        kept = put(root, key, outputs, meta)
    else:
        make()
        old = lookup(root, key)
        if old is not None:  # a refit: keep its values and other machines' times
            meta = {**old, "timings": {**old.get("timings", {}), cls: sec}}
        _write_entry(root, key, meta, _by_value(outputs, keep, derived), replace=old is not None)
        kept = True
    if provenance is not None:
        provenance.update(store=how if kept else f"{how}, not kept (cheap for its size)",
                          store_key=key)  # fmt: skip
    return sec


# -- what each reference writes, and harvesting old runs ----------------------------------


def _arg(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def outputs_of(cmd: list[str]) -> list[Path] | None:
    """The outputs a reference command writes that its check reads back, in the order its
    check passes them to timed_ref. One definition for the checks and for ``harvest``, so a
    harvested key is the key a live run computes. ``None``: not a stored reference."""
    tool = Path(cmd[0]).name
    try:
        if tool == "3dvolreg":
            return [Path(_arg(cmd, f)) for f in ("-prefix", "-1Dfile", "-1Dmatrix_save")]
        if tool == "3dTshift":
            return [Path(_arg(cmd, "-prefix"))]
        if tool == "melodic":
            out = Path(_arg(cmd, "-o"))
            return [out / "melodic_IC.nii.gz", out / "melodic_mix"]
        if tool == "align_epi_anat.py":
            return [Path(_arg(cmd, "-output_dir")) / "epi_mean_al_mat.aff12.1D"]
        if tool == "3dAllineate" and "-1Dmatrix_apply" in cmd:
            return [Path(_arg(cmd, "-prefix"))]
    except (ValueError, IndexError):
        return None
    return None


def env_of(cmd: list[str]) -> dict[str, str] | None:
    """The extra environment its check gives a reference command (part of the key)."""
    return {"FSLOUTPUTTYPE": "NIFTI_GZ"} if Path(cmd[0]).name == "melodic" else None


def version_of(cmd: list[str]) -> str:
    """The version string its check passes for a reference command."""
    from .checks.base import afni_version

    tool = Path(cmd[0]).name
    if tool == "melodic":
        from .checks.melodic import _melodic_version

        return _melodic_version()
    if tool == "3dTshift":
        return afni_version("3dTshift")
    if tool in ("align_epi_anat.py", "3dAllineate"):
        return afni_version("3dAllineate")
    return afni_version()


def _logged_runs(log: Path) -> list[tuple[list[str], float]]:
    runs, last = [], None
    for line in open(log, errors="replace"):
        if line.startswith("$ ") and not line.startswith("$ ("):
            last = line[2:].strip()
        elif line.startswith("# wall") and last is not None:
            try:
                runs.append((shlex.split(last), float(line.split()[2])))
            except ValueError:
                pass
            last = None
    return runs


def harvest(roots: list[Path], store: Path, threads: int | None = None) -> dict[str, int]:
    """File every finished reference fit found under ``roots`` (bench roots or host-set
    dirs: any tree of unit dirs with a commands.log) into ``store``.

    For each unit, the latest logged run of each output set is taken when its outputs still
    exist and are newer than its inputs; the key is computed from the files as they are now,
    exactly as a live run would. Run it where the fits were made (the same installed tool
    versions, the same paths). The logged time is stored for this machine's class at
    ``threads``, the bench's per-unit thread count there."""
    counts = {"stored": 0, "present": 0, "skipped": 0}
    cls = machine_class(threads)
    for root in roots:
        for log in sorted(Path(root).rglob("commands.log")):
            work = log.parent
            latest: dict[tuple, tuple[list[str], float]] = {}
            for cmd, wall in _logged_runs(log):
                outs = outputs_of(cmd)
                if outs:
                    latest[tuple(str(o) for o in outs)] = (cmd, wall)
            for cmd, wall in latest.values():
                outs = outputs_of(cmd) or []
                if not all(o.is_file() for o in outs):
                    counts["skipped"] += 1
                    continue
                oldest = min(o.stat().st_mtime for o in outs)
                if any(i.stat().st_mtime > oldest for i in _input_files(cmd, outs, work)):
                    counts["skipped"] += 1
                    continue
                key, norm = ref_key(cmd, outs, work, version_of(cmd), work, env_of(cmd))
                if any(t.startswith("/") for t in norm[1:]):
                    # an input that is gone (a pruned download) would key on its bare path,
                    # which no live run produces
                    counts["skipped"] += 1
                    continue
                if lookup(store, key) is not None:
                    counts["present"] += 1
                    continue
                kept = put(store, key, outs, {
                    "cmd": norm, "version": version_of(cmd), "host": socket.gethostname(),
                    "created": time.time(), "timings": {cls: wall}, "harvested_from": str(work),
                })  # fmt: skip
                counts["stored" if kept else "skipped"] += 1
    return counts
