"""How long does a 4-D run take to save and load? The default route against the toolbox's.

Every timing runs in its own child process and covers only the operation: the array is
already in memory for a write, and a read ends with the voxels in a numpy array (a
nibabel image that is never read has read nothing). The files live on a RAM disk when
there is one, so this times the codec, not the drive. Separate processes matter: the
toolbox installs a multi-core gzip reader into nibabel once used, which would otherwise
speed up the plain-nibabel row too.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# (label, kind, code): code runs with `src` (plain .nii), `dst` and `n` (threads) defined
# and sets `t` to the timed seconds.
_PREP = "import time, numpy as np, nibabel as nib\n"
WRITERS = (
    ("gzip -6, 1 thread", "cli", ["gzip", "-6", "-c"]),
    ("nibabel .nii.gz (zlib, 1 thread)", "py",
     "img = nib.load(src); a = np.asarray(img.dataobj); im = nib.Nifti1Image(a, img.affine, img.header)\n"
     "t0 = time.perf_counter(); nib.save(im, dst); t = time.perf_counter() - t0"),
    ("pigz -6, all threads", "cli", ["pigz", "-6", "-p", "{n}", "-c"]),
    ("ffs .nii.gz (ISA-L, all threads)", "py",
     "from fastfuncstuff.io.afni import save_nifti\n"
     "img = nib.load(src); a = np.asarray(img.dataobj)\n"
     "t0 = time.perf_counter(); save_nifti(a, dst, affine=img.affine, header=img.header); "
     "t = time.perf_counter() - t0"),
    ("ffs .nii.zst (zstd -1, all threads)", "py",
     "from fastfuncstuff.io.afni import save_nifti\n"
     "img = nib.load(src); a = np.asarray(img.dataobj)\n"
     "t0 = time.perf_counter(); save_nifti(a, dst, affine=img.affine, header=img.header); "
     "t = time.perf_counter() - t0"),
)  # fmt: skip
EXT = {0: ".nii.gz", 1: ".nii.gz", 2: ".nii.gz", 3: ".nii.gz", 4: ".nii.zst"}

READERS = (
    ("nibabel (zlib, 1 thread)", 3,
     "t0 = time.perf_counter(); a = np.asarray(nib.load(dst).dataobj); t = time.perf_counter() - t0"),
    ("ffs load (rapidgzip, all threads)", 3,
     "from fastfuncstuff.io.afni import load_nifti\n"
     "t0 = time.perf_counter(); a = np.asarray(load_nifti(dst).dataobj); t = time.perf_counter() - t0"),
    ("ffs load .nii.zst (all threads)", 4,
     "from fastfuncstuff.io.afni import load_nifti\n"
     "t0 = time.perf_counter(); a = np.asarray(load_nifti(dst).dataobj); t = time.perf_counter() - t0"),
)  # fmt: skip


def _scratch(need_bytes: int) -> tuple[Path, bool]:
    shm = Path("/dev/shm")
    if shm.is_dir() and shutil.disk_usage(shm).free > 3 * need_bytes:
        return Path(tempfile.mkdtemp(prefix="ffs_demo_", dir=shm)), True
    return Path(tempfile.mkdtemp(prefix="ffs_demo_")), False


def _py(code: str, src: Path, dst: Path, n: int) -> float:
    prog = f"{_PREP}src, dst, n = {str(src)!r}, {str(dst)!r}, {n}\n{code}\nprint(t)"
    env = {**os.environ, "FFS_NUM_THREADS": str(n)}
    out = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, env=env)
    if out.returncode != 0:
        raise RuntimeError(out.stderr[-800:])
    return float(out.stdout.strip().splitlines()[-1])


def _cli(argv: list[str], src: Path, dst: Path, n: int) -> float:
    import time

    argv = [a.format(n=n) for a in argv]
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        t0 = time.perf_counter()
        subprocess.run(argv, stdin=fi, stdout=fo, check=True)
        return time.perf_counter() - t0


def race(series: Path, out: Path, threads: int | None = None, reps: int = 2) -> dict:
    """Write and read ``series`` every way; the best of ``reps`` per way, sizes in bytes."""
    import nibabel as nib

    from .runner import BOLD, DIM, RESET, say

    n = threads or os.cpu_count() or 1
    img = nib.Nifti1Image.from_filename(str(series))
    raw_bytes = img.get_data_dtype().itemsize * math.prod(img.shape)
    work, ram = _scratch(raw_bytes)
    say(f"    {DIM}{series.name}: {img.shape}, {raw_bytes / 1e6:.0f} MB uncompressed; "
        f"scratch on {'a RAM disk' if ram else 'disk (no RAM disk with room)'}{RESET}")  # fmt: skip
    try:
        src = work / "plain.nii"
        nib.save(nib.Nifti1Image(img.dataobj, img.affine, img.header), str(src))
        res: dict = {"file": series.name, "shape": list(img.shape), "raw_bytes": raw_bytes,
                     "threads": n, "ram_disk": ram, "write": [], "read": []}  # fmt: skip
        for i, (label, kind, spec) in enumerate(WRITERS):
            if kind == "cli" and shutil.which(spec[0]) is None:
                continue
            dst = work / f"w{i}{EXT[i]}"
            best = float("inf")
            for _ in range(reps):  # a slow way's second try adds nothing but minutes
                t = _cli(spec, src, dst, n) if kind == "cli" else _py(spec, src, dst, n)  # type: ignore[arg-type]
                best = min(best, t)
                if t > 5:
                    break
            size = dst.stat().st_size
            res["write"].append({"label": label, "seconds": best, "bytes": size, "file": dst.name})
            say(f"    write  {label:<40} {BOLD}{best:6.2f} s{RESET}  {size / 1e6:6.0f} MB "
                f"({raw_bytes / best / 1e6:5.0f} MB/s)")  # fmt: skip
        for label, wi, code in READERS:
            dst = work / f"w{wi}{EXT[wi]}"
            if not dst.exists():
                continue
            best = min(_py(code, src, dst, n) for _ in range(reps))
            res["read"].append({"label": label, "seconds": best, "file": dst.name})
            say(
                f"    read   {label:<40} {BOLD}{best:6.2f} s{RESET}  ({raw_bytes / best / 1e6:5.0f} MB/s)"
            )
        (out / "compression.json").write_text(json.dumps(res, indent=1))
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)
