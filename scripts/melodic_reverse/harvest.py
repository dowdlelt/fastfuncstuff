"""MELODIC dimensionality dumps for many bench units, fast.

    python scripts/melodic_reverse/harvest.py OUT [PER_DATASET=4] [LANES=5]

Picks up to PER_DATASET melodic units per public dataset from the bench worklist, preps
them exactly as the melodic check does (trim, steady state, 3dAutomask, 6 mm
3dBlurInMask), runs ``melodic -v --debug`` single-threaded, and kills it once tmpPPCA
(its last dimensionality dump) is stable -- minutes instead of the hours a full MELODIC
takes on long runs. Output: OUT/<dataset>/unit<id>/{pcaD,AdjEV,PercEV,tmpPPCA,log.txt,
meta.json}. Score them with score.py.
"""

import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BENCH = Path(os.environ.get("FFS_BENCH_ROOT", "/mnt/atlas01/data/.fastfuncstuff/bench"))
OUT = Path(sys.argv[1])
PER_DS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
LANES = int(sys.argv[3]) if len(sys.argv) > 3 else 5

from fastfuncstuff.benchmark.census import load_manifests  # noqa: E402
from fastfuncstuff.benchmark.checks import CHECKS  # noqa: E402
from fastfuncstuff.benchmark.checks.base import (  # noqa: E402
    UnitResult,
    first_steady_volume,  # noqa: E402
    timed,
    volume_means,
)
from fastfuncstuff.benchmark.checks.melodic import MIN_VOLUMES, SMOOTH_FWHM  # noqa: E402
from fastfuncstuff.benchmark.fetch import fetch  # noqa: E402

DUMPS = ("pcaD", "AdjEV", "PercEV", "tmpPPCA", "log.txt")
mans = {m["dataset_id"]: m for m in load_manifests(BENCH / "manifests", curated=False)}
done_study: set[int] = set()  # unit ids to skip (e.g. already dumped elsewhere)
rows = (
    sqlite3.connect(BENCH / "worklist.sqlite")
    .execute(
        "select id, dataset, inputs from units where check_name='melodic' order by dataset, id"
    )
    .fetchall()
)
pick, per = [], {}
for uid, ds, ins in rows:
    if ds not in mans or uid in done_study or mans[ds].get("source", {}).get("kind") == "local":
        continue
    if per.get(ds, 0) >= PER_DS:
        continue
    per[ds] = per.get(ds, 0) + 1
    pick.append((uid, ds, json.loads(ins)))
print(f"{len(pick)} units from {len(per)} datasets", flush=True)
chk = CHECKS["melodic"]()


def one(item):
    uid, ds, rels = item
    out = OUT / ds / f"unit{uid:06d}"
    if (out / "tmpPPCA").exists():
        return uid, ds, "cached"
    work = OUT / "_work" / f"unit{uid:06d}"
    work.mkdir(parents=True, exist_ok=True)
    log = work / "commands.log"
    try:
        paths, _ = fetch(mans[ds], rels, BENCH / "cache")
        inputs = {r: paths[r] for r in rels}
        src = next(p for r, p in inputs.items() if r.endswith((".nii", ".nii.gz")))
        tr = float(chk.read_meta(inputs).get("RepetitionTime") or 0) or 0.0
        if tr <= 0:
            import nibabel as nib

            tr = float(nib.load(str(src)).header.get_zooms()[3])
        src, _ = chk.trim_noise(src, work, log, UnitResult())
        means = volume_means(src)
        start = first_steady_volume(means)
        if len(means) - start < MIN_VOLUMES:
            return uid, ds, "too short"
        block, mean, mask, smooth = (
            work / f for f in ("block.nii.gz", "mean.nii.gz", "mask.nii.gz", "smooth.nii.gz")
        )
        timed(["3dTcat", "-overwrite", "-prefix", str(block), f"{src}[{start}..$]"], work, log)
        timed(["3dTstat", "-overwrite", "-mean", "-prefix", str(mean), str(block)], work, log)
        timed(["3dAutomask", "-overwrite", "-prefix", str(mask), str(mean)], work, log)
        timed(
            [
                "3dBlurInMask",
                "-overwrite",
                "-input",
                str(block),
                "-mask",
                str(mask),
                "-FWHM",
                f"{SMOOTH_FWHM:g}",
                "-prefix",
                str(smooth),
            ],
            work,
            log,
        )
        ica = work / "ref.ica"
        env = {**os.environ, "FSLOUTPUTTYPE": "NIFTI_GZ", "OMP_NUM_THREADS": "1"}
        p = subprocess.Popen(
            [
                "melodic",
                "-i",
                str(smooth),
                "-o",
                str(ica),
                "-m",
                str(mask),
                "--nobet",
                f"--tr={tr:g}",
                "-v",
                "--debug",
            ],
            stdout=open(work / "melodic.out", "w"),
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        t0, last = time.time(), None
        while p.poll() is None and time.time() - t0 < 4 * 3600:
            f = ica / "tmpPPCA"
            if f.exists():
                sz = f.stat().st_size
                if sz and sz == last:
                    break
                last = sz
            time.sleep(5)
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
        out.mkdir(parents=True, exist_ok=True)
        for name in DUMPS:
            if (ica / name).exists():
                shutil.copy(ica / name, out / name)
        (out / "meta.json").write_text(
            json.dumps(
                {
                    "tr": tr,
                    "start": int(start),
                    "n_volumes": len(means) - start,
                    "mask_voxels": int(
                        (np.asarray(__import__("nibabel").load(str(mask)).dataobj) > 0).sum()
                    ),
                    "seconds": time.time() - t0,
                }
            )
        )
        shutil.rmtree(work, ignore_errors=True)
        return (
            uid,
            ds,
            f"ok {time.time() - t0:.0f} s" if (out / "tmpPPCA").exists() else "no tmpPPCA",
        )
    except Exception as e:  # keep going
        return uid, ds, f"ERR {e!r}"[:160]


with ThreadPoolExecutor(LANES) as ex:
    for uid, ds, status in ex.map(one, pick):
        print(f"{uid} {ds} {status}", flush=True)
print("done", flush=True)
