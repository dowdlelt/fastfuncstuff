"""TASKFORCE's reviewed CMRR physio logs as BIDS ``*_physio.tsv.gz`` beside each BOLD run.

The bench reads recordings only in BIDS form. TASKFORCE keeps them as ``clean_PULS.log`` /
``clean_RESP.log`` (200 Hz, the series the reviewed peaks index) under derivatives, with
each run's start in ``all_physio/<task>_run<NN>_info.json``. This writes one recording per
run and never overwrites a file it did not write. ``-remove`` deletes exactly what it would
write, and only files whose sidecar carries this script's GeneratedBy name.
"""

import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np

DERIV = Path("/mnt/belegost/Projects/TASKFORCE/derivatives/sub-pilot01")
BIDS = Path("/mnt/belegost/Data/nii_data/PROJECT_TASKFORCE/subjects/sub-pilot01")
TAG = "fastfuncstuff scripts/physio_phase_review/taskforce_bids_physio.py"


def runs():
    for d in sorted(DERIV.glob("ses-*/physio_task-*_run*")):
        m = re.fullmatch(r"physio_task-(.+)_run(\d+)", d.name)
        ses = d.parent.name
        task, run = m.group(1), m.group(2)
        info = d.parent / "all_physio" / f"task-{task}_run{run}_info.json"
        stem = f"sub-pilot01_{ses}_task-{task}_run-{run}"
        yield d, info, BIDS / ses / "func" / stem


def ours(json_path: Path) -> bool:
    try:
        meta = json.loads(json_path.read_text())
    except (OSError, ValueError):
        return False
    return any(g.get("Name") == TAG for g in meta.get("GeneratedBy", []))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-remove", action="store_true", help="Delete the files this script wrote.")
    p.add_argument("-dry", action="store_true", help="Print what would happen.")
    args = p.parse_args()
    written = skipped = 0
    for d, info, stem in runs():
        tsv, side = Path(f"{stem}_physio.tsv.gz"), Path(f"{stem}_physio.json")
        if args.remove:
            if ours(side):
                print(f"remove {tsv.name}")
                if not args.dry:
                    tsv.unlink(missing_ok=True)
                    side.unlink()
            continue
        bold = Path(f"{stem}_part-mag_bold.nii.gz")
        if not bold.exists() or not info.exists():
            print(f"skip {d.relative_to(DERIV)}: no {'BOLD' if not bold.exists() else 'info.json'}")
            skipped += 1
            continue
        if (tsv.exists() or side.exists()) and not ours(side):
            print(f"skip {tsv.name}: exists and is not ours")
            skipped += 1
            continue
        meta = json.loads(info.read_text())
        puls = np.loadtxt(d / "clean_PULS.log")
        resp = np.loadtxt(d / "clean_RESP.log")
        n = min(puls.size, resp.size)
        sidecar = {
            "SamplingFrequency": float(meta["freq"]),
            "StartTime": float(meta["start_time"]),
            "Columns": ["pulse", "respiratory"],
            "pulse": {"Description": "Finger pulse oximeter (CMRR PULS), cleaned and reviewed"},
            "respiratory": {"Description": "Respiratory belt (CMRR RESP), cleaned and reviewed"},
            "GeneratedBy": [{"Name": TAG, "Description": f"from {d}/clean_{{PULS,RESP}}.log; "
                             f"StartTime from {info.name}"}],
        }  # fmt: skip
        print(f"write {tsv.name}: {n} samples at {meta['freq']} Hz, start {meta['start_time']} s"
              + (f" (PULS {puls.size} vs RESP {resp.size}, trimmed)" if puls.size != resp.size else ""))  # fmt: skip
        if not args.dry:
            with gzip.open(tsv, "wt") as f:
                np.savetxt(f, np.column_stack([puls[:n], resp[:n]]), delimiter="\t", fmt="%.6g")
            side.write_text(json.dumps(sidecar, indent=2) + "\n")
        written += 1
    if not args.remove:
        print(f"{written} written, {skipped} skipped")


if __name__ == "__main__":
    main()
