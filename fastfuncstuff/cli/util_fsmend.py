"""CLI: find faults in a finished FreeSurfer subject and mend them in a copy.

Command: ffs_util_fsmend

Usage:
    ffs_util_fsmend -subject $SUBJECTS_DIR/sub-01 -out $SUBJECTS_DIR/sub-01_mended
    ffs_util_fsmend -subject $SUBJECTS_DIR/sub-01 -out checks/sub-01 -find_only
    ffs_util_fsmend -subject $SUBJECTS_DIR/sub-01 -out $SUBJECTS_DIR/sub-01_mended \\
        -inv2 sub-01_acq-inv2_T1w.nii.gz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from fastfuncstuff.cli_help import FfsArgumentParser

_DESCRIPTION = """\
EXPERIMENTAL: built on T1-weighted scans of a few people; look at the pictures.

Find where the surfaces of a finished FreeSurfer subject miss the scan, and mend a copy.

What it mends: pial surface that runs out into dura or a sinus. Those patches move back in,
as far as the scan shows plainly; all other vertices, and all vertex numbers, stay. What it
only lists: such places where the scan leaves doubt (-doubtful moves them too), a pial surface
that stops short, and a white surface too far in or out. The last 3 mm before cortex ends are
left alone.

Give -inv2 whenever the subject was made from an MP2RAGE: a T1 alone cannot always tell dura
from cortex, and at 7T noise in the temporal lobe can look like it.

The subject itself is only read. OUT is a complete FreeSurfer subject:
  surf/?h.pial, thickness, area.pial, area.mid, volume, curv.pial    mended
  mri/ribbon, aseg, aparc*+aseg, wmparc                              follow the mended surface
  stats/                                                             counted again by FreeSurfer
  surf/?h.pial.unmended, ?h.thickness.unmended                       as they were
  surf/?h.pial.moved                                                 mm moved, per vertex
  faults.tsv       every place, those with the most tissue wrong first (x y z: scanner mm)
  faults.png       the largest places, each slice clean and with its surfaces
  MENDED.txt       which files follow the mend and which are still the old ones
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_util_fsmend", description=_DESCRIPTION)
    req = p.add_argument_group("required")
    req.add_argument("-subject", required=True, help="Folder of the finished FreeSurfer subject")
    req.add_argument(
        "-out", required=True, help="Folder for the mended copy; it must not exist yet"
    )
    o = p.add_argument_group("options")
    o.add_argument(
        "-find_only",
        action="store_true",
        help="Write only faults.tsv and faults.png into OUT: nothing is mended or copied",
    )
    o.add_argument(
        "-inv2",
        metavar="SCAN",
        help="Second inversion of the MP2RAGE the subject was made from, lying on it as scanned. "
        "Dura is dark in it, so more dura is certain, and noise and vessels pass for it less often",
    )
    o.add_argument(
        "-doubtful", action="store_true", help="Move the doubtful part of the dura places as well"
    )
    o.add_argument(
        "-pictures", type=int, default=10, metavar="N", help="Places to draw; 0 draws none"
    )
    o.add_argument(
        "-quick",
        action="store_true",
        help="Leave aseg.stats and wmparc.stats as they were: they take most of the time, and "
        "change little beside their cortex totals",
    )
    o.add_argument(
        "-flatten",
        action="store_true",
        help="Add flat maps with autoflatten, if installed (minutes per hemisphere)",
    )
    o.add_argument("-hemi", nargs="+", choices=("lh", "rh"), default=["lh", "rh"])
    o.add_argument("-workers", type=int, default=2, help="Processes to use")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from fastfuncstuff.surface.repair import draw_faults, list_faults, mend_subject

    source, out = Path(args.subject), Path(args.out)
    needed = ["mri/orig.mgz"]
    for h in args.hemi:
        needed += [f"surf/{h}.white", f"surf/{h}.pial", f"label/{h}.cortex.label"]
        needed += [] if args.find_only else [f"surf/{h}.thickness"]
    missing = [name for name in needed if not (source / name).exists()]
    if missing:
        sys.exit(f"ERROR: {source} is no finished FreeSurfer subject: no {', '.join(missing)}")
    if args.inv2 and not Path(args.inv2).exists():
        sys.exit(f"ERROR: no such file: {args.inv2}")
    if out.exists():
        sys.exit(f"ERROR: {out} exists; give a new folder")
    begun = time.time()
    if args.find_only:
        out.mkdir(parents=True)
        listed = list_faults(source, out / "faults.tsv", args.hemi, args.workers, args.inv2)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        listed = mend_subject(
            source,
            out,
            args.hemi,
            args.workers,
            args.doubtful,
            args.flatten,
            not args.quick,
            args.inv2,
        )
    rows = [line.split("\t") for line in listed.read_text().splitlines()[1:]]
    moved = [r for r in rows if float(r[6]) > 0]
    print(f"  {len(rows)} places listed, {len(moved)} mended ({time.time() - begun:.0f} s)")
    for r in sorted(rows, key=lambda r: -float(r[5]))[:5]:
        did = f"moved up to {r[6]} mm" if float(r[6]) > 0 else "only listed"
        print(f"    {r[0]} {r[3]}: {r[2]}, {r[4]} mm over {float(r[5]) / 1000:.1f} cm3, {did}")
    if args.pictures > 0:
        drawn = draw_faults(
            listed, source if args.find_only else out, out / "faults.png", args.pictures
        )
        if drawn:
            print(f"  Pictures: {drawn}")
    print(f"  List: {listed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
