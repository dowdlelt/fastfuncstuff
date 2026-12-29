"""CLI: a head's anatomical scans to a FreeSurfer-like folder of cortical surfaces, in minutes.

Command: ffs_surffast

Usage:
    ffs_surffast -input sub01_T1w.nii.gz -subject sub01 -outdir ~/surfaces
    ffs_surffast -input T1w.nii.gz -t2 T2w.nii.gz -subject sub01
    ffs_surffast -uni UNI.nii.gz -inv1 INV1.nii.gz -inv2 INV2.nii.gz -subject sub01
    ffs_surffast -input T1w.nii.gz -subject sub01 -qc_plots -movie
    ffs_surffast -subject sub01 -qc_plots                 (a folder that is there already)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from fastfuncstuff.cli_help import FfsArgumentParser, add_device_arg
from fastfuncstuff.qc.record import add_qc_args

_DESCRIPTION = """\
Makes the white, pial, inflated and spherical surfaces of both hemispheres, lines them up
with fsaverage, and writes a folder that FreeSurfer's viewer and other programs can read as
a subject. No FreeSurfer run is needed, but two released files are: SPM's tissue template
(TPM.nii) and, from a FreeSurfer install, a labelled average brain and fsaverage.
ffs_util_config remembers where they are.

Give the scans as they came off the scanner; they are lined up here:
  -input T1                      one T1
  -input T1 T1 ...               repeats, averaged
  -input T1 -t2 T2               the T2 helps to tell dura from cortex
  -uni UNI -inv1 I1 -inv2 I2     an MP2RAGE: the T1 is UNI times INV2, as presurfer makes it,
                                 and INV2 tells dura from cortex
With a T2 or an INV2, the pial surface is taken back out of dura it ran into (-mend).

The folder also gets the volumes and tables other programs ask for: ribbon, aseg, aparc+aseg,
wmparc, talairach.xfm, aseg.stats and more. Only the DKT atlas's regions need FreeSurfer's own
program; without it they are left out. White matter lesions are not looked for.
Cortex and white matter volumes came within 8% of FreeSurfer's in 11 people. Use those of the
ventricles (up to twice as large), hippocampus and amygdala with care.

To check the result, -qc_plots draws pages of it: the surfaces on the scan, thickness, where the
pial was drawn out of dura, the folds on the average brain, the regions. For a folder that is
there already, leave the scans out; a folder of FreeSurfer's own works too, with -qc DIR, and
with one DIR for both the pages lie next to each other. -movie shows the surfaces of this very
run being made.
"""
ATLAS = "subjects/cvs_avg35_inMNI152/mri/aseg.mgz"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_surffast", description=_DESCRIPTION)
    p.add_argument("-input", nargs="+", default=[], metavar="T1",
                   help="T1-weighted image, or repeats of it.")  # fmt: skip
    p.add_argument("-t2", nargs="+", default=[], metavar="T2",
                   help="T2-weighted image, or repeats of it.")  # fmt: skip
    p.add_argument("-uni", help="UNI of an MP2RAGE. With -input as well, that stays the T1.")
    p.add_argument("-inv1", help="Its first inversion.")
    p.add_argument("-inv2", help="Its second inversion.")
    p.add_argument("-subject", required=True, help="Name of the folder to make.")
    p.add_argument("-outdir", default=".", help="Where to make it. Default: here.")
    p.add_argument("-hemi", choices=("both", "lh", "rh"), default="both", help="Side(s) to do.")
    p.add_argument("-mend", choices=("auto", "yes", "no"), default="auto",
                   help="Take the pial surface out of dura and sinus it ran into. auto: with a "
                   "T2 or INV2; a T1 alone can mistake thick cortex for dura.")  # fmt: skip
    p.add_argument("-tpm", help="SPM's TPM.nii. Default: the configured one.")
    p.add_argument("-atlas", help="Labelled brain in MNI space (aseg numbers). Default: "
                   f"{ATLAS} in FreeSurfer's folder.")  # fmt: skip
    p.add_argument("-fsaverage", help="fsaverage's folder. Default: the one in FreeSurfer's.")
    p.add_argument("-no_register", action="store_true", help="Leave out sphere.reg.")
    p.add_argument("-overwrite", action="store_true",
                   help="Write into a folder that exists; files of the same name are replaced. "
                   "Never one that recon-all made.")  # fmt: skip
    add_qc_args(p)
    look = next(g for g in p._action_groups if g.title == "Quality control")
    look.add_argument("-qc_plots", action="store_true",
                      help="The same into the folder qc of the subject. Without any scan, for a "
                      "subject that is there already.")  # fmt: skip
    look.add_argument("-movie", nargs="?", const="", metavar="FILE",
                      help="Write a movie of the surfaces being made (.mp4, or a small .gif where "
                      "there is no ffmpeg). Default: qc/SUBJECT.movie.mp4 in the subject's "
                      "folder. Takes about one to one and a half minutes more.")  # fmt: skip
    p.add_argument("-quiet", action="store_true", help="Write the log file only.")
    add_device_arg(p)
    args = p.parse_args(argv)
    if not args.input and not args.uni:
        if args.movie is not None:
            p.error("-movie shows a run, so it needs the scans")
        if args.qc is None and not args.qc_plots:
            p.error("give a T1 (-input) or the UNI of an MP2RAGE (-uni)")
    return args


def _files(args) -> tuple[Path, Path, Path | None]:
    from fastfuncstuff.site_config import configured

    home = configured("freesurfer")
    found = {
        "tpm": args.tpm or configured("tpm"),
        "atlas": args.atlas or (home and Path(home) / ATLAS),
        "fsaverage": args.fsaverage or (home and Path(home) / "subjects/fsaverage"),
    }
    if args.no_register:
        found.pop("fsaverage")
    for name, path in found.items():
        if not path or not Path(path).exists():
            raise SystemExit(
                f"ffs_surffast: {path or 'no file'} for -{name}; give it, or run ffs_util_config"
            )
    average = found.get("fsaverage")
    return Path(found["tpm"]), Path(found["atlas"]), Path(average) if average else None


def _average(args) -> Path | None:
    """fsaverage's folder, if there is one."""
    from fastfuncstuff.site_config import configured

    home = configured("freesurfer")
    path = args.fsaverage or (home and Path(home) / "subjects/fsaverage")
    return Path(path) if path and not args.no_register and Path(path).exists() else None


def _scans(args, tpm: Path, device, log) -> tuple:
    """``(T1, the other scans on its voxels)`` from the files that were given."""
    from fastfuncstuff.io.afni import load_nifti

    if len(args.input) == 1 and not (args.t2 or args.uni or args.inv1 or args.inv2):
        return load_nifti(args.input[0]), {}
    from fastfuncstuff.surface.scans import Mp2rage, gather

    begin = time.perf_counter()
    try:
        found = gather(args.input, args.t2, Mp2rage(args.uni, args.inv1, args.inv2), tpm, device)
    except ValueError as error:
        raise SystemExit(f"ffs_surffast: {error}") from None
    log(f"{'scans lined up':<28s} {time.perf_counter() - begin:6.1f} s  {'; '.join(found.notes)}")
    # One T1 as its file holds it: the header tells how coarsely its brightness was stored.
    t1 = load_nifti(args.input[0]) if len(args.input) == 1 else found.t1
    return t1, found.others


def _side(
    folder: str,
    hemi: str,
    device: str,
    fsaverage: str | None,
    threads: int,
    mend: bool,
    film: bool,
) -> list[str]:
    """One hemisphere in its own process; returns its log."""
    import torch

    from fastfuncstuff.surface.recon import reconstruct_side

    lines: list[str] = []
    torch.set_num_threads(threads)
    average = Path(fsaverage) if fsaverage else None
    where = torch.device(device)
    reconstruct_side(Path(folder), hemi, where, average, threads, lines.append, mend, film)
    return lines


def make_surfaces(
    folder: Path,
    hemis,
    device,
    fsaverage: Path | None,
    threads: int,
    log,
    mend: bool = False,
    film: bool = False,
) -> None:
    """All surfaces from the volumes in ``folder``, the sides next to each other."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    each = max(1, threads // len(hemis))
    average = str(fsaverage) if fsaverage else None
    # Processes, not threads: the mesh steps hold Python's lock. Spawned, because a forked
    # child cannot use the GPU.
    with ProcessPoolExecutor(len(hemis), mp_context=mp.get_context("spawn")) as pool:
        same = (str(device), average, each, mend, film)
        jobs = [pool.submit(_side, str(folder), h, *same) for h in hemis]
        for job in jobs:
            for line in job.result():
                log(line)


def _pages(args, folder: Path, fsaverage: Path | None, log) -> None:
    from fastfuncstuff.surface.recon_figures import write_pages

    begin = time.perf_counter()
    for where in dict.fromkeys(filter(None, (args.qc, args.qc_plots and folder / "qc"))):
        rec = write_pages(folder, where, args.qc_label or args.subject, fsaverage)
        seconds = time.perf_counter() - begin
        look = ", ".join(rec.flagged())
        log(f"{'pages to check it by':<28s} {seconds:6.1f} s  {len(rec.figures)} in {where}"
            + (f"; look at: {look}" if look else ""))  # fmt: skip


def _movie(args, folder: Path, hemis, fsaverage: Path | None, threads: int, log) -> None:
    from fastfuncstuff.surface.recon import reel_path
    from fastfuncstuff.surface.recon_movie import write

    begin = time.perf_counter()
    path = Path(args.movie or folder / "qc" / f"{args.subject}.movie.mp4").expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    reels = {h: reel_path(folder, h) for h in hemis}
    made = write(folder, reels, path, fsaverage, threads)
    for reel in reels.values():
        reel.unlink()
    log(f"{'movie':<28s} {time.perf_counter() - begin:6.1f} s  {made}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    folder = Path(args.outdir).expanduser() / args.subject
    if not args.input and not args.uni:
        if not (folder / "surf").is_dir():
            raise SystemExit(f"ffs_surffast: {folder} is not there; give scans to make it")
        if (folder / "scripts" / "recon-all.log").exists() and args.qc_plots:
            raise SystemExit(f"ffs_surffast: {folder} was made by recon-all; write to -qc DIR")
        _pages(args, folder, _average(args), print)
        return 0
    tpm, atlas, fsaverage = _files(args)
    if (folder / "scripts" / "recon-all.log").exists():
        raise SystemExit(f"ffs_surffast: {folder} was made by recon-all; choose another name")
    if folder.exists() and any(folder.iterdir()) and not args.overwrite:
        raise SystemExit(f"ffs_surffast: {folder} exists; give -overwrite to write into it")

    import torch

    from fastfuncstuff.cli_utils import setup_device
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.site_config import configured
    from fastfuncstuff.surface.folder import complete_folder
    from fastfuncstuff.surface.recon import SHOW_DURA, prepare

    begin = time.perf_counter()
    device = setup_device(args.device)
    (folder / "scripts").mkdir(parents=True, exist_ok=True)
    with open(folder / "scripts" / "ffs_surffast.log", "w") as fh:

        def log(line: str) -> None:
            print(line, file=fh, flush=True)
            if not args.quiet:
                print(line, flush=True)

        log("ffs_surffast " + " ".join(sys.argv[1:] if argv is None else argv))
        t1, others = _scans(args, tpm, device, log)
        prepare(t1, folder, tpm, load_nifti(str(atlas)), device, log, others)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        hemis = ("lh", "rh") if args.hemi == "both" else (args.hemi,)
        mend = args.mend == "yes" or (args.mend == "auto" and any(n in others for n in SHOW_DURA))
        threads, film = torch.get_num_threads(), args.movie is not None
        make_surfaces(folder, hemis, device, fsaverage, threads, log, mend, film)
        home = configured("freesurfer")
        complete_folder(folder, hemis, device, fsaverage, Path(home) if home else None, log, t1)
        if args.qc_plots or args.qc:
            _pages(args, folder, fsaverage, log)
        if film:
            _movie(args, folder, hemis, fsaverage, threads, log)
        log(f"done in {time.perf_counter() - begin:.0f} s on {device} -> {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
