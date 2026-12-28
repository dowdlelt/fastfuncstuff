"""CLI: a T1 image to a FreeSurfer-like folder of cortical surfaces, in minutes.

Command: ffs_surffast

Usage:
    ffs_surffast -input sub01_T1w.nii.gz -subject sub01 -outdir ~/surfaces
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from fastfuncstuff.cli_help import FfsArgumentParser, add_device_arg

_DESCRIPTION = """\
Makes the white, pial, inflated and spherical surfaces of both hemispheres from one
T1-weighted image, lines them up with fsaverage, and writes a folder that FreeSurfer's
viewer and other programs can read as a subject. No FreeSurfer run is needed, but two
released files are: SPM's tissue template (TPM.nii) and, from a FreeSurfer install, a
labelled average brain and fsaverage. ffs_util_config remembers where they are.
"""
ATLAS = "subjects/cvs_avg35_inMNI152/mri/aseg.mgz"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_surffast", description=_DESCRIPTION)
    p.add_argument("-input", required=True, metavar="T1", help="One T1-weighted image.")
    p.add_argument("-subject", required=True, help="Name of the folder to make.")
    p.add_argument("-outdir", default=".", help="Where to make it. Default: here.")
    p.add_argument("-hemi", choices=("both", "lh", "rh"), default="both", help="Side(s) to do.")
    p.add_argument("-tpm", help="SPM's TPM.nii. Default: the configured one.")
    p.add_argument("-atlas", help="Labelled brain in MNI space (aseg numbers). Default: "
                   f"{ATLAS} in FreeSurfer's folder.")  # fmt: skip
    p.add_argument("-fsaverage", help="fsaverage's folder. Default: the one in FreeSurfer's.")
    p.add_argument("-no_register", action="store_true", help="Leave out sphere.reg.")
    p.add_argument("-overwrite", action="store_true",
                   help="Write into a folder that exists; files of the same name are replaced. "
                   "Never one that recon-all made.")  # fmt: skip
    p.add_argument("-quiet", action="store_true", help="Write the log file only.")
    add_device_arg(p)
    return p.parse_args(argv)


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


def _start(folder: str, hemi: str, threads: int) -> list[str]:
    """First half of a hemisphere, in its own process; returns its log."""
    from fastfuncstuff.surface.recon import start_side

    lines: list[str] = []
    start_side(Path(folder), hemi, threads, lines.append)
    return lines


def _finish(folder: str, hemi: str, device: str, fsaverage: str | None, threads: int) -> list[str]:
    import torch

    from fastfuncstuff.surface.recon import finish_side

    lines: list[str] = []
    torch.set_num_threads(threads)
    average = Path(fsaverage) if fsaverage else None
    finish_side(Path(folder), hemi, torch.device(device), average, lines.append)
    return lines


def make_surfaces(folder: Path, hemis, device, fsaverage: Path | None, threads: int, log) -> None:
    """All surfaces from the volumes in ``folder``, the sides next to each other."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from fastfuncstuff.surface.recon import share_brightness

    each = max(1, threads // len(hemis))
    average = str(fsaverage) if fsaverage else None
    # Processes, not threads: the mesh steps hold Python's lock. Spawned, because a forked
    # child cannot use the GPU.
    with ProcessPoolExecutor(len(hemis), mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(_start, str(folder), h, each) for h in hemis]
        for job in jobs:
            for line in job.result():
                log(line)
        if len(hemis) == 2:
            share_brightness(folder)
        jobs = [pool.submit(_finish, str(folder), h, str(device), average, each) for h in hemis]
        for job in jobs:
            for line in job.result():
                log(line)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tpm, atlas, fsaverage = _files(args)
    folder = Path(args.outdir).expanduser() / args.subject
    if (folder / "scripts" / "recon-all.log").exists():
        raise SystemExit(f"ffs_surffast: {folder} was made by recon-all; choose another name")
    if folder.exists() and any(folder.iterdir()) and not args.overwrite:
        raise SystemExit(f"ffs_surffast: {folder} exists; give -overwrite to write into it")

    import torch

    from fastfuncstuff.cli_utils import setup_device
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.surface.recon import prepare

    begin = time.perf_counter()
    device = setup_device(args.device)
    (folder / "scripts").mkdir(parents=True, exist_ok=True)
    with open(folder / "scripts" / "ffs_surffast.log", "w") as fh:

        def log(line: str) -> None:
            print(line, file=fh, flush=True)
            if not args.quiet:
                print(line, flush=True)

        log("ffs_surffast " + " ".join(sys.argv[1:] if argv is None else argv))
        prepare(load_nifti(args.input), folder, tpm, load_nifti(str(atlas)), device, log)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        hemis = ("lh", "rh") if args.hemi == "both" else (args.hemi,)
        make_surfaces(folder, hemis, device, fsaverage, torch.get_num_threads(), log)
        log(f"done in {time.perf_counter() - begin:.0f} s on {device} -> {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
