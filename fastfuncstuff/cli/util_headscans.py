"""CLI: ffs_util_headscans -- the anatomical scans of one head, lined up on one good T1.

ffs_util_headscans -t1 run1.nii.gz run2.nii.gz -t2 t2.nii.gz -prefix sub01
ffs_util_headscans -uni UNI.nii.gz -inv1 INV1.nii.gz -inv2 INV2.nii.gz -prefix sub01
"""

from __future__ import annotations

import time
from pathlib import Path

from fastfuncstuff.cli_help import FfsArgumentParser
from fastfuncstuff.cli_utils import add_device_arg, parse_prefix, setup_device


def build_parser() -> FfsArgumentParser:
    p = FfsArgumentParser(
        prog="ffs_util_headscans",
        description="""Bring the anatomical scans of one head together, as they come off the scanner.

Out comes one T1 on the voxels it was scanned in, and the other scans on the same voxels:
  one T1          used as it is
  several T1s     lined up and averaged, on the voxels of the sharpest
  UNI and INV2    multiplied as presurfer does, which takes out the noise around the head

A scan stays where it was given if a rigid fit matches the T1 no better.

Outputs (prefix P): P_T1, and P_T2, P_uni, P_inv1, P_inv2 for what was given""",
    )
    scans = p.add_argument_group("Scans (a T1 or a UNI is needed)")
    scans.add_argument("-t1", nargs="+", default=[], metavar="FILE", help="T1, or repeats of it")
    scans.add_argument("-t2", nargs="+", default=[], metavar="FILE", help="T2, or repeats of it")
    scans.add_argument("-uni", metavar="FILE", help="MP2RAGE UNI")
    scans.add_argument("-inv1", metavar="FILE", help="MP2RAGE first inversion")
    scans.add_argument("-inv2", metavar="FILE", help="MP2RAGE second inversion")
    out = p.add_argument_group("Output")
    out.add_argument("-prefix", required=True, help="output prefix")
    more = p.add_argument_group("More")
    more.add_argument(
        "-brain",
        metavar="FILE",
        help="brain mask on the T1's voxels: T2 and MP2RAGE are then fitted to the brain alone",
    )
    more.add_argument(
        "-tpm",
        help="SPM's tissue template (TPM.nii), for UNI with INV2. "
        "Default: $FFS_TPM, else the one ffs_util_config recorded.",
    )
    add_device_arg(more)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.t1 and args.uni is None:
        parser.error("give -t1 or -uni")

    import numpy as np
    import torch

    from fastfuncstuff.processing.io import save_image
    from fastfuncstuff.site_config import configured
    from fastfuncstuff.surface.scans import Mp2rage, gather, read_scan

    device = setup_device(args.device)
    start = time.time()
    brain = None if args.brain is None else np.asarray(read_scan(args.brain).dataobj) > 0
    try:
        found = gather(
            args.t1,
            args.t2,
            Mp2rage(args.uni, args.inv1, args.inv2),
            args.tpm or configured("tpm"),
            device,
            brain,
        )
    except ValueError as error:
        raise SystemExit(f"ffs_util_headscans: {error}") from None
    prefix = parse_prefix(args.prefix)
    Path(prefix.stem).parent.mkdir(parents=True, exist_ok=True)
    for name, image in {"T1": found.t1, **found.others}.items():
        data = torch.from_numpy(np.array(image.dataobj, np.float32).T.copy())
        path = f"{prefix.stem}_{name}{prefix.nifti_ext}"
        save_image(data, path, header_info={"affine": image.affine}, affine=image.affine)
    print("\n".join(found.notes))
    size = np.linalg.norm(found.t1.affine[:3, :3], axis=0)
    print(f"{' x '.join(f'{s:.2f}' for s in size)} mm, {time.time() - start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
