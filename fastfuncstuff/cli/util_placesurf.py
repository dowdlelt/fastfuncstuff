"""CLI: place a white or pial surface on a T1-weighted image, or re-place a patch of one.

Command: ffs_util_placesurf

Usage:
    ffs_util_placesurf -surf white -in lh.orig -image brain.finalsurfs.mgz \
        -stats autodet.gw.stats.lh.dat -seg aseg.presurf.mgz -out lh.white
    ffs_util_placesurf -surf pial -in lh.white -image brain.finalsurfs.mgz \
        -stats autodet.gw.stats.lh.dat -cortex lh.cortex.label -out lh.pial
    ffs_util_placesurf -surf pial -in lh.pial -patch bad_spot.label -white lh.white ... \
        -out lh.pial.fixed
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, add_device_arg

_DESCRIPTION = """\
Moves a cortical mesh onto the gray/white border (white) or the gray/CSF border (pial).

Each vertex looks along its normal for the border and is drawn there, while springs keep
the triangles even and the surface smooth. Triangles never cross. The vertices and
triangles keep their numbers, so the result lines up with every other surface of the
hemisphere. The method is Dale, Fischl & Sereno (1999) and Fischl & Dale (2000), with the
open choices measured; it uses no FreeSurfer code.

To repair a finished surface, give it as -in and a -patch label: only those vertices move,
the others are written back bit for bit.
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_util_placesurf", description=_DESCRIPTION)
    p.add_argument("-surf", required=True, choices=("white", "pial"), help="Border to find.")
    p.add_argument("-in", dest="input", required=True, metavar="SURFACE",
                   help="Start mesh: ?h.orig for white, ?h.white for pial, or with -patch the "
                   "finished surface to repair.")  # fmt: skip
    p.add_argument("-image", required=True, help="T1-weighted brain, e.g. brain.finalsurfs.mgz.")
    p.add_argument("-stats", metavar="DAT",
                   help="Tissue brightness, autodet.gw.stats.?h.dat or a -save_stats file. "
                   "Default: measured, on any brightness scale, for white beside the start mesh "
                   "and for the pial beside the white surface. -patch needs the file its "
                   "surface was placed with.")  # fmt: skip
    p.add_argument("-save_stats", metavar="DAT",
                   help="Write the tissue brightness used, for a later -patch.")  # fmt: skip
    p.add_argument("-even_along", metavar="SURFACE",
                   help="Divide slow changes of the white matter brightness along this first "
                   "mesh (?h.orig) out of the image, for a scan with shading left in it. Give "
                   "the same mesh for white, pial and -patch. -stats then belong to the "
                   "evened image: leave them out, or give a -save_stats file made with it.")  # fmt: skip
    p.add_argument("-out", required=True, help="Surface to write; never the input itself.")
    p.add_argument("-seg", help="aseg.presurf.mgz: hold vertices beside subcortical structures "
                   "still; for the pial also beside hippocampus and amygdala.")  # fmt: skip
    p.add_argument("-cortex", metavar="LABEL",
                   help="?h.cortex.label: hold every vertex outside it still.")  # fmt: skip
    p.add_argument("-patch", metavar="LABEL", help="Move only the vertices in this label.")
    p.add_argument("-white", metavar="SURFACE",
                   help="White surface a pial must stay outside of. Default: -in; with -patch "
                   "give it, or nothing keeps the patch off the white.")  # fmt: skip
    p.add_argument("-nsmooth", type=int, default=None,
                   help="Average the start mesh with its neighbours this many times first. "
                   "Default: 5 for white without -patch or -cortex, else 0.")  # fmt: skip
    p.add_argument("-quiet", action="store_true", help="Print errors only.")
    add_device_arg(p)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import nibabel.freesurfer as nfs

    from fastfuncstuff.cli_utils import setup_device
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.freesurfer import read_surface, tkr_to_scanner, write_surface_like
    from fastfuncstuff.surface.agreement import surface_faults
    from fastfuncstuff.surface.place import (
        NO_PIAL,
        PIAL,
        SUBCORTICAL,
        WHITE,
        BorderStats,
        even_white,
        held_near_subcortex,
        place_surface,
        smoothed_start,
    )

    if not args.stats and args.patch:
        raise SystemExit(
            "ffs_util_placesurf: -patch needs -stats, the -save_stats file of the surface it "
            "repairs; measured anew, the patch would not fit the rest"
        )
    start = time.perf_counter()
    device = setup_device(args.device)
    surf = read_surface(args.input)
    n = len(surf.vertices)
    given = surf.vertices.astype(np.float64)
    to_mesh = np.linalg.inv(tkr_to_scanner(surf.volume_info))
    image = load_nifti(args.image)

    def members(path: str) -> np.ndarray:
        ids = nfs.read_label(path)
        if len(ids) and ids.max() >= n:
            raise SystemExit(
                f"ffs_util_placesurf: {path} names vertex {ids.max()}, but {args.input} has {n}"
            )
        mask = np.zeros(n, bool)
        mask[ids] = True
        return mask

    hold = np.zeros(n, bool)
    if args.cortex:
        hold |= ~members(args.cortex)
    if args.patch:
        hold |= ~members(args.patch)
    if hold.all():
        raise SystemExit("ffs_util_placesurf: the labels leave no vertex free to move")
    smooth = args.nsmooth
    if smooth is None:
        smooth = 5 if args.surf == "white" and not (args.patch or args.cortex) else 0
    x = smoothed_start(given, surf.faces, smooth, ~hold) if smooth else given
    if args.seg:
        seg = load_nifti(args.seg)
        hold |= held_near_subcortex(
            x,
            surf.faces,
            np.asarray(seg.dataobj),
            to_mesh @ np.asarray(seg.affine),
            structures=SUBCORTICAL if args.surf == "white" else SUBCORTICAL + NO_PIAL,
        )
    white = None
    if args.surf == "pial":
        if args.white:
            white = read_surface(args.white).vertices
            if len(white) != n:
                raise SystemExit(
                    f"ffs_util_placesurf: {args.white} is not the mesh of {args.input}"
                )
        elif not args.patch:
            white = given
    data = np.asarray(image.dataobj, np.float32)
    tkr = to_mesh @ np.asarray(image.affine)
    if args.stats:
        stats = BorderStats.read(args.stats)
    try:
        if args.even_along:
            first = read_surface(args.even_along)
            # Its own way to scanner space: it may come from another run than -in.
            own = np.linalg.inv(tkr_to_scanner(first.volume_info)) @ np.asarray(image.affine)
            data = even_white(first.vertices, first.faces, data, own)
        if not args.stats:
            if white is None:
                stats = BorderStats.measure(given, surf.faces, data, tkr)
            else:
                stats = BorderStats.measure_for_pial(white, surf.faces, data, tkr)
    except ValueError as err:
        raise SystemExit(f"ffs_util_placesurf: {err}") from None
    if args.save_stats:
        stats.write(args.save_stats)
    log = None if args.quiet else lambda m: print(f"  {m}", flush=True)
    x = place_surface(
        x,
        surf.faces,
        data,
        tkr,
        stats,
        WHITE if args.surf == "white" else PIAL,
        hold,
        device,
        log,
        white,
    )
    write_surface_like(args.out, args.input, x)
    if not args.quiet:
        if not args.stats:
            print(
                f"  measured brightness: white {stats.white_mean:.4g}, gray "
                f"{stats.gray_mean:.4g}, gray SD {stats.gray_std:.3g}"
            )
        faults = surface_faults(x, surf.faces)
        print(
            f"ffs_util_placesurf: {args.surf}, {int((~hold).sum())} of {n} vertices free, "
            f"{faults['crossing']} crossing triangles, "
            f"{time.perf_counter() - start:.1f} s on {device} -> {args.out}"
        )
        if faults["crossing"]:
            was = surface_faults(given, surf.faces)["crossing"]
            print(
                f"  {args.input} came with {was}. Left are those out of reach of the vertices "
                "that may move, and strands that already pass through each other: those need "
                "the topology repaired."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
