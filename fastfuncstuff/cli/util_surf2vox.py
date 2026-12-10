"""CLI: surface ROI labels (.label / .annot / per-vertex .mgz / .gii) -> a volume ROI.

Command: ffs_util_surf2vox

Usage:
    ffs_util_surf2vox -roi sub01.lh.ROIs.mgz sub01.rh.ROIs.mgz -fs_subj sub01 \
        -master betas.nii.gz -prefix rois_epi
    ffs_util_surf2vox -roi lh.V1_exvivo.label -fs_subj sub01 -master T1.nii.gz \
        -method mode -frac -prefix V1
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser
from fastfuncstuff.cli_utils import add_device_arg, parse_prefix, setup_device
from fastfuncstuff.surface.ribbon_args import add_ribbon_frac_arg, ribbon_frac

_DESCRIPTION = """\
Fills the cortical ribbon of -master's grid with the labels of a surface ROI file on
the subject's own mesh.

A voxel is in the ribbon when it lies between white and pial (winding numbers, so no
holes). Its label comes from -method:
  nn    (default) the label of the vertex that owns it: the nearest midthickness
        corner of the voxel's grey-matter part. Labels are never blended.
  mode  the voxel is cut -sub times per axis, and takes the commonest label among
        its sub-voxels in the ribbon. Unlabelled cortex counts too, so a voxel that is
        mostly outside the ROI stays 0. Slower; -frac also writes each label's share
        of each voxel.

Surfaces are placed in scanner RAS from their own volume geometry, so -master must be
in the space of the anatomical FreeSurfer was run on (rawavg.mgz). An EPI aligned to
that anatomical qualifies; a template-space image does not. ROI files on another mesh
(fsaverage, say) are refused.

The hemisphere comes from the file name (lh. / .lh. / hemi-L); give -hemi for a file
that names neither. Hemispheres write into one volume and keep their values, so lh and
rh V1 are both 1 if the files say so.

Outputs (prefix P): P.nii.gz (int32 labels), and with -frac P_frac.nii.gz (one volume
per label value, in increasing order, each label's share of each voxel).
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_util_surf2vox", description=_DESCRIPTION)
    req = p.add_argument_group("required")
    req.add_argument("-roi", nargs="+", required=True, metavar="FILE",
                     help="Surface label file(s): .label, .annot, or per-vertex .mgz/.mgh/"
                     ".gii/.nii (integers, 0 = none). One per hemisphere.")  # fmt: skip
    req.add_argument("-fs_subj", required=True,
                     help="FreeSurfer subject: a folder, or a name in $SUBJECTS_DIR")  # fmt: skip
    req.add_argument("-master", required=True,
                     help="Image whose grid to write on (header only is read)")  # fmt: skip
    req.add_argument("-prefix", required=True, help="Output prefix")
    o = p.add_argument_group("options")
    o.add_argument("-method", default="nn", choices=("nn", "mode"),
                   help="Label per voxel: owner vertex (nn) or commonest sub-voxel label")  # fmt: skip
    o.add_argument("-sub", type=int, default=4, metavar="K",
                   help="-method mode: sub-voxels per axis (K^3 per voxel)")  # fmt: skip
    o.add_argument("-frac", action="store_true",
                   help="-method mode: also write P_frac, each label's share per voxel")  # fmt: skip
    o.add_argument("-labels", nargs="+", default=None, metavar="L",
                   help="Keep only these labels (numbers, or names from a .annot)")  # fmt: skip
    o.add_argument("-hemi", default=None, choices=("lh", "rh"),
                   help="Hemisphere of a single -roi whose name says neither")  # fmt: skip
    o.add_argument("-white", default="white", help="White surface name in surf/")
    o.add_argument("-pial", default="pial", help="Pial surface name in surf/")
    add_ribbon_frac_arg(o, "With -method mode, the share of sub-voxels instead. ")
    add_device_arg(o)
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    if args.frac and args.method != "mode":
        p.error("-frac needs -method mode")
    return args


def _hemis(rois: list[str], hemi: str | None) -> dict[str, list[str]]:
    from fastfuncstuff.processing.ribbon_sample import hemisphere_of

    out: dict[str, list[str]] = {}
    for roi in rois:
        got = hemisphere_of(roi)
        h = got[0] if got is not None else hemi
        if h is None:
            raise SystemExit(f"ffs_util_surf2vox: {roi} names no hemisphere; give -hemi")
        out.setdefault(h, []).append(roi)
    return out


def main(argv: list[str] | None = None) -> int:
    from fastfuncstuff.cli.util_surf2layers import master_grid
    from fastfuncstuff.io.afni import save_nifti
    from fastfuncstuff.io.freesurfer import load_hemisphere
    from fastfuncstuff.processing.surface_projection import resolve_subject
    from fastfuncstuff.surface.labels import load_rois
    from fastfuncstuff.surface.ribbon import labels_to_volume

    args = parse_args(argv)
    t0 = time.perf_counter()
    device = setup_device(args.device)
    subj = resolve_subject(args.fs_subj)
    affine, shape = master_grid(args.master)
    by_hemi = _hemis(args.roi, args.hemi)
    vol = np.zeros(shape, np.int32)
    fracs: dict[int, np.ndarray] = {}
    names: dict[int, str] = {}
    for h, files in sorted(by_hemi.items()):
        states = tuple(dict.fromkeys(("white", "pial", args.white, args.pial)))
        hm = load_hemisphere(subj, h, states=states, morph=(), patches=False)
        white, pial = hm.states[args.white], hm.states[args.pial]
        try:
            labels, these, _ = load_rois(files, h, len(white), subj, None, keep=args.labels)
        except ValueError as err:
            raise SystemExit(f"ffs_util_surf2vox: {err}") from err
        names.update(these)
        v, frac, values = labels_to_volume(
            white, pial, hm.faces, labels, affine, shape, args.method, args.sub,
            ribbon_frac(args), device,
        )  # fmt: skip
        vol = np.where(v > 0, v, vol)
        if frac is not None:
            for i, val in enumerate(values):
                fracs[int(val)] = fracs.get(int(val), 0) + frac[..., i]
        n_vert = {int(x): int((labels == x).sum()) for x in values}
        print(f"  {h}: {', '.join(files)} -- {len(values)} labels, vertices {n_vert}")

    pi = parse_prefix(args.prefix)
    out = f"{pi.stem}{pi.nifti_ext}"
    save_nifti(vol, out, affine=affine)
    if args.frac:
        keys = sorted(fracs)
        stack = np.stack([np.minimum(fracs[k], 1.0) for k in keys], -1).astype(np.float32)
        save_nifti(stack, f"{pi.stem}_frac{pi.nifti_ext}", affine=affine)
        print(f"  _frac volumes, in order: {keys}")
    found, counts = np.unique(vol[vol > 0], return_counts=True)
    table = ", ".join(
        f"{int(k)}{'=' + names[int(k)] if names.get(int(k), str(int(k))) != str(int(k)) else ''}: {int(c)}"
        for k, c in zip(found, counts, strict=True)
    )
    print(f"ffs_util_surf2vox: voxels per label {{{table}}} -> {out} "
          f"({time.perf_counter() - t0:.1f} s)")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
