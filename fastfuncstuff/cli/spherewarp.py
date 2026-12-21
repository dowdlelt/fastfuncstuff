"""Command-line interface for ffs_z_spherewarp (EXPERIMENTAL) — spherical (cortical surface) registration.

Warps a FreeSurfer subject's sphere onto a template, MSM's problem solved with a
continuous, GPU-first optimiser (see ``surface/spherewarp.py``). The output is a new
registered sphere, a drop-in for ``?h.sphere.reg``: same vertices, same file layout,
new positions on the template sphere.

Usage:
    # Refine FreeSurfer's registration against FreeSurfer's own atlas (fsaverage space)
    ffs_z_spherewarp -subject $SUBJECTS_DIR/sub-01 -prefix sw/

    # From scratch: start at the unregistered ?h.sphere (rigid search first)
    ffs_z_spherewarp -subject $SUBJECTS_DIR/sub-01 -init sphere -prefix sw/

    # A study aligned to itself (template = the group, anchored to fsaverage)
    ffs_z_spherewarp -subject $SUBJECTS_DIR/sub-* -template group -prefix sw/

    # ... adding a functional map to the folding channels (one file per subject)
    ffs_z_spherewarp -subject $SUBJECTS_DIR/sub-* -template group -prefix sw/ \\
        -extra faces={subject_dir}/../maps/{subject}.{hemi}.faces.mgh -weight faces=2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, add_device_arg
from fastfuncstuff.site_config import configured

_DESCRIPTION = """\
EXPERIMENTAL: validated on one study only; FreeSurfer's own sphere.reg stays the
default everywhere else.

Spherical registration of FreeSurfer hemispheres: a smooth, invertible warp of each
subject's sphere onto a template, written as a new registered sphere
(PREFIX/SUBJECT.?h.sphere.TAG.reg) that any tool taking ?h.sphere.reg can use.

The model (surface/spherewarp.py): stationary velocity fields on a coarse control
icosphere, coarse to fine (control ico2 -> ico5, data smoothed 24 -> 3 mm), integrated
by scaling and squaring so the inverse is exact; z-scored channel differences (weighted
by the template's variance where it has one) plus MSM's hyperelastic strain energy and a
barrier against folding.

Templates: 'fsaverage' (default) is FreeSurfer's folding atlas, the target mris_register
uses, so results are in fsaverage space. 'group' builds the study's own template from its
subjects, unbiased each round so it stays in fsaverage's frame. 'subject:DIR' aligns to
one other subject. -extra channels (T1w/T2w, an activation map) need 'group' or
'subject:' templates, since FreeSurfer's atlas has only folding.

Outputs per subject and hemisphere (stem PREFIX/SUBJECT.HEMI): .sphere.TAG.reg,
.TAG.warp.npz (both fields on the template grid), .TAG.areal.mgh / .TAG.shape.mgh
(log2 areal / shape distortion per vertex), .TAG.qc.png and .TAG.json.
"""


def _pairs(items, what: str, cast=str) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"ffs_z_spherewarp: {what} '{it}' must be NAME=VALUE")
        k, v = it.split("=", 1)
        out[k] = cast(v)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_z_spherewarp", description=_DESCRIPTION)
    p.add_argument("-subject", nargs="+", required=True, metavar="DIR",
                   help="FreeSurfer subject folder(s).")  # fmt: skip
    p.add_argument("-hemi", nargs="+", default=["lh", "rh"], choices=["lh", "rh"])
    p.add_argument("-template", default="fsaverage",
                   help="'fsaverage' (FreeSurfer's folding atlas), a folding-atlas .tif, "
                   "'group', 'subject:DIR', or a group.?h.<tag>.template.npz written by "
                   "an earlier -template group run (e.g. built without a held-out subject).")  # fmt: skip
    p.add_argument("-init", default="sphere.reg", choices=["sphere.reg", "sphere"],
                   help="Sphere to start from: FreeSurfer's registration (refine it) or "
                   "the unregistered sphere (rigid search, then the full warp).")  # fmt: skip
    p.add_argument("-channels", nargs="+", default=["inflated.H", "sulc", "curv"],
                   help="Per-vertex files in surf/ that drive the match. The fsaverage atlas "
                   "has exactly these three.")  # fmt: skip
    p.add_argument("-extra", nargs="+", default=None, metavar="NAME=FILE",
                   help="More channels, one file per subject: {subject}, {subject_dir} and "
                   "{hemi} are filled in. .mgh/.mgz, GIfTI or curv format, native mesh.")  # fmt: skip
    p.add_argument("-weight", nargs="+", default=None, metavar="NAME=W",
                   help="Channel weight multipliers (default 1 each).")  # fmt: skip
    p.add_argument("-strain_space", default="sphere", choices=["sphere", "anat"],
                   help="Measure the warp's distortion on the sphere, or on the subject's "
                   "midthickness (protect the cortex rather than its inflation).")  # fmt: skip
    p.add_argument("-strain_scale", type=float, default=1.0,
                   help="Multiplies every level's strain weight: lower aligns harder and "
                   "distorts more.")  # fmt: skip
    p.add_argument("-max_level", type=int, default=5, choices=[2, 3, 4, 5],
                   help="Finest control icosphere: 5 warps down to ~4 mm (sphere) detail, 4 to "
                   "~8 mm, 3 to ~15 mm. A hard cap on how local the warp can be.")  # fmt: skip
    p.add_argument("-shape_weight", type=float, default=1.0,
                   help="Multiplies the shape (angle) term of the strain energy against the "
                   "areal term. Higher keeps triangles' shape at some cost in alignment.")  # fmt: skip
    p.add_argument("-iters", type=int, default=None, help="Iterations per level (default 150).")
    p.add_argument("-group_rounds", type=int, default=3,
                   help="Template refinements for -template group.")  # fmt: skip
    p.add_argument("-prefix", required=True, help="Output folder.")
    p.add_argument("-tag", default="spherewarp", help="Name inside the output file names.")
    p.add_argument("-no_qc", action="store_true", help="Skip the QC figure.")
    add_device_arg(p)
    return p.parse_args(argv)


def _subject_name(d: str) -> str:
    return os.path.basename(os.path.normpath(d))


def main(argv: list[str] | None = None) -> int:
    import nibabel as nib
    import torch

    from fastfuncstuff.cli_utils import setup_device
    from fastfuncstuff.io.freesurfer import write_surface_like
    from fastfuncstuff.surface import spherewarp as sw
    from fastfuncstuff.surface.spherewarp_qc import native_distortion, qc_figure
    from fastfuncstuff.utils import REGISTRATION_TF32

    args = parse_args(argv)
    device = setup_device(args.device, tf32=REGISTRATION_TF32)
    weights = _pairs(args.weight, "-weight", float)
    extras = _pairs(args.extra, "-extra")
    is_atlas = args.template == "fsaverage" or args.template.endswith(".tif")
    if extras and is_atlas:
        raise SystemExit("ffs_z_spherewarp: FreeSurfer's atlas has only folding; -extra channels "
                         "need -template group, subject:DIR or a group template .npz")  # fmt: skip
    if is_atlas and list(args.channels) != list(sw.FOLDING_CHANNELS):
        raise SystemExit(f"ffs_z_spherewarp: the folding atlas matches {list(sw.FOLDING_CHANNELS)}")
    if args.template == "group" and len(args.subject) < 3:
        raise SystemExit("ffs_z_spherewarp: -template group needs at least 3 subjects")
    levels = [replace(lv, strain=lv.strain * args.strain_scale,
                      iters=args.iters or lv.iters)
              for lv in sw.DEFAULT_LEVELS if lv.control <= args.max_level]  # fmt: skip
    mu = sw.MU * args.shape_weight
    os.makedirs(args.prefix, exist_ok=True)
    cmd = " ".join(["ffs_z_spherewarp", *(argv if argv is not None else sys.argv[1:])])

    for hemi in args.hemi:
        loaded = []
        for d in args.subject:
            name = _subject_name(d)
            ex = {k: v.format(subject=name, subject_dir=d, hemi=hemi) for k, v in extras.items()}
            loaded.append((name, *sw.load_subject(d, hemi, args.channels, ex, sphere=args.init)))
        t0 = time.time()
        group_log = None
        if args.template == "group":
            results, template, group_log = sw.register_group(
                [mv for _, mv, _ in loaded], levels, rounds=args.group_rounds, device=device,
                channel_weights=weights, strain_space=args.strain_space, mu=mu,
                rotation_search=args.init == "sphere",
            )  # fmt: skip
            np.savez_compressed(os.path.join(args.prefix, f"group.{hemi}.{args.tag}.template.npz"),
                                names=np.array(template.names), mean=template.mean,
                                variance=template.variance, mask=template.mask)  # fmt: skip
        else:
            template = _single_template(args.template, hemi, args.channels, extras)
            results = [
                sw.register(template, mv, levels, channel_weights=weights, device=device,
                            strain_space=args.strain_space, rotation_search=args.init == "sphere",
                            mu=mu)
                for _, mv, _ in loaded
            ]  # fmt: skip
        elapsed = time.time() - t0
        for (name, mv, nat), res in zip(loaded, results, strict=True):
            stem = os.path.join(args.prefix, f"{name}.{hemi}")
            final = sw.native_registered_sphere(res, nat)
            write_surface_like(f"{stem}.sphere.{args.tag}.reg", nat.sphere_path, final)
            np.savez_compressed(f"{stem}.{args.tag}.warp.npz", forward=res.forward,
                                inverse=res.inverse, start=res.start,
                                grid_level=res.grid_level)  # fmt: skip
            lj, lr, moved, _, _ = native_distortion(nat.sphere, final, nat.faces)
            for suffix, vals in (("areal", lj), ("shape", lr), ("moved", moved)):
                img = nib.MGHImage(vals.astype(np.float32).reshape(-1, 1, 1), np.eye(4))
                nib.save(img, f"{stem}.{args.tag}.{suffix}.mgh")
            summary = dict(command=cmd, subject=name, hemi=hemi, template=args.template,
                           init=args.init, levels=res.history, group=group_log,
                           seconds=elapsed / len(results))  # fmt: skip
            if not args.no_qc:
                ref = None
                if args.init == "sphere":
                    reg = os.path.join(os.path.dirname(nat.sphere_path), f"{hemi}.sphere.reg")
                    ref = _read_sphere(reg) if os.path.exists(reg) else None
                summary["qc"] = qc_figure(
                    f"{stem}.{args.tag}.qc.png", hemi, res, template, mv, nat, final,
                    inflated=nat.inflated, title=f"{name} -> {args.template}",
                    reference_sphere=ref,
                )  # fmt: skip
            with open(f"{stem}.{args.tag}.json", "w") as fh:
                json.dump(summary, fh, indent=2, default=float)
            print(f"{name} {hemi}: wrote {stem}.sphere.{args.tag}.reg")
        del loaded
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


def _read_sphere(path: str) -> np.ndarray:
    import nibabel.freesurfer as nfs

    return np.asarray(nfs.read_geometry(path)[0], np.float64)


def _single_template(spec: str, hemi: str, channels, extras):
    from fastfuncstuff.surface import spherewarp as sw

    if spec == "fsaverage":
        fs_home = configured("freesurfer") or ""
        path = os.path.join(fs_home, "average",
                            f"{hemi}.folding.atlas.acfb40.noaparc.i12.2016-08-02.tif")  # fmt: skip
        if not os.path.exists(path):
            raise SystemExit(f"ffs_z_spherewarp: FreeSurfer's atlas not found ({path}); "
                             "run ffs_util_config, set FREESURFER_HOME or pass -template ATLAS.tif")  # fmt: skip
        return sw.template_from_atlas(path)
    if spec.endswith(".tif"):
        return sw.template_from_atlas(spec.replace("?h", hemi))
    if spec.startswith("subject:"):
        d = spec.split(":", 1)[1]
        name = _subject_name(d)
        ex = {k: v.format(subject=name, subject_dir=d, hemi=hemi) for k, v in extras.items()}
        mv, _ = sw.load_subject(d, hemi, channels, ex, sphere="sphere.reg", grid_level=6)
        return sw.TemplateData(names=mv.names, mean=mv.data, mask=mv.mask, grid_level=6)
    if spec.endswith(".npz"):
        z = np.load(spec.replace("?h", hemi))
        missing = set(channels) | set(extras)
        missing -= set(z["names"].tolist())
        if missing:
            raise SystemExit(
                f"ffs_z_spherewarp: template {spec} has no channel(s) {sorted(missing)}"
            )
        return sw.TemplateData(names=list(z["names"]), mean=z["mean"], variance=z["variance"],
                               mask=z["mask"], grid_level=6)  # fmt: skip
    raise SystemExit(f"ffs_z_spherewarp: unknown -template {spec!r}")


if __name__ == "__main__":
    sys.exit(main())
