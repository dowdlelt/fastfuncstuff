"""CLI: any per-vertex map on the whole cortex in one figure.

Command: ffs_util_surfplot

Usage:
    ffs_util_surfplot -input stats.lh.func.gii -brick 'face#0_Coef' -thr_brick 'face#0_Tstat' \
        -pthr 0.001 -clust_alpha 0.05 -prefix face.png
    ffs_util_surfplot -input gm_prob.nii.gz -fs_subj /fs/sub-01 -depth 1.0 -prefix gm_pial.png
    ffs_util_surfplot -fs_subj /fs/sub-01 -surf pial -views lateral medial -prefix anat.png
    ffs_util_surfplot -fs_subj /fs/sub-01 -rois aparc -roi_names -prefix aparc.png
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, add_device_arg

_DESCRIPTION = """\
Draws per-vertex data -- a statistic, a beta, a QC map, a volume sampled onto the
cortex -- over the folding of both hemispheres, from enough views that the whole
cortex is in one figure. Left hemisphere left, right right; every row is one view.
Lateral, ventral, dorsal and flat are turned so the two occipital poles meet at the
centre seam (ventral: lateral edge up; dorsal: medial edge up); in the medial row
the frontal poles meet. One millimetre scale for every folded view; a flat row has
its own, no wider than the rest.

Data:
  * a surface file (.func.gii / .shape.gii from ffs_reml, ffs_nwarp -surf, ...). One
    hemisphere's file is enough when its .lh/.rh partner sits beside it. It is bound
    to its mesh by vertex index: the subject and mesh it records (native or a
    template such as onavg-ico64) pick the surfaces, -fs_subj / -mesh override.
  * a volume (.nii / .nii.gz / .nii.zst), already in register with -fs_subj's
    anatomy: read at -depth (0 = white, 1 = pial, equivolume) between each vertex's
    white and pial points and averaged. -depth 1 puts a GM probability on the pial
    surface, where a segmentation that runs past the cortex shows up.
  * nothing: the folding alone.

What is drawn (AFNI's split: one brick colours, another may threshold):
  -brick picks the coloured sub-brick (index or label); -thr_brick the one that
  thresholds (default: the same). -thr is a value, -pthr a p turned into one through
  the brick's t / z / F code. -thr_sided bi (|v|, default), pos, neg, or 2 (as bi,
  but clusters may mix signs). -clust_alpha keeps only clusters as large as the
  SurfClustSim table attached by ffs_reml -clustsim demands at -pthr; -clust_area
  gives the minimum area in mm^2 directly. With no threshold every vertex is drawn
  at full opacity. The medial wall (outside ?h.cortex.label) is never coloured
  unless -show_medial_wall.

Colour: signed data get a symmetric window, red-yellow up and blue-cyan down (sign
reads from hue); data thresholded on their own brick get the positive half from the
threshold up; any other non-negative map (a probability, a count) gets viridis over
its 1st-99th percentile; a mask (one value wherever drawn) one colour and no colour
bar. -cmap (a matplotlib name) and -range override.

Views (-views, rows in the order given): lateral medial ventral dorsal anterior
posterior flat. flat needs a flattened patch (?h.*flat*.patch.3d or ?h.*.patch.flat
in the subject's surf/, or -flat_patch) on the subject's own mesh.

ROI borders (off by default): -rois takes FreeSurfer names from the subject's
label/ (aparc, aparc.a2009s, aparc.DKTatlas, BA_exvivo.thresh, V1_exvivo, ...) and
label files of your own -- give one hemisphere's (lh.myroi.label) and the other's
is found by swapping lh/rh in the name. -roi_labels picks regions by name,
-roi_names prints them. Outlines take the annotation's colours on the bare folding
and go white over data (-roi_color to choose).

Underlay (-underlay): binary (default; FreeSurfer's two-tone gyri/sulci, cleanest
on the inflated surface), curv, sulc, off.
"""

_BG = {"dark": "#1a1a19", "black": "#000000", "white": "#ffffff", "transparent": None}


def _background(spec: str) -> tuple[int, int, int] | None:
    """A -bg value as RGB, None for transparent."""
    from fastfuncstuff.qc import style

    if spec.lower() in _BG:
        named = _BG[spec.lower()]
        return None if named is None else style.hex_rgb(named)
    if re.fullmatch(r"#?[0-9A-Fa-f]{6}", spec):
        return style.hex_rgb("#" + spec.lstrip("#"))
    raise ValueError(spec)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from fastfuncstuff.surface.render import VIEWS

    p = FfsArgumentParser(prog="ffs_util_surfplot", description=_DESCRIPTION)
    p.add_argument("-input", nargs="+", default=None, metavar="DATA",
                   help="Surface file(s) (.func.gii/.shape.gii, one per hemisphere or one "
                   "with its partner beside it), or one volume (.nii*). Omit to draw the "
                   "folding alone.")  # fmt: skip
    p.add_argument("-prefix", default=None, metavar="OUT.png",
                   help="Figure to write. With several -brick, OUT.<label>.png each. "
                   "Not needed with -qc.")  # fmt: skip
    p.add_argument("-hemis", nargs="+", default=["lh", "rh"], choices=["lh", "rh"],
                   help="Hemispheres to draw.")  # fmt: skip

    surf = p.add_argument_group("surfaces")
    surf.add_argument("-fs_subj", default=None, metavar="DIR",
                      help="FreeSurfer subject (path or name in $SUBJECTS_DIR). Default: the "
                      "subject the data records. Required for a volume or no -input.")  # fmt: skip
    surf.add_argument("-mesh", default=None, metavar="MESH",
                      help="Mesh the data live on: native, or a template (onavg-ico64) the "
                      "subject is carried onto through ?h.sphere.reg. Default: what the data "
                      "record, else native.")  # fmt: skip
    surf.add_argument("-surf", default="inflated", metavar="SHAPE",
                      help="Shape drawn: inflated, pial, white, mid, smoothwm, sphere.")  # fmt: skip
    surf.add_argument("-underlay", default="binary", choices=["binary", "curv", "sulc", "off"],
                      help="Folding shade under the data.")  # fmt: skip
    surf.add_argument("-underlay_contrast", type=float, default=1.0, metavar="C",
                      help="Scales the underlay's light/dark difference (0 = flat grey).")  # fmt: skip
    surf.add_argument("-flat_patch", nargs="+", default=None, metavar="PATCH",
                      help="Flattened patch per hemisphere, in -hemis order, for -views flat.")  # fmt: skip

    vol = p.add_argument_group("volume input")
    vol.add_argument("-depth", nargs="+", type=float, default=[0.5], metavar="FRAC",
                     help="Equivolume depths read and averaged: 0 = white, 1 = pial.")  # fmt: skip
    add_device_arg(vol)

    data = p.add_argument_group("data and threshold")
    data.add_argument("-brick", nargs="+", default=["0"], metavar="SEL",
                      help="Sub-brick(s) to colour: index, label, or auto (the first t, else "
                      "z, else F statistic, else #0). Several -> one figure each.")  # fmt: skip
    data.add_argument("-thr_brick", default=None, metavar="SEL",
                      help="Sub-brick that thresholds (default: the coloured one).")  # fmt: skip
    data.add_argument("-thr", type=float, default=None, metavar="VALUE",
                      help="Draw where the threshold brick passes VALUE (see -thr_sided).")  # fmt: skip
    data.add_argument("-pthr", type=float, default=None, metavar="P",
                      help="Threshold as a p-value, through the threshold brick's t/z/F code.")  # fmt: skip
    data.add_argument("-thr_sided", default="bi", choices=["bi", "pos", "neg", "2"],
                      help="bi: |v| >= thr, clusters split by sign; pos / neg: one tail; "
                      "2: |v|, clusters may mix signs. An F is always pos.")  # fmt: skip
    data.add_argument("-clust_alpha", type=float, default=None, metavar="A",
                      help="Keep clusters the attached SurfClustSim table passes at -pthr, "
                      "family-wise alpha A.")  # fmt: skip
    data.add_argument("-clust_area", type=float, default=None, metavar="MM2",
                      help="Keep clusters of at least MM2 mm^2 (midthickness area).")  # fmt: skip
    data.add_argument("-show_medial_wall", action="store_true",
                      help="Colour the medial wall too (outside ?h.cortex.label).")  # fmt: skip

    roi = p.add_argument_group("ROI borders (off unless -rois)")
    roi.add_argument("-rois", nargs="+", default=None, metavar="ROI",
                     help="Outline regions. Each is a FreeSurfer name looked up in the "
                     "subject's label/ (aparc, aparc.a2009s, aparc.DKTatlas, BA_exvivo, "
                     "BA_exvivo.thresh, V1_exvivo, HCPMMP1 ...: ?h.NAME[.annot|.label]) or "
                     "a file for one hemisphere (.annot, .label, .gii, .mgz); its partner "
                     "is the same name with lh/rh swapped, and a hemisphere without one "
                     "gets no outline. Labels on the subject's mesh are carried onto a "
                     "template mesh through ?h.sphere.reg.")  # fmt: skip
    roi.add_argument("-roi_labels", nargs="+", default=None, metavar="NAME",
                     help="Only these regions of -rois, by name (V1 matches V1_exvivo) or "
                     "value.")  # fmt: skip
    roi.add_argument("-roi_color", default="auto", metavar="COLOUR",
                     help="auto: the annotation's own colours on the bare folding, white "
                     "over data; annot; white; black; or #rrggbb.")  # fmt: skip
    roi.add_argument("-roi_width", type=float, default=1.0, metavar="PX",
                     help="Outline width in output pixels.")  # fmt: skip
    roi.add_argument("-roi_names", action="store_true",
                     help="Name each region where enough of it shows, in every panel.")  # fmt: skip

    look = p.add_argument_group("appearance")
    look.add_argument("-views", nargs="+", default=["lateral", "medial", "ventral"],
                      choices=list(VIEWS), help="Rows of the figure, top to bottom.")  # fmt: skip
    look.add_argument("-cmap", default=None, metavar="NAME",
                      help="Matplotlib colormap instead of the automatic choice.")  # fmt: skip
    look.add_argument("-range", nargs="+", type=float, default=None, metavar="V",
                      help="Colour window: one value = symmetric -V..V, two = LO HI.")  # fmt: skip
    look.add_argument("-alpha", type=float, default=1.0, metavar="A",
                      help="Data opacity over the underlay.")  # fmt: skip
    look.add_argument("-interp", default="linear", choices=["linear", "nearest"],
                      help="linear blends within a triangle; nearest takes the heaviest "
                      "corner (labels, parcellations).")  # fmt: skip
    look.add_argument("-outline", action="store_true",
                      help="A dark line round every drawn region.")  # fmt: skip
    look.add_argument("-width", type=int, default=1600, metavar="PX",
                      help="Figure width in pixels; the height follows the views.")  # fmt: skip
    look.add_argument("-supersample", type=int, default=2, metavar="N",
                      help="Draw N times larger and filter down (antialiasing).")  # fmt: skip
    look.add_argument("-bg", default="dark", metavar="COLOUR",
                      help="Background behind the hemispheres: dark, black, white, #rrggbb, "
                      "or transparent (an RGBA PNG of the hemispheres alone, edges "
                      "antialiased in alpha; the colour bar goes to PREFIX.colorbar.png).")  # fmt: skip
    look.add_argument("-title", default=None, help="Header title (default: input and brick).")  # fmt: skip
    look.add_argument("-plain", action="store_true",
                      help="Hemispheres (and colour bar) only: no header or caption band.")  # fmt: skip
    from fastfuncstuff.qc.record import add_qc_args

    add_qc_args(p)
    qc = next(g for g in p._action_groups if g.title == "Quality control")
    qc.add_argument("-qc_check", default="map", metavar="NAME",
                    help="With -qc: what the figure shows, in its file name "
                    "(65.surface.NN-NAME.LABEL.png) and the record.")  # fmt: skip
    qc.add_argument("-qc_step", type=int, default=1, metavar="N",
                    help="With -qc: the check's place among the surface figures (NN).")  # fmt: skip
    qc.add_argument("-caption", default=None, metavar="TEXT",
                    help="What to look for, printed under the figure.")  # fmt: skip
    args = p.parse_args(argv)
    if args.prefix is None and args.qc is None:
        p.error("give -prefix, or -qc to write into a QC folder")
    if args.input is None and args.fs_subj is None:
        p.error("give -input, -fs_subj, or both")
    if args.pthr is not None and args.thr is not None:
        p.error("-thr and -pthr both set a threshold; give one")
    if args.flat_patch is not None and len(args.flat_patch) != len(args.hemis):
        p.error(f"-flat_patch: {len(args.flat_patch)} files for {len(args.hemis)} hemispheres")
    if not all(np.isfinite(args.depth)):
        p.error("-depth must be finite")
    try:
        _background(args.bg)
    except ValueError:
        p.error(f"-bg {args.bg!r}: dark, black, white, transparent or #rrggbb")
    if args.roi_color.lower() not in ("auto", "annot") and _roi_rgb(args.roi_color) is None:
        p.error(f"-roi_color {args.roi_color!r}: auto, annot, white, black or #rrggbb")
    if args.roi_width <= 0:
        p.error("-roi_width must be > 0")
    if args.supersample < 1 or args.width < 200:
        p.error("-supersample >= 1 and -width >= 200")
    return args


def _roi_rgb(spec: str) -> tuple[int, int, int] | None:
    """A fixed outline colour, or None for auto / annot / not a colour."""
    named = {"white": (255, 255, 255), "black": (0, 0, 0)}
    if spec.lower() in named:
        return named[spec.lower()]
    if re.fullmatch(r"#?[0-9A-Fa-f]{6}", spec):
        h = spec.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return None


def _safe(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", label).strip("_") or "brick"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()

    from fastfuncstuff.qc import render as qr
    from fastfuncstuff.surface import figure as fig
    from fastfuncstuff.surface.render import Overlay, render_figure

    loaded = fig.load_inputs(args.input, args.hemis) if args.input else None
    meta = next(iter(loaded.values())).meta if isinstance(loaded, dict) else {}
    subject = args.fs_subj or meta.get("subject")
    if not subject:
        raise SystemExit("ffs_util_surfplot: the data record no subject; give -fs_subj")
    mesh = args.mesh or meta.get("mesh") or "native"
    if isinstance(loaded, str):
        mesh = args.mesh or "native"
    if "flat" in args.views and mesh != "native":
        raise SystemExit(f"ffs_util_surfplot: -views flat needs the subject's own mesh, not "
                         f"{mesh} (a patch is a cut of the native mesh)")  # fmt: skip
    hemis_wanted = list(loaded) if isinstance(loaded, dict) else args.hemis
    hemispheres = fig.load_hemispheres(subject, mesh, hemis_wanted)

    if isinstance(loaded, str):
        from fastfuncstuff.cli_utils import setup_device

        device = setup_device(args.device)
        data = fig.sample_volume_input(loaded, hemispheres, args.depth, device=device)
    else:
        data = loaded or {}
    for h, d in data.items():
        if h in hemispheres and len(d.values) != hemispheres[h].n_vertices:
            raise SystemExit(
                f"ffs_util_surfplot: {d.source} has {len(d.values)} vertices, the {mesh} "
                f"{h} mesh of {subject} {hemispheres[h].n_vertices}; give -fs_subj / -mesh"
            )

    flat = None
    if "flat" in args.views:
        from fastfuncstuff.processing.surface_projection import resolve_subject

        given = dict(zip(args.hemis, args.flat_patch or [None] * len(args.hemis), strict=True))
        sdir = resolve_subject(subject)
        try:
            flat = {h: fig.find_flat_patch(sdir, h, given.get(h)) for h in hemispheres}
        except FileNotFoundError as e:
            raise SystemExit(f"ffs_util_surfplot: {e}") from None

    bg = _background(args.bg)
    roi_sets = {}
    if args.rois:
        try:
            roi_sets = fig.load_borders(args.rois, hemispheres, subject, mesh, args.roi_labels)
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(f"ffs_util_surfplot: {e}") from None
    thr = fig.Threshold(args.thr, args.pthr, args.thr_sided, args.clust_alpha, args.clust_area)
    any_thr = args.thr is not None or args.pthr is not None
    bricks = args.brick if data else [None]
    written = []
    rec = None
    if args.qc:
        from fastfuncstuff.qc.record import QCRecord

        src = args.input[0] if args.input else str(subject)
        rec = QCRecord.for_args(args, "surface", src)
    for sel in bricks:
        overlays, shown, cut, label, n_kept, n_all = {}, [], None, "", 0, 0
        thr_same = True
        if sel is not None:
            first = next(iter(data.values()))
            k = fig.auto_brick(first) if sel == "auto" else fig.pick_brick(first, sel)
            kt = fig.pick_brick(first, args.thr_brick) if args.thr_brick is not None else k
            thr_same = kt == k
            label = first.labels[k]
            keeps = {}
            for h, d in data.items():
                if not any_thr and (args.clust_alpha or args.clust_area):
                    raise SystemExit("ffs_util_surfplot: a cluster threshold needs -thr or -pthr")
                try:
                    keeps[h], cut = fig.keep_mask(d, kt, thr, hemispheres[h],
                                                  not args.show_medial_wall)  # fmt: skip
                except ValueError as e:
                    raise SystemExit(f"ffs_util_surfplot: {e}") from None
                shown.append(d.values[keeps[h], k])
                n_kept += int(keeps[h].sum())
                n_all += len(keeps[h])
            scale = fig.colour_scale(np.concatenate(shown), args.cmap, args.range, cut, thr_same)
            for h, d in data.items():
                overlays[h] = Overlay(
                    d.values[:, k].astype(np.float64),
                    keeps[h],
                    scale.table,
                    scale.lo,
                    scale.hi,
                    alpha=args.alpha,
                    nearest=args.interp == "nearest",
                    outline=args.outline,
                )
        borders = _borders(roi_sets, args, has_data=bool(overlays))
        scenes = fig.build_scenes(
            hemispheres, args.views, args.surf, args.underlay, args.underlay_contrast,
            overlays, flat, borders,
        )  # fmt: skip
        body = render_figure(scenes, args.views, width=args.width,
                             supersample=args.supersample, background=bg)  # fmt: skip
        parts = [body if bg is None else body.convert("RGB")]
        bar = None
        if sel is not None and scale.name != "single":
            marks = []
            if cut is not None and thr_same:
                marks = [(cut, f"{cut:.3g}")]
                if scale.lo < 0:
                    marks.append((-cut, f"-{cut:.3g}"))
            note = f"{n_kept} of {n_all} vertices drawn"
            if not thr_same and cut is not None:
                note += f"; threshold {first.labels[kt]} {cut:.3g}"
            bar = qr.colorbar(scale.table, scale.lo, scale.hi, _short(label), marks=marks,
                              note=note, width=args.width, fmt="{:.3g}",
                              bar_w=min(560, int(args.width * 0.4)))  # fmt: skip
        check = args.qc_check + (f"-{_safe(label)}" if len(bricks) > 1 else "")
        if rec is not None:
            out = rec.figure_path(args.qc_step, check)
        else:
            out = Path(args.prefix)
            if len(bricks) > 1:
                out = out.with_name(f"{out.stem}.{_safe(label)}{out.suffix or '.png'}")
        if bg is None:
            # Transparent: the hemispheres alone, to lay over anything; the bar apart.
            qr.save_png(body, out)
            written.append(out)
            if bar is not None:
                qr.save_png(bar, out.with_name(f"{out.stem}.colorbar.png"))
                written.append(out.with_name(f"{out.stem}.colorbar.png"))
            continue
        if bar is not None:
            parts.append(bar)
        img = qr.vstack(parts, width=args.width) if len(parts) > 1 else parts[0]
        if not args.plain:
            src = Path(next(iter(data.values())).source).name if data else Path(subject).name
            title = args.title or (f"{src} [{label}]" if label else src)
            sub = f"{args.surf} · {mesh} mesh · {Path(str(subject)).name}"
            stats = []
            if cut is not None:
                stats.append(
                    (f"thr {cut:.3g}" + (f" (p={args.pthr:g})" if args.pthr else ""), None)
                )
            img = qr.compose(img, title, sub, stats, caption=args.caption or "",
                             width=args.width)  # fmt: skip
        qr.save_png(img, out)
        written.append(out)
        if rec is not None:
            rec.add_figure(args.qc_step, check, title if not args.plain else check, out)
            if n_all:
                rec.metric(f"{check}.drawn_frac", round(n_kept / n_all, 4), "fraction",
                           f"share of vertices drawn in {check}")  # fmt: skip
    if rec is not None:
        _merge_record(rec)
        rec.write()
    print(f"ffs_util_surfplot: wrote {', '.join(map(str, written))} "
          f"({time.perf_counter() - t0:.1f} s)")  # fmt: skip
    return 0


def _borders(roi_sets: dict, args, has_data: bool) -> dict:
    """Per-hemisphere :class:`surface.render.Borders` from the loaded label sets."""
    from fastfuncstuff.surface.render import Borders

    fixed = _roi_rgb(args.roi_color)
    use_annot = args.roi_color.lower() == "annot" or (
        args.roi_color.lower() == "auto" and not has_data
    )
    out = {}
    for h, (labels, names, colours) in roi_sets.items():
        out[h] = Borders(
            labels,
            colours if use_annot else {},
            default=fixed or (255, 255, 255),
            names=names,
            show_names=args.roi_names,
            width=args.roi_width,
        )
    return out


def _merge_record(rec) -> None:
    """Keep the other checks already recorded under this label.

    A record is one file per (tool, label), and autoproc draws several surface checks
    for one label -- each call adds its own and must not drop the others'."""
    import json

    from fastfuncstuff.qc.record import RECORDS_DIR, Metric

    path = rec.qc_dir / RECORDS_DIR / f"{rec.order:02d}.surface.{rec.label}.json"
    if not path.is_file():
        return
    try:
        old = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    mine = {f["check"] for f in rec.figures}
    rec.figures[:0] = [f for f in old.get("figures", []) if f.get("check") not in mine]
    for name, m in old.get("metrics", {}).items():
        if name not in rec.metrics:
            rec.metrics[name] = Metric(m.get("value"), m.get("unit", ""), m.get("desc", ""),
                                       m.get("warn"))  # fmt: skip


def _short(label: str, n: int = 12) -> str:
    return label if len(label) <= n else label[: n - 1] + "…"


if __name__ == "__main__":
    raise SystemExit(main())
