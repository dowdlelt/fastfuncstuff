#!/usr/bin/env python3
"""ffs_connfield -- connective-field models on the cortical surface (Haak et al. 2013).

Each target vertex is modelled as a Gaussian pool of a source region's activity,
the Gaussian laid along the source cortex. The fitted centre and size say where in
the source a target vertex draws from and over how many mm; with a pRF map of the
source, the centre carries its visual-field position over to the target, so
retinotopy can be read from data without a mapping stimulus.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter

_EPILOG = """\
examples:
  # V1 -> V2/V3 on fmriprep-style per-hemisphere surface runs (partners found by name)
  ffs_connfield -input run-0{1,2,3}.lh.func.gii -prefix cf/sub01 \\
      -source lh.ROIs_V1-4.mgz -source_label 1 \\
      -target lh.ROIs_V1-4.mgz -target_label 2 3

  # Inherit the V1 pRF map: positions, eccentricity, angle and a CF-implied pRF size
  ffs_connfield ... -source_prf x=lh.x.mgz y=lh.y.mgz sigma=lh.sigma.mgz weight=lh.vexpl.mgz

  # Volumes already in register with a FreeSurfer subject: sample the ribbon first
  ffs_connfield -input rest_run-0*.nii.gz -fs_subj sub01 -prefix cf/rest \\
      -source V1_exvivo.thresh -target cortex

outputs (one .lh / .rh GIfTI pair per map, zero outside the targets):
  {prefix}_r          correlation of the target with its best pooled source
  {prefix}_sigma      CF size, mm of source cortex (refined between grid sizes)
  {prefix}_centre     the source vertex the CF is centred on (that hemisphere's numbering)
  {prefix}_gain       regression gain of the target on its pooled source
  {prefix}_cv_r2      held-out R^2 (-cv), the honest measure of fit; r is optimistic
  {prefix}_cv_r       held-out correlation
  with -source_prf:   _x _y _ecc _angle (degrees, atan2(y, x)) and _prf_sigma
  {prefix}_profile    with -save_profile: best r at every grid size, one column each

notes:
  * Shared noise inflates CF size. Global signal, motion and physiology are common
    to the whole source, and a large Gaussian averages it best, so sizes grow and
    centres blur when the data are not cleaned. Compare -cv_r2 between denoising
    choices rather than trusting r.
  * r is the maximum over every candidate and is optimistic: with thousands of
    centres some correlation is always found. -cv_r2 above zero is the referee.
  * A CF centre is only searched in the target's own hemisphere unless -cross_hemi.
"""


def create_parser():
    from fastfuncstuff.cli_utils import (
        add_device_arg,
        add_hemi_pairing_args,
        add_ribbon_sampling_args,
        add_verbose_arg,
    )

    parser = FfsArgumentParser(
        description="ffs_connfield - connective-field models: target vertices as Gaussian "
        "pools of a source region, laid along the cortex.",
        epilog=_EPILOG,
        formatter_class=FfsHelpFormatter,
    )
    req = parser.add_argument_group("required arguments")
    req.add_argument(
        "-input", nargs="+", required=True, help="Surface (GIfTI) runs, or volumes with -fs_subj"
    )
    req.add_argument("-prefix", required=True, help="Output prefix")
    req.add_argument(
        "-source",
        required=True,
        metavar="SPEC",
        help="Source region: a label/annot/mgz/gii per hemisphere (lh.X found from rh.X and "
        "back), one file on the merged mesh, a name in the subject's label/ with -fs_subj, "
        "or 'cortex' for every masked vertex (whole-cortex fits: the target then defaults "
        "to the whole cortex too, each vertex barred from its own neighbourhood)",
    )
    roi = parser.add_argument_group("regions")
    roi.add_argument(
        "-source_label",
        nargs="+",
        default=None,
        metavar="L",
        help="Keep only these values (or annot names) of -source. Default: every nonzero",
    )
    roi.add_argument(
        "-target",
        default=None,
        metavar="SPEC",
        help="Target region, as -source; 'cortex' for every masked vertex outside the "
        "source (all of them when -source is cortex). Default: cortex",
    )
    roi.add_argument("-target_label", nargs="+", default=None, metavar="L", help="As -source_label")
    roi.add_argument(
        "-target_volume",
        default=None,
        metavar="DSET",
        help="Subcortical targets beside the cortex: a label volume (aseg.mgz, a mask) in "
        "-input's space. Its voxels' time series in the -input volumes (with -fs_subj) are "
        "fitted against the cortical source, each scored against its own hemisphere's "
        "source (that of its nearest cortical vertex; any with -cross_hemi). Maps go to "
        "{prefix}_volume.nii.gz, one labelled brick per map",
    )
    roi.add_argument(
        "-target_volume_label",
        nargs="+",
        type=int,
        default=None,
        metavar="L",
        help="Keep only these values of -target_volume (aseg: 10 49 thalamus, 17 53 "
        "hippocampus). Default: every nonzero",
    )
    roi.add_argument(
        "-depths",
        nargs="+",
        default=None,
        metavar="D",
        help="Laminar CFs: fit every target vertex at each cortical depth. -input names one "
        "depth's files (ffs_nwarp -surf_depth_combine none writes PREFIX...depth-0.30.func.gii); "
        "'all' finds every depth-* sibling of each run, or list the tags (0.10 0.50 0.90). "
        "The source is pooled at -source_depth and the target set grows by the number of "
        "depths -- one fit, one heat operator. Every map is written per depth: "
        "{prefix}_<map>.depth-<D>.{lh,rh}.func.gii",
    )
    roi.add_argument(
        "-source_depth",
        default="mean",
        metavar="D",
        help="With -depths: the source's depth tag, or 'mean' for the average of the depths "
        "(the ribbon mean, the source's best SNR)",
    )
    roi.add_argument(
        "-mask",
        default=None,
        help="Vertex mask; vertices outside it are neither source nor target. Default: the "
        "sampled ribbon's coverage mask when there is one",
    )
    roi.add_argument(
        "-source_prf",
        nargs="+",
        default=None,
        metavar="KEY=FILE",
        help="Source pRF maps to inherit: x= and y= (degrees) are required; sigma= adds the "
        "CF-implied pRF size; weight= (e.g. variance explained) down-weights unreliable "
        "source vertices in the average",
    )
    model = parser.add_argument_group("model")
    model.add_argument(
        "-sigma_range",
        nargs=3,
        type=float,
        default=[0.5, 20.0, 20],
        metavar=("LO", "HI", "N"),
        help="CF sizes searched, mm, log-spaced. The low end is about one vertex of a "
        "FreeSurfer mesh; raise HI for areas far up the hierarchy",
    )
    model.add_argument(
        "-polort",
        type=int,
        default=None,
        help="Legendre drift order per run. Default: 1 + floor(run duration / 150 s)",
    )
    model.add_argument(
        "-tr",
        type=float,
        default=None,
        help="TR in seconds, for the default -polort. Default: the input metadata",
    )
    model.add_argument(
        "-cv",
        choices=["loro", "halves", "none"],
        default="loro",
        help="Held-out evaluation: leave-one-run-out, odd/even halves, or none. Each fold "
        "is a full refit",
    )
    model.add_argument(
        "-cross_hemi",
        action="store_true",
        help="Let a CF centre sit in either hemisphere's source (off: same hemisphere only)",
    )
    model.add_argument(
        "-save_profile", action="store_true", help="Also write the r-by-size profile"
    )
    model.add_argument(
        "-conditions",
        default=None,
        metavar="FILE",
        help="Compare conditions within this dataset: a text file of one row per BOLD "
        "volume, all runs end to end, and one column per factor (e.g. stimulus "
        "category and the question asked). Positive integers name a factor's levels, "
        "0 leaves the volume out of that factor; an optional first line of names "
        "labels the columns (default cond, or f1, f2, ...). Labels mark the BOLD "
        "volumes as given, so shift them for the hemodynamic lag yourself (a block's "
        "response starts ~5 s after its onset). Every level gets its own CF, pooled "
        "over the other factors, and every pair of levels is compared. Writes "
        "<factor><level>_r/_sigma (and _x/_y with -prf), and per pair <factor>_<a>v<b>_ "
        "log_sigma_ratio, centre_shift, r_change with p_sigma, p_shift, p_r; with three "
        "or more levels also <factor>_any_p_sigma/_p_shift/_p_r (do the levels differ "
        "at all). Pair p-values are not corrected across pairs",
    )
    model.add_argument(
        "-condition_test",
        choices=("permutation", "runs"),
        default="permutation",
        help="How -conditions are tested.  permutation: shuffle a factor's labels "
        "between blocks (same-label stretches within a run) and refit; blocks trade "
        "only with blocks at the same levels of the other factors. When the design "
        "allows no more than -condition_perms relabellings, every one is used (exact). "
        "runs: each run fitted alone per level, runs as samples (Welch t, Hotelling "
        "T^2 on the centres, ANOVA) -- for levels that fill whole runs, where too few "
        "blocks exist to permute (3 runs vs 3 cannot reach p < 0.1)",
    )
    model.add_argument(
        "-condition_perms",
        type=int,
        default=200,
        metavar="N",
        help="Block-label permutations for -conditions; the smallest p is 1/(N+1)",
    )
    model.add_argument(
        "-condition_exchange",
        choices=("blocks", "position"),
        default="blocks",
        help="What the -conditions null may swap.  blocks: any block with any other "
        "(within the other factors' levels).  position: only blocks at the same "
        "position within their runs -- exact when every run shows the same stimulus "
        "sequence (the free shuffle also mixes stimulus content and turns "
        "conservative); needs two levels at some position",
    )
    model.add_argument(
        "-cross_run",
        action="store_true",
        help="Also fit each target run against the NEXT run's source (runs rotated by one): "
        "only what the stimulus drives survives a change of run, so xrun_r is the "
        "stimulus-locked coupling and r - xrun_r what is shared within a run beyond it. "
        "Needs runs of equal length showing the same stimulus sequence (not checked). "
        "Writes xrun_r, xrun_sigma and xrun_shift (mm between the two fits' centres)",
    )
    model.add_argument(
        "-pooling",
        choices=("auto", "geodesic", "heat"),
        default="auto",
        help="How a centre pools its source.  geodesic: Gaussian of exact mesh distance "
        "(Haak 2013), needs the source-by-source distance matrix.  heat: every centre at "
        "once by diffusion along the mesh, nothing source-by-source -- a whole hemisphere "
        "as source.  auto: geodesic while the matrix fits in 2 GB (~23k source vertices)",
    )
    model.add_argument(
        "-exclude_radius",
        type=float,
        default=None,
        metavar="MM",
        help="Bar each target from centres nearer than MM + 3 sigma, straight-line through "
        "the volume (the data's own blur and shared voxels across a sulcus would "
        "otherwise make a vertex's neighbourhood its best CF).  Needs heat pooling.  "
        "Default: 10 when source and target overlap, else 0",
    )
    fig = parser.add_argument_group("figures")
    fig.add_argument(
        "-figures",
        default=None,
        metavar="FS_SUBJ",
        help="Draw the maps on this FreeSurfer subject's sphere with ffs_util_prfplot "
        "({prefix}_maps.png): angle, eccentricity, held-out R2 and CF size with -source_prf, "
        "else CF size and R2",
    )
    fig.add_argument(
        "-figure_rois",
        nargs="+",
        default=None,
        help="ROI borders for the figure. Default: the -source and -target files",
    )
    fig.add_argument(
        "-figure_r2_min",
        type=float,
        default=5.0,
        metavar="PCT",
        help="Colour only vertices with held-out R2 at or above this (percent)",
    )
    proc = parser.add_argument_group("processing")
    add_device_arg(proc)
    add_verbose_arg(proc, default=1)
    surf = parser.add_argument_group("surface input")
    add_ribbon_sampling_args(surf, tool="the connective-field fit")
    add_hemi_pairing_args(surf, tool="the connective-field fit")
    return parser


def _select(values: np.ndarray, names: dict[int, str], wanted: list[str] | None) -> np.ndarray:
    if not wanted:
        return values > 0
    keep = []
    by_name = {v.lower(): k for k, v in names.items()}
    for w in wanted:
        if w.lstrip("-").isdigit():
            keep.append(int(w))
        elif w.lower() in by_name:
            keep.append(by_name[w.lower()])
        else:
            raise ValueError(f"label {w!r} not found (have: {', '.join(names.values()) or 'ints'})")
    return np.isin(values, keep)


def _region(spec: str, labels: list[str] | None, sample, subject: str | None) -> np.ndarray:
    from fastfuncstuff.processing.ribbon_sample import load_merged_vertex_map
    from fastfuncstuff.surface.labels import read_labels

    path = spec
    if not os.path.exists(spec) and subject:
        from fastfuncstuff.processing.surface_projection import resolve_subject
        from fastfuncstuff.surface.labels import roi_files

        found = roi_files([spec], "lh", resolve_subject(subject))
        if not found:
            raise FileNotFoundError(f"{spec}: no such file, nor lh.{spec} in {subject}/label")
        path = found[0]
    values = load_merged_vertex_map(path, sample, labels=True)
    names = {}
    if path.endswith(".annot"):
        names = read_labels(path)[1]
    return _select(values, names, labels)


def _depth_siblings(inputs: list[str], wanted: list[str]) -> dict[str, list[str]]:
    """``{depth tag: runs}``: each input's files at the other depths.

    Read from what the projector recorded in each file (its ``depth`` and the run's
    ``depths``), and named by its own :func:`depth_path`, not guessed from names.
    """
    from fastfuncstuff.io.gifti import gifti_header
    from fastfuncstuff.processing.surface_projection import depth_path

    per_run = []
    for path in inputs:
        meta = gifti_header(path).meta
        if "depth" not in meta or "depths" not in meta:
            raise ValueError(f"-depths: {path} is not one depth of a per-depth projection "
                             "(ffs_nwarp -surf -surf_depth_combine none)")  # fmt: skip
        own = depth_path("", float(meta["depth"]))
        if not path.endswith(own):
            raise ValueError(f"-depths: {path} is not named as its depth {meta['depth']}")
        stem = path[: -len(own)]
        found = {f"{float(f):.2f}": depth_path(stem, float(f)) for f in meta["depths"].split()}
        per_run.append({t: p for t, p in found.items() if os.path.exists(p)})
    common = set.intersection(*(set(f) for f in per_run))
    tags = sorted(common, key=float) if wanted == ["all"] else [f"{float(w):.2f}" for w in wanted]
    missing = [t for t in tags if t not in common]
    if missing:
        raise ValueError(f"-depths: depth {missing[0]} missing for some run (found "
                         f"{sorted(common, key=float)})")  # fmt: skip
    if not tags:
        raise ValueError("-depths: no depth found in every run")
    return {t: [f[t] for f in per_run] for t in tags}


def _read_conditions(path: str) -> tuple[np.ndarray, list[str] | None]:
    """Condition labels, (T,) or (T, n_factors), and the column names if a first line
    of non-numbers gives them."""
    with open(path) as fh:
        lines = [ln.split() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    names = None
    try:
        float(lines[0][0])
    except ValueError:
        names, lines = lines[0], lines[1:]
    labels = np.array([[float(v) for v in ln] for ln in lines])
    if np.any(labels != np.round(labels)):
        raise SystemExit(f"ffs_connfield: -conditions {path}: labels must be integers")
    labels = labels.astype(np.int64)
    if names is not None and len(names) != labels.shape[1]:
        raise SystemExit(f"ffs_connfield: -conditions {path}: {len(names)} names, "
                         f"{labels.shape[1]} columns")  # fmt: skip
    return (labels[:, 0] if labels.shape[1] == 1 else labels), names


def _volume_targets(inputs: list[str], spec: str, labels: list[int] | None):
    """Time series of the labelled voxels of the ``inputs`` volumes, and where they are.

    The label volume may sit on any grid in the same space (aseg at 1 mm under 2 mm
    BOLD): each BOLD voxel takes the label nearest its centre.
    """
    import nibabel as nib
    from nibabel.affines import apply_affine
    from nibabel.spatialimages import SpatialImage

    from fastfuncstuff.io.afni import load_nifti

    first = load_nifti(inputs[0])
    shape, affine = first.shape[:3], first.affine
    lab_img = nib.load(spec) if spec.endswith((".mgz", ".mgh")) else load_nifti(spec)
    assert isinstance(lab_img, SpatialImage)
    lab = np.asarray(lab_img.dataobj)
    lab = lab[..., 0] if lab.ndim == 4 else lab
    ijk = np.indices(shape).reshape(3, -1).T
    world = apply_affine(affine, ijk)
    at = np.rint(apply_affine(np.linalg.inv(lab_img.affine), world)).astype(np.int64)
    inside = np.all((at >= 0) & (at < np.array(lab.shape)), axis=1)
    values = np.zeros(len(ijk), lab.dtype)
    values[inside] = lab[tuple(at[inside].T)]
    keep = np.isin(values, labels) if labels else values != 0
    flat = np.flatnonzero(keep)
    series = []
    for path in inputs:
        img = load_nifti(path)
        if img.shape[:3] != shape or not np.allclose(img.affine, affine, atol=1e-3):
            raise ValueError(f"{path}: not on {inputs[0]}'s grid")
        # C order, as ``ijk`` above: voxel k of the flat index is ijk[k].
        data = np.asarray(img.dataobj, np.float32).reshape(-1, img.shape[3])
        series.append(data[flat])
    return np.concatenate(series, 1), flat, world[flat], (shape, affine, first.header)


def _save_volume_bucket(path: str, maps: dict, flat: np.ndarray, grid) -> None:
    """The subcortical targets' maps as one labelled bucket on the input grid."""
    from fastfuncstuff.io.afni import save_nifti

    shape, affine, header = grid
    names = [k for k in maps if len(maps[k])]
    if "angle" in maps:
        maps = {**maps, "angle": np.mod(maps["angle"], 360.0)}
    out = np.zeros((int(np.prod(shape)), len(names)), np.float32)
    for k, name in enumerate(names):
        out[flat, k] = np.nan_to_num(np.asarray(maps[name], np.float64))
    save_nifti(out.reshape(*shape, len(names)), path, affine=affine,
               brick_labels=names)  # fmt: skip


def _output_meta(sample, run_meta: dict[str, str], out_dir: Path) -> dict[str, str]:
    """The merged-mesh metadata of the runs, with geometry pointers valid from ``out_dir``."""
    from fastfuncstuff.processing.ribbon_sample import MERGED_HEMIS_KEY

    run_dir = Path(sample.runs[0]).resolve().parent
    bounds = []
    for part in sample.hemis:
        part = dict(part)
        if part.get("geometry"):
            part["geometry"] = os.path.relpath(run_dir / part["geometry"], out_dir.resolve())
        bounds.append(part)
    keep = ("mesh_fingerprint", "space", "subject")
    meta = {k: v for k, v in run_meta.items() if k in keep}
    meta[MERGED_HEMIS_KEY] = json.dumps(bounds)
    return meta


def main(argv: list[str] | None = None) -> int:
    import torch

    from fastfuncstuff.cli_utils import (
        pair_hemisphere_inputs,
        parse_prefix,
        remove_hemi_merge,
        sample_input_to_ribbon,
        setup_device,
        split_ribbon_outputs,
    )
    from fastfuncstuff.design.builder import legendre_polynomials
    from fastfuncstuff.design.polort import auto_polort
    from fastfuncstuff.design.prf import project_nuisance_per_run
    from fastfuncstuff.io.gifti import (
        gifti_header,
        load_gifti_data,
        load_gifti_surface,
        save_gifti_data,
    )
    from fastfuncstuff.processing.ribbon_sample import load_merged_vertex_map
    from fastfuncstuff.surface.geodesic import roi_distances
    from fastfuncstuff.topography.connective_field import (
        TRUNCATE_SIGMAS,
        cross_validate_connective_fields,
        fit_connective_fields,
        fit_gains,
        inherit_source_maps,
        inherited_prf_size,
        run_folds,
    )

    parser = create_parser()
    args = parser.parse_args(argv)
    verb = args.verb
    t_start = time.time()
    stem = parse_prefix(args.prefix).stem
    out_dir = Path(stem).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    lo, hi, n_sig = args.sigma_range
    if not (0 < lo < hi) or n_sig < 1:
        parser.error("-sigma_range needs 0 < LO < HI and N >= 1")
    sigmas = np.geomspace(lo, hi, int(n_sig))
    prf_maps = {}
    for item in args.source_prf or []:
        key, _, path = item.partition("=")
        if key not in ("x", "y", "sigma", "weight") or not path:
            parser.error(f"-source_prf {item!r}: expected x=, y=, sigma= or weight=FILE")
        prf_maps[key] = path
    if prf_maps and not {"x", "y"} <= set(prf_maps):
        parser.error("-source_prf needs both x= and y=")

    # tf32 off: neighbouring centres differ in r by less than TF32's rounding, which
    # would make the chosen centre jitter between them.
    device = setup_device(args.device, tf32=False)
    inputs, depth_runs = list(args.input), None
    if args.depths:
        if args.fs_subj or args.target_volume:
            parser.error("-depths reads per-depth surface runs (ffs_nwarp -surf "
                         "-surf_depth_combine none), not -fs_subj or -target_volume")  # fmt: skip
        try:
            depth_runs = _depth_siblings(inputs, args.depths)
        except ValueError as error:
            parser.error(str(error))
        if args.source_depth != "mean":
            try:
                args.source_depth = f"{float(args.source_depth):.2f}"
            except ValueError:
                parser.error(f"-source_depth {args.source_depth}: a depth or 'mean'")
        if args.source_depth != "mean" and args.source_depth not in depth_runs:
            parser.error(f"-source_depth {args.source_depth}: not one of {list(depth_runs)}")
        inputs = depth_runs[next(iter(depth_runs))]
    sample = sample_input_to_ribbon(args, parser, inputs, stem, device=device)
    merged_here = False
    if sample is None:
        sample = pair_hemisphere_inputs(args, parser, inputs, stem, mask=args.mask)
        merged_here = sample is not None and not args.hemi_dir
    if sample is None:
        parser.error("-input must be surface runs on a merged mesh: per-hemisphere GIfTI "
                     "(partners found by name), or volumes with -fs_subj")  # fmt: skip
    if not sample.geometry:
        parser.error("no mesh found beside the surface runs: their metadata must name a geometry")

    try:
        vertices, faces, _ = load_gifti_surface(sample.geometry)
        run_meta = gifti_header(sample.runs[0]).meta
        series = [np.asarray(load_gifti_data(run)[0], np.float32) for run in sample.runs]
        n_vertices = series[0].shape[0]
        lengths = [s.shape[1] for s in series]
        run_starts = list(np.cumsum([0, *lengths[:-1]]))
        data = np.concatenate(series, axis=1)
        del series
        depth_data, depth_samples = None, []
        if depth_runs:
            import argparse

            depth_data = {}
            for tag, files in depth_runs.items():
                if files == inputs:
                    depth_data[tag] = data
                    continue
                a = argparse.Namespace(**vars(args))
                a.hemi_dir = os.path.join(args.hemi_dir, f"depth-{tag}") if args.hemi_dir else None
                smp = pair_hemisphere_inputs(
                    a, parser, files, f"{stem}.depth-{tag}", mask=args.mask
                )
                if smp is None:
                    parser.error(f"-depths: depth {tag}'s runs did not pair as -input's did")
                if not args.hemi_dir:
                    depth_samples.append(smp)
                depth_data[tag] = np.concatenate(
                    [np.asarray(load_gifti_data(r)[0], np.float32) for r in smp.runs], axis=1
                )
                if depth_data[tag].shape != data.shape:
                    parser.error(f"-depths: depth {tag} is {depth_data[tag].shape}, "
                                 f"-input {data.shape}")  # fmt: skip
            if args.source_depth == "mean":
                acc = np.zeros_like(data)
                for dd in depth_data.values():
                    acc += dd
                data = acc / len(depth_data)
            else:
                data = depth_data[args.source_depth]

        mask = np.ones(n_vertices, bool)
        mask_spec = args.mask or sample.mask
        if mask_spec:
            mask &= load_merged_vertex_map(mask_spec, sample) > 0
        # A constant vertex correlates as 0/0; it must never be a source or a target.
        mask &= data.std(1) > 0
        for dd in (depth_data or {}).values():
            mask &= dd.std(1) > 0
        if args.source == "cortex":
            source = mask.copy()
        else:
            source = _region(args.source, args.source_label, sample, args.fs_subj) & mask
        if args.target in (None, "cortex") and args.source == "cortex":
            target = mask.copy()
        elif args.target in (None, "cortex"):
            target = mask & ~source
        else:
            target = _region(args.target, args.target_label, sample, args.fs_subj) & mask & ~source
        prf = {k: load_merged_vertex_map(p, sample) for k, p in prf_maps.items()}
        vol = None
        if args.target_volume:
            if not args.fs_subj:
                parser.error("-target_volume needs volume -input sampled with -fs_subj")
            vol_ts, vol_flat, vol_world, vol_grid = _volume_targets(
                args.input, args.target_volume, args.target_volume_label
            )
            if vol_ts.shape[1] != data.shape[1]:
                parser.error(
                    f"-target_volume: {vol_ts.shape[1]} timepoints, the runs {data.shape[1]}"
                )
            live = vol_ts.std(1) > 0
            vol = (vol_ts[live], vol_flat[live], vol_world[live], vol_grid)
            if not live.any():
                parser.error("-target_volume: no labelled voxel with signal in -input")
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    s_idx, t_idx = np.flatnonzero(source), np.flatnonzero(target)
    if len(s_idx) == 0 or len(t_idx) == 0:
        parser.error(f"empty region: {len(s_idx)} source and {len(t_idx)} target vertices")

    hemi_of = np.zeros(n_vertices, np.int64)
    for k, part in enumerate(sample.hemis):
        hemi_of[int(part["start"]) : int(part["stop"])] = k
    s_group = None if args.cross_hemi else hemi_of[s_idx]
    t_group = None if args.cross_hemi else hemi_of[t_idx]
    n_vol = 0 if vol is None else len(vol[0])
    t_pos = vertices[t_idx]
    n_dep = len(depth_data) if depth_data else 1
    if n_dep > 1:  # every target vertex once per depth, depth-major
        t_pos = np.tile(t_pos, (n_dep, 1))
        t_group = None if t_group is None else np.tile(t_group, n_dep)
    if vol is not None:
        from scipy.spatial import KDTree

        # A subcortical voxel belongs to the hemisphere of the cortex nearest it.
        cortex = np.flatnonzero(mask)
        _, near = KDTree(vertices[cortex]).query(vol[2])
        if t_group is not None:
            t_group = np.r_[t_group, hemi_of[cortex[near]]]
        t_pos = np.r_[t_pos, vol[2]]
        data = np.concatenate([data, vol[0]], 0)
        if verb:
            print(f"[ffs_connfield] {n_vol} subcortical target voxels from {args.target_volume}")
    if verb:
        print(f"[ffs_connfield] {len(s_idx)} source, {len(t_idx)} target vertices, "
              f"{len(lengths)} run(s), {sum(lengths)} timepoints, {len(sigmas)} sizes "
              f"{lo:g}-{hi:g} mm, device {device}")  # fmt: skip
        if depth_data:
            print(f"  {n_dep} depths ({', '.join(depth_data)}) per target; source at "
                  f"{args.source_depth}")  # fmt: skip

    # Drift out run by run, before anything is compared across runs or folds.
    tr = args.tr or float(run_meta.get("TR_seconds", 0) or 0)
    nuisance = []
    for n in lengths:
        order = args.polort
        if order is None:
            order = auto_polort(n * tr) if tr > 0 else 2
        nuisance.append(torch.as_tensor(legendre_polynomials(n, order), dtype=torch.float32))
    same = np.array_equal(s_idx, t_idx)  # whole-cortex: one copy serves both roles
    vol_rows = n_vertices + np.arange(n_vol)
    rows = np.r_[s_idx, vol_rows] if same else np.r_[s_idx, t_idx, vol_rows]
    if depth_data:
        data = np.concatenate([data[s_idx], *(dd[t_idx] for dd in depth_data.values())], 0)
        depth_tags = list(depth_data)
        del depth_data
        same, rows = False, np.arange(len(data))
    # Projected block by block into one device array: the whole cortex is ~2 GB and
    # a one-shot projection would hold the input, its transpose and the result.
    projected = torch.empty((len(rows), data.shape[1]), dtype=torch.float32, device=device)
    nuisance = [q.to(device) for q in nuisance]
    for r0 in range(0, len(rows), 32768):
        block = torch.as_tensor(data[rows[r0 : r0 + 32768]]).to(device)
        projected[r0 : r0 + len(block)] = project_nuisance_per_run(block, nuisance, run_starts)
    del data, block
    src_ts = projected[: len(s_idx)]
    if same:
        tgt_ts = projected if n_vol else src_ts
    else:
        tgt_ts = projected[len(s_idx) :]

    overlap = bool(np.intersect1d(s_idx, t_idx).size)
    exclude = args.exclude_radius if args.exclude_radius is not None else (10.0 if overlap else 0.0)
    pooling = args.pooling
    if pooling == "auto":
        pooling = "heat" if (exclude > 0 or 4 * len(s_idx) ** 2 > 2 * 1024**3) else "geodesic"
    if pooling == "geodesic" and exclude > 0:
        parser.error("-exclude_radius (and overlapping source and target) need -pooling heat")
    t0 = time.time()
    if pooling == "heat":
        from fastfuncstuff.topography.heat_pooling import HeatPooling

        distances = HeatPooling(vertices, faces, s_idx, sigmas, device=device)
    else:
        distances = roi_distances(vertices, faces, s_idx, limit=TRUNCATE_SIGMAS * hi)
        if verb:
            print(f"  geodesic distances across the source: {time.time() - t0:.1f} s")
    if verb and pooling == "heat":
        print("  heat pooling over the mesh"
              + (f", targets barred within {exclude:g} mm + 3 sigma" if exclude else ""))  # fmt: skip

    kw = {"source_group": s_group, "target_group": t_group, "exclude_radius": exclude,
          "target_positions": t_pos if exclude else None}  # fmt: skip
    fit = fit_connective_fields(
        src_ts, tgt_ts, distances, sigmas, device=device, verbose=verb > 0, **kw
    )
    gain = fit_gains(src_ts, tgt_ts, distances, fit.centre, fit.sigma, device=device)
    xrun = None
    if args.cross_run:
        if len(lengths) < 2 or len(set(lengths)) != 1:
            parser.error("-cross_run needs two or more runs of equal length")
        # Rolling the target by one run pairs target run k with source run k+1; the
        # source, and so its bound pooling levels, is unchanged.
        tgt_x = torch.roll(tgt_ts, shifts=int(lengths[0]), dims=1)
        xrun = fit_connective_fields(
            src_ts, tgt_x, distances, sigmas, device=device, verbose=verb > 0, **kw
        )
        del tgt_x

    maps: dict[str, np.ndarray] = {
        "r": fit.r,
        "sigma": fit.sigma,
        "gain": gain,
    }
    if args.conditions:
        from fastfuncstuff.topography.connective_field import compare_conditions

        labels, names = _read_conditions(args.conditions)
        if len(labels) != sum(lengths):
            parser.error(f"-conditions: {len(labels)} rows, the runs {sum(lengths)} volumes")
        try:
            factors = compare_conditions(src_ts, tgt_ts, distances, sigmas, labels, run_starts,
                                         vertices[s_idx], names=names,
                                         n_perm=args.condition_perms,
                                         exchange=args.condition_exchange,
                                         test=args.condition_test,
                                         device=device, verbose=verb > 0, **kw)  # fmt: skip
        except ValueError as error:
            parser.error(f"-conditions: {error}")
        w = prf["weight"][s_idx] if prf and "weight" in prf else None
        for fc in factors:
            for lv, cf in zip(fc.levels, fc.fits, strict=True):
                maps[f"{fc.name}{lv}_r"], maps[f"{fc.name}{lv}_sigma"] = cf.r, cf.sigma
                if prf:
                    xy = inherit_source_maps(np.c_[prf["x"][s_idx], prf["y"][s_idx]], distances,
                                             cf.centre, cf.sigma, w)  # fmt: skip
                    maps[f"{fc.name}{lv}_x"], maps[f"{fc.name}{lv}_y"] = xy[:, 0], xy[:, 1]
            for k, (a, b) in enumerate(fc.pairs):
                tag = f"{fc.name}_{a}v{b}"
                maps |= {f"{tag}_log_sigma_ratio": fc.log_sigma_ratio[k],
                         f"{tag}_centre_shift": fc.centre_shift[k],
                         f"{tag}_r_change": fc.r_change[k], f"{tag}_p_sigma": fc.p_sigma[k],
                         f"{tag}_p_shift": fc.p_shift[k], f"{tag}_p_r": fc.p_r[k]}  # fmt: skip
            if fc.p_any_sigma is not None:
                maps |= {f"{fc.name}_any_p_sigma": fc.p_any_sigma,
                         f"{fc.name}_any_p_shift": fc.p_any_shift,
                         f"{fc.name}_any_p_r": fc.p_any_r}  # fmt: skip
            if fc.min_p > 0.05:
                print(f"[ffs_connfield] WARNING: factor {fc.name!r} allows only {fc.n_null} "
                      f"relabellings, so no p can fall below {fc.min_p:.3g}; with levels "
                      "that fill whole runs, try -condition_test runs", file=sys.stderr)  # fmt: skip
            if verb:
                how = {"exact": f"all {fc.n_null} relabellings",
                       "permutation": f"{fc.n_null} permutations",
                       "runs": "run replicates"}[fc.test]  # fmt: skip
                for k, (a, b) in enumerate(fc.pairs):
                    p = fc.p_sigma[k]
                    print(f"  {fc.name} {a} vs {b}: {int(np.sum(p <= 0.05))} of "
                          f"{int(np.isfinite(p).sum())} targets with p_sigma <= 0.05 ({how})")  # fmt: skip
    if xrun is not None:
        both = (fit.centre >= 0) & (xrun.centre >= 0)
        pos = vertices[s_idx]
        shift = np.full(len(fit.r), np.nan)
        shift[both] = np.linalg.norm(pos[fit.centre[both]] - pos[xrun.centre[both]], axis=1)
        maps |= {"xrun_r": xrun.r, "xrun_sigma": xrun.sigma, "xrun_shift": shift}
        if verb:
            ok = np.isfinite(fit.r) & np.isfinite(xrun.r)
            print(f"  cross-run: median r {np.median(xrun.r[ok]):.3f} (within-run "
                  f"{np.median(fit.r[ok]):.3f}), median centre shift "
                  f"{np.nanmedian(shift):.1f} mm")  # fmt: skip
    folds = run_folds(run_starts, sum(lengths), args.cv)
    if folds:
        held = cross_validate_connective_fields(
            src_ts, tgt_ts, distances, sigmas, folds, device=device, verbose=verb > 1, **kw
        )
        maps["cv_r2"], maps["cv_r"] = held.r2, held.r
    elif args.cv != "none" and verb:
        print("  -cv skipped: one run gives no held-out data")

    # Centre as a vertex number of its own hemisphere's mesh, which is what any
    # viewer of the split .lh/.rh files can look up.
    centre_vertex = s_idx[np.maximum(fit.centre, 0)]
    starts = np.array([int(p["start"]) for p in sample.hemis])
    maps["centre"] = np.where(fit.centre >= 0, centre_vertex - starts[hemi_of[centre_vertex]], -1)
    if prf:
        w = prf["weight"][s_idx] if "weight" in prf else None
        xy = inherit_source_maps(
            np.c_[prf["x"][s_idx], prf["y"][s_idx]], distances, fit.centre, fit.sigma, w
        )
        maps["x"], maps["y"] = xy[:, 0], xy[:, 1]
        maps["ecc"] = np.hypot(xy[:, 0], xy[:, 1])
        maps["angle"] = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
        if "sigma" in prf:
            maps["prf_sigma"] = inherited_prf_size(
                prf["x"][s_idx], prf["y"][s_idx], prf["sigma"][s_idx], distances, fit.centre,
                fit.sigma, w,
            )  # fmt: skip

    meta = _output_meta(sample, run_meta, out_dir)
    meta["tool"] = "ffs_connfield"
    meta["source"] = args.source
    n_t = len(t_idx)
    n_cx = n_t * n_dep
    vol_maps = {k: np.asarray(v)[n_cx:] for k, v in maps.items() if k != "centre"}
    all_maps = {k: np.asarray(v)[:n_cx] for k, v in maps.items()}
    fit_r = fit.r
    profile = fit.profile[:n_cx]
    chunks = [("", slice(0, n_t))]
    if n_dep > 1:
        chunks = [(f".depth-{t}", slice(k * n_t, (k + 1) * n_t)) for k, t in enumerate(depth_tags)]
    for suffix, sl in chunks:
        maps = {k: v[sl] for k, v in all_maps.items()}
        for name, values in maps.items():
            full = np.zeros(n_vertices, np.float32)
            full[t_idx] = np.nan_to_num(np.asarray(values, np.float64), nan=0.0)
            save_gifti_data(f"{stem}_{name}{suffix}.func.gii", full, meta=meta, time_series=False)
        if args.save_profile:
            full = np.zeros((n_vertices, len(sigmas)), np.float32)
            full[t_idx] = np.nan_to_num(profile[sl], neginf=0.0)
            save_gifti_data(f"{stem}_profile{suffix}.func.gii", full, meta=meta,
                            time_series=False)  # fmt: skip
        # One labelled bucket of everything, in the names ffs_util_prfplot and the
        # viewer read (angle 0-360 counter-clockwise from the right horizontal
        # meridian, r2 a fraction): the held-out R2 is the r2, since r is optimistic.
        r2 = np.clip(maps["cv_r2"] if "cv_r2" in maps else maps["r"] ** 2, 0, None)
        bucket = {"r2": r2, "cf_sigma": maps["sigma"],
                  "cf_r": maps["r"], "cf_gain": maps["gain"]}  # fmt: skip
        if "x" in maps:
            bucket = {"angle": np.mod(maps["angle"], 360.0), "eccentricity": maps["ecc"],
                      **bucket, "x": maps["x"], "y": maps["y"]}  # fmt: skip
            if "prf_sigma" in maps:
                bucket["prf_sigma"] = maps["prf_sigma"]
        full = np.zeros((n_vertices, len(bucket)), np.float32)
        full[t_idx] = np.nan_to_num(
            np.stack([np.asarray(v, np.float64) for v in bucket.values()], 1)
        )
        save_gifti_data(f"{stem}_bucket{suffix}.func.gii", full, meta=meta, time_series=False,
                        names=list(bucket))  # fmt: skip
        if verb and n_dep > 1:
            good = np.isfinite(maps["r"])
            line = (f"  depth {suffix[7:]}: median r {np.median(maps['r'][good]):.3f}, median "
                    f"sigma {np.median(maps['sigma'][good]):.2f} mm")  # fmt: skip
            if "cv_r2" in maps:
                line += f", median held-out R2 {np.nanmedian(maps['cv_r2']):.3f}"
            print(line)
    fig_suffix = chunks[len(chunks) // 2][0]
    if vol is not None:
        _save_volume_bucket(f"{stem}_volume.nii.gz", vol_maps, vol[1], vol[3])
        if verb:
            good = np.isfinite(fit_r[n_cx:])
            print(
                f"  subcortex: median r {np.median(fit_r[n_cx:][good]):.3f} -> {stem}_volume.nii.gz"
            )
    (Path(f"{stem}_sigmas.1D")).write_text("\n".join(f"{s:.6g}" for s in sigmas) + "\n")
    split_ribbon_outputs(stem, verbose=verb > 1)
    if merged_here:
        remove_hemi_merge(sample, verbose=verb > 1)
    for smp in depth_samples:
        remove_hemi_merge(smp, verbose=verb > 1)
    if args.figures:
        from fastfuncstuff.topography.figures import render_sphere_maps

        rois = args.figure_rois or list(dict.fromkeys(
            [p for p in (args.source, args.target) if p and os.path.exists(p)]))  # fmt: skip
        shown = ["angle", "eccentricity", "r2", "cf_sigma"] if "x" in maps else ["cf_sigma", "r2"]
        png = render_sphere_maps(
            f"{stem}_bucket{fig_suffix}.lh.func.gii", args.figures, f"{stem}_maps.png", shown, rois=rois or None,
            r2_min=args.figure_r2_min, title=f"{Path(stem).name}: connective fields from {Path(args.source).name}",
        )  # fmt: skip
        if verb:
            print(f"  figure: {png}")

    if verb:
        good = np.isfinite(all_maps["r"])
        msg = (f"  median r {np.median(all_maps['r'][good]):.3f}, median sigma "
               f"{np.median(all_maps['sigma'][good]):.2f} mm")  # fmt: skip
        if "cv_r2" in maps:
            msg += f", median held-out R2 {np.nanmedian(maps['cv_r2']):.3f}"
        print(msg)
        print(
            f"[ffs_connfield] done in {time.time() - t_start:.1f} s -> {stem}_*.{{lh,rh}}.func.gii"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
