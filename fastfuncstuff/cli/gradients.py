#!/usr/bin/env python3
"""ffs_gradients -- connectivity gradients (diffusion maps) and connectopic maps.

Gradients: each row's strongest correlations, cosine affinity, diffusion-map
embedding (Margulies et al. 2016; the BrainSpace recipe), at full resolution: the
dense affinity is never formed. Connectopic mapping (-connectopic ROI): the
topography inside one region from how its voxels connect to everything outside it
(after Haak et al. 2018).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter

_EPILOG = """\
examples:
  # Cortical gradients of one subject's HCP-style runs (fsLR, full 32k resolution)
  ffs_gradients -input rfMRI_REST{1,2}_LR_Atlas.dtseries.nii -prefix sub01_grad

  # A group gradient: every subject's runs at once (each run is standardised first,
  # so the correlation is the mean over runs), then align each subject to it
  ffs_gradients -input sub*/rest*.dtseries.nii -prefix group_grad
  ffs_gradients -input sub01/rest*.dtseries.nii -prefix sub01_grad \\
      -reference group_grad.dscalar.nii

  # Connectopic maps of the left hippocampus against the rest of the grayordinates
  ffs_gradients -input rest*.dtseries.nii -prefix hipp -connectopic hippocampus_left

  # Per-hemisphere GIfTI runs, or volumes under a mask
  ffs_gradients -input run-0{1,2}.lh.func.gii -prefix grad
  ffs_gradients -input rest.nii.gz -mask gm.nii.gz -prefix grad

outputs (in the input's own form: .dscalar.nii, .lh/.rh .func.gii, or NIfTI):
  {prefix}                   gradient_1..k (diffusion coordinates; sign fixed so the
                             longer tail is positive, or to match -reference)
  {prefix}_eigenvalues.1D    eigenvalue and share of the kept total per gradient
  with -connectopic:         connectopic_1..k inside the region, zero elsewhere

notes:
  * Gradient order and sign are arbitrary between datasets when eigenvalues are close;
    compare subjects only after -reference (Procrustes rotation onto a template).
  * -keep 0.1 keeps each row's top 10% of correlations (BrainSpace's sparsity 0.9).
    Memory scales with it: B and its transpose hold 2 x 8 x n^2 x keep bytes.
"""


def create_parser():
    from fastfuncstuff.cli_utils import add_device_arg, add_hemi_pairing_args, add_verbose_arg

    parser = FfsArgumentParser(
        description="ffs_gradients - connectivity gradients and connectopic maps at full resolution",
        epilog=_EPILOG,
        formatter_class=FfsHelpFormatter,
    )
    req = parser.add_argument_group("required arguments")
    req.add_argument(
        "-input", nargs="+", required=True, help="Runs: CIFTI .dtseries.nii, GIfTI, or NIfTI"
    )
    req.add_argument("-prefix", required=True, help="Output prefix")
    g = parser.add_argument_group("gradients")
    g.add_argument("-n_components", type=int, default=10, help="Gradients (or maps) to keep")
    g.add_argument(
        "-keep",
        type=float,
        default=0.1,
        help="Fraction of each row's correlations kept before the cosine affinity",
    )
    g.add_argument(
        "-alpha", type=float, default=0.5, help="Diffusion-map anisotropy (0.5 = Fokker-Planck)"
    )
    g.add_argument(
        "-diffusion_time",
        type=float,
        default=0.0,
        help="0: scale each gradient by lambda/(1-lambda) (multiscale); t > 0: by lambda^t",
    )
    g.add_argument(
        "-reference",
        default=None,
        help="Gradients to align to (a previous output on the same rows): Procrustes rotation",
    )
    c = parser.add_argument_group("connectopic mapping")
    c.add_argument(
        "-connectopic",
        default=None,
        metavar="ROI",
        help="Map the topography inside this region (a file in the input's form, or a CIFTI "
        "structure name) from its voxels' connectivity to everything outside it",
    )
    c.add_argument("-roi_label", nargs="+", default=None, help="Values of the ROI file to use")
    c.add_argument(
        "-knn",
        type=int,
        default=None,
        help="Keep each region voxel's k most similar neighbours before the eigenmaps (default: full graph)",
    )
    perm = parser.add_argument_group("connectopic task contrasts & within-subject permutation")
    perm.add_argument(
        "-events",
        nargs="+",
        default=None,
        metavar="TSV",
        help="With -connectopic: BIDS events.tsv file(s), one per run, for task-weighted connectopic permutation testing",
    )
    perm.add_argument(
        "-contrasts_toml",
        default=None,
        metavar="TOML",
        help="ffs_reml-style [[contrasts]] TOML file (wildcards, ALLOTHERS, balance)",
    )
    perm.add_argument(
        "-contrast_sym",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="Inline ffs_reml symbolic contrast(s), e.g. 'stim_vs_nostim: +1*stim__* -1*nostim__*'",
    )
    perm.add_argument(
        "-run_groups",
        nargs="+",
        default=None,
        metavar="GROUP",
        help="Per-run group label (e.g. 'stim stim stim nostim nostim nostim') for TOML contrasts",
    )
    perm.add_argument(
        "-single_trial",
        action="store_true",
        default=False,
        help="Extract per-trial Nyström connectopic maps (*_trial_connectopic.npz) and test contrasts at the trial level",
    )
    perm.add_argument(
        "-weight_mode",
        choices=("hrf", "block"),
        default="hrf",
        help="Condition weight mode: hrf (default) or block",
    )
    perm.add_argument(
        "-keep_evoked",
        action="store_true",
        default=False,
        help="Keep mean evoked task responses (default: project out for background connectopic mapping)",
    )
    perm.add_argument(
        "-perm_mode",
        choices=("auto", "block", "shift", "run"),
        default="auto",
        help="Within-subject null for non-single-trial contrasts (default: auto)",
    )
    perm.add_argument(
        "-n_perm",
        type=int,
        default=1000,
        help="Number of permutations (default: 1000)",
    )
    perm.add_argument(
        "-max_target_dims",
        type=int,
        default=100,
        help="Target-brain SVD dimensions for connectopic permutation testing (default: 100)",
    )
    f = parser.add_argument_group("figures")
    f.add_argument(
        "-figures",
        default=None,
        metavar="FS_SUBJ",
        help="Draw each map on this FreeSurfer subject's inflated surface with "
        "ffs_util_surfplot ({prefix}_<map>.png). Surface and volume outputs; CIFTI needs "
        "fsLR meshes, not yet supported",
    )
    f.add_argument(
        "-figure_rois", nargs="+", default=None, help="ROI borders for the figures (-rois)"
    )
    f.add_argument("-figure_maps", type=int, default=3, help="How many maps to draw")
    f.add_argument(
        "-figure_views",
        nargs="+",
        default=None,
        help="Views (ffs_util_surfplot -views). Default: lateral medial for gradients, "
        "medial posterior ventral for -connectopic",
    )
    d = parser.add_argument_group("data")
    d.add_argument("-mask", default=None, help="Rows to use (required for volume input)")
    d.add_argument(
        "-polort", type=int, default=None, help="Legendre drift order per run (default auto)"
    )
    d.add_argument("-tr", type=float, default=None, help="TR (s) for the default -polort")
    proc = parser.add_argument_group("processing")
    add_device_arg(proc)
    add_verbose_arg(proc, default=1)
    add_hemi_pairing_args(parser.add_argument_group("surface input"), tool="the gradients")
    return parser


def _load_reference(path: str, series) -> np.ndarray:
    from fastfuncstuff.io.cifti import is_cifti, load_cifti

    if series.kind == "cifti" and is_cifti(path):
        return load_cifti(path).data[series.rows]
    if series.kind == "surface":
        from fastfuncstuff.io.gifti import load_gifti_data
        from fastfuncstuff.processing.ribbon_sample import hemisphere_partner

        parts = [np.asarray(load_gifti_data(hemisphere_partner(path, h["hemi"]))[0])
                 for h in series.template.hemis]  # fmt: skip
        return np.concatenate([p if p.ndim == 2 else p[:, None] for p in parts])[series.rows]
    from fastfuncstuff.io.afni import load_nifti

    img = load_nifti(path)
    a = np.asarray(img.dataobj, np.float32)
    return a.reshape(-1, a.shape[-1] if a.ndim == 4 else 1, order="F")[series.rows]


def main(argv: list[str] | None = None) -> int:
    from fastfuncstuff.cli_utils import parse_prefix, remove_hemi_merge, setup_device
    from fastfuncstuff.topography.gradients import (
        connectivity_gradients,
        eta2_similarity,
        laplacian_eigenmaps,
        orient_signs,
        procrustes_align,
    )
    from fastfuncstuff.topography.series import (
        load_row_region,
        load_row_series,
        row_groups,
        save_row_maps,
    )

    parser = create_parser()
    args = parser.parse_args(argv)
    t0 = time.time()
    stem = parse_prefix(args.prefix).stem
    if not 0 < args.keep <= 1:
        parser.error("-keep is a fraction in (0, 1]")
    device = setup_device(args.device, tf32=False)
    try:
        series = load_row_series(
            args.input, mask=args.mask, polort=args.polort, tr=args.tr, hemi_args=args,
            parser=parser, stem=stem,
        )  # fmt: skip
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    n_rows, n_time = series.data.shape
    k = args.n_components
    if args.verb:
        print(f"[ffs_gradients] {n_rows} rows ({series.kind}), {len(series.run_starts)} run(s), "
              f"{n_time} timepoints, device {device}")  # fmt: skip

    if args.connectopic:
        try:
            roi = load_row_region(args.connectopic, args.roi_label, series)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        if roi.sum() < k + 2:
            parser.error(f"the region has {int(roi.sum())} usable rows; need more than {k + 1}")
        # Each hemisphere's (or structure's) part of the region is mapped on its own:
        # mapped jointly, the first map is just which side a voxel is on.
        groups = row_groups(series)
        maps = np.zeros((int(roi.sum()), k))
        roi_rows = np.flatnonzero(roi)
        evals_all = []
        for g in np.unique(groups[roi]):
            part = roi & (groups == g)
            if part.sum() < k + 2:
                continue
            sim = eta2_similarity(
                series.data[part], series.data[~roi], device=device, verbose=args.verb > 0
            )
            got, evals = laplacian_eigenmaps(sim, k, knn=args.knn)
            maps[np.isin(roi_rows, np.flatnonzero(part))] = orient_signs(got)
            evals_all.append(evals)
        names = [f"connectopic_{i + 1}" for i in range(k)]
        written = save_row_maps(series, maps, stem, names, rows=roi_rows)
        np.savetxt(f"{stem}_eigenvalues.1D", np.array(evals_all), fmt="%.6g",
                   header="Laplacian eigenvalues, one row per hemisphere/structure")  # fmt: skip

        # Optional within-subject connectopic permutation testing (condition-weighted or single-trial TOML).
        if args.events:
            import json

            from fastfuncstuff.design.bids_events import parse_bids_events
            from fastfuncstuff.dynamics.task_fc import (
                build_condition_weights_from_events,
                parse_fc_contrasts,
            )
            from fastfuncstuff.topography.connectopic_perm import (
                connectopic_permutation_test,
                extract_single_trial_connectopic,
                single_trial_connectopic_permutation_test,
            )
            from fastfuncstuff.viz.dfc_plots import plot_connectopic_contrast

            starts = list(series.run_starts) + [n_time]
            run_lengths = [starts[i + 1] - starts[i] for i in range(len(series.run_starts))]
            if len(args.events) != len(run_lengths):
                parser.error(
                    f"-events count ({len(args.events)}) must match run count ({len(run_lengths)})"
                )
            all_onsets, durations, cond_names = parse_bids_events(args.events)
            tr_val = float(args.tr or getattr(series, "tr", None) or 1.0)
            roi_runs = [
                series.data[roi_rows, starts[i] : starts[i + 1]].astype(np.float32, copy=False)
                for i in range(len(run_lengths))
            ]
            out_rows = np.flatnonzero(~roi)
            outside_runs = [
                series.data[out_rows, starts[i] : starts[i + 1]].astype(np.float32, copy=False)
                for i in range(len(run_lengths))
            ]

            if args.single_trial or args.contrasts_toml or args.contrast_sym:
                st_conn = extract_single_trial_connectopic(
                    roi_runs,
                    outside_runs,
                    all_onsets,
                    durations,
                    cond_names,
                    tr=tr_val,
                    run_groups=args.run_groups,
                    n_components=k,
                    knn=args.knn,
                    max_target_dims=args.max_target_dims,
                    weight_mode=args.weight_mode,
                    remove_evoked=not args.keep_evoked,
                    device=device,
                )
                np.savez(
                    f"{stem}_trial_connectopic.npz",
                    trial_maps=st_conn.trial_maps,
                    g_ref=st_conn.g_ref,
                )
                specs = parse_fc_contrasts(
                    toml_path=args.contrasts_toml, sym_specs=args.contrast_sym
                )
                for c_spec in specs:
                    c_res = single_trial_connectopic_permutation_test(
                        st_conn, c_spec, n_perm=args.n_perm, device=device
                    )
                    tag = c_spec.label.replace(" ", "_")
                    written += save_row_maps(
                        series,
                        c_res.delta_g,
                        f"{stem}_conn_{tag}_delta",
                        [f"delta_g{i + 1}" for i in range(k)],
                        rows=roi_rows,
                    )
                    written += save_row_maps(
                        series,
                        c_res.p_fwe_map,
                        f"{stem}_conn_{tag}_pfwe",
                        [f"pfwe_g{i + 1}" for i in range(k)],
                        rows=roi_rows,
                        fill=1.0,
                    )
                    with open(f"{stem}_conn_{tag}_summary.json", "w") as fh:
                        json.dump(
                            {
                                "label": c_spec.label,
                                "sym": c_spec.sym,
                                "perm_mode": c_res.perm_mode,
                                "n_perm": c_res.n_perm,
                                "global_disparity": c_res.global_disparity,
                                "p_global_disparity": c_res.p_global_disparity,
                                "grad_dissimilarity": c_res.grad_dissimilarity.tolist(),
                                "p_grad_dissimilarity": c_res.p_grad_dissimilarity.tolist(),
                            },
                            fh,
                            indent=2,
                        )
                    plot_connectopic_contrast(c_res, f"{stem}_conn_{tag}.png")
            else:
                weights_by_cond, evoked_by_run = build_condition_weights_from_events(
                    all_onsets,
                    durations,
                    cond_names,
                    run_lengths,
                    tr=tr_val,
                    weight_mode=args.weight_mode,
                )
                cond_a = cond_names[0]
                cond_b = cond_names[1] if len(cond_names) > 1 else None
                c_res = connectopic_permutation_test(
                    roi_runs,
                    outside_runs,
                    weights_by_cond[cond_a],
                    weights_by_cond[cond_b] if cond_b is not None else None,
                    cond_a=cond_a,
                    cond_b=cond_b,
                    n_components=k,
                    knn=args.knn,
                    max_target_dims=args.max_target_dims,
                    evoked_by_run=evoked_by_run,
                    remove_evoked=not args.keep_evoked,
                    perm_mode=args.perm_mode,
                    n_perm=args.n_perm,
                    tr=tr_val,
                    device=device,
                )
                tag = f"{cond_a}_vs_{cond_b or 'rest'}"
                written += save_row_maps(
                    series,
                    c_res.delta_g,
                    f"{stem}_conn_{tag}_delta",
                    [f"delta_g{i + 1}" for i in range(k)],
                    rows=roi_rows,
                )
                plot_connectopic_contrast(c_res, f"{stem}_conn_{tag}.png")
    else:
        need = 2 * 8 * n_rows * max(1, round(args.keep * n_rows))
        from fastfuncstuff.memory import get_available_memory

        if need > get_available_memory(device, safety_factor=0.9):
            parser.error(f"the sparsified matrix needs {need / 2**30:.1f} GiB on {device}; lower "
                         "-keep, mask fewer rows, or use -device cpu")  # fmt: skip
        emb = connectivity_gradients(
            series.data, k, keep=args.keep, alpha=args.alpha, diffusion_time=args.diffusion_time,
            device=device, verbose=args.verb > 0,
        )  # fmt: skip
        grads = emb.gradients
        if args.reference:
            ref = _load_reference(args.reference, series)[:, :k]
            grads = orient_signs(procrustes_align(grads, ref), ref)
        else:
            grads = orient_signs(grads)
        names = [f"gradient_{i + 1}" for i in range(k)]
        written = save_row_maps(series, grads, stem, names)
        np.savetxt(f"{stem}_eigenvalues.1D", np.c_[emb.eigenvalues, emb.explained], fmt="%.6g",
                   header="eigenvalue share_of_kept")  # fmt: skip

        # Optional within-subject whole-brain gradient permutation testing.
        if args.events:
            import json

            from fastfuncstuff.design.bids_events import parse_bids_events
            from fastfuncstuff.dynamics.task_fc import (
                build_condition_weights_from_events,
                parse_fc_contrasts,
            )
            from fastfuncstuff.topography.connectopic_perm import (
                extract_single_trial_gradients,
                gradient_permutation_test,
                single_trial_gradient_permutation_test,
            )
            from fastfuncstuff.viz.dfc_plots import plot_connectopic_contrast

            starts = list(series.run_starts) + [n_time]
            run_lengths = [starts[i + 1] - starts[i] for i in range(len(series.run_starts))]
            if len(args.events) != len(run_lengths):
                parser.error(
                    f"-events count ({len(args.events)}) must match run count ({len(run_lengths)})"
                )
            all_onsets, durations, cond_names = parse_bids_events(args.events)
            tr_val = float(args.tr or getattr(series, "tr", None) or 1.0)
            all_runs = [
                series.data[:, starts[i] : starts[i + 1]].astype(np.float32, copy=False)
                for i in range(len(run_lengths))
            ]

            if args.single_trial or args.contrasts_toml or args.contrast_sym:
                st_grad = extract_single_trial_gradients(
                    all_runs,
                    all_onsets,
                    durations,
                    cond_names,
                    tr=tr_val,
                    run_groups=args.run_groups,
                    n_components=k,
                    g_ref=grads,
                    weight_mode=args.weight_mode,
                    remove_evoked=not args.keep_evoked,
                    device=device,
                )
                np.savez(
                    f"{stem}_trial_gradients.npz",
                    trial_maps=st_grad.trial_maps,
                    g_ref=st_grad.g_ref,
                )
                specs = parse_fc_contrasts(
                    toml_path=args.contrasts_toml, sym_specs=args.contrast_sym
                )
                for c_spec in specs:
                    c_res = single_trial_gradient_permutation_test(
                        st_grad, c_spec, n_perm=args.n_perm, device=device
                    )
                    tag = c_spec.label.replace(" ", "_")
                    written += save_row_maps(
                        series,
                        c_res.delta_g,
                        f"{stem}_grad_{tag}_delta",
                        [f"delta_g{i + 1}" for i in range(k)],
                    )
                    written += save_row_maps(
                        series,
                        c_res.p_fwe_map,
                        f"{stem}_grad_{tag}_pfwe",
                        [f"pfwe_g{i + 1}" for i in range(k)],
                        fill=1.0,
                    )
                    with open(f"{stem}_grad_{tag}_summary.json", "w") as fh:
                        json.dump(
                            {
                                "label": c_spec.label,
                                "sym": c_spec.sym,
                                "perm_mode": c_res.perm_mode,
                                "n_perm": c_res.n_perm,
                                "global_disparity": c_res.global_disparity,
                                "p_global_disparity": c_res.p_global_disparity,
                                "grad_dissimilarity": c_res.grad_dissimilarity.tolist(),
                                "p_grad_dissimilarity": c_res.p_grad_dissimilarity.tolist(),
                                "delta_range": c_res.delta_range.tolist(),
                                "p_delta_range": c_res.p_delta_range.tolist(),
                            },
                            fh,
                            indent=2,
                        )
                    plot_connectopic_contrast(c_res, f"{stem}_grad_{tag}.png")
            else:
                weights_by_cond, evoked_by_run = build_condition_weights_from_events(
                    all_onsets,
                    durations,
                    cond_names,
                    run_lengths,
                    tr=tr_val,
                    weight_mode=args.weight_mode,
                )
                cond_a = cond_names[0]
                cond_b = cond_names[1] if len(cond_names) > 1 else None
                c_res = gradient_permutation_test(
                    all_runs,
                    weights_by_cond[cond_a],
                    weights_by_cond[cond_b] if cond_b is not None else None,
                    cond_a=cond_a,
                    cond_b=cond_b,
                    n_components=k,
                    g_ref=grads,
                    evoked_by_run=evoked_by_run,
                    remove_evoked=not args.keep_evoked,
                    perm_mode=args.perm_mode,
                    n_perm=args.n_perm,
                    tr=tr_val,
                    device=device,
                )
                tag = f"{cond_a}_vs_{cond_b or 'rest'}"
                written += save_row_maps(
                    series,
                    c_res.delta_g,
                    f"{stem}_grad_{tag}_delta",
                    [f"delta_g{i + 1}" for i in range(k)],
                )
                plot_connectopic_contrast(c_res, f"{stem}_grad_{tag}.png")
    if args.figures:
        if series.kind == "cifti":
            print("  -figures: CIFTI output needs fsLR meshes; skipped", file=sys.stderr)
        else:
            from fastfuncstuff.topography.figures import Panel, render_panels, render_sphere_maps

            bucket = next(p for p in written if p.endswith((".lh.func.gii", ".nii.gz")))
            shown = names[: args.figure_maps]
            if args.connectopic and series.kind == "surface" and not args.figure_views:
                # A region's maps on the sphere, aimed at the region: the inflated
                # whole-hemisphere view leaves it a few pixels wide.
                rois = args.figure_rois or [args.connectopic]
                subset = args.roi_label if not args.figure_rois else None
                tmp = save_row_maps(
                    series, maps, f"{stem}_figure_tmp", names, rows=roi_rows, fill=np.nan
                )
                try:
                    written.append(render_sphere_maps(
                        tmp[0], args.figures, f"{stem}_maps.png", shown, rois=rois,
                        roi_subset=subset, center="rois",
                        title=f"{Path(stem).name}: connectopic maps of {Path(args.connectopic).name}",
                    ))  # fmt: skip
                finally:
                    for path in tmp:
                        Path(path).unlink(missing_ok=True)
            else:
                # Gradients and connectopic maps are signed with an arbitrary origin: a
                # diverging map centred on zero reads as "which end", which is the point.
                views = args.figure_views or (
                    ["medial", "posterior", "ventral"]
                    if args.connectopic
                    else ["lateral", "medial"]
                )
                panels = [Panel(n, cmap="RdBu_r") for n in shown]
                written += render_panels(
                    bucket, args.figures, stem, panels, rois=args.figure_rois, views=views
                )

        remove_hemi_merge(series.template, verbose=False)
    if args.verb:
        print(f"[ffs_gradients] done in {time.time() - t0:.1f} s -> {', '.join(written)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
