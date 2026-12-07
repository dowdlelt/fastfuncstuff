#!/usr/bin/env python3
"""ffs_dynaica — GPU sliding-window dFC/dFNC and instantaneous phase-state (LEiDA) analysis.

Discovers recurrent dynamic functional connectivity states and quantifies brain
state kinetics (fractional occupancy, mean dwell time, transition matrices,
effective state count, FCD) on GPU or CPU.

Two complementary engines share one pipeline:
* ``-method window`` (default): tapered sliding-window correlation (or OAS-shrunk
  partial correlation) across ROIs or ``ffs_ica`` component timecourses (dFNC),
  clustered with k-means (L1/L2/cosine).
* ``-method leida``: Leading Eigenvector Dynamics Analysis (Cabral et al. 2017)
  via an exact ``O(N T)`` rank-2 Hilbert phase-coherence eigensolver — no window
  length trade-off and scales effortlessly to large atlases or laminar depth nodes.

When FreeSurfer surfaces are passed alongside a 4-D volume and surface/volume
atlas, ``ffs_dynaica`` samples each ROI across ``-depths`` cortical depths
(default **3**: deep, mid, superficial) and computes per-state **laminar
depth x depth coupling** matrices.

Examples
--------
    ffs_dynaica -input roi_run1.1D roi_run2.1D -method window -window 30 \\
        -n_states auto -movie -prefix sub01_dfc

    ffs_dynaica -input rest.nii.gz -atlas Schaefer200.nii.gz -method leida \\
        -n_states 5 -tr 0.8 -prefix sub01_leida
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter
from fastfuncstuff.cli_utils import (
    add_device_arg,
    parse_prefix,
    print_cli_header,
    setup_device,
)
from fastfuncstuff.dynamics.dfc import fit_dynamic_fc
from fastfuncstuff.dynamics.hilbert import clean_run_series, depth_labels, sample_volumes_to_depths
from fastfuncstuff.dynamics.task_fc import (
    build_condition_weights_from_events,
    extract_single_trial_fc,
    parse_fc_contrasts,
    single_trial_fc_permutation_test,
    task_fc_permutation_test,
)
from fastfuncstuff.surface.ribbon_args import add_ribbon_args


def _is_nifti(path: str) -> bool:
    return path.lower().endswith((".nii", ".nii.gz", ".nii.zst"))


def _is_gifti(path: str) -> bool:
    return path.lower().endswith(".gii")


def _n_states_arg(val: str) -> int | str:
    return "auto" if val.lower() == "auto" else int(val)


def _build_parser() -> argparse.ArgumentParser:
    p = FfsArgumentParser(prog="ffs_dynaica", description=__doc__, formatter_class=FfsHelpFormatter)

    io = p.add_argument_group("Input / output")
    io.add_argument(
        "-input",
        nargs="+",
        required=True,
        metavar="FILE",
        help="2-D ROI/ICA time series (.1D/.tsv/.npy), 4-D NIfTI (+ -atlas), or .func.gii (+ -atlas).",
    )
    io.add_argument("-prefix", required=True, help="Output prefix (files written as PREFIX_*).")
    io.add_argument(
        "-atlas",
        "-rois",
        dest="atlas",
        default=None,
        help="3-D integer label map (for NIfTI) or .label.gii/.annot (for surfaces).",
    )
    io.add_argument(
        "-time_axis",
        choices=("auto", "rows", "cols"),
        default="auto",
        help="For 2-D text/npy input: which axis is time (default: auto = larger dim).",
    )
    io.add_argument(
        "-tr",
        type=float,
        default=None,
        help="Repetition time in seconds (read from NIfTI header when omitted; default 1.0).",
    )

    surf = p.add_argument_group("Surfaces & cortical depths")
    add_ribbon_args(surf, hemi=True)
    surf.add_argument(
        "-depths",
        type=int,
        default=3,
        metavar="N",
        help="Cortical depths per ROI when surfaces are given with 4-D volume(s) (default: 3).",
    )
    depth_how = surf.add_mutually_exclusive_group()
    depth_how.add_argument(
        "-equivolume",
        dest="depth_method",
        action="store_const",
        const="equivolume",
        help="Equal-volume cortical depth bins (default).",
    )
    depth_how.add_argument(
        "-equidistant",
        dest="depth_method",
        action="store_const",
        const="equidistant",
        help="Equal-thickness cortical depth bins.",
    )
    surf.set_defaults(depth_method="equivolume")

    prep = p.add_argument_group("Temporal preprocessing")
    prep.add_argument(
        "-polort",
        type=int,
        default=2,
        help="Legendre polynomial detrending degree per run (-1 disables; default: 2).",
    )
    prep.add_argument(
        "-passband",
        type=float,
        nargs=2,
        default=None,
        metavar=("F_LO", "F_HI"),
        help="Optional passband (Hz) applied per run (recommended for LEiDA, e.g. 0.01 0.1).",
    )

    dyn = p.add_argument_group("Dynamic FC & clustering")
    dyn.add_argument(
        "-method",
        choices=("window", "leida"),
        default="window",
        help="Engine: window (tapered sliding-window dFC/dFNC, default) or leida (Hilbert phase states).",
    )
    dyn.add_argument(
        "-n_states",
        type=_n_states_arg,
        default=4,
        help="Number of discrete brain states (int, or 'auto' via silhouette; default: 4).",
    )
    dyn.add_argument(
        "-k_range",
        type=int,
        nargs=2,
        default=[2, 8],
        metavar=("K_MIN", "K_MAX"),
        help="Range of K tested when -n_states auto (default: 2 8).",
    )
    dyn.add_argument(
        "-window", type=int, default=30, help="Sliding window length in TRs (default: 30)."
    )
    dyn.add_argument(
        "-step", type=int, default=1, help="Sliding window stride in TRs (default: 1)."
    )
    dyn.add_argument(
        "-taper",
        choices=("gaussian", "tukey", "hann", "rect"),
        default="gaussian",
        help="Window taper shape (default: gaussian).",
    )
    dyn.add_argument(
        "-metric",
        choices=("corr", "fisherz", "partial"),
        default="corr",
        help="Windowed FC metric: corr (default), fisherz, or partial.",
    )
    dyn.add_argument(
        "-shrink",
        type=float,
        default=0.0,
        help="Shrinkage toward identity: 0=none (default), -1=auto OAS, or (0,1) fixed alpha.",
    )
    dyn.add_argument(
        "-distance",
        choices=("l1", "euclidean", "cosine"),
        default=None,
        help="k-means distance (default: l1 for window, euclidean for leida).",
    )
    dyn.add_argument(
        "-trim_edges",
        type=int,
        default=1,
        help="Boundary TRs dropped at each end for LEiDA Hilbert phase (default: 1).",
    )
    dyn.add_argument("-n_init", type=int, default=20, help="k-means restarts (default: 20).")
    dyn.add_argument("-seed", type=int, default=42, help="Random seed (default: 42).")

    task = p.add_argument_group("Task-weighted FC & within-subject permutation")
    task.add_argument(
        "-events",
        nargs="+",
        default=None,
        metavar="TSV",
        help="BIDS events.tsv file(s), one per run, for task-weighted FC & permutation testing.",
    )
    task.add_argument(
        "-weight_corr",
        nargs="+",
        default=None,
        metavar="FILE",
        help="Custom per-TR weight file(s) (.1D/.tsv/.npy, shape T x C), one per run, instead of -events.",
    )
    task.add_argument(
        "-contrast",
        nargs="+",
        default=None,
        metavar="COND",
        help="Simple condition contrast: '-contrast A B' (A minus B) or '-contrast A' (A minus rest). "
        "With -weight_corr, pass 1-based column indices (e.g. '-contrast 1 2').",
    )
    task.add_argument(
        "-contrasts_toml",
        default=None,
        metavar="TOML",
        help="ffs_reml-style [[contrasts]] TOML file (supports wildcards, ALLOTHERS, balance).",
    )
    task.add_argument(
        "-contrast_sym",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="Inline ffs_reml symbolic contrast(s), e.g. 'stim_vs_nostim: +1*stim__* -1*nostim__*'.",
    )
    task.add_argument(
        "-run_groups",
        nargs="+",
        default=None,
        metavar="GROUP",
        help="Optional per-run group label (e.g. 'stim stim stim nostim nostim nostim'); "
        "prefixes trial labels as '<group>__<condition>' for TOML contrasts.",
    )
    task.add_argument(
        "-single_trial",
        action="store_true",
        default=False,
        help="Extract per-trial connectivity vectors (*_trial_fc.npy + *_trials.tsv) and test "
        "TOML/symbolic contrasts at the trial level (automatic when -contrasts_toml/-contrast_sym is given).",
    )
    task.add_argument(
        "-weight_mode",
        choices=("hrf", "block"),
        default="hrf",
        help="How -events builds condition weights: hrf (canonical HRF >=0, default) or block (HRF-shifted boxcar).",
    )
    task.add_argument(
        "-keep_evoked",
        action="store_true",
        default=False,
        help="Keep mean evoked task response in the series (default: regress it out for background FC).",
    )
    task.add_argument(
        "-n_perm",
        type=int,
        default=2000,
        help="Number of within-subject permutations for task-weighted FC (default: 2000).",
    )
    task.add_argument(
        "-perm_mode",
        choices=("auto", "block", "shift", "run"),
        default="auto",
        help="Within-subject null: auto (default), block (trial/block labels), shift (circular within-run), or run (sign-flip).",
    )
    task.add_argument(
        "-min_shift_s",
        type=float,
        default=15.0,
        help="Minimum circular shift (seconds) for -perm_mode shift (default: 15.0).",
    )
    task.add_argument(
        "-nbs_thresh",
        type=float,
        default=2.5,
        help="Primary |z| threshold for NBS connected-component FWE (default: 2.5).",
    )
    task.add_argument(
        "-alpha",
        type=float,
        default=0.05,
        help="Significance level for FWE / NBS reporting (default: 0.05).",
    )

    viz = p.add_argument_group("Visuals & movies")
    viz.add_argument(
        "-plot",
        dest="plot",
        action="store_true",
        default=True,
        help="Save publication dFC dashboard PNG (default: on).",
    )
    viz.add_argument(
        "-no_plot", dest="plot", action="store_false", help="Disable PNG figure output."
    )
    viz.add_argument(
        "-plots",
        nargs="+",
        choices=("all", "dashboard", "surfaces", "contrast"),
        default=["all"],
        help="Which figure subsets to generate when -plot is on: all (default), dashboard, surfaces, contrast.",
    )
    viz.add_argument(
        "-movie",
        action="store_true",
        default=False,
        help="Render live evolving dFC matrix + state-timeline movie (MP4 or GIF).",
    )
    viz.add_argument(
        "-movie_frames", type=int, default=160, help="Max movie frames (default: 160)."
    )
    viz.add_argument("-movie_fps", type=int, default=12, help="Movie frame rate (default: 12).")
    viz.add_argument(
        "-movie_fmt", choices=("mp4", "gif"), default=None, help="Movie container (mp4/gif)."
    )

    add_device_arg(p)
    return p


def _load_2d_session(path: str, time_axis: str) -> np.ndarray:
    arr = np.load(path) if path.endswith(".npy") else np.loadtxt(path)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2:
        raise SystemExit(f"Expected 2-D ROI series in {path}, got shape {arr.shape}")
    if time_axis == "rows":
        arr = arr.T
    elif time_axis == "auto" and arr.shape[0] > arr.shape[1]:
        arr = arr.T
    return arr  # (N, T)


def _parcellate_volume_runs(
    paths: list[str],
    atlas_path: str,
    tr_override: float | None,
) -> tuple[list[np.ndarray], list[str], float]:
    from fastfuncstuff.io.afni import load_nifti

    a_img = load_nifti(atlas_path)
    labels = np.rint(np.asarray(a_img.dataobj)).astype(np.int64)
    ids = [int(v) for v in np.unique(labels) if v > 0]
    if not ids:
        raise SystemExit(f"No positive ROI labels found in {atlas_path}")
    masks = [labels == i for i in ids]
    names = [f"ROI_{i}" for i in ids]

    sessions: list[np.ndarray] = []
    tr = float(tr_override) if tr_override is not None else 0.0
    for path in paths:
        img = load_nifti(path)
        if tr <= 0.0:
            zooms = img.header.get_zooms()
            tr = float(zooms[3]) if len(zooms) > 3 and zooms[3] > 0 else 1.0
        data = np.asarray(img.dataobj, dtype=np.float32)
        n_t = data.shape[-1]
        ts = np.zeros((len(ids), n_t), dtype=np.float32)
        for idx, m in enumerate(masks):
            ts[idx] = data[m].mean(axis=0)
        sessions.append(ts)
    return sessions, names, tr


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    device = setup_device(args.device)
    pinfo = parse_prefix(args.prefix)
    prefix = pinfo.stem
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    print_cli_header("ffs_dynaica", device)

    first = args.input[0]
    tr = float(args.tr) if args.tr is not None else 1.0
    n_depths = 1
    node_names: list[str] | None = None
    hemispheres = None
    roi_labels_by_hemi = None

    if _is_nifti(first):
        if not args.atlas:
            raise SystemExit("-atlas is required for 4-D NIfTI input to ffs_dynaica")
        if args.fs_subj or args.white_mesh:
            # Laminar ROI x N-depth mode on cortical surfaces!
            from fastfuncstuff.io.freesurfer import load_hemisphere
            from fastfuncstuff.processing.ribbon_sample import hemisphere_partner
            from fastfuncstuff.surface.labels import read_labels

            hemi_list = ["lh", "rh"] if args.hemi == "both" else [args.hemi]
            hemispheres = {h: load_hemisphere(args.fs_subj, h) for h in hemi_list}
            depth_data = sample_volumes_to_depths(
                args.input,
                hemispheres,
                n_depths=int(args.depths),
                method=args.depth_method,
                device=device,
                tr_override=args.tr,
            )
            tr = depth_data.tr
            n_depths = depth_data.n_depths
            d_names = depth_labels(n_depths)

            # Collapse sampled (V, D, T) into (N_roi * D, T) using surface atlas.
            roi_labels_by_hemi = {}
            all_lbls = []
            offset_id = 0
            label_names: dict[int, str] = {}
            for info in depth_data.hemis:
                h = info["hemi"]
                apath = hemisphere_partner(args.atlas, h)
                if not Path(apath).is_file():
                    apath = args.atlas
                lbl, lnames, _ = read_labels(apath)
                # Shift rh IDs so hemispheres don't collide.
                shifted = np.where(lbl > 0, lbl + offset_id, 0)
                for k_id, nm in lnames.items():
                    label_names[k_id + offset_id] = f"{h}_{nm}"
                offset_id += int(lbl.max(initial=0))
                roi_labels_by_hemi[h] = shifted
                all_lbls.append(shifted)
            merged_lbl = np.concatenate(all_lbls, axis=0)
            roi_ids = [int(v) for v in np.unique(merged_lbl) if v > 0]
            if not roi_ids:
                raise SystemExit(f"No positive surface ROI labels in {args.atlas}")
            node_names = [
                f"{label_names.get(rid, f'ROI_{rid}')}_{dn}" for rid in roi_ids for dn in d_names
            ]
            sessions = []
            for run_vdt in depth_data.runs:
                n_t = run_vdt.shape[2]
                mat = np.zeros((len(roi_ids) * n_depths, n_t), dtype=np.float32)
                for r_idx, rid in enumerate(roi_ids):
                    sel = (merged_lbl == rid) & depth_data.valid_mask
                    if np.any(sel):
                        mat[r_idx * n_depths : (r_idx + 1) * n_depths] = run_vdt[sel].mean(axis=0)
                sessions.append(mat)
            print(
                f"  Laminar ROI mode: {len(roi_ids)} ROIs x {n_depths} depths = {len(node_names)} nodes, TR={tr:g}s"
            )
        else:
            sessions, node_names, tr = _parcellate_volume_runs(args.input, args.atlas, args.tr)
            print(
                f"  Volume atlas mode: {len(node_names)} ROIs, {len(sessions)} run(s), TR={tr:g}s"
            )
    else:
        sessions = [_load_2d_session(p, args.time_axis) for p in args.input]
        node_names = [f"node_{i + 1}" for i in range(sessions[0].shape[0])]
        print(
            f"  2-D series mode: {sessions[0].shape[0]} nodes, {len(sessions)} run(s), TR={tr:g}s"
        )

    # Per-run cleaning.
    pb = (float(args.passband[0]), float(args.passband[1])) if args.passband is not None else None
    sessions = clean_run_series(sessions, polort=args.polort, passband=pb, tr=tr, device=device)

    print(f"  Running {args.method.upper()} dynamic FC (states={args.n_states})...")
    res = fit_dynamic_fc(
        sessions,
        method=args.method,
        n_states=args.n_states,
        k_range=(int(args.k_range[0]), int(args.k_range[1])),
        window_len=args.window,
        step=args.step,
        taper=args.taper,
        shrink_lw=args.shrink,
        metric=args.metric,
        distance=args.distance,
        trim_edges=args.trim_edges,
        n_init=args.n_init,
        seed=args.seed,
        tr=tr,
        node_names=node_names,
        n_depths=n_depths,
        device=device,
    )

    # Save numeric outputs.
    npz_path = f"{prefix}_states.npz"
    save_dict = {
        "state_matrices": res.state_matrices,
        "state_vectors": res.state_vectors,
        "fcd_matrix": res.fcd_matrix,
        "occupancy": res.occupancy,
        "mean_lifetime_s": res.mean_lifetime_s,
        "transition_matrix": res.transition_matrix,
    }
    if res.depth_coupling is not None:
        save_dict["depth_coupling"] = res.depth_coupling
        save_dict["depth_inter_intra_ratio"] = res.depth_inter_intra_ratio
    np.savez(npz_path, **save_dict)

    np.savetxt(f"{prefix}_transition.txt", res.transition_matrix, fmt="%.6f")
    for r_idx, rl in enumerate(res.run_labels):
        np.savetxt(f"{prefix}_run-{r_idx + 1:02d}_states.1D", rl + 1, fmt="%d")

    with open(f"{prefix}_state_kinetics.tsv", "w") as fh:
        fh.write("state\toccupancy\tmean_lifetime_s\tn_visits\n")
        for ci in range(res.n_states):
            fh.write(
                f"S{ci + 1}\t{res.occupancy[ci]:.6f}\t{res.mean_lifetime_s[ci]:.4f}\t"
                f"{len(res.dwell_distributions_s[ci])}\n"
            )

    summary = {
        "method": res.method,
        "n_nodes": res.n_nodes,
        "n_states": res.n_states,
        "n_depths": res.n_depths,
        "tr": res.tr,
        "effective_states": res.effective_states,
        "occupancy": res.occupancy.tolist(),
        "mean_lifetime_s": res.mean_lifetime_s.tolist(),
        "k_metrics": {str(k): v for k, v in res.k_metrics.items()},
    }
    if res.depth_inter_intra_ratio is not None:
        summary["depth_inter_intra_ratio"] = res.depth_inter_intra_ratio.tolist()
    with open(f"{prefix}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    plot_sets = set(args.plots)
    want_dash = "all" in plot_sets or "dashboard" in plot_sets
    want_surf = "all" in plot_sets or "surfaces" in plot_sets
    want_contrast_plot = "all" in plot_sets or "contrast" in plot_sets

    if args.plot:
        from fastfuncstuff.viz.dfc_plots import plot_dynaica_dashboard, render_state_surface_gallery

        if want_dash:
            dash = plot_dynaica_dashboard(res, f"{prefix}_dashboard.png")
            print(f"  Wrote dashboard figure: {dash}")

        if want_surf and hemispheres is not None and roi_labels_by_hemi is not None:
            # Paint each state's node strength (window) or leading eigenvector (LEiDA) onto cortex.
            state_maps_by_hemi: list[dict[str, np.ndarray]] = []
            state_titles: list[str] = []
            for ci in range(res.n_states):
                if res.method == "leida":
                    node_vals = res.state_vectors[ci]  # (N_roi * D,)
                else:
                    mat = res.state_matrices[ci].copy()
                    np.fill_diagonal(mat, 0.0)
                    node_vals = mat.mean(axis=1)
                # Average across depths if D > 1 for the overview surface gallery.
                if res.n_depths > 1:
                    node_vals = node_vals.reshape(-1, res.n_depths).mean(axis=1)
                per_hemi: dict[str, np.ndarray] = {}
                for h, lbl_arr in roi_labels_by_hemi.items():
                    vmap = np.zeros(lbl_arr.shape[0], dtype=np.float32)
                    for r_idx, rid in enumerate(roi_ids):
                        vmap[lbl_arr == rid] = float(node_vals[r_idx])
                    per_hemi[h] = vmap
                state_maps_by_hemi.append(per_hemi)
                state_titles.append(
                    f"State {ci + 1}  (FO={res.occupancy[ci] * 100:.1f}%, DT={res.mean_lifetime_s[ci]:.1f}s)"
                )
            sg = render_state_surface_gallery(
                hemispheres,
                state_maps_by_hemi,
                f"{prefix}_state_surfaces.png",
                state_titles=state_titles,
            )
            print(f"  Wrote state cortical gallery: {sg}")

    if args.movie:
        from fastfuncstuff.viz.dfc_plots import render_dfc_movie

        mpath = render_dfc_movie(
            res,
            f"{prefix}_dfc_movie",
            max_frames=args.movie_frames,
            fps=args.movie_fps,
            fmt=args.movie_fmt,
        )
        print(f"  Wrote dynamic FC movie: {mpath}")

    # Optional task-weighted FC + within-subject permutation testing.
    if args.events and (args.single_trial or args.contrasts_toml or args.contrast_sym):
        from fastfuncstuff.design.bids_events import parse_bids_events

        if len(args.events) != len(sessions):
            raise SystemExit(
                f"-events count ({len(args.events)}) must match -input run count ({len(sessions)})"
            )
        all_onsets, durations, cond_names = parse_bids_events(args.events)
        print(f"  Extracting single-trial connectivity elements across {len(sessions)} run(s)...")
        st_fc = extract_single_trial_fc(
            sessions,
            all_onsets,
            durations,
            cond_names,
            tr=tr,
            run_groups=args.run_groups,
            weight_mode=args.weight_mode,
            remove_evoked=not args.keep_evoked,
            node_names=node_names,
            n_depths=n_depths,
            device=device,
        )
        np.save(f"{prefix}_trial_fc.npy", st_fc.trial_edges)
        with open(f"{prefix}_trials.tsv", "w") as fh:
            fh.write("trial_idx\trun\trun_group\tcondition\tfull_label\tonset\tduration\n")
            for row in st_fc.trials:
                fh.write(
                    f"{row['trial_idx']}\t{row['run']}\t{row['run_group']}\t"
                    f"{row['condition']}\t{row['full_label']}\t{row['onset']:.4f}\t{row['duration']:.4f}\n"
                )
        print(
            f"  Wrote single-trial FC: {prefix}_trial_fc.npy "
            f"({st_fc.trial_edges.shape[0]} trials x {st_fc.trial_edges.shape[1]} edges), "
            f"labels={st_fc.labels}"
        )

        specs = parse_fc_contrasts(
            toml_path=args.contrasts_toml,
            sym_specs=args.contrast_sym,
        )
        tri_r, tri_c = np.triu_indices(st_fc.n_nodes, k=1)
        for c_spec in specs:
            print(
                f"  Testing contrast '{c_spec.label}' ({c_spec.sym}) with {args.n_perm} permutations..."
            )
            t_res = single_trial_fc_permutation_test(
                st_fc,
                c_spec,
                n_perm=args.n_perm,
                nbs_thresh=args.nbs_thresh,
                alpha=args.alpha,
                seed=args.seed,
                device=device,
            )
            if t_res.perm_mode == "trial_across_runs":
                print(
                    f"  Note: '{c_spec.label}' contrasts run-nested groups; permuting trials across runs "
                    "(within-session trial-exchangeable null)."
                )
            tag = c_spec.label.replace(" ", "_")
            c_npz: dict[str, np.ndarray] = {
                "fc_a": t_res.fc_a,
                "fc_b": t_res.fc_b,
                "delta_z": t_res.delta_z,
                "z_score": t_res.z_score,
                "p_uncorr": t_res.p_uncorr,
                "p_fwe": t_res.p_fwe,
                "q_fdr": t_res.q_fdr,
                "nbs_sig_mask": t_res.nbs_sig_mask,
                "null_max_abs": t_res.null_max_abs,
                "null_nbs_max_extent": t_res.null_nbs_max_extent,
            }
            if t_res.depth_delta_z is not None and t_res.depth_p_fwe is not None:
                c_npz["depth_delta_z"] = t_res.depth_delta_z
                c_npz["depth_p_fwe"] = t_res.depth_p_fwe
            np.savez(f"{prefix}_taskfc_{tag}.npz", **c_npz)

            order = np.argsort(-np.abs(t_res.z_score[tri_r, tri_c]))
            with open(f"{prefix}_taskfc_{tag}_edges.tsv", "w") as fh:
                fh.write("node_i\tnode_j\tdelta_z\tz_score\tp_uncorr\tp_fwe\tq_fdr\tnbs_sig\n")
                for idx_e in order:
                    i, j = int(tri_r[idx_e]), int(tri_c[idx_e])
                    fh.write(
                        f"{t_res.node_names[i]}\t{t_res.node_names[j]}\t"
                        f"{t_res.delta_z[i, j]:.5f}\t{t_res.z_score[i, j]:.4f}\t"
                        f"{t_res.p_uncorr[i, j]:.6f}\t{t_res.p_fwe[i, j]:.6f}\t"
                        f"{t_res.q_fdr[i, j]:.6f}\t{int(t_res.nbs_sig_mask[i, j])}\n"
                    )
            c_sum = {
                "label": c_spec.label,
                "sym": c_spec.sym,
                "perm_mode": t_res.perm_mode,
                "n_perm": t_res.n_perm,
                "n_trials": int(st_fc.trial_edges.shape[0]),
                "evoked_removed": t_res.evoked_removed,
                "n_sig_fwe": int((t_res.p_fwe[tri_r, tri_c] <= args.alpha).sum()),
                "n_sig_fdr": int((t_res.q_fdr[tri_r, tri_c] <= args.alpha).sum()),
                "n_sig_nbs": int(t_res.nbs_sig_mask[tri_r, tri_c].sum()),
                "nbs_components": t_res.nbs_components,
            }
            with open(f"{prefix}_taskfc_{tag}_summary.json", "w") as fh:
                json.dump(c_sum, fh, indent=2)
            if args.plot and want_contrast_plot:
                from fastfuncstuff.viz.dfc_plots import plot_task_fc_contrast

                p_c = plot_task_fc_contrast(t_res, f"{prefix}_taskfc_{tag}.png", alpha=args.alpha)
                print(
                    f"  Wrote contrast figure: {p_c} "
                    f"(FWE={c_sum['n_sig_fwe']}, NBS={c_sum['n_sig_nbs']} edges)"
                )
    elif args.events or args.weight_corr:
        run_lengths = [int(s.shape[1]) for s in sessions]
        evoked_by_run: list[np.ndarray] | None = None

        if args.events:
            from fastfuncstuff.design.bids_events import parse_bids_events

            if len(args.events) != len(sessions):
                raise SystemExit(
                    f"-events count ({len(args.events)}) must match -input run count ({len(sessions)})"
                )
            all_onsets, durations, cond_names = parse_bids_events(args.events)
            weights_by_cond, evoked_by_run = build_condition_weights_from_events(
                all_onsets,
                durations,
                cond_names,
                run_lengths,
                tr=tr,
                weight_mode=args.weight_mode,
            )
            if args.contrast:
                cond_a = args.contrast[0]
                cond_b = args.contrast[1] if len(args.contrast) > 1 else None
            else:
                cond_a = cond_names[0]
                cond_b = cond_names[1] if len(cond_names) > 1 else None
            if cond_a not in weights_by_cond:
                raise SystemExit(f"Condition {cond_a!r} not in events ({cond_names})")
            if cond_b is not None and cond_b not in weights_by_cond:
                raise SystemExit(f"Condition {cond_b!r} not in events ({cond_names})")
            wa_runs = weights_by_cond[cond_a]
            wb_runs = weights_by_cond[cond_b] if cond_b is not None else None
        else:
            if len(args.weight_corr) != len(sessions):
                raise SystemExit(
                    f"-weight_corr count ({len(args.weight_corr)}) must match -input run count ({len(sessions)})"
                )
            w_mats = []
            for wp, t_r in zip(args.weight_corr, run_lengths, strict=True):
                arr = np.load(wp) if wp.endswith(".npy") else np.loadtxt(wp)
                arr = np.asarray(arr, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr[:, None]
                if arr.shape[0] != t_r and arr.shape[1] == t_r:
                    arr = arr.T
                if arr.shape[0] != t_r:
                    raise SystemExit(
                        f"Weight file {wp} has {arr.shape[0]} rows, expected {t_r} TRs"
                    )
                w_mats.append(arr)
            n_cols = w_mats[0].shape[1]
            c_a = int(args.contrast[0]) - 1 if args.contrast else 0
            c_b = (
                int(args.contrast[1]) - 1
                if (args.contrast and len(args.contrast) > 1)
                else (1 if n_cols > 1 else None)
            )
            cond_a = f"col{c_a + 1}"
            cond_b = f"col{c_b + 1}" if c_b is not None else None
            wa_runs = [m[:, c_a] for m in w_mats]
            wb_runs = [m[:, c_b] for m in w_mats] if c_b is not None else None

        print(
            f"  Running task-weighted FC contrast ({cond_a} vs {cond_b or 'rest'}, "
            f"perm_mode={args.perm_mode}, n_perm={args.n_perm})..."
        )
        t_res = task_fc_permutation_test(
            sessions,
            wa_runs,
            wb_runs,
            cond_a=cond_a,
            cond_b=cond_b,
            evoked_by_run=evoked_by_run,
            remove_evoked=not args.keep_evoked,
            perm_mode=args.perm_mode,
            n_perm=args.n_perm,
            min_shift_s=args.min_shift_s,
            nbs_thresh=args.nbs_thresh,
            alpha=args.alpha,
            tr=tr,
            node_names=node_names,
            n_depths=n_depths,
            seed=args.seed,
            device=device,
        )
        if t_res.weight_overlap_frac > 0.35:
            print(
                f"  Note: condition weights overlap substantially (cosine={t_res.weight_overlap_frac:.2f}); "
                "interpret contrast specificity carefully."
            )

        tfc_npz: dict[str, np.ndarray] = {
            "fc_a": t_res.fc_a,
            "fc_b": t_res.fc_b,
            "delta_z": t_res.delta_z,
            "z_score": t_res.z_score,
            "p_uncorr": t_res.p_uncorr,
            "p_fwe": t_res.p_fwe,
            "q_fdr": t_res.q_fdr,
            "nbs_sig_mask": t_res.nbs_sig_mask,
            "null_max_abs": t_res.null_max_abs,
            "null_nbs_max_extent": t_res.null_nbs_max_extent,
        }
        if t_res.depth_delta_z is not None and t_res.depth_p_fwe is not None:
            tfc_npz["depth_delta_z"] = t_res.depth_delta_z
            tfc_npz["depth_p_fwe"] = t_res.depth_p_fwe
        np.savez(f"{prefix}_taskfc_contrast.npz", **tfc_npz)

        # Write top / significant edges TSV.
        tri_r, tri_c = np.triu_indices(t_res.n_nodes, k=1)
        order = np.argsort(-np.abs(t_res.z_score[tri_r, tri_c]))
        with open(f"{prefix}_taskfc_edges.tsv", "w") as fh:
            fh.write("node_i\tnode_j\tdelta_z\tz_score\tp_uncorr\tp_fwe\tq_fdr\tnbs_sig\n")
            for idx_e in order:
                i, j = int(tri_r[idx_e]), int(tri_c[idx_e])
                fh.write(
                    f"{t_res.node_names[i]}\t{t_res.node_names[j]}\t"
                    f"{t_res.delta_z[i, j]:.5f}\t{t_res.z_score[i, j]:.4f}\t"
                    f"{t_res.p_uncorr[i, j]:.6f}\t{t_res.p_fwe[i, j]:.6f}\t"
                    f"{t_res.q_fdr[i, j]:.6f}\t{int(t_res.nbs_sig_mask[i, j])}\n"
                )

        tfc_summary = {
            "cond_a": t_res.cond_a,
            "cond_b": t_res.cond_b,
            "perm_mode": t_res.perm_mode,
            "n_perm": t_res.n_perm,
            "evoked_removed": t_res.evoked_removed,
            "weight_overlap_frac": t_res.weight_overlap_frac,
            "n_sig_fwe": int((t_res.p_fwe[tri_r, tri_c] <= args.alpha).sum()),
            "n_sig_fdr": int((t_res.q_fdr[tri_r, tri_c] <= args.alpha).sum()),
            "n_sig_nbs": int(t_res.nbs_sig_mask[tri_r, tri_c].sum()),
            "nbs_components": t_res.nbs_components,
        }
        with open(f"{prefix}_taskfc_summary.json", "w") as fh:
            json.dump(tfc_summary, fh, indent=2)

        if args.plot and want_contrast_plot:
            from fastfuncstuff.viz.dfc_plots import plot_task_fc_contrast

            p_tfc = plot_task_fc_contrast(t_res, f"{prefix}_taskfc_contrast.png", alpha=args.alpha)
            print(
                f"  Wrote task-FC contrast figure: {p_tfc} "
                f"(FWE={tfc_summary['n_sig_fwe']}, NBS={tfc_summary['n_sig_nbs']} edges)"
            )

    print(f"  Done -> {npz_path} (K={res.n_states}, eff. states={res.effective_states:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
