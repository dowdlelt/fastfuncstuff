#!/usr/bin/env python3
"""BETA. ffs_plexica — Complex PCA, Complex FastICA, and Time-Lagged ICA for fMRI.

Restores time and phase propagation to spatial decomposition by applying a GPU
Hilbert transform to BOLD time series before decomposing into complex-valued
spatiotemporal modes (magnitude + instantaneous phase).

Inputs
------
* 4-D NIfTI volume(s) (with optional ``-mask``)
* Surface time series (``.func.gii`` — auto-discovers the ``.lh``/``.rh`` twin)
* 4-D NIfTI + FreeSurfer surfaces (``-fs_subj`` or ``-white_mesh`` / ``-pial_mesh``):
  automatically samples the cortical ribbon across ``-depths`` equivolume depths
  (default **3**: deep, mid, superficial), runs a joint ``(V * D) x T`` complex
  decomposition, and quantifies per-vertex & per-component **cross-depth phase
  propagation** (building on CortiLag-ICA, Chen 2025) to separate deep-to-pial
  vascular lag, synchronous non-BOLD artifacts, and non-monotonic laminar modes.
* 2-D ROI/component time series (``.1D`` / ``.tsv`` / ``.npy``).

Examples
--------
    ffs_plexica -input rest.nii.gz -mask mask.nii.gz -n_comps 10 \\
        -method cpca -rotate varimax -movie -prefix sub01_cpca

    ffs_plexica -input rest_in_anat.nii.gz -fs_subj $SUBJECTS_DIR/sub01 \\
        -depths 3 -equivolume -method cica -n_comps 15 -movie -prefix sub01_laminar
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter, suggest
from fastfuncstuff.cli_utils import (
    add_device_arg,
    parse_prefix,
    print_cli_header,
    setup_device,
)
from fastfuncstuff.decomposition.complex import (
    compute_depth_propagation,
    fit_complex_ica,
    fit_cpca,
    fit_tica,
    reconstruct_phase_cycle,
)
from fastfuncstuff.dynamics.hilbert import clean_run_series, sample_volumes_to_depths
from fastfuncstuff.surface.ribbon_args import add_ribbon_args


def _is_nifti(path: str) -> bool:
    low = path.lower()
    return low.endswith((".nii", ".nii.gz", ".nii.zst"))


def _is_gifti(path: str) -> bool:
    return path.lower().endswith(".gii")


def _resolve_underlay(
    spec: str | None, fs_subj: str | None
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Resolve ``-plot_underlay`` to ``(volume_3d, affine, label)`` or ``None`` (use mean EPI).

    Accepts ``"auto"`` (uses FreeSurfer ``brain`` / ``T1`` when ``-fs_subj`` is given, else EPI),
    ``"epi"``, a direct volume path (NIfTI / MGZ / AFNI), or a FreeSurfer ``mri/`` shorthand
    (``brain``, ``T1``, ``T2``, ``orig``, ``norm``, ``nu``, ``brainmask``).
    """
    if not spec or spec.lower() == "epi":
        return None

    def _load_vol(p: Path) -> tuple[np.ndarray, np.ndarray, str]:
        if p.suffix.lower() in (".mgz", ".mgh"):
            import nibabel as nib

            img = nib.MGHImage.from_filename(str(p))
            data = np.asarray(img.dataobj, dtype=np.float32)
            if data.ndim == 4:
                data = data.mean(axis=-1)
            return data, np.asarray(img.affine, dtype=np.float64), str(p)
        from fastfuncstuff.io.afni import load_nifti

        img = load_nifti(str(p))
        data = np.asarray(img.dataobj, dtype=np.float32)
        if data.ndim == 4:
            data = data.mean(axis=-1)
        return data, np.asarray(img.affine, dtype=np.float64), str(p)

    def _find_fs_vol(name: str) -> Path | None:
        if not fs_subj:
            return None
        root = Path(fs_subj)
        candidates = [
            root / "mri" / f"{name}.mgz",
            root / "mri" / f"{name}.mgh",
            root / "mri" / f"{name}.nii.gz",
            root / "mri" / f"{name}.nii",
            root / "SUMA" / f"{name}.nii.gz",
            root / "SUMA" / f"{name}.nii",
        ]
        for c in candidates:
            if c.is_file():
                return c
        mri_dir = root / "mri"
        if mri_dir.is_dir():
            low = name.lower()
            for f in mri_dir.iterdir():
                if f.is_file() and f.stem.lower() == low and f.suffix.lower() in (".mgz", ".mgh"):
                    return f
        return None

    if spec.lower() == "auto":
        if not fs_subj:
            return None
        for name in ("brain", "T1", "norm", "orig"):
            found = _find_fs_vol(name)
            if found is not None:
                return _load_vol(found)
        return None

    direct = Path(spec)
    if direct.is_file():
        return _load_vol(direct)

    found = _find_fs_vol(spec)
    if found is not None:
        return _load_vol(found)

    if fs_subj:
        raise FileNotFoundError(
            f"-plot_underlay '{spec}' not found as a file or under {fs_subj}/{{mri,SUMA}}/"
        )
    raise FileNotFoundError(
        f"-plot_underlay '{spec}' not found (pass a volume path or provide -fs_subj for shorthands like brain/T1/T2)"
    )


def _parse_comp_selector(spec: str, n_comps: int) -> list[int]:
    """Parse a component selector into 0-based indices.

    Accepts a single integer count ``"5"`` (top 5: ``[0, 1, 2, 3, 4]``) or an
    explicit 1-based comma/range list like ``"1,3,8"`` or ``"2..5"``.
    """
    s = str(spec).strip()
    if s.isdigit():
        return list(range(min(int(s), n_comps)))
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ".." in part or "-" in part:
            sep = ".." if ".." in part else "-"
            a_s, b_s = part.split(sep, 1)
            a, b = int(a_s), int(b_s)
            for idx1 in range(min(a, b), max(a, b) + 1):
                if 1 <= idx1 <= n_comps and (idx1 - 1) not in out:
                    out.append(idx1 - 1)
        else:
            idx1 = int(part)
            if 1 <= idx1 <= n_comps and (idx1 - 1) not in out:
                out.append(idx1 - 1)
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = FfsArgumentParser(prog="ffs_plexica", description=__doc__, formatter_class=FfsHelpFormatter)

    io = p.add_argument_group("Input / output")
    io.add_argument(
        "-input",
        nargs="+",
        required=True,
        metavar="FILE",
        help="4-D NIfTI volume(s), .func.gii surface series, or 2-D ROI series (.1D/.tsv/.npy).",
    )
    io.add_argument("-prefix", required=True, help="Output prefix (files written as PREFIX_*).")
    io.add_argument("-mask", default=None, help="Optional 3-D brain mask for NIfTI volume input.")
    io.add_argument(
        "-tr",
        type=float,
        default=None,
        help="Repetition time in seconds (read from header when omitted; default 1.0 for 2-D text).",
    )

    surf = p.add_argument_group("Surfaces & cortical depths")
    add_ribbon_args(surf, hemi=True)
    surf.add_argument(
        "-voxels",
        action="store_true",
        default=False,
        help="Keep decomposition in native 3-D voxel space (including WM, CSF, deep GM) "
        "even when -fs_subj is passed.",
    )
    surf.add_argument(
        "-depths",
        type=int,
        default=3,
        metavar="N",
        help="Number of cortical depths sampled when surfaces are given with 4-D volume(s) (default: 3).",
    )
    depth_how = surf.add_mutually_exclusive_group()
    depth_how.add_argument(
        "-equivolume",
        dest="depth_method",
        action="store_const",
        const="equivolume",
        help="Equal-volume cortical depth bins (Bok; default).",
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
        help="Optional passband (Hz) applied per run via rank-safe projection (e.g. 0.01 0.1).",
    )
    prep.add_argument(
        "-taper",
        type=float,
        default=0.05,
        help="Cosine edge taper fraction [0, 0.5] before Hilbert FFT (default: 0.05; 0 disables).",
    )
    prep.add_argument(
        "-no_normalize",
        action="store_true",
        help="Skip per-voxel z-scoring before Hilbert transform.",
    )

    model = p.add_argument_group("Decomposition")
    model.add_argument(
        "-method",
        choices=("cpca", "cica", "tica"),
        default="cpca",
        help="Decomposition method: cpca (Complex PCA, default), cica (Complex FastICA), or tica.",
    )
    model.add_argument("-n_comps", type=int, default=10, help="Number of components (default: 10).")
    model.add_argument(
        "-rotate",
        choices=("none", "varimax", "promax"),
        default="none",
        help="Complex rotation for cpca: none (default), varimax, or promax.",
    )
    model.add_argument(
        "-fun",
        choices=("log", "sqrt", "pow2"),
        default="log",
        help="Complex FastICA contrast nonlinearity (default: log).",
    )
    model.add_argument(
        "-lag",
        type=int,
        default=1,
        help="Temporal lag in TRs for -method tica (default: 1).",
    )
    model.add_argument(
        "-max_iter", type=int, default=200, help="Max FastICA iterations (default: 200)."
    )
    model.add_argument("-seed", type=int, default=42, help="Random seed (default: 42).")

    viz = p.add_argument_group("Visuals & movies")
    viz.add_argument(
        "-plot",
        dest="plot",
        action="store_true",
        default=True,
        help="Save publication summary and cortical surface PNG figures (default: on).",
    )
    viz.add_argument(
        "-no_plot", dest="plot", action="store_false", help="Disable PNG figure output."
    )
    viz.add_argument(
        "-plots",
        nargs="+",
        choices=("all", "summary", "cards", "depths"),
        default=["all"],
        help="Which figure subsets to generate when -plot is on: all (default), summary, cards, depths.",
    )
    viz.add_argument(
        "-movie",
        action="store_true",
        default=False,
        help="Render looping 0 -> 2*pi phase-delay wave movie(s) (MP4 via ffmpeg, or GIF).",
    )
    viz.add_argument(
        "-movie_comps",
        type=str,
        default="3",
        help="Components to render as wave movies: count (e.g. '3') or 1-based list/range (e.g. '1,3,8' or '2..5').",
    )
    viz.add_argument(
        "-movie_frames",
        type=int,
        default=36,
        help="Frames per 2*pi cycle in phase-delay movie (default: 36).",
    )
    viz.add_argument("-movie_fps", type=int, default=12, help="Movie frame rate (default: 12).")
    viz.add_argument(
        "-movie_fmt",
        choices=("mp4", "gif"),
        default=None,
        help="Movie container (default: mp4 when ffmpeg is available, else gif).",
    )
    viz.add_argument(
        "-plot_comps",
        type=str,
        default="5",
        help="Components to render as full Magnitude+Phase+Timecourse+FFT cards: count ('5') or 1-based list ('1,3,8').",
    )
    suggest(
        viz.add_argument(
            "-plot_underlay",
            type=str,
            default="auto",
            metavar="FILE|NAME",
            help=(
                "Anatomical underlay for volume figures/movies (composited in scanner RAS mm "
                "without upsampling components): 'auto' (FreeSurfer brain/T1 if -fs_subj given, "
                "else mean EPI), 'epi', a volume path, or a FreeSurfer shorthand (brain, T1, T2, orig, norm)."
            ),
        ),
        ["auto", "epi", "brain", "T1", "T2", "orig", "norm", "brainmask"],
    )
    suggest(
        viz.add_argument(
            "-plot_phase_cmap",
            type=str,
            default="twilight",
            metavar="CMAP",
            help="Cyclic colormap for phase maps & movie phase dial (default: twilight; e.g. hsv, twilight_shifted).",
        ),
        ["twilight", "hsv", "twilight_shifted"],
    )
    viz.add_argument(
        "-views",
        nargs="+",
        default=["lateral", "medial"],
        help="Cortical surface figure views (default: lateral medial).",
    )

    add_device_arg(p)
    return p


def _load_hemispheres_for_cli(args) -> dict | None:
    if not args.fs_subj and not args.white_mesh:
        return None
    from fastfuncstuff.io.freesurfer import load_hemisphere
    from fastfuncstuff.surface.volume_depth import resolve_ribbon_surfaces

    hemis = ["lh", "rh"] if args.hemi == "both" else [args.hemi]
    if args.fs_subj:
        out = {}
        for h in hemis:
            out[h] = load_hemisphere(args.fs_subj, h)
        return out
    ribbons = resolve_ribbon_surfaces(
        fs_subj=None,
        white_mesh=args.white_mesh,
        pial_mesh=args.pial_mesh,
        cortex_label=args.cortex_label,
        hemi=args.hemi,
    )
    # Wrap RibbonSurfaces into a lightweight hemisphere-like object for rendering/sampling.
    from types import SimpleNamespace

    out = {}
    for rib in ribbons:
        out[rib.name] = SimpleNamespace(
            name=rib.name,
            states={"white": rib.white, "pial": rib.pial, "inflated": 0.5 * (rib.white + rib.pial)},
            faces=rib.faces,
            cortex=rib.cortex,
            curv=None,
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    device = setup_device(args.device)
    pinfo = parse_prefix(args.prefix)
    prefix = pinfo.stem
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    print_cli_header("ffs_plexica", device)

    hemispheres = _load_hemispheres_for_cli(args)
    first = args.input[0]

    # Mode dispatch: (1) volume + surfaces (N depths), (2) volume only, (3) .func.gii, (4) 2-D text/npy.
    depth_data = None
    vol_img = None
    vol_mask = None
    vol_mean_bg = None
    surf_inputs = None
    tr = float(args.tr) if args.tr is not None else 1.0

    if _is_nifti(first) and hemispheres is not None and not args.voxels:
        print(
            f"  Sampling {len(args.input)} volume run(s) across {args.depths} {args.depth_method} cortical depths..."
        )
        depth_data = sample_volumes_to_depths(
            args.input,
            hemispheres,
            n_depths=int(args.depths),
            method=args.depth_method,
            device=device,
            tr_override=args.tr,
        )
        tr = depth_data.tr
        runs = depth_data.stacked_runs(valid_only=True)
        print(
            f"  Cortical ribbon: {int(depth_data.valid_mask.sum()):,} valid vertices x {depth_data.n_depths} depths "
            f"= {runs[0].shape[0]:,} features, TR={tr:g}s"
        )
    elif _is_nifti(first):
        from fastfuncstuff.io.afni import load_nifti

        vol_img = load_nifti(first)
        if args.tr is None:
            zooms = vol_img.header.get_zooms()
            tr = float(zooms[3]) if len(zooms) > 3 and zooms[3] > 0 else 1.0
        d0 = np.asarray(vol_img.dataobj, dtype=np.float32)
        vol_mean_bg = np.nanmean(d0, axis=-1).astype(np.float32)
        if args.mask:
            m_img = load_nifti(args.mask)
            vol_mask = np.asarray(m_img.dataobj) > 0
        else:
            vol_mask = (np.std(d0, axis=-1) > 1e-6) & np.isfinite(d0).all(axis=-1)
        runs = [d0[vol_mask]]
        for path in args.input[1:]:
            img = load_nifti(path)
            arr = np.asarray(img.dataobj, dtype=np.float32)
            runs.append(arr[vol_mask])
        print(f"  Volume mode: {int(vol_mask.sum()):,} voxels, {len(runs)} run(s), TR={tr:g}s")
    elif _is_gifti(first):
        from fastfuncstuff.surface.figure import load_surface_inputs

        hemi_list = ["lh", "rh"] if args.hemi == "both" else [args.hemi]
        surf_inputs = load_surface_inputs(args.input, hemi_list)
        ordered = [h for h in ("lh", "rh") if h in surf_inputs]
        merged = np.concatenate([surf_inputs[h].values for h in ordered], axis=0).astype(np.float32)
        runs = [merged]
        print(f"  Surface mode: {merged.shape[0]:,} vertices x {merged.shape[1]} TRs, TR={tr:g}s")
    else:
        runs = []
        for path in args.input:
            arr = np.load(path) if path.endswith(".npy") else np.loadtxt(path)
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim != 2:
                raise SystemExit(f"Expected 2-D array in {path}, got shape {arr.shape}")
            if arr.shape[0] > arr.shape[1]:
                arr = arr.T  # ensure (F, T)
            runs.append(arr)
        print(f"  2-D series mode: {runs[0].shape[0]} features, {len(runs)} run(s), TR={tr:g}s")

    pb = (float(args.passband[0]), float(args.passband[1])) if args.passband is not None else None
    runs = clean_run_series(runs, polort=args.polort, passband=pb, tr=tr, device=device)

    # Fit decomposition.
    print(f"  Running {args.method.upper()} (K={args.n_comps})...")
    if args.method == "cpca":
        res = fit_cpca(
            runs,
            n_components=args.n_comps,
            rotate=None if args.rotate == "none" else args.rotate,
            normalize=not args.no_normalize,
            taper_frac=args.taper,
            tr=tr,
            device=device,
        )
    elif args.method == "cica":
        res = fit_complex_ica(
            runs,
            n_components=args.n_comps,
            nonlinearity=args.fun,
            max_iter=args.max_iter,
            seed=args.seed,
            normalize=not args.no_normalize,
            taper_frac=args.taper,
            tr=tr,
            device=device,
        )
    else:
        res = fit_tica(
            runs,
            n_components=args.n_comps,
            lag=args.lag,
            normalize=not args.no_normalize,
            tr=tr,
            device=device,
        )

    # Cross-depth propagation analysis when N_depths >= 2 and complex loadings exist.
    if depth_data is not None and depth_data.n_depths >= 2 and np.iscomplexobj(res.loadings):
        n_valid_v = int(depth_data.valid_mask.sum())
        res.depth_propagation = compute_depth_propagation(
            res.loadings,
            res.scores,
            n_vertices=n_valid_v,
            n_depths=depth_data.n_depths,
            tr=tr,
        )
        tsv_path = f"{prefix}_depth_propagation.tsv"
        dp = res.depth_propagation
        with open(tsv_path, "w") as fh:
            d_hdr = "\t".join(f"lag_s_{nm}" for nm in depth_data.depth_names)
            fh.write(
                f"component\tdom_freq_hz\tspearman_r\tlag_span_s\tlag_spread_s\tclass\t{d_hdr}\n"
            )
            for ci in range(res.loadings.shape[0]):
                lags = "\t".join(f"{v:.4f}" for v in dp.comp_depth_lag_s[ci])
                fh.write(
                    f"C{ci + 1}\t{res.dominant_freq_hz[ci]:.5f}\t{dp.spearman_r[ci]:.4f}\t"
                    f"{dp.lag_span_s[ci]:.4f}\t{dp.lag_spread_s[ci]:.4f}\t{dp.classification[ci]}\t{lags}\n"
                )
        print(f"  Wrote cross-depth propagation table: {tsv_path}")

    # Save numeric outputs.
    npz_path = f"{prefix}_results.npz"
    save_dict: dict[str, np.ndarray] = {
        "loadings": res.loadings,
        "scores": res.scores,
        "singular_values": res.singular_values,
        "explained_variance_ratio": res.explained_variance_ratio,
        "dominant_freq_hz": res.dominant_freq_hz,
    }
    if res.depth_propagation is not None:
        save_dict["depth_lag_s"] = res.depth_propagation.comp_depth_lag_s
        save_dict["depth_spearman_r"] = res.depth_propagation.spearman_r
        save_dict["vertex_lag_slope_s"] = res.depth_propagation.vertex_lag_slope_s
    np.savez(npz_path, **save_dict)

    # Save spatial maps as NIfTI when in volume mode.
    if vol_img is not None and vol_mask is not None:
        from fastfuncstuff.io.afni import save_nifti

        k = res.loadings.shape[0]
        for tag, arr2d in [
            ("magnitude", res.magnitude),
            ("phase", res.phase),
            ("real", np.real(res.loadings)),
            ("imag", np.imag(res.loadings)),
        ]:
            out_vol = np.zeros((*vol_img.shape[:3], k), dtype=np.float32)
            out_vol[vol_mask] = arr2d.T.astype(np.float32)
            save_nifti(
                out_vol,
                f"{prefix}_{tag}{pinfo.nifti_ext}",
                reference_img=args.input[0],
            )

    # Compute per-component circular phase spread (0 = zero-lag stationary, ->1 = broad traveling wave).
    phase_spread = []
    for ci in range(res.loadings.shape[0]):
        mag_c = res.magnitude[ci]
        thr = float(np.percentile(mag_c, 75.0)) if mag_c.size else 0.0
        sel = mag_c >= thr
        if np.any(sel) and np.iscomplexobj(res.loadings):
            w = mag_c[sel]
            r_len = float(
                np.abs(np.sum(w * np.exp(1j * res.phase[ci, sel]))) / max(float(w.sum()), 1e-12)
            )
            phase_spread.append(round(1.0 - r_len, 4))
        else:
            phase_spread.append(0.0)

    # Save summary JSON.
    phase_r2 = (
        res.phase_r2_share.tolist() if res.phase_r2_share.size else [0.0] * res.loadings.shape[0]
    )
    summary = {
        "method": res.method,
        "rotation": res.rotation,
        "n_components": int(res.loadings.shape[0]),
        "tr": tr,
        "explained_variance_ratio": res.explained_variance_ratio.tolist(),
        "phase_r2_share": [round(float(v), 4) for v in phase_r2],
        "dominant_freq_hz": res.dominant_freq_hz.tolist(),
        "phase_spread": phase_spread,
        "converged": res.converged,
        "n_iter": res.n_iter,
    }
    if res.depth_propagation is not None:
        summary["depth_classification"] = res.depth_propagation.classification
        summary["depth_spearman_r"] = res.depth_propagation.spearman_r.tolist()
        summary["depth_lag_span_s"] = res.depth_propagation.lag_span_s.tolist()
    with open(f"{prefix}_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    # Visuals & movies.
    plot_sets = set(args.plots)
    want_summary = "all" in plot_sets or "summary" in plot_sets
    want_cards = "all" in plot_sets or "cards" in plot_sets
    want_depths = "all" in plot_sets or "depths" in plot_sets

    plot_bg_vol = vol_mean_bg
    plot_bg_affine = vol_img.affine if vol_img is not None else None
    if vol_img is not None and (args.plot or args.movie):
        resolved_bg = _resolve_underlay(args.plot_underlay, args.fs_subj)
        if resolved_bg is not None:
            plot_bg_vol, plot_bg_affine, bg_label = resolved_bg
            print(f"  Using plot underlay: {bg_label} {plot_bg_vol.shape}")

    if args.plot:
        from fastfuncstuff.viz.dfc_plots import (
            plot_plexica_summary,
            render_complex_surface_figure,
            render_complex_volume_figure,
            render_depth_strip_figure,
        )

        if want_summary:
            p_sum = plot_plexica_summary(res, f"{prefix}_summary.png")
            print(f"  Wrote summary figure: {p_sum}")

        plot_indices = _parse_comp_selector(args.plot_comps, res.loadings.shape[0])

        if depth_data is not None and hemispheres is not None and (want_cards or want_depths):
            unpacked_mag = depth_data.unpack_vertex_depth(res.magnitude)
            unpacked_ph = depth_data.unpack_vertex_depth(res.phase)
            dp = res.depth_propagation
            for ci in plot_indices:
                mid_d = depth_data.n_depths // 2
                mag_h = {h: arr[:, mid_d, ci] for h, arr in unpacked_mag.items()}
                ph_h = {h: arr[:, mid_d, ci] for h, arr in unpacked_ph.items()}
                lag_h = None
                if dp is not None:
                    full_slope = np.zeros(depth_data.n_vertices, dtype=np.float32)
                    full_slope[depth_data.valid_mask] = dp.vertex_lag_slope_s[ci]
                    lag_h = {
                        info["hemi"]: full_slope[info["start"] : info["stop"]]
                        for info in depth_data.hemis
                    }
                tag = f" [{dp.classification[ci]}]" if dp is not None else ""
                if want_cards:
                    render_complex_surface_figure(
                        hemispheres,
                        mag_h,
                        ph_h,
                        f"{prefix}_comp{ci + 1:02d}_surface.png",
                        title=(
                            f"Component {ci + 1} ({res.explained_variance_ratio[ci] * 100:.1f}% var | "
                            f"phase R² share={phase_r2[ci] * 100:.1f}%){tag}"
                        ),
                        views=args.views,
                        lag_slope_by_hemi=lag_h,
                        score_k=res.scores[:, ci],
                        tr=tr,
                        phase_cmap=args.plot_phase_cmap,
                    )
                if want_depths and depth_data.n_depths >= 2:
                    mag_vd = {h: arr[:, :, ci] for h, arr in unpacked_mag.items()}
                    ph_vd = {h: arr[:, :, ci] for h, arr in unpacked_ph.items()}
                    render_depth_strip_figure(
                        hemispheres,
                        mag_vd,
                        ph_vd,
                        depth_data.depth_names,
                        f"{prefix}_comp{ci + 1:02d}_depths.png",
                        title=f"Component {ci + 1} Across Cortical Depths",
                        phase_cmap=args.plot_phase_cmap,
                    )
        elif vol_img is not None and vol_mask is not None and want_cards:
            v_mag = np.zeros(vol_img.shape[:3], dtype=np.float32)
            v_ph = np.zeros(vol_img.shape[:3], dtype=np.float32)
            for ci in plot_indices:
                v_mag.fill(0.0)
                v_ph.fill(0.0)
                v_mag[vol_mask] = res.magnitude[ci]
                v_ph[vol_mask] = res.phase[ci]
                render_complex_volume_figure(
                    v_mag,
                    v_ph,
                    f"{prefix}_comp{ci + 1:02d}_volume.png",
                    affine=vol_img.affine,
                    bg_vol=plot_bg_vol,
                    bg_affine=plot_bg_affine,
                    score_k=res.scores[:, ci],
                    tr=tr,
                    phase_cmap=args.plot_phase_cmap,
                    title=(
                        f"Component {ci + 1} ({res.explained_variance_ratio[ci] * 100:.1f}% var | "
                        f"phase R² share={phase_r2[ci] * 100:.1f}% | dom={res.dominant_freq_hz[ci]:.3f} Hz)"
                    ),
                )

    if args.movie and np.iscomplexobj(res.loadings):
        from fastfuncstuff.viz.dfc_plots import render_phase_wave_movie

        movie_indices = _parse_comp_selector(args.movie_comps, res.loadings.shape[0])
        for ci in movie_indices:
            frames, angles = reconstruct_phase_cycle(res.loadings[ci], n_frames=args.movie_frames)
            if depth_data is not None and hemispheres is not None:
                mid_d = depth_data.n_depths // 2

                def _map_fn(frame_1d, _mid=mid_d, _dd=depth_data):
                    u = _dd.unpack_vertex_depth(frame_1d)
                    return {h: arr[:, _mid] for h, arr in u.items()}

                mpath = render_phase_wave_movie(
                    frames,
                    angles,
                    f"{prefix}_comp{ci + 1:02d}_wave",
                    hemispheres=hemispheres,
                    hemi_map_fn=_map_fn,
                    score_k=res.scores[:, ci],
                    tr=tr,
                    views=args.views,
                    fps=args.movie_fps,
                    fmt=args.movie_fmt,
                    phase_cmap=args.plot_phase_cmap,
                    title=f"ffs_plexica C{ci + 1} ({res.dominant_freq_hz[ci]:.3f} Hz)",
                )
                print(f"  Wrote phase-wave movie: {mpath}")
            elif vol_img is not None and vol_mask is not None:
                mpath = render_phase_wave_movie(
                    frames,
                    angles,
                    f"{prefix}_comp{ci + 1:02d}_wave",
                    volume_shape=vol_img.shape[:3],
                    volume_mask=vol_mask,
                    affine=vol_img.affine,
                    bg_vol=plot_bg_vol,
                    bg_affine=plot_bg_affine,
                    score_k=res.scores[:, ci],
                    tr=tr,
                    fps=args.movie_fps,
                    fmt=args.movie_fmt,
                    phase_cmap=args.plot_phase_cmap,
                    title=f"ffs_plexica C{ci + 1} ({res.dominant_freq_hz[ci]:.3f} Hz)",
                )
                print(f"  Wrote phase-wave movie: {mpath}")

    print(f"  Done -> {npz_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
