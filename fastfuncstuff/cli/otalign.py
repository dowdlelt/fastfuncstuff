#!/usr/bin/env python3
"""ffs_z_otalign -- Fused Unbalanced Gromov-Wasserstein & SpectralOT hyperalignment."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter, add_device_arg

_EPILOG = """\
examples:
  # Self-contained synthetic misaligned cortical patch benchmark + diagnostic figures
  ffs_z_otalign -demo -prefix demo_otalign -device cpu

  # Pairwise alignment directly from FreeSurfer subjects + raw 4-D BOLD NIfTIs
  ffs_z_otalign -src_fs_subj /data/sub01 -src_vol sub01_run1.nii.gz sub01_run2.nii.gz \\
      -tgt_fs_subj /data/sub02 -tgt_vol sub02_run1.nii.gz sub02_run2.nii.gz \\
      -hemi lh -depth_frac 0.5 -prefix sub01_to_sub02

  # Pairwise alignment from loose white/pial meshes + 4-D BOLD NIfTIs
  ffs_z_otalign -src_white_mesh sub01.lh.white.gii -src_pial_mesh sub01.lh.pial.gii \\
      -src_vol sub01_bold.nii.gz \\
      -tgt_white_mesh sub02.lh.white.gii -tgt_pial_mesh sub02.lh.pial.gii \\
      -tgt_vol sub02_bold.nii.gz -prefix sub01_to_sub02

  # Multi-subject barycenter directly from FreeSurfer subjects + 4-D BOLD NIfTIs
  ffs_z_otalign -fs_subjs /data/sub01 /data/sub02 /data/sub03 \\
      -vols sub01_bold.nii.gz sub02_bold.nii.gz sub03_bold.nii.gz \\
      -hemi lh -prefix group_bary

  # Pairwise FUGW alignment from pre-extracted feature and geometry matrices
  ffs_z_otalign -source sub01_feat.npy -target sub02_feat.npy \\
      -source_geom sub01_coords.npy -target_geom sub02_coords.npy \\
      -alpha 0.5 -rho 1.0 -eps 0.05 -cv -prefix sub01_to_sub02

outputs:
  {prefix}_plan.npz               transport plan, aligned features, mass ratios, displacements
  {prefix}_aligned.func.gii       aligned source features on target mesh (surface modes)
  {prefix}_log2_mass_ratio.shape.gii  local areal expansion/compression map (surface modes)
  {prefix}_displacement_mm.shape.gii  expected cortical displacement in mm (surface modes)
  {prefix}_summary.png            4-panel FUGW diagnostic figure
  {prefix}_pareto.png             functional-vs-topological Pareto frontier (with -sweep_alpha)

references:
  Core method
    Thual A et al. (2022). Aligning individual brains with fused unbalanced
      Gromov-Wasserstein. NeurIPS. arXiv:2206.09398
    Sejourne T, Vialard FX, Peyre G (2021). The unbalanced Gromov-Wasserstein
      distance: conic formulation and relaxation. NeurIPS. arXiv:2009.04266
    Vayer T et al. (2020). Fused Gromov-Wasserstein distance for structured
      objects. Algorithms 13:212. doi:10.3390/a13090212
    Memoli F (2011). Gromov-Wasserstein distances and the metric approach to
      object matching. Found Comput Math 11:417. doi:10.1007/s10208-011-9093-5
  Solvers
    Cuturi M (2013). Sinkhorn distances: lightspeed computation of optimal
      transportation distances. NeurIPS. arXiv:1306.0895
    Chizat L et al. (2018). Scaling algorithms for unbalanced optimal transport
      problems. Math Comp 87:2563. doi:10.1090/mcom/3303
  Inspirations
    Haxby JV et al. (2011). A common, high-dimensional model of the
      representational space in human ventral temporal cortex (hyperalignment).
      Neuron 72:404. doi:10.1016/j.neuron.2011.08.026
    Bazeille T et al. (2019). Local optimal transport for functional brain
      template estimation. IPMI. doi:10.1007/978-3-030-20351-1_18
    Reuter M, Wolter FE, Peinecke N (2006). Laplace-Beltrami spectra as
      'Shape-DNA' (spectral geometry). CAD 38:342. doi:10.1016/j.cad.2005.10.011
"""


def create_parser() -> FfsArgumentParser:
    parser = FfsArgumentParser(
        prog="ffs_z_otalign",
        description="EXPERIMENTAL: synthetic-data tests only, not yet validated on real data.\nffs_z_otalign - Fused Unbalanced Gromov-Wasserstein & SpectralOT hyperalignment",
        epilog=_EPILOG,
        formatter_class=FfsHelpFormatter,
    )

    mode = parser.add_argument_group("modes & inputs")
    mode.add_argument(
        "-demo",
        action="store_true",
        default=False,
        help="Run a synthetic misaligned cortical patch benchmark and save diagnostic figures",
    )
    mode.add_argument(
        "-source",
        "-src_feat",
        dest="source",
        default=None,
        help="Source features (.npy, .npz, .1D, .func.gii, or image)",
    )
    mode.add_argument(
        "-target",
        "-tgt_feat",
        dest="target",
        default=None,
        help="Target features (.npy, .npz, .1D, .func.gii, or image)",
    )
    mode.add_argument(
        "-source_geom",
        "-src_mesh",
        dest="source_geom",
        default=None,
        help="Source geometry embedding, 3-D coordinates (.npy/.1D), or surface mesh (.surf.gii)",
    )
    mode.add_argument(
        "-target_geom",
        "-tgt_mesh",
        dest="target_geom",
        default=None,
        help="Target geometry embedding, 3-D coordinates (.npy/.1D), or surface mesh (.surf.gii)",
    )
    mode.add_argument(
        "-barycenter",
        nargs="+",
        default=None,
        metavar="FEAT",
        help="Multi-subject feature files to compute a FUGW functional-geometric barycenter",
    )
    mode.add_argument(
        "-geoms",
        nargs="+",
        default=None,
        metavar="GEOM",
        help="Per-subject geometry files corresponding to -barycenter",
    )
    mode.add_argument("-prefix", default="otalign_out", help="Output file prefix")

    fs = parser.add_argument_group("FreeSurfer / ribbon + 4-D BOLD inputs")
    fs.add_argument(
        "-src_fs_subj",
        default=None,
        help="Source FreeSurfer subject directory (uses surf/?h.<white> and <pial>)",
    )
    fs.add_argument(
        "-src_vol",
        nargs="+",
        default=None,
        metavar="VOL",
        help="One or more source 4-D BOLD NIfTI volumes to project onto the source ribbon",
    )
    fs.add_argument(
        "-tgt_fs_subj",
        default=None,
        help="Target FreeSurfer subject directory (uses surf/?h.<white> and <pial>)",
    )
    fs.add_argument(
        "-tgt_vol",
        nargs="+",
        default=None,
        metavar="VOL",
        help="One or more target 4-D BOLD NIfTI volumes to project onto the target ribbon",
    )
    fs.add_argument(
        "-src_white_mesh",
        nargs="+",
        default=None,
        metavar="MESH",
        help="Source white surface mesh file(s) (alternative to -src_fs_subj)",
    )
    fs.add_argument(
        "-src_pial_mesh",
        nargs="+",
        default=None,
        metavar="MESH",
        help="Source pial surface mesh file(s) (alternative to -src_fs_subj)",
    )
    fs.add_argument(
        "-tgt_white_mesh",
        nargs="+",
        default=None,
        metavar="MESH",
        help="Target white surface mesh file(s) (alternative to -tgt_fs_subj)",
    )
    fs.add_argument(
        "-tgt_pial_mesh",
        nargs="+",
        default=None,
        metavar="MESH",
        help="Target pial surface mesh file(s) (alternative to -tgt_fs_subj)",
    )
    fs.add_argument(
        "-src_cortex_label",
        nargs="+",
        default=None,
        metavar="LABEL",
        help="Optional source ?h.cortex.label to exclude the medial wall",
    )
    fs.add_argument(
        "-tgt_cortex_label",
        nargs="+",
        default=None,
        metavar="LABEL",
        help="Optional target ?h.cortex.label to exclude the medial wall",
    )
    fs.add_argument(
        "-fs_subjs",
        nargs="+",
        default=None,
        metavar="SUBJ_DIR",
        help="Multi-subject FreeSurfer subject directories for barycenter estimation",
    )
    fs.add_argument(
        "-vols",
        nargs="+",
        default=None,
        metavar="VOL",
        help=(
            "Per-subject 4-D BOLD NIfTI volume(s) matching -fs_subjs "
            "(separate multiple runs for one subject with commas)"
        ),
    )
    fs.add_argument(
        "-hemi",
        default="lh",
        choices=("lh", "rh"),
        help="Cortical hemisphere to project and align",
    )
    fs.add_argument("-white", default="white", help="White surface name in surf/ (?h.<white>)")
    fs.add_argument("-pial", default="pial", help="Pial surface name in surf/ (?h.<pial>)")
    fs.add_argument(
        "-depth_frac",
        type=float,
        default=0.5,
        help="Equivolume cortical depth fraction in [0, 1] (0=white, 0.5=mid, 1=pial)",
    )
    fs.add_argument(
        "-depth_range",
        nargs=2,
        type=float,
        default=None,
        metavar=("LO", "HI"),
        help="Optional equivolume depth range [LO, HI] to average across when projecting",
    )
    fs.add_argument(
        "-depth_interp",
        default="linear",
        choices=("linear", "cubic", "nearest"),
        help="Volume interpolation mode for cortical surface projection",
    )

    opt = parser.add_argument_group("FUGW hyperparameters")
    opt.add_argument(
        "-alpha",
        type=float,
        default=0.5,
        help="Trade-off between functional cost (0) and geometric GW structure (1)",
    )
    opt.add_argument(
        "-rho",
        type=float,
        default=1.0,
        help="KL marginal relaxation weight (use inf for strictly balanced OT)",
    )
    opt.add_argument(
        "-eps",
        type=float,
        default=0.05,
        help="Entropic regularization strength",
    )
    opt.add_argument(
        "-metric",
        default="correlation",
        choices=("correlation", "euclidean"),
        help="Functional dissimilarity metric",
    )
    opt.add_argument("-max_iter", type=int, default=35, help="Max FUGW outer BCD iterations")
    opt.add_argument(
        "-coarse_threshold",
        type=int,
        default=4000,
        help="Auto-switch to coarse-to-fine FUGW whenever max(N_s, N_t) exceeds this vertex count",
    )
    opt.add_argument(
        "-coarse_landmarks",
        type=int,
        default=None,
        help="Explicit landmark count for coarse-to-fine FUGW (default: auto when above threshold)",
    )

    ev = parser.add_argument_group("evaluation & plotting")
    ev.add_argument(
        "-cv",
        action="store_true",
        default=False,
        help="Run split-half cross-validated ISC and timepoint-retrieval evaluation",
    )
    ev.add_argument(
        "-no_cv",
        action="store_true",
        default=False,
        help="Disable automatic split-half CV (normally enabled when multi-run or T >= 20)",
    )
    ev.add_argument(
        "-sweep_alpha",
        action="store_true",
        default=False,
        help="Sweep alpha in [0, 1] and plot the functional-vs-topological Pareto frontier",
    )
    ev.add_argument(
        "-alphas",
        nargs="+",
        type=float,
        default=[0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
        help="Alpha grid for -sweep_alpha",
    )
    ev.add_argument(
        "-no_plots",
        action="store_true",
        default=False,
        help="Skip saving PNG diagnostic figures",
    )

    rt = parser.add_argument_group("runtime")
    add_device_arg(rt)
    rt.add_argument("-verbose", action="store_true", default=False, help="Show progress bars")
    return parser


def _load_matrix(path_str: str) -> np.ndarray:
    p = Path(path_str)
    name_low = p.name.lower()
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p)
    elif suffix == ".npz":
        z = np.load(p)
        arr = z[z.files[0]]
    elif suffix in {".1d", ".txt", ".tsv", ".csv"}:
        arr = np.loadtxt(p)
    elif name_low.endswith(".gii"):
        from fastfuncstuff.io.gifti import load_gifti_data

        arr, _ = load_gifti_data(p)
    else:
        from fastfuncstuff.io.afni import load_nifti

        img = load_nifti(p)
        data = np.asarray(img.dataobj, dtype=np.float32)
        arr = data.reshape(-1, data.shape[-1]) if data.ndim > 2 else data
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def _load_geom_or_mesh(path_str: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Load either a geometry matrix or a surface mesh, returning ``(coords, faces_or_None)``."""
    p = Path(path_str)
    suffix = p.suffix.lower()
    if suffix in {".npy", ".npz", ".1d", ".txt", ".tsv", ".csv"}:
        return _load_matrix(path_str), None
    from fastfuncstuff.io.freesurfer import read_scanner_surface

    verts, faces = read_scanner_surface(p)
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64)


def _resolve_coarse_landmarks(
    n_max: int,
    coarse_landmarks: int | None,
    coarse_threshold: int,
) -> int | None:
    if coarse_landmarks is not None:
        return int(coarse_landmarks)
    if n_max > coarse_threshold:
        return min(256, max(16, int(coarse_threshold)))
    return None


def _make_demo_patch(
    grid_n: int = 10, n_time: int = 40, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic cortical patch with rotated/shifted functional topography."""
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.linspace(-1.0, 1.0, grid_n), np.linspace(-1.0, 1.0, grid_n))
    coords = np.stack([xs.ravel(), ys.ravel(), np.zeros(grid_n * grid_n)], axis=1).astype(
        np.float32
    )

    # Shared latent retinotopic/functional timecourses for 6 spatial basis fields.
    n_basis = 6
    latent = rng.standard_normal((n_basis, n_time)).astype(np.float32)

    def _fields(xy: np.ndarray) -> np.ndarray:
        u, v = xy[:, 0], xy[:, 1]
        b = np.stack(
            [
                np.sin(np.pi * u),
                np.cos(np.pi * v),
                np.sin(np.pi * (u + v) * 0.7),
                np.cos(np.pi * (u - v) * 0.7),
                np.exp(-((u - 0.35) ** 2 + (v + 0.25) ** 2) / 0.25),
                np.exp(-((u + 0.4) ** 2 + (v - 0.35) ** 2) / 0.25),
            ],
            axis=1,
        )
        return (b @ latent).astype(np.float32)

    # Target has a 25-degree rotation + smooth shift relative to source.
    theta = np.deg2rad(25.0)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy_warped = coords[:, :2] @ rot.T + np.array([[0.18, -0.12]])

    feat_s = _fields(coords[:, :2]) + 0.15 * rng.standard_normal((coords.shape[0], n_time)).astype(
        np.float32
    )
    feat_t = _fields(xy_warped) + 0.15 * rng.standard_normal((coords.shape[0], n_time)).astype(
        np.float32
    )
    return feat_s, feat_t, coords, coords.copy()


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)

    from fastfuncstuff.cli_utils import setup_device
    from fastfuncstuff.io.gifti import mesh_fingerprint
    from fastfuncstuff.otalign import (
        SubjectSurfaceData,
        align_subjects,
        evaluate_alignment_cv,
        fugw_barycenter,
        load_subject_from_ribbon,
        plot_alpha_pareto,
        plot_otalign_summary,
        save_barycenter_gifti,
        save_otalign_giftis,
        sweep_alpha_pareto,
        transport_features,
    )

    t0 = time.perf_counter()
    device = setup_device(args.device)
    rho = None if math.isinf(args.rho) else float(args.rho)
    prefix = Path(args.prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    log_fn = print if args.verbose else None
    depth_range = tuple(args.depth_range) if args.depth_range is not None else None

    if args.demo:
        feat_s, feat_t, coords_s, coords_t = _make_demo_patch()
        cv_res = evaluate_alignment_cv(
            feat_s,
            feat_t,
            geom_s=coords_s,
            geom_t=coords_t,
            coords_s=coords_s,
            coords_t=coords_t,
            alpha=args.alpha,
            rho=rho,
            eps=args.eps,
            metric=args.metric,
            max_iter=args.max_iter,
            device=device,
        )
        res = cv_res.align_result
        np.savez_compressed(
            f"{prefix}_plan.npz",
            plan=res.plan,
            aligned_features=res.aligned_features,
            source_mass_ratio=res.source_mass_ratio,
            target_mass_ratio=res.target_mass_ratio,
            anatomical_isc=cv_res.anatomical_isc,
            aligned_isc=cv_res.aligned_isc,
        )
        print(
            f"[ffs_z_otalign demo] Anatomical ISC={cv_res.mean_anatomical_isc:.3f} -> "
            f"FUGW ISC={cv_res.mean_aligned_isc:.3f} | "
            f"Retrieval={100 * (cv_res.retrieval_acc_anatomical or 0):.1f}% -> "
            f"{100 * cv_res.retrieval_acc_aligned:.1f}% | "
            f"Topo={cv_res.topological_preservation:.3f} ({time.perf_counter() - t0:.2f}s)"
        )
        if not args.no_plots:
            plot_otalign_summary(res, cv_res, output_path=f"{prefix}_summary.png")
        if args.sweep_alpha:
            pareto = sweep_alpha_pareto(
                feat_s,
                feat_t,
                geom_s=coords_s,
                geom_t=coords_t,
                coords_s=coords_s,
                coords_t=coords_t,
                alphas=tuple(args.alphas),
                rho=rho,
                eps=args.eps,
                metric=args.metric,
                max_iter=args.max_iter,
                device=device,
            )
            if not args.no_plots:
                plot_alpha_pareto(pareto, output_path=f"{prefix}_pareto.png")
        return 0

    # --- Multi-subject barycenter from FreeSurfer subjects + 4-D BOLD volumes ---
    if args.fs_subjs is not None:
        if args.vols is None or len(args.vols) != len(args.fs_subjs):
            parser.error(
                "-fs_subjs requires -vols with one entry per subject "
                "(comma-separated if a subject has multiple runs)"
            )
        subjects = [
            load_subject_from_ribbon(
                fs_subj=subj,
                white=args.white,
                pial=args.pial,
                hemi=args.hemi,
                vols=[v.strip() for v in vol_spec.split(",") if v.strip()],
                depth_frac=args.depth_frac,
                depth_range=depth_range,
                interp=args.depth_interp,
                log=log_fn,
            )
            for subj, vol_spec in zip(args.fs_subjs, args.vols, strict=True)
        ]
        feats = [s.features for s in subjects]
        geoms = [s.vertices for s in subjects]
        n_max = max(f.shape[0] for f in feats)
        landmarks = _resolve_coarse_landmarks(n_max, args.coarse_landmarks, args.coarse_threshold)
        bary = fugw_barycenter(
            feats,
            geometries_list=geoms,
            alpha=args.alpha,
            rho=rho,
            eps=args.eps,
            metric=args.metric,
            fugw_max_iter=args.max_iter,
            coarse_landmarks=landmarks,
            device=device,
            verbose=args.verbose,
        )
        np.savez_compressed(
            f"{prefix}_barycenter.npz",
            barycenter_features=bary.barycenter_features,
            barycenter_geometry=(
                bary.barycenter_geometry if bary.barycenter_geometry is not None else np.array([])
            ),
            loss_history=np.asarray(bary.loss_history, dtype=np.float32),
        )
        gii_path = save_barycenter_gifti(
            prefix,
            barycenter_features=bary.barycenter_features,
            template_surface=subjects[0],
        )
        print(
            f"[ffs_z_otalign barycenter] {len(subjects)} FreeSurfer subjects ({args.hemi}) -> "
            f"{prefix}_barycenter.npz, {gii_path.name} ({time.perf_counter() - t0:.2f}s)"
        )
        return 0

    if args.barycenter is not None:
        feats = [_load_matrix(p) for p in args.barycenter]
        geoms = [_load_geom_or_mesh(p)[0] for p in args.geoms] if args.geoms is not None else None
        n_max = max(f.shape[0] for f in feats)
        landmarks = _resolve_coarse_landmarks(n_max, args.coarse_landmarks, args.coarse_threshold)
        bary = fugw_barycenter(
            feats,
            geometries_list=geoms,
            alpha=args.alpha,
            rho=rho,
            eps=args.eps,
            metric=args.metric,
            fugw_max_iter=args.max_iter,
            coarse_landmarks=landmarks,
            device=device,
            verbose=args.verbose,
        )
        np.savez_compressed(
            f"{prefix}_barycenter.npz",
            barycenter_features=bary.barycenter_features,
            barycenter_geometry=(
                bary.barycenter_geometry if bary.barycenter_geometry is not None else np.array([])
            ),
            loss_history=np.asarray(bary.loss_history, dtype=np.float32),
        )
        print(
            f"[ffs_z_otalign barycenter] {len(feats)} subjects -> "
            f"{prefix}_barycenter.npz ({time.perf_counter() - t0:.2f}s)"
        )
        return 0

    # --- Pairwise alignment: FreeSurfer/ribbon + 4-D BOLD OR pre-extracted features ---
    use_ribbon_src = (
        args.src_fs_subj is not None
        or args.src_white_mesh is not None
        or args.src_pial_mesh is not None
    )
    use_ribbon_tgt = (
        args.tgt_fs_subj is not None
        or args.tgt_white_mesh is not None
        or args.tgt_pial_mesh is not None
    )

    tgt_surface: SubjectSurfaceData | None = None
    run_lengths: list[int] | None = None

    if use_ribbon_src or use_ribbon_tgt:
        if not (use_ribbon_src and use_ribbon_tgt):
            parser.error(
                "Ribbon mode requires both source (-src_fs_subj or -src_white_mesh/-src_pial_mesh) "
                "and target (-tgt_fs_subj or -tgt_white_mesh/-tgt_pial_mesh) surfaces"
            )
        if not args.src_vol or not args.tgt_vol:
            parser.error("Ribbon mode requires both -src_vol and -tgt_vol 4-D BOLD NIfTI volume(s)")

        src_sub = load_subject_from_ribbon(
            fs_subj=args.src_fs_subj,
            white_mesh=args.src_white_mesh,
            pial_mesh=args.src_pial_mesh,
            cortex_label=args.src_cortex_label,
            white=args.white,
            pial=args.pial,
            hemi=args.hemi,
            vols=args.src_vol,
            depth_frac=args.depth_frac,
            depth_range=depth_range,
            interp=args.depth_interp,
            log=log_fn,
        )
        tgt_sub = load_subject_from_ribbon(
            fs_subj=args.tgt_fs_subj,
            white_mesh=args.tgt_white_mesh,
            pial_mesh=args.tgt_pial_mesh,
            cortex_label=args.tgt_cortex_label,
            white=args.white,
            pial=args.pial,
            hemi=args.hemi,
            vols=args.tgt_vol,
            depth_frac=args.depth_frac,
            depth_range=depth_range,
            interp=args.depth_interp,
            log=log_fn,
        )
        feat_s, feat_t = src_sub.features, tgt_sub.features
        geom_s, geom_t = src_sub.vertices, tgt_sub.vertices
        tgt_surface = tgt_sub
        if src_sub.run_lengths == tgt_sub.run_lengths:
            run_lengths = src_sub.run_lengths
    else:
        if args.source is None or args.target is None:
            parser.error(
                "Provide -demo, -barycenter / -fs_subjs, ribbon inputs "
                "(-src_fs_subj/-src_vol & -tgt_fs_subj/-tgt_vol), or both -source and -target"
            )
        feat_s = _load_matrix(args.source)
        feat_t = _load_matrix(args.target)
        geom_s = None
        geom_t = None
        if args.source_geom:
            geom_s, _ = _load_geom_or_mesh(args.source_geom)
        if args.target_geom:
            geom_t, tgt_faces = _load_geom_or_mesh(args.target_geom)
            if tgt_faces is not None and geom_t.shape[0] == feat_t.shape[0]:
                tgt_surface = SubjectSurfaceData(
                    features=feat_t,
                    vertices=geom_t,
                    faces=tgt_faces,
                    full_vertices=geom_t,
                    cortex_mask=None,
                    hemi=args.hemi,
                    run_lengths=[int(feat_t.shape[1])],
                    fingerprint=mesh_fingerprint(tgt_faces, geom_t.shape[0]),
                    n_vertices_full=int(geom_t.shape[0]),
                )

    n_max = max(feat_s.shape[0], feat_t.shape[0])
    landmarks = _resolve_coarse_landmarks(n_max, args.coarse_landmarks, args.coarse_threshold)
    if landmarks is not None and args.verbose:
        print(
            f"[ffs_z_otalign] Large mesh (max V={n_max:,} > {args.coarse_threshold:,}) -> "
            f"coarse-to-fine FUGW ({landmarks} landmarks)"
        )

    n_time = feat_s.shape[1]
    auto_cv = (
        not args.no_cv
        and n_time >= 4
        and ((run_lengths is not None and len(run_lengths) >= 2) or n_time >= 20)
    )
    run_cv = args.cv or auto_cv

    cv_res = None
    if run_cv:
        cv_res = evaluate_alignment_cv(
            feat_s,
            feat_t,
            geom_s=geom_s,
            geom_t=geom_t,
            coords_s=geom_s,
            coords_t=geom_t,
            alpha=args.alpha,
            rho=rho,
            eps=args.eps,
            metric=args.metric,
            run_lengths=run_lengths,
            max_iter=args.max_iter,
            coarse_landmarks=landmarks,
            device=device,
        )
        res = cv_res.align_result
        plan_op = res.plan if res.plan is not None else res.tiled_plan
        assert plan_op is not None
        aligned_full = transport_features(plan_op, feat_s)
    else:
        res = align_subjects(
            feat_s,
            feat_t,
            geom_s=geom_s,
            geom_t=geom_t,
            coords_s=geom_s,
            coords_t=geom_t,
            alpha=args.alpha,
            rho=rho,
            eps=args.eps,
            metric=args.metric,
            max_iter=args.max_iter,
            coarse_landmarks=landmarks,
            device=device,
            verbose=args.verbose,
        )
        aligned_full = res.aligned_features

    save_payload: dict[str, np.ndarray] = {
        "aligned_features": aligned_full,
        "source_mass_ratio": res.source_mass_ratio,
        "target_mass_ratio": res.target_mass_ratio,
        "log2_area_ratio_source": res.log2_area_ratio_source,
        "log2_area_ratio_target": res.log2_area_ratio_target,
        "loss_history": np.asarray(res.loss_history, dtype=np.float32),
    }
    if res.plan is not None:
        save_payload["plan"] = res.plan
    elif res.tiled_plan is not None:
        save_payload["u"] = res.tiled_plan.u.detach().cpu().numpy().astype(np.float32)
        save_payload["v"] = res.tiled_plan.v.detach().cpu().numpy().astype(np.float32)
        save_payload["log_a"] = res.tiled_plan.log_a.detach().cpu().numpy().astype(np.float32)
        save_payload["log_b"] = res.tiled_plan.log_b.detach().cpu().numpy().astype(np.float32)
    if res.displacement_source is not None:
        save_payload["displacement_source"] = res.displacement_source
    if res.displacement_target is not None:
        save_payload["displacement_target"] = res.displacement_target
    if cv_res is not None:
        save_payload["aligned_isc"] = cv_res.aligned_isc
        if cv_res.anatomical_isc is not None:
            save_payload["anatomical_isc"] = cv_res.anatomical_isc
    np.savez_compressed(f"{prefix}_plan.npz", **save_payload)

    written_giis: list[Path] = []
    if tgt_surface is not None:
        written_giis = save_otalign_giftis(
            prefix,
            aligned_features=aligned_full,
            log2_mass_ratio=res.log2_area_ratio_target,
            displacement_mm=res.displacement_target,
            target_surface=tgt_surface,
        )

    if not args.no_plots:
        plot_otalign_summary(res, cv_res, output_path=f"{prefix}_summary.png")

    if args.sweep_alpha:
        pareto = sweep_alpha_pareto(
            feat_s,
            feat_t,
            geom_s=geom_s,
            geom_t=geom_t,
            coords_s=geom_s,
            coords_t=geom_t,
            alphas=tuple(args.alphas),
            rho=rho,
            eps=args.eps,
            metric=args.metric,
            run_lengths=run_lengths,
            max_iter=args.max_iter,
            coarse_landmarks=landmarks,
            device=device,
        )
        if not args.no_plots:
            plot_alpha_pareto(pareto, output_path=f"{prefix}_pareto.png")

    gii_note = f", {', '.join(p.name for p in written_giis)}" if written_giis else ""
    if cv_res is not None:
        anat_str = (
            f"Anat ISC={cv_res.mean_anatomical_isc:.3f} -> "
            if cv_res.mean_anatomical_isc is not None
            else ""
        )
        print(
            f"[ffs_z_otalign] {anat_str}FUGW ISC={cv_res.mean_aligned_isc:.3f} | "
            f"Topo={cv_res.topological_preservation:.3f} "
            f"({time.perf_counter() - t0:.2f}s) -> {prefix}_plan.npz{gii_note}"
        )
    else:
        print(
            f"[ffs_z_otalign] Done in {time.perf_counter() - t0:.2f}s -> {prefix}_plan.npz{gii_note}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
