#!/usr/bin/env python3
"""ffs_otalign -- Fused Unbalanced Gromov-Wasserstein & SpectralOT hyperalignment."""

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
  ffs_otalign -demo -prefix demo_otalign -device cpu

  # Pairwise FUGW alignment with spectral/coordinate geometry and split-half CV
  ffs_otalign -source sub01_feat.npy -target sub02_feat.npy \\
      -source_geom sub01_coords.npy -target_geom sub02_coords.npy \\
      -alpha 0.5 -rho 1.0 -eps 0.05 -cv -prefix sub01_to_sub02

  # Alpha Pareto sweep (functional ISC vs topological preservation)
  ffs_otalign -source sub01_feat.npy -target sub02_feat.npy \\
      -source_geom sub01_coords.npy -target_geom sub02_coords.npy \\
      -sweep_alpha -prefix pareto_out

  # Multi-subject functional-geometric barycenter template
  ffs_otalign -barycenter sub01.npy sub02.npy sub03.npy \\
      -geoms g01.npy g02.npy g03.npy -prefix group_bary

outputs:
  {prefix}_plan.npz          transport plan, aligned features, mass ratios, displacements
  {prefix}_summary.png       4-panel FUGW diagnostic figure
  {prefix}_pareto.png        functional-vs-topological Pareto frontier (with -sweep_alpha)
"""


def create_parser() -> FfsArgumentParser:
    parser = FfsArgumentParser(
        description="ffs_otalign - Fused Unbalanced Gromov-Wasserstein & SpectralOT hyperalignment",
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
    mode.add_argument("-source", default=None, help="Source features (.npy, .npz, .1D, or image)")
    mode.add_argument("-target", default=None, help="Target features (.npy, .npz, .1D, or image)")
    mode.add_argument(
        "-source_geom",
        default=None,
        help="Source geometry embedding or 3-D coordinates (.npy/.1D)",
    )
    mode.add_argument(
        "-target_geom",
        default=None,
        help="Target geometry embedding or 3-D coordinates (.npy/.1D)",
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
        "-coarse_landmarks",
        type=int,
        default=None,
        help="Enable landmark-accelerated coarse-to-fine FUGW above this vertex count",
    )

    ev = parser.add_argument_group("evaluation & plotting")
    ev.add_argument(
        "-cv",
        action="store_true",
        default=False,
        help="Run split-half cross-validated ISC and timepoint-retrieval evaluation",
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
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p)
    elif suffix == ".npz":
        z = np.load(p)
        arr = z[z.files[0]]
    elif suffix in {".1d", ".txt", ".tsv", ".csv"}:
        arr = np.loadtxt(p)
    else:
        from fastfuncstuff.io import load_image

        img = load_image(str(p))
        data = np.asarray(img.data, dtype=np.float32)
        arr = data.reshape(-1, data.shape[-1]) if data.ndim > 2 else data
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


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
    from fastfuncstuff.otalign import (
        align_subjects,
        evaluate_alignment_cv,
        fugw_barycenter,
        plot_alpha_pareto,
        plot_otalign_summary,
        sweep_alpha_pareto,
    )

    t0 = time.perf_counter()
    device = setup_device(args.device)
    rho = None if math.isinf(args.rho) else float(args.rho)
    prefix = Path(args.prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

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
            f"[ffs_otalign demo] Anatomical ISC={cv_res.mean_anatomical_isc:.3f} -> "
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

    if args.barycenter is not None:
        feats = [_load_matrix(p) for p in args.barycenter]
        geoms = [_load_matrix(p) for p in args.geoms] if args.geoms is not None else None
        bary = fugw_barycenter(
            feats,
            geometries_list=geoms,
            alpha=args.alpha,
            rho=rho,
            eps=args.eps,
            metric=args.metric,
            fugw_max_iter=args.max_iter,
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
            f"[ffs_otalign barycenter] {len(feats)} subjects -> "
            f"{prefix}_barycenter.npz ({time.perf_counter() - t0:.2f}s)"
        )
        return 0

    if args.source is None or args.target is None:
        parser.error("Provide -demo, -barycenter, or both -source and -target")

    feat_s = _load_matrix(args.source)
    feat_t = _load_matrix(args.target)
    geom_s = _load_matrix(args.source_geom) if args.source_geom else None
    geom_t = _load_matrix(args.target_geom) if args.target_geom else None

    cv_res = None
    if args.cv:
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
            max_iter=args.max_iter,
            device=device,
        )
        res = cv_res.align_result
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
            coarse_landmarks=args.coarse_landmarks,
            device=device,
            verbose=args.verbose,
        )

    np.savez_compressed(
        f"{prefix}_plan.npz",
        plan=res.plan,
        aligned_features=res.aligned_features,
        source_mass_ratio=res.source_mass_ratio,
        target_mass_ratio=res.target_mass_ratio,
        loss_history=np.asarray(res.loss_history, dtype=np.float32),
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
            max_iter=args.max_iter,
            device=device,
        )
        if not args.no_plots:
            plot_alpha_pareto(pareto, output_path=f"{prefix}_pareto.png")

    print(f"[ffs_otalign] Done in {time.perf_counter() - t0:.2f}s -> {prefix}_plan.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
