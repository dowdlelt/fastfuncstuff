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
    from fastfuncstuff.topography.series import load_row_region, load_row_series, save_row_maps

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
        sim = eta2_similarity(
            series.data[roi], series.data[~roi], device=device, verbose=args.verb > 0
        )
        maps, evals = laplacian_eigenmaps(sim, k, knn=args.knn)
        maps = orient_signs(maps)
        names = [f"connectopic_{i + 1}" for i in range(k)]
        written = save_row_maps(series, maps, stem, names, rows=np.flatnonzero(roi))
        np.savetxt(f"{stem}_eigenvalues.1D", evals, fmt="%.6g", header="Laplacian eigenvalue")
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
    if series.kind == "surface" and not getattr(args, "hemi_dir", None):
        remove_hemi_merge(series.template, verbose=False)
    if args.verb:
        print(f"[ffs_gradients] done in {time.time() - t0:.1f} s -> {', '.join(written)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
