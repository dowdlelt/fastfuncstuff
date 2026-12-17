"""CLI for ffs_micare: GPU multi-echo ICA denoising (tedana's workflow).

Command: ffs_micare (registered as entry point in pyproject.toml)

Optimal combination, MA-PCA reduction, FastICA, TE-dependence metrics, a tedana
decision tree and removal of the rejected components -- tedana's defaults, so the same
inputs classify the same components -- with tedana's BIDS output names, so the outputs
drop into anything that reads tedana's.

Usage:
    ffs_micare -input echo1.nii.gz echo2.nii.gz echo3.nii.gz \\
        -tes 0.015 0.039 0.063 -mask brain.nii.gz -out_dir sub01_micare
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter, add_device_arg
from fastfuncstuff.cli_utils import add_verbose_arg, setup_device
from fastfuncstuff.processing.io import load_image, save_image


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(
        formatter_class=FfsHelpFormatter,
        prog="ffs_micare",
        description="Multi-echo ICA denoising on the GPU: tedana's core workflow (optimal "
        "combination, MA-PCA, FastICA, kappa/rho metrics, decision tree, denoising) with "
        "tedana's defaults and output names.",
    )
    p.add_argument(
        "-input", "-d", nargs="+", required=True, help="Per-echo 4D files, ascending TE."
    )
    p.add_argument(
        "-tes",
        "-e",
        nargs="+",
        type=float,
        required=True,
        help="Echo times in seconds (BIDS); millisecond values are detected and converted.",
    )
    p.add_argument("-out_dir", default=".", help="Output directory (created if missing).")
    p.add_argument("-prefix", default="", help="Filename prefix for every output.")
    p.add_argument(
        "-mask",
        default=None,
        help="Brain mask. Without one, 3dAutomask of the first echo's mean is used "
        "(tedana uses nilearn's compute_epi_mask, so masks -- and results -- differ).",
    )
    p.add_argument(
        "-tedpca",
        default="aic",
        help="PCA order: aic (default), kic, mdl, an integer number of components, or a "
        "fraction (0-1) of variance to keep.",
    )
    p.add_argument(
        "-tree",
        default="tedana_orig",
        help="Decision tree: tedana_orig (default), meica, minimal, or a tedana-format JSON.",
    )
    p.add_argument("-fittype", default="loglin", choices=["loglin", "curvefit"])
    p.add_argument("-combmode", default="t2s", choices=["t2s", "paid"])
    p.add_argument(
        "-masktype", nargs="+", default=["dropout"], choices=["dropout", "decay", "none"]
    )
    p.add_argument(
        "-ica_method",
        default="fastica",
        choices=["fastica", "robustica", "melodic", "infomax"],
        help="ICA on the reduced data:\n"
        "  fastica    tedana's default: scikit-learn FastICA (logcosh), reproduced exactly\n"
        "  robustica  tedana's robustica: DBSCAN consensus of -n_robust_runs FastICA runs\n"
        "  melodic    ffs_ica's MELODIC-style FastICA (row-centred whitening, pow3)\n"
        "  infomax    ffs_ica's extended InfoMax (GIFT/EEGLAB runica)",
    )
    p.add_argument(
        "-n_robust_runs",
        type=int,
        default=30,
        help="FastICA runs robustica clusters (tedana --n-robust-runs). All run as one "
        "batch on the device, so more runs cost little.",
    )
    p.add_argument(
        "-ica_fun",
        default=None,
        choices=["logcosh", "pow3", "cube", "exp"],
        help="FastICA contrast. Default: logcosh for fastica/robustica (tedana's), "
        "pow3 for melodic (MELODIC's). Ignored by infomax.",
    )
    p.add_argument("-seed", type=int, default=42, help="ICA seed (tedana --seed).")
    p.add_argument("-maxit", type=int, default=500, help="ICA iterations per attempt.")
    p.add_argument(
        "-maxrestart",
        type=int,
        default=10,
        help="Reseeded ICA attempts when FastICA fails to converge or no component is "
        "BOLD-like (not robustica, which tedana never restarts).",
    )
    p.add_argument(
        "-n_independent_echos",
        type=int,
        default=None,
        help="Independent echoes for the F-tests (EPTI); default: the number of echoes.",
    )
    p.add_argument("-dummy_scans", type=int, default=0, help="Drop this many leading volumes.")
    p.add_argument(
        "-mix",
        default=None,
        help="Use this mixing matrix (tedana desc-ICA_mixing.tsv) instead of PCA+ICA.",
    )
    p.add_argument(
        "-out_ext",
        default=".nii.gz",
        choices=[".nii.gz", ".nii", ".nii.zst"],
        help="Image format for every output.",
    )
    p.add_argument(
        "-accepted_ts",
        action="store_true",
        help="Also write the accepted (high-kappa) component series (desc-ICAAccepted_bold).",
    )
    p.add_argument(
        "-no_components",
        action="store_true",
        help="Skip the z-scored component maps (desc-ICA_stat-z_components).",
    )
    add_device_arg(p)
    add_verbose_arg(p)
    return p.parse_args(argv)


def _tes_ms(tes: list[float]) -> torch.Tensor:
    t = torch.tensor(tes, dtype=torch.float32)
    return t if float(t.max()) > 1.0 else t * 1000.0


def _tedpca_value(v: str) -> str | int | float:
    if v.lower() in ("aic", "kic", "mdl"):
        return v.lower()
    if "." in v:
        f = float(v)
        if not 0 < f < 1:
            raise SystemExit("-tedpca as a fraction must be in (0, 1)")
        return f
    return int(v)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if len(args.input) != len(args.tes):
        raise SystemExit(f"{len(args.input)} echo files but {len(args.tes)} echo times.")
    from fastfuncstuff.micare.workflow import run_micare

    device = setup_device(args.device)
    verb = args.verb
    t0 = time.perf_counter()
    tes = _tes_ms(args.tes)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=len(args.input)) as ex:
        loaded = list(ex.map(lambda f: load_image(f), args.input))
    header = loaded[0][1]
    vols = [v for v, _ in loaded]
    del loaded
    shape = tuple(vols[0].shape)
    if any(tuple(v.shape) != shape for v in vols) or len(shape) != 4:
        raise SystemExit("Every echo must be a 4D series of the same shape.")
    if args.dummy_scans:
        vols = [v[args.dummy_scans :] for v in vols]
    spatial = shape[1:]

    if args.mask:
        m, _ = load_image(args.mask)
        mask = (m if m.ndim == 3 else m[0]) > 0.5
        if tuple(mask.shape) != spatial:
            raise SystemExit("-mask grid does not match the echoes.")
    else:
        from fastfuncstuff.processing.mask import automask

        mask = automask(vols[0].mean(dim=0).to(device), device=device).cpu() > 0
    data_cat = vols[0].new_empty((int(mask.sum()), len(vols), vols[0].shape[0]))
    for e, v in enumerate(vols):
        data_cat[:, e] = v[:, mask].T
    del v
    del vols
    t_load = time.perf_counter() - t0
    n_v, n_e, n_t = data_cat.shape
    if verb >= 1:
        print(f"ffs_micare: {n_e} echoes, {n_t} volumes, {n_v} voxels, device={device}")

    mixing = None
    if args.mix:
        mixing = pd.read_table(args.mix).to_numpy(dtype=np.float64)
    res = run_micare(
        data_cat,
        tes,
        mask,
        compute_device=device,
        tedpca=_tedpca_value(args.tedpca),
        tree=args.tree,
        fittype=args.fittype,
        combmode=args.combmode,
        masktype=tuple(args.masktype),
        ica_method=args.ica_method,
        ica_fun=args.ica_fun,
        n_robust_runs=args.n_robust_runs,
        seed=args.seed,
        max_iter=args.maxit,
        max_restart=args.maxrestart,
        n_independent=args.n_independent_echos,
        mixing=mixing,
        want_accepted=args.accepted_ts,
        verbose=verb >= 2,
    )
    del data_cat

    t_save = time.perf_counter()
    pre = f"{out}/{args.prefix}"
    ext = args.out_ext
    mask_d = mask.cpu()

    def grid(values: torch.Tensor) -> torch.Tensor:
        values = values.cpu()
        if values.ndim == 1:
            g = torch.zeros(spatial, dtype=values.dtype, device=values.device)
            g[mask_d] = values
            return g
        g = torch.zeros((values.shape[1], *spatial), dtype=values.dtype, device=values.device)
        g[:, mask_d] = values.T
        return g

    jobs = [
        (grid(res.denoised), f"{pre}desc-denoised_bold{ext}", np.float32),
        (grid(res.optcom), f"{pre}desc-optcom_bold{ext}", np.float32),
        (grid(res.t2s / 1000.0), f"{pre}T2starmap{ext}", np.float32),
        (grid(res.s0), f"{pre}S0map{ext}", np.float32),
        (grid(res.adaptive.to(torch.float32)), f"{pre}desc-adaptiveGoodSignal_mask{ext}", np.int16),
    ]
    if res.accepted_ts is not None:
        jobs.append((grid(res.accepted_ts), f"{pre}desc-ICAAccepted_bold{ext}", np.float32))
    if not args.no_components:
        from fastfuncstuff.micare.metrics import standardized_betas

        den = res.adaptive >= 1
        z = torch.zeros(
            (n_v, res.mixing.shape[1]), device=res.optcom.device, dtype=res.optcom.dtype
        )
        z[den] = standardized_betas(res.optcom[den], res.mixing)
        jobs.append((grid(z), f"{pre}desc-ICA_stat-z_components{ext}", np.float32))
    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as ex:
        list(ex.map(lambda j: save_image(j[0], j[1], header_info=header, dtype=j[2]), jobs))

    from fastfuncstuff.design.spec import write_component_regressors

    rejected = (res.table["classification"] == "rejected").to_numpy(dtype=bool)
    write_component_regressors(f"{pre}rejected.1D", res.mixing[:, rejected])
    comp_names = res.table["Component"].tolist()
    pd.DataFrame(res.mixing, columns=comp_names).to_csv(
        f"{pre}desc-ICA_mixing.tsv", sep="\t", index=False
    )
    res.table.to_csv(f"{pre}desc-tedana_metrics.tsv", sep="\t", index=False)
    res.status.to_csv(f"{pre}desc-ICA_status_table.tsv", sep="\t", index=False)
    cross = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in res.cross.items()}
    with open(f"{pre}desc-ICACrossComponent_metrics.json", "w") as f:
        json.dump(cross, f, indent=2, default=float)
    info = {
        "n_components": int(res.mixing.shape[1]),
        "n_accepted": int((res.table["classification"] == "accepted").sum()),
        "n_rejected": int((res.table["classification"] == "rejected").sum()),
        "ica_seed": res.ica.seed,
        "ica_iterations": res.ica.n_iter,
        "ica_converged": res.ica.converged,
        "n_restarts": res.n_restarts,
        "ica_method": res.ica.method,
        **(
            {
                "robustica_clustering": res.ica.clustering,
                "robustica_mean_index_quality": res.ica.index_quality,
                "robustica_runs_not_converged": res.ica.n_nonconverged,
                "robustica_n_outliers": int((res.ica.labels == -1).sum()),
            }
            if res.ica.labels is not None
            else {}
        ),
        "timings_s": {"load": t_load, **res.timings, "save": time.perf_counter() - t_save},
    }
    if res.pca is not None:
        info["pca"] = {
            "criterion": res.pca.criterion,
            "aic": res.pca.n_aic,
            "kic": res.pca.n_kic,
            "mdl": res.pca.n_mdl,
            "varex_90": res.pca.n_varex_90,
            "varex_95": res.pca.n_varex_95,
            "subsample_depth": res.pca.subsample_depth,
        }
    with open(f"{pre}desc-micare_info.json", "w") as f:
        json.dump(info, f, indent=2)

    if verb >= 1:
        print(
            f"  {info['n_components']} components: {info['n_accepted']} accepted, "
            f"{info['n_rejected']} rejected ({res.ica.method} seed {res.ica.seed}, "
            f"{res.ica.n_iter} iterations)"
        )
        if res.ica.labels is not None:
            print(
                f"  robustica: {args.n_robust_runs} runs, {res.ica.clustering}, "
                f"{info['robustica_n_outliers']} outlier sources, "
                f"{res.ica.n_nonconverged} runs not converged, "
                f"mean index quality {res.ica.index_quality:.3f}"
            )
        tim = " | ".join(f"{k} {v:.2f}s" for k, v in info["timings_s"].items())
        print(f"  {tim}")
        print(f"Time: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
