"""CLI for ffs_micare: GPU multi-echo ICA denoising (tedana's workflow).

Command: ffs_micare (registered as entry point in pyproject.toml)

Optimal combination, MA-PCA reduction, FastICA, TE-dependence metrics, a tedana
decision tree and removal of the rejected components -- tedana's defaults, so the same
inputs classify the same components -- with tedana's BIDS output names, so the outputs
drop into anything that reads tedana's. ``-engine tedana`` runs tedana itself instead.

Usage:
    ffs_micare -input echo1.nii.gz echo2.nii.gz echo3.nii.gz \\
        -tes 0.015 0.039 0.063 -mask brain.nii.gz -out_dir sub01_micare
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fastfuncstuff.cli_help import FfsArgumentParser, FfsHelpFormatter, add_device_arg
from fastfuncstuff.cli_utils import (
    add_batch_args,
    add_verbose_arg,
    collect_batch_jobs,
    run_batch_jobs,
    setup_device,
)
from fastfuncstuff.processing.io import load_image, save_image


def parse_args(
    argv: list[str] | None = None, namespace: argparse.Namespace | None = None
) -> argparse.Namespace:
    p = FfsArgumentParser(
        formatter_class=FfsHelpFormatter,
        prog="ffs_micare",
        description="Multi-echo ICA denoising on the GPU: tedana's core workflow (optimal "
        "combination, MA-PCA, FastICA, kappa/rho metrics, decision tree, denoising) with "
        "tedana's defaults and output names.",
    )
    p.add_argument(
        "-input", "-d", nargs="+", default=None, help="Per-echo 4D files, ascending TE [required]."
    )
    p.add_argument(
        "-tes",
        "-e",
        nargs="+",
        type=float,
        default=None,
        help="Echo times in seconds (BIDS); millisecond values are detected and converted "
        "[required].",
    )
    p.add_argument("-out_dir", default=".", help="Output directory (created if missing).")
    p.add_argument("-prefix", default="", help="Filename prefix for every output.")
    add_batch_args(
        p,
        tool="ffs_micare",
        what="multi-echo runs",
        example="-input e1.nii e2.nii e3.nii -tes 0.015 0.039 0.063 -prefix run1.",
        skip_note="-out_dir / -prefix (the denoised series, rejected.1D and the metrics table)",
    )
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
    g = p.add_argument_group("Another program's components")
    g.add_argument(
        "-engine",
        choices=("ffs", "tedana"),
        default="ffs",
        help="Who does the work. tedana: your own tedana install (found by ffs_util_config) "
        "with our mask, on the CPU whatever -device says. The files keep their names, and the "
        "rest of what it writes, its report included, goes to PREFIX + tedana/. It uses one "
        "core, so give a batch of runs -batch_jobs auto.",
    )
    g.add_argument(
        "-engine_opts",
        default=None,
        metavar="'OPTS'",
        help="More options in tedana's own words, as one string with an = sign, e.g. "
        "-engine tedana -engine_opts='--tedort --gscontrol mir'.",
    )
    add_device_arg(p)
    add_verbose_arg(p)
    return p.parse_args(argv, namespace)


# ours alone; tedana has no such setting
_ENGINE_CANNOT = ("ica_fun", "accepted_ts")
_TEDANA_CHOICES = {"combmode": ("t2s",), "ica_method": ("fastica", "robustica")}
# handed over only when changed: the defaults are tedana's own
_TEDANA_FLAGS = {
    "tedpca": "--tedpca",
    "tree": "--tree",
    "fittype": "--fittype",
    "masktype": "--masktype",
    "ica_method": "--ica-method",
    "n_robust_runs": "--n-robust-runs",
    "seed": "--seed",
    "maxit": "--maxit",
    "maxrestart": "--maxrestart",
    "n_independent_echos": "--n-independent-echos",
    "mix": "--mix",
}


def engine_clashes(args: argparse.Namespace) -> list[str]:
    """Options set here that tedana cannot honour."""
    defaults = vars(parse_args([]))
    bad = [k for k in _ENGINE_CANNOT if getattr(args, k) != defaults[k]]
    return bad + [
        f"{k} {getattr(args, k)}" for k, ok in _TEDANA_CHOICES.items() if getattr(args, k) not in ok
    ]


def _tedana_opts(args: argparse.Namespace) -> list[str]:
    defaults = vars(parse_args([]))
    words: list[str] = []
    for key, flag in _TEDANA_FLAGS.items():
        value = getattr(args, key)
        if value == defaults[key]:
            continue
        if key in ("tree", "mix") and os.path.exists(value):  # it runs in another folder
            value = os.path.abspath(value)
        words += [flag, *(str(v) for v in (value if isinstance(value, list) else [value]))]
    return words + shlex.split(args.engine_opts or "")


def _validate(args: argparse.Namespace) -> None:
    if not args.input or not args.tes:
        raise SystemExit("ffs_micare needs -input and -tes (or -batch FILE).")
    if len(args.input) != len(args.tes):
        raise SystemExit(f"{len(args.input)} echo files but {len(args.tes)} echo times.")
    if args.engine == "ffs":
        if args.engine_opts:
            raise SystemExit("-engine_opts is for -engine tedana.")
        return
    from fastfuncstuff.external import ExternalToolError, require

    if clash := engine_clashes(args):
        raise SystemExit("-engine tedana cannot take " + ", ".join(f"-{c}" for c in clash))
    try:
        require(args.engine)
    except ExternalToolError as exc:
        raise SystemExit(str(exc)) from None


def _expected_outputs(args: argparse.Namespace) -> list[str]:
    pre = f"{Path(args.out_dir)}/{args.prefix}"
    return [
        f"{pre}desc-denoised_bold{args.out_ext}",
        f"{pre}rejected.1D",
        f"{pre}desc-tedana_metrics.tsv",
    ]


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
    # TF32 moved kappa by up to 7 on a real run and flipped components; it saves no time
    device = setup_device(args.device, tf32=False)
    if args.batch is not None or args.batch_run:
        run_batch_jobs(
            tool="ffs_micare",
            jobs=collect_batch_jobs(args.batch, args.batch_run),
            device=device,
            parse_line=lambda line, base: parse_args(shlex.split(line), base),
            defaults=args,
            dispatch=_run,
            validate=_validate,
            is_nested=lambda ra: ra.batch is not None or ra.batch_run is not None,
            expected_outputs=_expected_outputs,
            skip_existing=args.batch_skip,
            verb=args.verb,
        )
        return
    _validate(args)
    _run(args, device)


def _run_tedana(args, echoes, mask, header, out: Path) -> None:
    """tedana's answer under our file names, the rest of what it wrote in PREFIX + tedana/."""
    import shutil

    from fastfuncstuff.design.spec import write_component_regressors
    from fastfuncstuff.external import ExternalToolError, run_tedana
    from fastfuncstuff.io.dsetinfo import read_info

    pre = f"{out}/{args.prefix}"
    tr = read_info(args.input[0]).tr
    tes = [t / 1000 for t in args.tes] if max(args.tes) > 1.0 else args.tes  # as in _tes_ms
    with tempfile.TemporaryDirectory(prefix=".tedana_", dir=out) as tmp:
        try:
            got = run_tedana(
                echoes, tes, mask, header["affine"], tr or 1.0,
                Path(tmp).resolve(), opts=_tedana_opts(args), verb=args.verb,
            )  # fmt: skip
        except ExternalToolError as exc:
            raise SystemExit(f"Error: {exc}") from None
        table = pd.read_table(got / "desc-tedana_metrics.tsv")
        # with --tedort it removed these, not the ones in the mixing matrix
        orth = got / "desc-ICAOrth_mixing.tsv"
        mixing = pd.read_table(orth if orth.exists() else got / "desc-ICA_mixing.tsv")
        gone = table.loc[table["classification"] == "rejected", "Component"].tolist()

        images = ["desc-denoised_bold", "desc-optcom_bold", "T2starmap", "S0map",
                  "desc-adaptiveGoodSignal_mask"]  # fmt: skip
        if not args.no_components:
            images.append("desc-ICA_stat-z_components")
        for name in images:
            src = got / f"{name}.nii.gz"
            if src.exists():
                data, _ = load_image(str(src))
                dtype = np.int16 if name.endswith("_mask") else np.float32
                save_image(data, f"{pre}{name}{args.out_ext}", header_info=header, dtype=dtype)
                src.unlink()
        for name in ("desc-ICA_mixing.tsv", "desc-ICA_status_table.tsv",
                     "desc-ICACrossComponent_metrics.json"):  # fmt: skip
            if (got / name).exists():
                shutil.copyfile(got / name, f"{pre}{name}")
        rest = Path(f"{pre}tedana")
        shutil.copytree(got, rest, dirs_exist_ok=True)  # never cleared: it may not be ours
        write_component_regressors(f"{pre}rejected.1D", mixing[gone].to_numpy())
        # last: with the denoised series and rejected.1D it marks the run as finished
        shutil.copyfile(got / "desc-tedana_metrics.tsv", f"{pre}desc-tedana_metrics.tsv")
    if args.verb >= 1:
        print(f"  {len(table)} components: {len(table) - len(gone)} accepted, {len(gone)} rejected")
        if (rest / "tedana_report.html").exists():
            print(f"  Report: {rest}/tedana_report.html")


def _run(args: argparse.Namespace, device: torch.device) -> None:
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
    if args.engine == "tedana":
        _run_tedana(args, vols, mask, header, out)
        if verb >= 1:
            print(f"Time: {time.perf_counter() - t0:.2f}s")
        return
    from fastfuncstuff.micare.workflow import run_micare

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
