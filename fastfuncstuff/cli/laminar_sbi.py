"""CLI: Amortized GPU biophysical laminar inversion (Neural Posterior Estimation).

Command: ffs_laminar_sbi

Usage:
    # End-to-end synthetic benchmark & diagnostic figures
    ffs_laminar_sbi -demo -prefix out/demo -device cpu

    # Train a reusable amortized posterior estimator + SBC calibration report
    ffs_laminar_sbi -train -K 9 -n_scans 12 -TR 1.6 -duration 2.0 -n_sims 4096 \\
        -epochs 80 -prefix models/lbr_k9

    # Infer whole-brain depth-sampled columns from a saved checkpoint
    ffs_laminar_sbi -infer -model models/lbr_k9_sbi_model.pt -input columns.npy \\
        -prefix results/sub01 -plots
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff.cli_help import FfsArgumentParser
from fastfuncstuff.cli_utils import add_device_arg, setup_device

_DESCRIPTION = """\
Amortized Simulation-Based Inference (Neural Posterior Estimation) for the
Havlicek & Uludag (2020) laminar BOLD generative model (LBR-DCM).

Trains a conditional normalizing flow (RealNVP with ActNorm and a spatiotemporal
summary encoder) on batched LBR-DCM rollouts, then inverts thousands of cortical
columns in milliseconds with full posterior uncertainty, feedforward-vs-feedback
dominance indices, Simulation-Based Calibration (SBC), and posterior predictive
misspecification checks.
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_laminar_sbi", description=_DESCRIPTION)

    mode = p.add_argument_group("Mode (choose one)")
    mx = mode.add_mutually_exclusive_group(required=True)
    mx.add_argument(
        "-train",
        action="store_true",
        help="Simulate LBR-DCM training data, train the normalizing flow, run SBC "
        "calibration, and save checkpoint + calibration figures.",
    )
    mx.add_argument(
        "-infer",
        action="store_true",
        help="Load a trained checkpoint (-model) and run memory-chunked amortized "
        "inference on depth-sampled BOLD columns (-input).",
    )
    mx.add_argument(
        "-demo",
        action="store_true",
        help="End-to-end synthetic benchmark: simulate, train, calibrate (SBC), "
        "infer synthetic feedforward/feedback/vein columns, and write all figures.",
    )

    data = p.add_argument_group("Data & checkpoint")
    data.add_argument(
        "-input",
        default=None,
        metavar="FILE",
        help="Depth-sampled BOLD array for -infer (.npy, .npz, or .tsv) with shape "
        "(n_columns, K, T) or (K, T).",
    )
    data.add_argument(
        "-model",
        default=None,
        metavar="PT",
        help="Trained checkpoint path (*_sbi_model.pt) for -infer.",
    )
    data.add_argument(
        "-vein_weight",
        default=None,
        metavar="FILE",
        help="Optional per-column empirical vein-weight vector (.npy or .tsv) in [0, 1].",
    )
    data.add_argument("-prefix", required=True, metavar="PREFIX", help="Output file prefix.")

    mdl = p.add_argument_group("LBR-DCM forward model")
    mdl.add_argument("-N", type=int, default=3, help="Number of neuronal depths.")
    mdl.add_argument("-K", type=int, default=7, help="Number of vascular/BOLD depths.")
    mdl.add_argument("-n_scans", type=int, default=12, help="Number of TRs per event curve.")
    mdl.add_argument("-TR", type=float, default=1.6, help="Repetition time (s).")
    mdl.add_argument("-dt", type=float, default=0.05, help="ODE microtime step (s).")
    mdl.add_argument("-duration", type=float, default=2.0, help="Stimulus duration (s).")
    mdl.add_argument("-TE", type=float, default=0.028, help="Echo time (s).")
    mdl.add_argument("-B0", type=float, default=7.0, help="Field strength (T).")
    mdl.add_argument(
        "-integrator",
        choices=("rk2", "rk4", "ito_taylor"),
        default="rk2",
        help="Batched LBR-DCM integrator used for simulation and PPC.",
    )
    mdl.add_argument(
        "-use_vein_weight",
        action="store_true",
        help="Condition the posterior estimator on an empirical vein-weight prior.",
    )

    tr = p.add_argument_group("Training & inference")
    tr.add_argument("-n_sims", type=int, default=1024, help="Training simulations.")
    tr.add_argument("-epochs", type=int, default=40, help="Max training epochs.")
    tr.add_argument("-batch_size", type=int, default=128, help="Training minibatch size.")
    tr.add_argument("-lr", type=float, default=2e-3, help="AdamW learning rate.")
    tr.add_argument("-n_layers", type=int, default=6, help="RealNVP coupling layers.")
    tr.add_argument("-hidden_dim", type=int, default=96, help="Flow MLP hidden width.")
    tr.add_argument("-context_dim", type=int, default=64, help="Summary encoder output dim.")
    tr.add_argument("-n_samples", type=int, default=256, help="Posterior draws per column.")
    tr.add_argument("-n_sbc", type=int, default=64, help="SBC calibration replicates.")
    tr.add_argument("-chunk_size", type=int, default=None, help="Override inference chunk size.")
    tr.add_argument("-seed", type=int, default=42, help="Random seed.")

    out = p.add_argument_group("Output & runtime")
    out.add_argument(
        "-plots",
        action="store_true",
        help="Write publication-grade diagnostic PNGs (always enabled in -demo).",
    )
    out.add_argument("-verb", type=int, default=1, help="0 quiet, 1 progress.")
    add_device_arg(out)
    return p.parse_args(argv)


def _load_array(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        return np.asarray(np.load(p), dtype=np.float32)
    if p.suffix == ".npz":
        z = np.load(p)
        key = "bold" if "bold" in z else next(iter(z.files))
        return np.asarray(z[key], dtype=np.float32)
    return np.asarray(np.loadtxt(p), dtype=np.float32)


def _run_train(args: argparse.Namespace, device: torch.device) -> int:
    from fastfuncstuff.laminar.params import ModelSpec
    from fastfuncstuff.laminar.sbi import (
        LaminarPrior,
        TrainConfig,
        build_default_stimulus,
        posterior_predictive_check,
        run_sbc,
        save_estimator,
        simulate_bold_batch,
        train_posterior_estimator,
    )
    from fastfuncstuff.laminar.sbi_plots import plot_sbi_calibration, plot_training_diagnostics

    spec = ModelSpec(
        N=args.N,
        K=args.K,
        TE=args.TE,
        B0=args.B0,
        dt=args.dt,
        TR=args.TR,
        dtype=torch.float32,
        device=device,
    )
    prior = LaminarPrior(n_neuronal=args.N, use_vein_weight=args.use_vein_weight)
    u = build_default_stimulus(spec, args.n_scans, duration=args.duration)
    cfg = TrainConfig(
        n_simulations=args.n_sims,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        n_layers=args.n_layers,
        hidden_dim=args.hidden_dim,
        context_dim=args.context_dim,
        integrator=args.integrator,
        seed=args.seed,
        show_progress=args.verb > 0,
    )

    est = train_posterior_estimator(spec, prior, u, args.n_scans, config=cfg, device=device)
    model_path = save_estimator(est, f"{args.prefix}_sbi_model.pt")
    sbc = run_sbc(
        est,
        n_sbc=args.n_sbc,
        n_posterior_samples=min(args.n_samples, 128),
        device=device,
        seed=args.seed + 100,
        show_progress=args.verb > 0,
    )

    gen = torch.Generator(device=device).manual_seed(args.seed + 200)
    th_val, vw_val = prior.sample(min(args.n_sbc, 64), device=device, generator=gen)
    y_val = simulate_bold_batch(
        th_val, spec, u, args.n_scans, noise_sd=prior.noise_sd_range, integrator=args.integrator, generator=gen
    )
    assert isinstance(y_val, torch.Tensor)
    ppc = posterior_predictive_check(est, y_val, vein_weight=vw_val, device=device, seed=args.seed + 201)

    summary = {
        "mode": "train",
        "model_path": model_path,
        "best_epoch": est.history.best_epoch,
        "best_val_nll": est.history.best_val_loss,
        "sbc_ks_pvalues": sbc.ks_pvalues,
        "sbc_r2": sbc.r2,
        "sbc_coverage_90": sbc.coverage_90,
        "ppc_median_r2": float(torch.median(ppc.r2).item()),
    }
    json_path = Path(f"{args.prefix}_sbi_calibration.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    if args.plots:
        plot_sbi_calibration(sbc, f"{args.prefix}_sbi_calibration.png")
        plot_training_diagnostics(est.history, ppc.r2, f"{args.prefix}_sbi_training.png", ood_mask=ppc.ood_mask)

    if args.verb >= 1:
        print(f"ffs_laminar_sbi: saved model -> {model_path}")
        print(f"ffs_laminar_sbi: best val NLL = {est.history.best_val_loss:.3f}, PPC median R2 = {summary['ppc_median_r2']:.3f}")
    return 0


def _run_infer(args: argparse.Namespace, device: torch.device) -> int:
    from fastfuncstuff.laminar.sbi import (
        infer_columns,
        load_estimator,
        posterior_predictive_check,
    )
    from fastfuncstuff.laminar.sbi_plots import (
        plot_laminar_recovery_summary,
        plot_training_diagnostics,
    )

    if not args.model or not args.input:
        raise ValueError("-infer requires both -model PT and -input FILE")

    est = load_estimator(args.model, device=device)
    arr = _load_array(args.input)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"-input must have shape (n_columns, K, T) or (K, T), got {arr.shape}")
    bold = torch.from_numpy(arr)

    vw: torch.Tensor | None = None
    if args.vein_weight:
        vw_arr = _load_array(args.vein_weight).reshape(-1)
        vw = torch.from_numpy(vw_arr)

    res = infer_columns(
        est,
        bold,
        vein_weight=vw,
        n_samples=args.n_samples,
        device=device,
        chunk_size=args.chunk_size,
        compute_ppc=True,
        return_samples=args.plots,
        seed=args.seed,
        show_progress=args.verb > 0,
    )
    ppc = posterior_predictive_check(
        est, bold, vein_weight=vw, n_ppc_draws=16, device=device, seed=args.seed + 1
    )

    out_npz = Path(f"{args.prefix}_sbi_posterior.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        param_names=np.array(res.param_names),
        posterior_mean=res.posterior_mean.numpy(),
        posterior_sd=res.posterior_sd.numpy(),
        ci_low=res.ci_low.numpy(),
        ci_high=res.ci_high.numpy(),
        ff_fb_index_mean=res.ff_fb_index_mean.numpy(),
        ff_fb_index_sd=res.ff_fb_index_sd.numpy(),
        ff_fb_prob_feedback=res.ff_fb_prob_feedback.numpy(),
        r2=res.r2.numpy() if res.r2 is not None else np.array([]),
        ood_mask=ppc.ood_mask.numpy(),
    )

    summary = {
        "mode": "infer",
        "n_columns": int(bold.shape[0]),
        "param_names": list(res.param_names),
        "median_r2": float(torch.median(ppc.r2).item()),
        "n_ood": int(ppc.ood_mask.sum().item()),
        "posterior_npz": str(out_npz),
    }
    Path(f"{args.prefix}_sbi_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if args.plots:
        plot_laminar_recovery_summary(
            bold, res, f"{args.prefix}_sbi_recovery.png", column_idx=0, TR=est.spec.TR
        )
        plot_training_diagnostics(
            est.history, ppc.r2, f"{args.prefix}_sbi_diagnostics.png", ood_mask=ppc.ood_mask
        )

    if args.verb >= 1:
        print(
            f"ffs_laminar_sbi: inferred {bold.shape[0]} column(s), "
            f"median R2 = {summary['median_r2']:.3f}, OOD = {summary['n_ood']}"
        )
    return 0


def _run_demo(args: argparse.Namespace, device: torch.device) -> int:
    from fastfuncstuff.laminar.params import ModelSpec
    from fastfuncstuff.laminar.sbi import (
        LaminarPrior,
        TrainConfig,
        build_default_stimulus,
        infer_columns,
        posterior_predictive_check,
        run_sbc,
        save_estimator,
        simulate_bold_batch,
        train_posterior_estimator,
    )
    from fastfuncstuff.laminar.sbi_plots import (
        plot_laminar_recovery_summary,
        plot_sbi_calibration,
        plot_training_diagnostics,
    )

    spec = ModelSpec(
        N=args.N,
        K=args.K,
        TE=args.TE,
        B0=args.B0,
        dt=args.dt,
        TR=args.TR,
        dtype=torch.float32,
        device=device,
    )
    prior = LaminarPrior(n_neuronal=args.N, use_vein_weight=args.use_vein_weight)
    u = build_default_stimulus(spec, args.n_scans, duration=args.duration)
    cfg = TrainConfig(
        n_simulations=args.n_sims,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        n_layers=args.n_layers,
        hidden_dim=args.hidden_dim,
        context_dim=args.context_dim,
        integrator=args.integrator,
        seed=args.seed,
        show_progress=args.verb > 0,
    )
    est = train_posterior_estimator(spec, prior, u, args.n_scans, config=cfg, device=device)
    model_path = save_estimator(est, f"{args.prefix}_sbi_model.pt")

    sbc = run_sbc(
        est,
        n_sbc=args.n_sbc,
        n_posterior_samples=min(args.n_samples, 128),
        device=device,
        seed=args.seed + 10,
        show_progress=args.verb > 0,
    )

    # Synthetic benchmark columns: feedforward (middle), feedback (sup+deep), deep-only with strong vein
    if args.N == 3:
        demo_theta = torch.tensor(
            [
                [0.2, 1.5, 0.2, 0.3, 0.0, 0.0],  # Feedforward (middle-dominant)
                [1.4, 0.2, 1.3, 0.1, 0.0, 0.0],  # Feedback (superficial + deep)
                [0.1, 0.2, 1.6, 0.7, 0.2, 0.0],  # Deep drive + strong draining vein
            ],
            dtype=torch.float32,
            device=device,
        )
    else:
        gen = torch.Generator(device=device).manual_seed(args.seed + 20)
        demo_theta, _ = prior.sample(3, device=device, generator=gen)

    gen = torch.Generator(device=device).manual_seed(args.seed + 30)
    y_demo = simulate_bold_batch(
        demo_theta, spec, u, args.n_scans, noise_sd=0.06, integrator=args.integrator, generator=gen
    )
    assert isinstance(y_demo, torch.Tensor)

    vw_demo = (
        torch.tensor([0.6, 0.5, 0.9], dtype=torch.float32, device=device)
        if prior.use_vein_weight
        else None
    )
    res = infer_columns(
        est,
        y_demo,
        vein_weight=vw_demo,
        n_samples=args.n_samples,
        device=device,
        compute_ppc=True,
        return_samples=True,
        seed=args.seed + 40,
        show_progress=False,
    )
    ppc = posterior_predictive_check(
        est, y_demo, vein_weight=vw_demo, n_ppc_draws=16, device=device, seed=args.seed + 41
    )

    rec_fig = plot_laminar_recovery_summary(
        y_demo,
        res,
        f"{args.prefix}_sbi_recovery.png",
        column_idx=0,
        true_neural=demo_theta[:, : args.N],
        TR=args.TR,
        title="Demo Column #0 (True Feedforward / Middle-Layer Drive)",
    )
    cal_fig = plot_sbi_calibration(sbc, f"{args.prefix}_sbi_calibration.png")
    diag_fig = plot_training_diagnostics(
        est.history, ppc.r2, f"{args.prefix}_sbi_training.png", ood_mask=ppc.ood_mask
    )

    summary = {
        "mode": "demo",
        "model_path": model_path,
        "figures": [rec_fig, cal_fig, diag_fig],
        "best_val_nll": est.history.best_val_loss,
        "sbc_r2": sbc.r2,
        "sbc_coverage_90": sbc.coverage_90,
        "demo_ff_fb_index": res.ff_fb_index_mean.tolist(),
        "demo_r2": res.r2.tolist() if res.r2 is not None else [],
    }
    Path(f"{args.prefix}_sbi_demo.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.verb >= 1:
        print(f"ffs_laminar_sbi -demo: wrote model + 3 figures under {args.prefix}_sbi_*")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    device = setup_device(args.device)
    try:
        if args.train:
            rc = _run_train(args, device)
        elif args.infer:
            rc = _run_infer(args, device)
        else:
            rc = _run_demo(args, device)
    except Exception as exc:
        print(f"ffs_laminar_sbi: ERROR: {exc}", file=sys.stderr)
        return 1
    if args.verb >= 1:
        print(f"ffs_laminar_sbi: done in {time.time() - t0:.1f} s")
    return rc


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
