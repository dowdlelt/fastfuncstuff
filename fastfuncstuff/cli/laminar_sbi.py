"""CLI: Amortized GPU biophysical laminar inversion (Neural Posterior Estimation).

Command: ffs_z_laminar_sbi

Usage:
    # End-to-end 4D BOLD NIfTI + FreeSurfer subject -> depths, SBI, .shape.gii, figures
    ffs_z_laminar_sbi -input bold.nii.gz -fs_subj /data/freesurfer/sub01 \\
        -depths 6 -t2s_vol t2s.nii.gz -prefix results/sub01

    # End-to-end synthetic benchmark & diagnostic figures
    ffs_z_laminar_sbi -demo -prefix out/demo -device cpu

    # Train a reusable amortized posterior estimator + SBC calibration report
    ffs_z_laminar_sbi -train -K 9 -n_scans 12 -TR 1.6 -duration 2.0 -n_sims 4096 \\
        -epochs 80 -prefix models/lbr_k9

    # Infer whole-brain depth-sampled columns from a saved checkpoint
    ffs_z_laminar_sbi -infer -model models/lbr_k9_sbi_model.pt -input columns.npy \\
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
from fastfuncstuff.surface.ribbon_args import add_ribbon_args, depth_requested

_DESCRIPTION = """\
EXPERIMENTAL: synthetic-data tests only, not yet validated on real data.

Amortized Simulation-Based Inference (Neural Posterior Estimation) for the
Havlicek & Uludag (2020) laminar BOLD generative model (LBR-DCM).

Trains a conditional normalizing flow (RealNVP with ActNorm and a spatiotemporal
summary encoder) on batched LBR-DCM rollouts, then inverts thousands of cortical
columns in milliseconds with full posterior uncertainty, feedforward-vs-feedback
dominance indices, Simulation-Based Calibration (SBC), and posterior predictive
misspecification checks.
"""

_EPILOG = """\
references:
  Core model
    Havlicek M, Uludag K (2020). A dynamical model of the laminar BOLD
      response. NeuroImage 204:116209. doi:10.1016/j.neuroimage.2019.116209
  Inference method
    Papamakarios G, Murray I (2016). Fast epsilon-free inference of simulation
      models with Bayesian conditional density estimation. NeurIPS. arXiv:1605.06376
    Cranmer K, Brehmer J, Louppe G (2020). The frontier of simulation-based
      inference. PNAS 117:30055. doi:10.1073/pnas.1912789117
    Dinh L, Sohl-Dickstein J, Bengio S (2017). Density estimation using Real
      NVP. ICLR. arXiv:1605.08803
    Kingma DP, Dhariwal P (2018). Glow (ActNorm). NeurIPS. arXiv:1807.03039
    Talts S et al. (2018). Validating Bayesian inference algorithms with
      simulation-based calibration. arXiv:1804.06788
  Inspirations
    Goncalves PJ et al. (2020). Training deep neural density estimators to
      identify mechanistic models of neural dynamics. eLife 9:e56261.
      doi:10.7554/eLife.56261
    Radev ST et al. (2022). BayesFlow. IEEE TNNLS 33:1452.
      doi:10.1109/TNNLS.2020.3042395
  Validation target (VASO laminar ground truth)
    Huber L et al. (2017). High-resolution CBV-fMRI allows mapping of laminar
      activity and connectivity of cortical input and output in human M1.
      Neuron 96:1253. doi:10.1016/j.neuron.2017.11.005
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = FfsArgumentParser(prog="ffs_z_laminar_sbi", description=_DESCRIPTION, epilog=_EPILOG)

    mode = p.add_argument_group("Mode (optional when -input + surfaces are given)")
    mx = mode.add_mutually_exclusive_group(required=False)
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
        help="4D BOLD NIfTI (with -fs_subj or -white_mesh/-pial_mesh) OR pre-extracted "
        "depth-sampled BOLD array for -infer (.npy, .npz, or .tsv) with shape "
        "(n_columns, K, T) or (K, T).",
    )
    data.add_argument(
        "-model",
        default=None,
        metavar="PT",
        help="Trained checkpoint path (*_sbi_model.pt). Optional in ribbon mode "
        "(trains a fresh flow if omitted); required for array -infer.",
    )
    data.add_argument(
        "-vein_weight",
        default=None,
        metavar="FILE",
        help="Optional per-column empirical vein-weight vector (.npy or .tsv) in [0, 1].",
    )
    data.add_argument("-prefix", required=True, metavar="PREFIX", help="Output file prefix.")

    rib = p.add_argument_group("Cortical ribbon & depth sampling (4D NIfTI mode)")
    add_ribbon_args(rib)
    rib.add_argument(
        "-depths",
        type=int,
        default=6,
        metavar="K",
        help="Number of cortical depth surfaces sampled between white and pial (default 6).",
    )
    dm = rib.add_mutually_exclusive_group()
    dm.add_argument(
        "-equivolume",
        dest="depth_method",
        action="store_const",
        const="equivolume",
        help="Equivolume depth spacing (Bok; default).",
    )
    dm.add_argument(
        "-equidistant",
        dest="depth_method",
        action="store_const",
        const="equidistant",
        help="Equidistant depth spacing.",
    )
    rib.set_defaults(depth_method="equivolume")
    rib.add_argument(
        "-depth_interp",
        choices=("linear", "cubic", "nearest"),
        default="linear",
        help="3D volume interpolation along depth surfaces (default linear).",
    )
    rib.add_argument(
        "-vein_vol",
        default=None,
        metavar="NII",
        help="Optional 3D vein probability/weight volume (higher = stronger vein prior).",
    )
    rib.add_argument(
        "-t2s_vol",
        default=None,
        metavar="NII",
        help="Optional 3D T2* volume (shorter T2* = stronger vein prior).",
    )
    rib.add_argument(
        "-roi",
        default=None,
        metavar="FILE",
        help="Optional 3D binary mask NIfTI or FreeSurfer .label restricting sampled columns.",
    )

    mdl = p.add_argument_group("LBR-DCM forward model")
    mdl.add_argument("-N", type=int, default=3, help="Number of neuronal depths.")
    mdl.add_argument("-K", type=int, default=7, help="Number of vascular/BOLD depths.")
    mdl.add_argument("-n_scans", type=int, default=12, help="Number of TRs per event curve.")
    mdl.add_argument(
        "-TR",
        "-tr",
        dest="TR",
        type=float,
        default=None,
        help="Repetition time (s). Auto-read from NIfTI header in 4D ribbon mode; default 1.6.",
    )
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

    tr_sec = float(args.TR) if args.TR is not None else 1.6
    spec = ModelSpec(
        N=args.N,
        K=args.K,
        TE=args.TE,
        B0=args.B0,
        dt=args.dt,
        TR=tr_sec,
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
        th_val,
        spec,
        u,
        args.n_scans,
        noise_sd=prior.noise_sd_range,
        integrator=args.integrator,
        generator=gen,
    )
    assert isinstance(y_val, torch.Tensor)
    ppc = posterior_predictive_check(
        est, y_val, vein_weight=vw_val, device=device, seed=args.seed + 201
    )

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
        plot_training_diagnostics(
            est.history, ppc.r2, f"{args.prefix}_sbi_training.png", ood_mask=ppc.ood_mask
        )

    if args.verb >= 1:
        print(f"ffs_z_laminar_sbi: saved model -> {model_path}")
        print(
            f"ffs_z_laminar_sbi: best val NLL = {est.history.best_val_loss:.3f}, PPC median R2 = {summary['ppc_median_r2']:.3f}"
        )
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
            f"ffs_z_laminar_sbi: inferred {bold.shape[0]} column(s), "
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

    tr_sec = float(args.TR) if args.TR is not None else 1.6
    spec = ModelSpec(
        N=args.N,
        K=args.K,
        TE=args.TE,
        B0=args.B0,
        dt=args.dt,
        TR=tr_sec,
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
        TR=tr_sec,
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
        print(f"ffs_z_laminar_sbi -demo: wrote model + 3 figures under {args.prefix}_sbi_*")
    return 0


def _load_roi_arg(
    roi_path: str | None,
    surfaces,
) -> tuple[np.ndarray | list[np.ndarray | None] | None, np.ndarray | None]:
    """Load an optional ``-roi`` as a 3D mask volume or FreeSurfer ``.label`` vertex mask."""
    if roi_path is None:
        return None, None
    p = Path(roi_path)
    if p.suffix.lower() == ".label":
        import nibabel.freesurfer as nfs

        from fastfuncstuff.io.freesurfer import infer_label

        ids = np.asarray(nfs.read_label(str(p)), dtype=np.int64)
        hemi_tag = infer_label(str(p))[0]
        masks: list[np.ndarray | None] = []
        for s in surfaces:
            n_v = int(s.white.shape[0])
            m = np.zeros(n_v, dtype=bool)
            if hemi_tag is None or hemi_tag == s.name or len(surfaces) == 1:
                valid = ids[(ids >= 0) & (ids < n_v)]
                m[valid] = True
            masks.append(m)
        return masks, None

    from fastfuncstuff.io.afni import load_nifti

    img = load_nifti(roi_path)
    data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    return data, np.asarray(img.affine, dtype=np.float64)


def _run_ribbon(args: argparse.Namespace, device: torch.device) -> int:
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.gifti import mesh_fingerprint, save_gifti_data
    from fastfuncstuff.io.headers import header_tr
    from fastfuncstuff.laminar.params import ModelSpec
    from fastfuncstuff.laminar.sbi import (
        LaminarPrior,
        TrainConfig,
        build_default_stimulus,
        infer_columns,
        load_estimator,
        posterior_predictive_check,
        run_sbc,
        sample_volume_to_laminar_columns,
        save_estimator,
        train_posterior_estimator,
    )
    from fastfuncstuff.laminar.sbi_plots import (
        plot_laminar_recovery_summary,
        plot_sbi_calibration,
        plot_training_diagnostics,
    )
    from fastfuncstuff.surface.volume_depth import resolve_ribbon_surfaces

    if not args.input:
        raise ValueError("Ribbon mode requires -input (4D BOLD NIfTI)")
    if args.vein_vol and args.t2s_vol:
        raise ValueError("Specify at most one of -vein_vol and -t2s_vol")

    log = print if args.verb >= 1 else None
    surfaces = resolve_ribbon_surfaces(
        fs_subj=args.fs_subj,
        white=args.white,
        pial=args.pial,
        white_mesh=args.white_mesh,
        pial_mesh=args.pial_mesh,
        cortex_label=args.cortex_label,
        hemi=args.hemi,
        log=log,
    )

    bold_img = load_nifti(args.input)
    bold_4d = np.asarray(bold_img.get_fdata(dtype=np.float32), dtype=np.float32)
    if bold_4d.ndim != 4:
        raise ValueError(f"-input must be a 4D BOLD NIfTI, got shape {bold_4d.shape}")
    bold_affine = np.asarray(bold_img.affine, dtype=np.float64)

    if args.TR is not None:
        tr_sec = float(args.TR)
    else:
        tr_hdr = header_tr(bold_img.header, warn=False)
        if tr_hdr is None:
            zooms = bold_img.header.get_zooms()
            tr_hdr = float(zooms[3]) if len(zooms) >= 4 and float(zooms[3]) > 0 else None
        tr_sec = float(tr_hdr) if (tr_hdr is not None and tr_hdr > 0) else 1.6

    roi_mask, roi_affine = _load_roi_arg(args.roi, surfaces)

    vein_vol_arg: tuple[np.ndarray, np.ndarray] | None = None
    if args.vein_vol:
        v_img = load_nifti(args.vein_vol)
        vein_vol_arg = (
            np.asarray(v_img.get_fdata(dtype=np.float32), dtype=np.float32),
            np.asarray(v_img.affine, dtype=np.float64),
        )

    t2s_vol_arg: tuple[np.ndarray, np.ndarray] | None = None
    if args.t2s_vol:
        t_img = load_nifti(args.t2s_vol)
        t2s_vol_arg = (
            np.asarray(t_img.get_fdata(dtype=np.float32), dtype=np.float32),
            np.asarray(t_img.affine, dtype=np.float64),
        )

    equivolume = args.depth_method != "equidistant"
    sampled = sample_volume_to_laminar_columns(
        bold_4d,
        bold_affine,
        surfaces,
        n_depths=args.depths,
        equivolume=equivolume,
        interp=args.depth_interp,
        roi_mask=roi_mask,
        roi_affine=roi_affine,
        vein_vol=vein_vol_arg,
        t2s_vol=t2s_vol_arg,
        show_progress=args.verb > 0,
    )
    bold = sampled.bold
    vw = sampled.vein_weight
    n_cols, n_depths, n_scans = bold.shape

    if args.verb >= 1:
        print(
            f"ffs_z_laminar_sbi: sampled {n_cols:,} columns x {n_depths} "
            f"{'equivolume' if equivolume else 'equidistant'} depths x {n_scans} TRs "
            f"(TR={tr_sec:g}s)"
        )

    if args.model:
        est = load_estimator(args.model, device=device)
        if est.spec.K != n_depths or est.n_scans != n_scans:
            raise ValueError(
                f"Loaded model expects (K={est.spec.K}, T={est.n_scans}), "
                f"but sampled BOLD has (K={n_depths}, T={n_scans})"
            )
        model_path = str(args.model)
    else:
        use_vw = bool(args.use_vein_weight or vw is not None)
        spec = ModelSpec(
            N=args.N,
            K=n_depths,
            TE=args.TE,
            B0=args.B0,
            dt=args.dt,
            TR=tr_sec,
            dtype=torch.float32,
            device=device,
        )
        prior = LaminarPrior(n_neuronal=args.N, use_vein_weight=use_vw)
        u = build_default_stimulus(spec, n_scans, duration=args.duration)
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
        est = train_posterior_estimator(spec, prior, u, n_scans, config=cfg, device=device)
        model_path = save_estimator(est, f"{args.prefix}_sbi_model.pt")

    sbc = run_sbc(
        est,
        n_sbc=args.n_sbc,
        n_posterior_samples=min(args.n_samples, 128),
        device=device,
        seed=args.seed + 100,
        show_progress=args.verb > 0,
    )

    vw_for_inf = vw if est.prior.use_vein_weight else None
    res = infer_columns(
        est,
        bold,
        vein_weight=vw_for_inf,
        n_samples=args.n_samples,
        device=device,
        chunk_size=args.chunk_size,
        compute_ppc=True,
        return_samples=True,
        seed=args.seed,
        show_progress=args.verb > 0,
    )
    ppc = posterior_predictive_check(
        est, bold, vein_weight=vw_for_inf, n_ppc_draws=16, device=device, seed=args.seed + 1
    )

    out_npz = Path(f"{args.prefix}_sbi_posterior.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, np.ndarray] = {
        "param_names": np.array(res.param_names),
        "posterior_mean": res.posterior_mean.numpy(),
        "posterior_sd": res.posterior_sd.numpy(),
        "ci_low": res.ci_low.numpy(),
        "ci_high": res.ci_high.numpy(),
        "ff_fb_index_mean": res.ff_fb_index_mean.numpy(),
        "ff_fb_index_sd": res.ff_fb_index_sd.numpy(),
        "ff_fb_prob_feedback": res.ff_fb_prob_feedback.numpy(),
        "r2": res.r2.numpy() if res.r2 is not None else np.array([]),
        "ppc_r2": ppc.r2.numpy(),
        "ood_mask": ppc.ood_mask.numpy(),
        "depth_fractions": sampled.fractions,
        "hemis": np.array(sampled.hemis),
    }
    if vw is not None:
        npz_payload["vein_weight"] = vw.numpy()
    np.savez(out_npz, **npz_payload)

    # Save per-hemisphere surface .shape.gii maps
    gifti_maps: dict[str, dict[str, str]] = {}
    neural_names = list(est.param_names[: est.spec.N])
    sd_idx = est.spec.N  # s_d (ascending-vein draining slope)
    for h in sampled.hemis:
        meta = {
            "mesh_fingerprint": mesh_fingerprint(sampled.faces[h], sampled.n_vertices[h]),
            "hemi": h,
        }
        h_maps: dict[str, str] = {}

        p_nd = f"{args.prefix}_{h}_neural_drive.shape.gii"
        save_gifti_data(
            p_nd,
            sampled.unmap_to_hemisphere(h, res.neural_drive_mean),
            meta=meta,
            time_series=False,
            names=neural_names,
        )
        h_maps["neural_drive"] = p_nd

        p_sd = f"{args.prefix}_{h}_draining_sd.shape.gii"
        save_gifti_data(
            p_sd,
            sampled.unmap_to_hemisphere(h, res.posterior_mean[:, sd_idx]),
            meta=meta,
            time_series=False,
            names=["s_d"],
        )
        h_maps["draining_sd"] = p_sd

        p_ff = f"{args.prefix}_{h}_ff_fb_index.shape.gii"
        save_gifti_data(
            p_ff,
            sampled.unmap_to_hemisphere(h, res.ff_fb_index_mean),
            meta=meta,
            time_series=False,
            names=["ff_fb_index"],
        )
        h_maps["ff_fb_index"] = p_ff

        p_r2 = f"{args.prefix}_{h}_ppc_r2.shape.gii"
        save_gifti_data(
            p_r2,
            sampled.unmap_to_hemisphere(h, ppc.r2),
            meta=meta,
            time_series=False,
            names=["ppc_r2"],
        )
        h_maps["ppc_r2"] = p_r2
        gifti_maps[h] = h_maps

    best_col = int(torch.argmax(ppc.r2).item()) if n_cols > 0 else 0
    rec_fig = plot_laminar_recovery_summary(
        bold, res, f"{args.prefix}_sbi_recovery.png", column_idx=best_col, TR=est.spec.TR
    )
    cal_fig = plot_sbi_calibration(sbc, f"{args.prefix}_sbi_calibration.png")
    diag_fig = plot_training_diagnostics(
        est.history, ppc.r2, f"{args.prefix}_sbi_training.png", ood_mask=ppc.ood_mask
    )

    summary = {
        "mode": "ribbon",
        "tr": tr_sec,
        "n_depths": n_depths,
        "n_scans": n_scans,
        "n_columns": n_cols,
        "hemis": list(sampled.hemis),
        "depth_method": "equivolume" if equivolume else "equidistant",
        "model_path": model_path,
        "posterior_npz": str(out_npz),
        "gifti_maps": gifti_maps,
        "figures": [rec_fig, cal_fig, diag_fig],
        "median_r2": float(torch.median(ppc.r2).item()),
        "n_ood": int(ppc.ood_mask.sum().item()),
    }
    Path(f"{args.prefix}_sbi_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if args.verb >= 1:
        print(
            f"ffs_z_laminar_sbi: inferred {n_cols:,} ribbon column(s) across "
            f"{','.join(sampled.hemis)}, median R2 = {summary['median_r2']:.3f}, "
            f"OOD = {summary['n_ood']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    device = setup_device(args.device)
    try:
        if args.demo:
            rc = _run_demo(args, device)
        elif args.train:
            rc = _run_train(args, device)
        elif depth_requested(args):
            rc = _run_ribbon(args, device)
        elif args.infer:
            rc = _run_infer(args, device)
        else:
            raise ValueError(
                "Specify one of -train, -infer, -demo, or -input with -fs_subj / "
                "-white_mesh & -pial_mesh"
            )
    except Exception as exc:
        print(f"ffs_z_laminar_sbi: ERROR: {exc}", file=sys.stderr)
        return 1
    if args.verb >= 1:
        print(f"ffs_z_laminar_sbi: done in {time.time() - t0:.1f} s")
    return rc


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
