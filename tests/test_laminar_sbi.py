"""CPU-only unit tests for amortized laminar SBI (ffs_laminar_sbi)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fastfuncstuff.cli.laminar_sbi import main as cli_main
from fastfuncstuff.cli.laminar_sbi import parse_args
from fastfuncstuff.laminar.params import ModelSpec
from fastfuncstuff.laminar.sbi import (
    ActNorm1d,
    AffineCouplingLayer,
    ConditionalRealNVP,
    LaminarPrior,
    TrainConfig,
    build_default_stimulus,
    infer_columns,
    load_estimator,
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

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def trained_fixture():
    """Shared lightweight CPU estimator for recovery, chunking, SBC, PPC, and plots."""
    spec = ModelSpec(N=3, K=5, dt=0.1, TR=1.6, dtype=torch.float32, device=CPU)
    n_scans = 8
    prior = LaminarPrior(
        n_neuronal=3,
        noise_sd_range=(0.03, 0.06),
        use_vein_weight=True,
    )
    u = build_default_stimulus(spec, n_scans, duration=2.0)
    cfg = TrainConfig(
        n_simulations=192,
        val_fraction=0.15,
        batch_size=48,
        epochs=25,
        lr=3e-3,
        patience=15,
        n_layers=4,
        hidden_dim=48,
        context_dim=32,
        integrator="rk2",
        sim_batch_size=192,
        seed=17,
        show_progress=False,
    )
    est = train_posterior_estimator(spec, prior, u, n_scans, config=cfg, device=CPU)
    return est, spec, prior, u, n_scans


def test_flow_bijectivity_and_exact_log_det_jacobian():
    """Forward-inverse roundtrip < 1e-5 and finite-difference log|det J| < 1e-4."""
    torch.manual_seed(0)
    flow = ConditionalRealNVP(
        param_dim=6,
        n_depths=5,
        n_timepoints=8,
        n_layers=4,
        hidden_dim=32,
        context_dim=16,
        use_vein_weight=True,
        seed=5,
    ).to(CPU)
    # Perturb final coupling layers away from zero init so log-det is non-trivial
    with torch.no_grad():
        for coupling in flow.couplings:
            assert isinstance(coupling, AffineCouplingLayer)
            last = coupling.net[-1]
            assert isinstance(last, torch.nn.Linear)
            last.weight.normal_(0.0, 0.15)
            last.bias.normal_(0.0, 0.15)
        for act in flow.actnorms:
            assert isinstance(act, ActNorm1d)
            act.bias.normal_(0.0, 0.2)
            act.log_scale.normal_(0.0, 0.2)
            act.initialized.fill_(True)
    flow.set_theta_stats(torch.linspace(-0.5, 0.5, 6), torch.linspace(0.6, 1.4, 6))
    flow.eval()

    x = torch.randn(4, 5, 8, device=CPU)
    vw = torch.rand(4, device=CPU)
    theta = torch.randn(4, 6, device=CPU)

    with torch.no_grad():
        ctx = flow.encode(x, vein_weight=vw)
        z, ld_fwd = flow.forward_to_base(theta, ctx)
        theta_rec, ld_inv = flow.inverse_from_base(z, ctx)

    assert torch.max(torch.abs(theta - theta_rec)).item() < 1e-5
    assert torch.max(torch.abs(ld_fwd + ld_inv)).item() < 1e-5

    # Central finite-difference Jacobian check in float64 to avoid float32 cancellation
    flow64 = flow.to(torch.float64)
    eps = 1e-6
    th0 = theta[0].to(torch.float64)
    ctx0 = ctx[0:1].to(torch.float64)
    J = np.zeros((6, 6), dtype=np.float64)
    with torch.no_grad():
        _, ld_fwd64 = flow64.forward_to_base(th0[None], ctx0)
        for j in range(6):
            dp = torch.zeros(6, device=CPU, dtype=torch.float64)
            dp[j] = eps
            zp, _ = flow64.forward_to_base((th0 + dp)[None], ctx0)
            zm, _ = flow64.forward_to_base((th0 - dp)[None], ctx0)
            J[:, j] = ((zp[0] - zm[0]) / (2.0 * eps)).numpy()
    _, fd_log_abs_det = np.linalg.slogdet(J)
    assert abs(float(ld_fwd64[0].item()) - float(fd_log_abs_det)) < 1e-6


def test_training_nll_decreases_and_beats_prior_mean(trained_fixture):
    """Training lowers validation NLL and recovers synthetic parameters better than prior mean."""
    est, spec, prior, u, n_scans = trained_fixture
    assert len(est.history.train_loss) >= 2
    assert est.history.best_val_loss < est.history.val_loss[0]

    gen = torch.Generator(device=CPU).manual_seed(999)
    theta_test, vw_test = prior.sample(24, device=CPU, generator=gen)
    y_test = simulate_bold_batch(
        theta_test, spec, u, n_scans, noise_sd=0.04, integrator="rk2", generator=gen
    )
    assert isinstance(y_test, torch.Tensor)

    inf = infer_columns(
        est,
        y_test,
        vein_weight=vw_test,
        n_samples=64,
        device=CPU,
        compute_ppc=True,
        seed=42,
        show_progress=False,
    )
    prior_mean = prior.prior_mean(device=CPU).expand_as(theta_test)
    rmse_sbi = torch.sqrt((inf.posterior_mean - theta_test).pow(2).mean()).item()
    rmse_prior = torch.sqrt((prior_mean - theta_test).pow(2).mean()).item()
    assert rmse_sbi < rmse_prior


def test_chunked_inference_matches_unchunked(trained_fixture):
    """Chunked infer_columns matches unchunked inference to floating-point tolerance."""
    est, spec, prior, u, n_scans = trained_fixture
    gen = torch.Generator(device=CPU).manual_seed(321)
    theta, vw = prior.sample(11, device=CPU, generator=gen)
    y = simulate_bold_batch(theta, spec, u, n_scans, noise_sd=0.04, integrator="rk2", generator=gen)
    assert isinstance(y, torch.Tensor)

    full = infer_columns(
        est, y, vein_weight=vw, n_samples=48, device=CPU, chunk_size=100, seed=77, show_progress=False
    )
    chunked = infer_columns(
        est, y, vein_weight=vw, n_samples=48, device=CPU, chunk_size=3, seed=77, show_progress=False
    )

    torch.testing.assert_close(chunked.posterior_mean, full.posterior_mean, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(chunked.posterior_sd, full.posterior_sd, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(chunked.ci_low, full.ci_low, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(chunked.ci_high, full.ci_high, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(chunked.ff_fb_index_mean, full.ff_fb_index_mean, rtol=1e-5, atol=1e-5)
    assert chunked.r2 is not None and full.r2 is not None
    torch.testing.assert_close(chunked.r2, full.r2, rtol=1e-5, atol=1e-5)


def test_sbc_and_ppc_diagnostics(trained_fixture):
    """SBC ranks stay in valid bounds and PPC separates in-distribution from OOD noise."""
    est, spec, prior, u, n_scans = trained_fixture
    sbc = run_sbc(est, n_sbc=20, n_posterior_samples=32, device=CPU, seed=55)
    assert sbc.ranks.shape == (20, prior.dim)
    assert int(sbc.ranks.min()) >= 0
    assert int(sbc.ranks.max()) <= 32
    assert set(sbc.ks_pvalues.keys()) == set(prior.param_names)

    gen = torch.Generator(device=CPU).manual_seed(88)
    th_id, vw_id = prior.sample(6, device=CPU, generator=gen)
    y_id = simulate_bold_batch(th_id, spec, u, n_scans, noise_sd=0.04, integrator="rk2", generator=gen)
    assert isinstance(y_id, torch.Tensor)
    # Construct clearly out-of-distribution inverted / high-amplitude noise columns
    y_ood = -2.5 + 1.5 * torch.randn((4, spec.K, n_scans), device=CPU, generator=gen)
    vw_ood = torch.full((4,), 0.5, device=CPU)

    ppc_id = posterior_predictive_check(est, y_id, vein_weight=vw_id, n_ppc_draws=8, device=CPU)
    ppc_ood = posterior_predictive_check(est, y_ood, vein_weight=vw_ood, n_ppc_draws=8, device=CPU)

    assert float(ppc_id.r2.median().item()) > float(ppc_ood.r2.median().item())
    assert bool(ppc_ood.ood_mask.all().item())


def test_checkpoint_save_and_load_roundtrip(trained_fixture, tmp_path: Path):
    """Saved and reloaded estimator produces identical log_prob."""
    est, spec, prior, u, n_scans = trained_fixture
    ckpt = save_estimator(est, tmp_path / "laminar_sbi.pt")
    loaded = load_estimator(ckpt, device=CPU)

    gen = torch.Generator(device=CPU).manual_seed(11)
    th, vw = prior.sample(4, device=CPU, generator=gen)
    y = simulate_bold_batch(th, spec, u, n_scans, noise_sd=0.04, integrator="rk2", generator=gen)
    assert isinstance(y, torch.Tensor)

    with torch.no_grad():
        lp1 = est.flow.log_prob(th, y, vein_weight=vw)
        lp2 = loaded.flow.log_prob(th, y, vein_weight=vw)
    torch.testing.assert_close(lp1, lp2, rtol=1e-6, atol=1e-6)


def test_all_figures_render_non_empty_pngs(trained_fixture, tmp_path: Path):
    """All three publication figure functions write valid non-empty PNGs."""
    est, spec, prior, u, n_scans = trained_fixture
    gen = torch.Generator(device=CPU).manual_seed(22)
    th, vw = prior.sample(6, device=CPU, generator=gen)
    y = simulate_bold_batch(th, spec, u, n_scans, noise_sd=0.04, integrator="rk2", generator=gen)
    assert isinstance(y, torch.Tensor)

    inf = infer_columns(
        est, y, vein_weight=vw, n_samples=40, device=CPU, compute_ppc=True, return_samples=True,
        seed=33, show_progress=False,
    )
    sbc = run_sbc(est, n_sbc=16, n_posterior_samples=24, device=CPU, seed=44)
    ppc = posterior_predictive_check(est, y, vein_weight=vw, n_ppc_draws=8, device=CPU)

    p1 = Path(
        plot_laminar_recovery_summary(
            y, inf, tmp_path / "recovery.png", column_idx=0, true_neural=th[:, :3], TR=spec.TR
        )
    )
    p2 = Path(plot_sbi_calibration(sbc, tmp_path / "calibration.png"))
    p3 = Path(
        plot_training_diagnostics(
            est.history, ppc.r2, tmp_path / "training.png", ood_mask=ppc.ood_mask
        )
    )

    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 1024
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_cli_parser_and_demo_smoke(tmp_path: Path):
    """CLI parser accepts train/infer/demo flags and -demo runs cleanly on CPU."""
    args_train = parse_args(["-train", "-K", "5", "-n_sims", "64", "-device", "cpu", "-prefix", "out"])
    assert args_train.train and args_train.K == 5 and args_train.device == "cpu"

    args_infer = parse_args(
        ["-infer", "-model", "m.pt", "-input", "x.npy", "-vein_weight", "w.npy", "-prefix", "out"]
    )
    assert args_infer.infer and args_infer.vein_weight == "w.npy"

    prefix = str(tmp_path / "demo_run")
    rc = cli_main(
        [
            "-demo",
            "-K",
            "5",
            "-n_scans",
            "8",
            "-dt",
            "0.1",
            "-n_sims",
            "48",
            "-epochs",
            "4",
            "-batch_size",
            "24",
            "-n_layers",
            "2",
            "-hidden_dim",
            "24",
            "-context_dim",
            "16",
            "-n_samples",
            "24",
            "-n_sbc",
            "10",
            "-device",
            "cpu",
            "-verb",
            "0",
            "-prefix",
            prefix,
        ]
    )
    assert rc == 0
    assert Path(f"{prefix}_sbi_model.pt").exists()
    assert Path(f"{prefix}_sbi_recovery.png").exists()
    assert Path(f"{prefix}_sbi_calibration.png").exists()
    assert Path(f"{prefix}_sbi_training.png").exists()
    assert Path(f"{prefix}_sbi_demo.json").exists()
