"""CPU-only unit tests for fastfuncstuff.complex_me and ffs_complex_me."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from fastfuncstuff.complex_me import (
    ComplexMEConfig,
    complex_me_forward,
    fit_complex_me_parameters,
    plot_complex_phasor_diagnostics,
    plot_unmixing_maps,
    simulate_complex_me_volume,
    unmix_complex_5d,
)
from fastfuncstuff.complex_me.physics import TWO_PI


def _batch_corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-row Pearson correlation along the last dimension."""
    ac = a - a.mean(dim=-1, keepdim=True)
    bc = b - b.mean(dim=-1, keepdim=True)
    num = (ac * bc).sum(dim=-1)
    den = torch.sqrt((ac * ac).sum(dim=-1) * (bc * bc).sum(dim=-1)).clamp_min(1e-12)
    return num / den


def test_solver_exact_recovery_with_phase_wrap() -> None:
    """Noiseless complex ME solver recovers (S0, R2*, phi0, omega) to <1e-4 past +-pi."""
    cpu = torch.device("cpu")
    tes_ms = torch.tensor([14.0, 30.0, 46.0], dtype=torch.float64, device=cpu)
    tes_s = tes_ms / 1000.0
    n_vox, n_time = 6, 12

    t = torch.linspace(0.0, 1.0, n_time, dtype=torch.float64, device=cpu)
    # Include frequencies where omega * TE_max exceeds +-2*pi (wraps multiple times past +-pi),
    # while |omega * dTE| < pi so complex echo ratios stay unambiguous.
    s0_base = torch.tensor([850.0, 1000.0, 720.0, 950.0, 1100.0, 800.0], dtype=torch.float64)
    r2s_base = torch.tensor([18.0, 24.0, 45.0, 30.0, 20.0, 38.0], dtype=torch.float64)
    phi0_true = torch.tensor([-2.4, -0.8, 0.3, 1.5, 2.7, -1.9], dtype=torch.float64)
    freq_base_hz = torch.tensor([22.0, -18.5, 15.0, -24.0, 19.5, -12.0], dtype=torch.float64)
    omega_base = TWO_PI * freq_base_hz

    # Confirm test genuinely wraps past +-pi at the longest echo.
    assert float((omega_base.abs() * tes_s[-1]).max()) > math.pi

    delta_s0 = 40.0 * torch.sin(TWO_PI * t).unsqueeze(0).expand(n_vox, n_time)
    delta_r2s = 1.8 * torch.cos(TWO_PI * t + 0.5).unsqueeze(0).expand(n_vox, n_time)
    delta_omega = (TWO_PI * 2.5 * torch.sin(TWO_PI * 2.0 * t)).unsqueeze(0).expand(n_vox, n_time)

    s0_t = s0_base.unsqueeze(-1) + delta_s0
    r2s_t = r2s_base.unsqueeze(-1) + delta_r2s
    omega_t = omega_base.unsqueeze(-1) + delta_omega
    phi0_t = phi0_true.unsqueeze(-1).expand(n_vox, n_time)

    # (V, T, E) -> (V, E, T)
    data = complex_me_forward(s0_t, r2s_t, phi0_t, omega_t, tes_s).permute(0, 2, 1)

    fit = fit_complex_me_parameters(data, tes_ms, max_iter=20, tol=1e-10, fix_static_phi0=True)

    assert float((fit.s0 - s0_t).abs().max()) < 1e-4
    assert float((fit.r2s - r2s_t).abs().max()) < 1e-4
    assert float((fit.omega - omega_t).abs().max()) < 1e-4
    # Circular phase difference for phi0.
    phi_err = torch.atan2(torch.sin(fit.phi0_base - phi0_true), torch.cos(fit.phi0_base - phi0_true))
    assert float(phi_err.abs().max()) < 1e-4
    assert float((fit.delta_omega - (delta_omega - delta_omega.mean(dim=-1, keepdim=True))).abs().max()) < 1e-4


def test_unmix_improves_microvascular_bold_and_separates_s0_and_veins() -> None:
    """5D unmixing beats naive magnitude OC on micro-BOLD, separates S0, and flags veins."""
    cpu = torch.device("cpu")
    synth = simulate_complex_me_volume(
        shape=(12, 12, 6),
        tes_ms=(14.0, 32.0, 50.0),
        n_time=48,
        tr=1.0,
        noise_sigma=20.0,
        inflow_amp_frac=0.09,
        resp_b0_amp_hz=1.8,
        seed=7,
        device=cpu,
    )
    cfg = ComplexMEConfig(
        denoise_nordic=True,
        patch_size=(3, 3, 3),
        patch_stride=(2, 2, 2),
        b0_fwhm_vox=2.5,
        unmix_veins=True,
    )
    res = unmix_complex_5d(
        synth.data,
        synth.tes_ms,
        mask=synth.mask,
        tr=synth.tr,
        config=cfg,
        device=cpu,
    )

    # 1. Microvascular BOLD correlation beats naive magnitude-only optimal combination.
    gm = synth.gm_mask
    r_unmixed = float(_batch_corr(res.delta_r2s_micro[gm], synth.delta_r2s_micro[gm]).mean())
    r_raw_oc = float(_batch_corr(res.optcom_raw[gm], -synth.delta_r2s_micro[gm]).mean())
    assert r_unmixed > r_raw_oc + 0.30
    assert r_unmixed > 0.75

    # 2. Non-BOLD inflow/motion S0(t) is cleanly separated.
    r_s0 = float(_batch_corr(res.delta_s0[gm], synth.delta_s0[gm]).mean())
    assert r_s0 > 0.85

    # 3. Macrovascular Vein Index is substantially higher in veins than in microvascular GM.
    vein_mean = float(res.vein_index[synth.vein_mask].mean())
    gm_mean = float(res.vein_index[gm].mean())
    assert vein_mean > gm_mean + 0.30
    assert vein_mean > 0.65

    # 4. tSNR improves over raw optimal combination.
    assert float(torch.median(res.tsnr_unmixed[synth.mask])) > float(
        torch.median(res.tsnr_raw_oc[synth.mask])
    )


def test_b0_demodulation_recovers_respiratory_frequency() -> None:
    """Dynamic B0 demodulation recovers the injected respiratory frequency accurately."""
    cpu = torch.device("cpu")
    resp_hz = 0.25
    n_time = 64
    tr = 1.0
    synth = simulate_complex_me_volume(
        shape=(10, 10, 6),
        tes_ms=(14.0, 32.0, 50.0),
        n_time=n_time,
        tr=tr,
        noise_sigma=15.0,
        resp_freq_hz=resp_hz,
        resp_b0_amp_hz=2.0,
        seed=13,
        device=cpu,
    )
    res = unmix_complex_5d(
        synth.data,
        synth.tes_ms,
        mask=synth.mask,
        tr=tr,
        config=ComplexMEConfig(patch_size=(3, 3, 3), patch_stride=(2, 2, 2), b0_fwhm_vox=2.5),
        device=cpu,
    )

    gt_b0_hz = synth.delta_omega_b0[synth.mask] / TWO_PI
    est_b0_hz = res.b0_hz[synth.mask]
    mean_corr = float(_batch_corr(est_b0_hz, gt_b0_hz).mean())
    assert mean_corr > 0.90

    # Check FFT peak of the spatial-mean B0 drift matches injected respiratory frequency.
    mean_ts = est_b0_hz.mean(dim=0).numpy()
    mean_ts = mean_ts - mean_ts.mean()
    freqs = np.fft.rfftfreq(n_time, d=tr)
    power = np.abs(np.fft.rfft(mean_ts)) ** 2
    # Exclude DC and lowest drift bin (index 0, 1) to isolate oscillatory respiration peak.
    peak_idx = int(np.argmax(power[2:])) + 2
    peak_freq = float(freqs[peak_idx])
    df = 1.0 / (n_time * tr)
    assert abs(peak_freq - resp_hz) <= df + 1e-6


def test_diagnostic_plots_render_pngs(tmp_path: Path) -> None:
    """Both diagnostic figure functions write valid non-empty PNGs."""
    cpu = torch.device("cpu")
    synth = simulate_complex_me_volume(
        shape=(10, 10, 6),
        tes_ms=(14.0, 32.0, 50.0),
        n_time=32,
        tr=1.0,
        noise_sigma=18.0,
        seed=99,
        device=cpu,
    )
    res = unmix_complex_5d(synth.data, synth.tes_ms, mask=synth.mask, tr=synth.tr, device=cpu)

    p1 = plot_complex_phasor_diagnostics(res, synth.data, tmp_path / "phasor.png", dpi=100)
    p2 = plot_unmixing_maps(res, tmp_path / "maps.png", dpi=100)

    for p in (p1, p2):
        assert p.exists()
        raw = p.read_bytes()
        assert len(raw) > 5_000
        assert raw[:4] == b"\x89PNG"


def test_cli_demo_mode(tmp_path: Path) -> None:
    """ffs_complex_me -demo runs end-to-end on CPU and writes NIfTIs + PNGs."""
    from fastfuncstuff.cli.complex_me import main

    prefix = tmp_path / "cme_demo"
    main(
        [
            "-demo",
            "-demo_shape",
            "8",
            "8",
            "5",
            "-demo_nt",
            "24",
            "-prefix",
            str(prefix),
            "-device",
            "cpu",
            "-verb",
            "0",
        ]
    )

    for suffix in ("T2star_ms", "vein_index", "B0_rms_Hz", "delta_R2s_micro", "optcom_unmixed"):
        nii = Path(f"{prefix}_{suffix}.nii.gz")
        assert nii.exists() and nii.stat().st_size > 0

    for suffix in ("phasor_diagnostics.png", "unmixing_maps.png"):
        png = Path(f"{prefix}_{suffix}")
        assert png.exists() and png.stat().st_size > 5_000
