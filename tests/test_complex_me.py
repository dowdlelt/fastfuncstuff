"""CPU-only unit tests for fastfuncstuff.complex_me and ffs_z_complex_me."""

from __future__ import annotations

import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from fastfuncstuff.complex_me import (
    ComplexMEConfig,
    auto_brain_mask,
    complex_me_forward,
    discover_echo_times_ms,
    ensure_phase_radians,
    extract_tr_from_nifti,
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
    phi_err = torch.atan2(
        torch.sin(fit.phi0_base - phi0_true), torch.cos(fit.phi0_base - phi0_true)
    )
    assert float(phi_err.abs().max()) < 1e-4
    assert (
        float(
            (fit.delta_omega - (delta_omega - delta_omega.mean(dim=-1, keepdim=True))).abs().max()
        )
        < 1e-4
    )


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
    """ffs_z_complex_me -demo runs end-to-end on CPU and writes NIfTIs + PNGs."""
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


def test_bids_sidecar_echo_time_discovery(tmp_path: Path) -> None:
    """BIDS .json sidecars with EchoTime in seconds auto-convert to ms."""
    paths: list[Path] = []
    for idx, (ext, te_s) in enumerate(
        [(".nii.gz", 0.012), (".nii.gz", 0.028), (".nii", 0.044)], start=1
    ):
        nii = tmp_path / f"sub-01_echo-{idx}_part-mag_bold{ext}"
        nii.write_bytes(b"")
        sidecar = tmp_path / f"sub-01_echo-{idx}_part-mag_bold.json"
        sidecar.write_text(json.dumps({"EchoTime": te_s}), encoding="utf-8")
        paths.append(nii)

    tes = discover_echo_times_ms(paths)
    assert tes is not None
    assert np.allclose(tes, [12.0, 28.0, 44.0], atol=1e-6)

    # Missing sidecar returns None cleanly.
    (tmp_path / "sub-01_echo-2_part-mag_bold.json").unlink()
    assert discover_echo_times_ms(paths) is None


def test_phase_auto_rescale_siemens_recovers_exact_omega() -> None:
    """Siemens [0, 4095] and [-4096, 4095] integer phase auto-rescaling recovers exact omega."""
    cpu = torch.device("cpu")
    tes_ms = torch.tensor([12.0, 28.0, 44.0], dtype=torch.float64, device=cpu)
    tes_s = tes_ms / 1000.0
    n_vox, n_time = 8, 10

    s0_true = torch.full((n_vox, n_time), 900.0, dtype=torch.float64)
    r2s_true = torch.full((n_vox, n_time), 25.0, dtype=torch.float64)
    phi0_true = (
        torch.linspace(-2.5, 2.5, n_vox, dtype=torch.float64).unsqueeze(-1).expand(-1, n_time)
    )
    freq_hz = torch.tensor([-20.0, -14.0, -7.5, -2.0, 3.5, 9.0, 15.5, 21.0], dtype=torch.float64)
    omega_true = (TWO_PI * freq_hz).unsqueeze(-1).expand(-1, n_time)

    # True complex signal (V, E, T)
    z_true = complex_me_forward(s0_true, r2s_true, phi0_true, omega_true, tes_s).permute(0, 2, 1)
    mag = z_true.abs().float()
    phi_rad = torch.angle(z_true).float()  # (-pi, pi]

    # 1. Siemens unsigned [0, 4095]
    raw_u12 = torch.round((phi_rad + math.pi) / TWO_PI * 4096.0).clamp(0.0, 4095.0)
    phi_u12, desc_u12 = ensure_phase_radians(raw_u12)
    assert "Siemens" in desc_u12
    fit_u12 = fit_complex_me_parameters(torch.polar(mag, phi_u12), tes_ms, max_iter=15)
    assert float((fit_u12.omega - omega_true).abs().max()) < 0.25

    # 2. Siemens signed [-4096, 4095]
    raw_s12 = torch.round(phi_rad / math.pi * 4096.0).clamp(-4096.0, 4095.0)
    phi_s12, desc_s12 = ensure_phase_radians(raw_s12)
    assert "Siemens" in desc_s12
    fit_s12 = fit_complex_me_parameters(torch.polar(mag, phi_s12), tes_ms, max_iter=15)
    assert float((fit_s12.omega - omega_true).abs().max()) < 0.15

    # 3. Philips/GE milliradians [-3141.6, 3141.6]
    raw_mrad = torch.round(phi_rad * 1000.0)
    phi_mrad, desc_mrad = ensure_phase_radians(raw_mrad)
    assert "milliradians" in desc_mrad
    fit_mrad = fit_complex_me_parameters(torch.polar(mag, phi_mrad), tes_ms, max_iter=15)
    assert float((fit_mrad.omega - omega_true).abs().max()) < 0.15

    # 4. Unsigned radians [0, 2*pi]
    raw_2pi = torch.remainder(phi_rad, TWO_PI)
    phi_2pi, desc_2pi = ensure_phase_radians(raw_2pi)
    assert "2*pi" in desc_2pi
    fit_2pi = fit_complex_me_parameters(torch.polar(mag, phi_2pi), tes_ms, max_iter=15)
    assert float((fit_2pi.omega - omega_true).abs().max()) < 1e-3


def test_cli_mag_phase_auto_bids_siemens_automask_tr_and_surface(tmp_path: Path) -> None:
    """End-to-end CLI with -mag/-phase omitting -tes/-mask/-tr, plus surface projection."""
    from fastfuncstuff.cli.complex_me import main
    from fastfuncstuff.io.gifti import load_gifti_data, save_gifti_surface

    cpu = torch.device("cpu")
    tes_ms = (12.0, 28.0, 44.0)
    tr_val = 1.75
    synth = simulate_complex_me_volume(
        shape=(10, 10, 6),
        tes_ms=tes_ms,
        n_time=20,
        tr=tr_val,
        noise_sigma=15.0,
        seed=42,
        device=cpu,
    )

    # Check auto_brain_mask directly on echo-1 magnitude.
    amask = auto_brain_mask(synth.data[:, :, :, 0, :].abs(), device=cpu)
    assert amask.shape == synth.mask.shape
    assert int(amask.sum()) > 0
    # Overlap with synthetic brain mask should be high.
    dice = 2.0 * float((amask & synth.mask).sum()) / float(amask.sum() + synth.mask.sum())
    assert dice > 0.85

    # Write per-echo magnitude + Siemens [0, 4095] integer phase NIfTIs with TR=1.75 & BIDS JSONs.
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    mag_paths: list[str] = []
    phase_paths: list[str] = []
    for e_idx, te_ms in enumerate(tes_ms):
        z_e = synth.data[:, :, :, e_idx, :]  # (X, Y, Z, T)
        mag_np = z_e.abs().numpy().astype(np.float32)
        ph_rad = torch.angle(z_e).numpy()
        ph_siemens = np.clip(np.round((ph_rad + math.pi) / TWO_PI * 4096.0), 0, 4095).astype(
            np.float32
        )

        mag_img = nib.Nifti1Image(mag_np, affine)
        mag_img.header.set_zooms((2.0, 2.0, 2.0, tr_val))
        ph_img = nib.Nifti1Image(ph_siemens, affine)
        ph_img.header.set_zooms((2.0, 2.0, 2.0, tr_val))

        mp = tmp_path / f"sub-01_echo-{e_idx + 1}_part-mag_bold.nii.gz"
        pp = tmp_path / f"sub-01_echo-{e_idx + 1}_part-phase_bold.nii.gz"
        nib.save(mag_img, str(mp))
        nib.save(ph_img, str(pp))

        (tmp_path / f"sub-01_echo-{e_idx + 1}_part-mag_bold.json").write_text(
            json.dumps({"EchoTime": te_ms / 1000.0}), encoding="utf-8"
        )
        mag_paths.append(str(mp))
        phase_paths.append(str(pp))

    assert abs(extract_tr_from_nifti(mag_paths[0]) - tr_val) < 1e-5

    # Build tiny synthetic white/pial GIfTI meshes inside the phantom volume (scanner RAS mm).
    verts_w = np.array(
        [[6.0, 6.0, 4.0], [12.0, 6.0, 4.0], [12.0, 12.0, 4.0], [6.0, 12.0, 4.0]],
        dtype=np.float32,
    )
    verts_p = verts_w + np.array([0.0, 0.0, 2.0], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    w_gii = tmp_path / "lh.white.surf.gii"
    p_gii = tmp_path / "lh.pial.surf.gii"
    save_gifti_surface(w_gii, verts_w, faces)
    save_gifti_surface(p_gii, verts_p, faces)

    prefix = tmp_path / "cme_auto"
    main(
        [
            "-mag",
            *mag_paths,
            "-phase",
            *phase_paths,
            "-prefix",
            str(prefix),
            "-white_mesh",
            str(w_gii),
            "-pial_mesh",
            str(p_gii),
            "-hemi",
            "lh",
            "-depth_frac",
            "0.5",
            "-no_plots",
            "-device",
            "cpu",
            "-verb",
            "0",
        ]
    )

    for suffix in ("T2star_ms", "vein_index", "B0_rms_Hz", "delta_R2s_micro", "optcom_unmixed"):
        nii = Path(f"{prefix}_{suffix}.nii.gz")
        assert nii.exists() and nii.stat().st_size > 0

    # Verify TR was preserved from NIfTI header.
    out_4d = nib.load(str(Path(f"{prefix}_delta_R2s_micro.nii.gz")))
    assert abs(float(out_4d.header.get_zooms()[3]) - tr_val) < 1e-4

    # Verify GIfTI surface projections.
    func_gii = Path(f"{prefix}_lh_delta_R2s_micro.func.gii")
    vein_gii = Path(f"{prefix}_lh_vein_index.shape.gii")
    t2s_gii = Path(f"{prefix}_lh_T2star_ms.shape.gii")
    assert func_gii.exists() and vein_gii.exists() and t2s_gii.exists()

    ts_surf, _ = load_gifti_data(func_gii)
    vein_surf, _ = load_gifti_data(vein_gii)
    t2s_surf, _ = load_gifti_data(t2s_gii)
    assert ts_surf.shape == (4, 20)
    assert vein_surf.shape == (4,)
    assert t2s_surf.shape == (4,)
    assert np.all(np.isfinite(ts_surf))
    assert float(t2s_surf.mean()) > 10.0


def test_lm_compiled_matches_eager_and_float32_option() -> None:
    """Compiled LM step kernel matches eager within 1e-5; float32 path is accurate."""
    cpu = torch.device("cpu")
    tes_ms = torch.tensor([14.0, 30.0, 46.0], dtype=torch.float64, device=cpu)
    tes_s = tes_ms / 1000.0
    n_vox, n_time = 16, 12

    gen = torch.Generator(device=cpu)
    gen.manual_seed(123)
    t = torch.linspace(0.0, 1.0, n_time, dtype=torch.float64, device=cpu)
    s0_t = (900.0 + 35.0 * torch.sin(TWO_PI * t)).unsqueeze(0).expand(n_vox, n_time)
    r2s_t = (24.0 + 2.0 * torch.cos(TWO_PI * t)).unsqueeze(0).expand(n_vox, n_time)
    phi0_t = torch.linspace(-2.2, 2.2, n_vox, dtype=torch.float64).unsqueeze(-1).expand(-1, n_time)
    omega_t = TWO_PI * (
        torch.linspace(-15.0, 15.0, n_vox, dtype=torch.float64).unsqueeze(-1) + 2.0 * t
    )

    clean = complex_me_forward(s0_t, r2s_t, phi0_t, omega_t, tes_s).permute(0, 2, 1)
    n_re = torch.randn(clean.shape, generator=gen, device=cpu, dtype=torch.float64) * 5.0
    n_im = torch.randn(clean.shape, generator=gen, device=cpu, dtype=torch.float64) * 5.0
    noisy = clean + torch.complex(n_re, n_im)

    fit_eager = fit_complex_me_parameters(
        noisy, tes_ms, max_iter=15, tol=1e-7, fix_static_phi0=True, use_compile=False
    )
    fit_comp = fit_complex_me_parameters(
        noisy, tes_ms, max_iter=15, tol=1e-7, fix_static_phi0=True, use_compile=True
    )

    # Compiled vs eager can differ by a few ULPs from FMA/fusion ordering (never assert torch.equal).
    torch.testing.assert_close(fit_comp.s0, fit_eager.s0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fit_comp.r2s, fit_eager.r2s, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fit_comp.omega, fit_eager.omega, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fit_comp.phi0_base, fit_eager.phi0_base, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fit_comp.residual_rms, fit_eager.residual_rms, rtol=1e-5, atol=1e-5)

    # Verify optional float32 working-precision path agrees closely with float64.
    fit_f32 = fit_complex_me_parameters(
        noisy.to(torch.complex64),
        tes_ms,
        max_iter=15,
        tol=1e-6,
        fix_static_phi0=True,
        dtype=torch.float32,
        use_compile=False,
    )
    torch.testing.assert_close(fit_f32.s0, fit_eager.s0.float(), rtol=1e-3, atol=1e-1)
    torch.testing.assert_close(fit_f32.r2s, fit_eager.r2s.float(), rtol=1e-3, atol=1e-2)
    torch.testing.assert_close(fit_f32.omega, fit_eager.omega.float(), rtol=1e-3, atol=1e-2)
