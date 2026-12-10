"""CPU-only unit tests for subject-specific blind 4D fMRI denoising."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from fastfuncstuff.cli.blind_denoise import main as cli_main
from fastfuncstuff.cli.blind_denoise import parse_args
from fastfuncstuff.denoise.blind import (
    BlindDenoiseConfig,
    BlindSpot4DNet,
    _ChannelNorm1d,
    auto_brain_mask,
    detect_bids_echo_times,
    evaluate_loro_r2,
    extract_tr_from_header,
    make_synthetic_fmri_4d,
    resolve_auto_mode,
    run_blind_denoise,
)
from fastfuncstuff.denoise.blind_plots import plot_blind_denoise_summary, plot_loro_comparison
from fastfuncstuff.io.gifti import load_gifti_data, save_gifti_surface
from fastfuncstuff.processing.io import load_image

CPU = torch.device("cpu")


def _mean_voxel_corr(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    m = mask.bool()
    a = pred[:, m]
    b = target[:, m]
    ac = a - a.mean(dim=0, keepdim=True)
    bc = b - b.mean(dim=0, keepdim=True)
    num = (ac * bc).sum(dim=0)
    den = (ac.pow(2).sum(dim=0) * bc.pow(2).sum(dim=0)).sqrt().clamp_min(1e-12)
    return float((num / den).mean().item())


def test_channel_norm_1d_matches_layernorm_and_has_zero_temporal_leakage() -> None:
    """_ChannelNorm1d matches LayerNorm over C to 1e-6 with strictly zero temporal leakage."""
    torch.manual_seed(13)
    batch, channels, t_len = 4, 16, 20
    x = torch.randn((batch, channels, t_len), dtype=torch.float32, requires_grad=True)

    cn = _ChannelNorm1d(channels)
    ln = torch.nn.LayerNorm(channels)
    with torch.no_grad():
        w = torch.randn(channels)
        b = torch.randn(channels)
        cn.weight.copy_(w.view(1, channels, 1))
        cn.bias.copy_(b.view(1, channels, 1))
        ln.weight.copy_(w)
        ln.bias.copy_(b)

    out_cn = cn(x)
    out_ln = ln(x.transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(out_cn, out_ln, rtol=1e-6, atol=1e-6)

    # Strict zero temporal gradient leakage: d out[..., t0] / d x[..., t'] == 0 for t' != t0
    t0 = 9
    loss = (out_cn[:, :, t0] * torch.randn((batch, channels))).sum()
    loss.backward()
    assert x.grad is not None
    grad_t0 = x.grad[:, :, t0].abs().max().item()
    assert grad_t0 > 1e-5, f"Expected non-zero gradient at t0, got {grad_t0}"

    other_mask = torch.ones(t_len, dtype=torch.bool)
    other_mask[t0] = False
    max_leak = x.grad[:, :, other_mask].abs().max().item()
    assert max_leak == 0.0, f"Temporal gradient leakage detected: {max_leak}"


@pytest.mark.parametrize("gap,use_spatial", [(1, True), (2, True), (1, False)])
def test_exact_j_invariance_perturbation_and_gradient(gap: int, use_spatial: bool) -> None:
    """Perturbing (z, y, x, tau) for |tau - t| <= gap must produce zero change/grad at (z, y, x, t)."""
    torch.manual_seed(7)
    t_len, nz, ny, nx = 24, 5, 5, 5
    vol = torch.randn((t_len, nz, ny, nx), dtype=torch.float32, requires_grad=True)
    mask = torch.ones((nz, ny, nx), dtype=torch.bool)

    net = BlindSpot4DNet(
        blind_spot=True,
        temporal_gap=gap,
        use_spatial=use_spatial,
        hidden_channels=12,
        n_temporal_blocks=2,
    ).to(CPU)
    net.eval()

    t0, z0, y0, x0 = 12, 2, 2, 2
    out = net.forward_volume(vol, mask=mask)
    val0 = out[t0, z0, y0, x0]
    val0.backward()
    assert vol.grad is not None

    # Exact zero gradient inside the temporal blind-spot [t0 - gap, t0 + gap]
    for dt in range(-gap, gap + 1):
        g = abs(float(vol.grad[t0 + dt, z0, y0, x0].item()))
        assert g < 1e-6, f"Non-zero blind-spot gradient at dt={dt}: {g}"

    # Exact zero forward perturbation inside the blind-spot gap
    with torch.no_grad():
        vol_pert = vol.detach().clone()
        for dt in range(-gap, gap + 1):
            vol_pert[t0 + dt, z0, y0, x0] += 50.0
        out_pert = net.forward_volume(vol_pert, mask=mask)
        diff = abs(float((out_pert[t0, z0, y0, x0] - out[t0, z0, y0, x0]).item()))
        assert diff < 1e-6, f"Blind-spot perturbation leaked: diff={diff}"

        # Non-triviality: perturbing OUTSIDE the gap (t0 + gap + 1) must change the output
        vol_out = vol.detach().clone()
        vol_out[t0 + gap + 1, z0, y0, x0] += 50.0
        out_outside = net.forward_volume(vol_out, mask=mask)
        diff_out = abs(float((out_outside[t0, z0, y0, x0] - out[t0, z0, y0, x0]).item()))
        assert diff_out > 1e-5, f"Network appears degenerate: outside diff={diff_out}"

        if use_spatial:
            # Spatial neighbor (z0, y0, x0 + 1) at t0 should contribute
            vol_sp = vol.detach().clone()
            vol_sp[t0, z0, y0, x0 + 1] += 50.0
            out_sp = net.forward_volume(vol_sp, mask=mask)
            diff_sp = abs(float((out_sp[t0, z0, y0, x0] - out[t0, z0, y0, x0]).item()))
            assert diff_sp > 1e-5, f"Spatial donut branch had no effect: diff={diff_sp}"


def test_j_invariant_single_run_improves_snr_and_corr() -> None:
    """Single-run autocorrelation-aware j_invariant denoising improves SNR & correlation."""
    noisy_runs, clean, mask, _ = make_synthetic_fmri_4d(
        shape=(64, 5, 6, 6),
        n_runs=1,
        snr=0.65,
        ar1_rho=0.45,
        seed=11,
    )
    raw = noisy_runs[0]
    cfg = BlindDenoiseConfig(
        mode="j_invariant",
        temporal_gap="auto",
        spatial_blind=True,
        epochs=25,
        hidden_channels=24,
        n_temporal_blocks=2,
        patience=8,
        seed=11,
        verbose=False,
    )
    res = run_blind_denoise(raw, mask=mask, config=cfg, device=CPU)

    assert res.mode_used == "j_invariant"
    assert res.temporal_gap_used >= 1
    den = res.denoised_runs[0]
    m = mask.bool()

    mse_raw = float((raw[:, m] - clean[:, m]).pow(2).mean().item())
    mse_den = float((den[:, m] - clean[:, m]).pow(2).mean().item())
    corr_raw = _mean_voxel_corr(raw, clean, mask)
    corr_den = _mean_voxel_corr(den, clean, mask)

    assert mse_den < mse_raw * 0.65, f"Expected MSE drop: raw={mse_raw:.2f}, den={mse_den:.2f}"
    assert corr_den > corr_raw + 0.12, f"Expected corr gain: raw={corr_raw:.3f}, den={corr_den:.3f}"


def test_cross_run_improves_heldout_loro_r2_and_zero_leakage() -> None:
    """cross_run mode holds out val_run strictly and improves held-out LORO R²."""
    noisy_runs, clean, mask, design = make_synthetic_fmri_4d(
        shape=(56, 5, 6, 6),
        n_runs=3,
        snr=0.65,
        ar1_rho=0.35,
        seed=23,
    )
    cfg = BlindDenoiseConfig(
        mode="cross_run",
        val_run=2,
        epochs=22,
        hidden_channels=24,
        n_temporal_blocks=2,
        patience=8,
        seed=23,
        verbose=False,
    )
    res = run_blind_denoise(
        noisy_runs,
        mask=mask,
        config=cfg,
        design_per_run=None,
        device=CPU,
    )

    assert res.mode_used == "cross_run"
    assert res.val_run_used == 2
    assert res.loro is not None
    # Repeated-run LORO referee on strictly held-out val_run=2
    assert res.loro.median_r2_blind > res.loro.median_r2_raw + 0.05
    assert res.loro.pct_voxels_improved > 75.0

    # Design-based LORO referee with realistic multi-regressor basis (12 regressors)
    rng = np.random.default_rng(99)
    extra_cols = torch.from_numpy(rng.standard_normal((design.shape[0], 10)).astype(np.float32))
    rich_design = torch.cat([design, extra_cols], dim=1)
    loro_design = evaluate_loro_r2(
        noisy_runs,
        res.denoised_runs,
        mask,
        design_per_run=rich_design,
        val_run=2,
        device=CPU,
    )
    assert loro_design.median_r2_blind > loro_design.median_r2_raw

    # Held-out run itself has higher correlation with ground truth after denoising
    corr_raw = _mean_voxel_corr(noisy_runs[2], clean, mask)
    corr_den = _mean_voxel_corr(res.denoised_runs[2], clean, mask)
    assert corr_den > corr_raw + 0.12


def test_cross_echo_denoises_multiecho() -> None:
    """cross_echo mode denoises multi-echo volumes with TE amplitude scaling."""
    scales = [1.0, 0.7, 0.45]
    echoes, clean, mask, _ = make_synthetic_fmri_4d(
        shape=(56, 5, 6, 6),
        snr=0.70,
        ar1_rho=0.25,
        echo_scales=scales,
        seed=31,
    )
    cfg = BlindDenoiseConfig(
        mode="cross_echo",
        epochs=22,
        hidden_channels=24,
        n_temporal_blocks=2,
        patience=8,
        seed=31,
        verbose=False,
    )
    res = run_blind_denoise(echoes, mask=mask, config=cfg, device=CPU)

    assert res.mode_used == "cross_echo"
    assert len(res.denoised_runs) == len(scales)
    m = mask.bool()
    for e_idx, sc in enumerate(scales):
        gt_e = clean * sc
        mse_raw = float((echoes[e_idx][:, m] - gt_e[:, m]).pow(2).mean().item())
        mse_den = float((res.denoised_runs[e_idx][:, m] - gt_e[:, m]).pow(2).mean().item())
        assert mse_den < mse_raw * 0.70, f"Echo {e_idx}: raw={mse_raw:.2f}, den={mse_den:.2f}"


def test_diagnostics_and_plots_render_nonempty_pngs(tmp_path: Path) -> None:
    """Diagnostics are finite and summary + LORO figures render non-empty PNGs."""
    noisy_runs, clean, mask, design = make_synthetic_fmri_4d(
        shape=(48, 5, 5, 5),
        n_runs=3,
        snr=0.75,
        ar1_rho=0.35,
        seed=41,
    )
    cfg = BlindDenoiseConfig(
        mode="cross_run",
        epochs=12,
        hidden_channels=16,
        n_temporal_blocks=2,
        seed=41,
        verbose=False,
    )
    res = run_blind_denoise(noisy_runs, mask=mask, config=cfg, design_per_run=design, device=CPU)

    assert res.diagnostics is not None
    d = res.diagnostics
    assert np.all(np.isfinite(d.psd_raw))
    assert np.all(np.isfinite(d.psd_denoised))
    assert np.all(np.isfinite(d.psd_residual))
    assert d.median_tsnr_gain > 1.0
    assert d.residual_carpet.ndim == 2

    p_sum = plot_blind_denoise_summary(res, tmp_path / "summary.png", ground_truth=clean, tr=1.0)
    assert p_sum.is_file() and p_sum.stat().st_size > 10_000

    assert res.loro is not None
    p_loro = plot_loro_comparison(res.loro, tmp_path / "loro.png")
    assert p_loro.is_file() and p_loro.stat().st_size > 10_000


def test_cli_parser_and_demo(tmp_path: Path) -> None:
    """CLI supports FfsArgumentParser hyphen/underscore twins and -demo mode on CPU."""
    ns = parse_args(["-demo", "-temporal-gap", "2", "-no-spatial-blind", "-device", "cpu"])
    assert ns.demo is True
    assert ns.temporal_gap == "2"
    assert ns.spatial_blind is False

    rc = cli_main(
        [
            "-demo",
            "-mode",
            "j_invariant",
            "-epochs",
            "8",
            "-device",
            "cpu",
            "-fig_dir",
            str(tmp_path),
            "-quiet",
        ]
    )
    assert rc == 0
    assert (tmp_path / "blind_denoise_summary.png").is_file()


def test_bids_echo_time_auto_mode_selection(tmp_path: Path) -> None:
    """BIDS .json EchoTime sidecars switch -mode auto between cross_echo, cross_run, j_invariant."""
    # 1) Distinct EchoTime values -> cross_echo
    me_paths: list[Path] = []
    for idx, te in enumerate((0.014, 0.032, 0.050), start=1):
        p = tmp_path / f"sub-01_task-rest_echo-{idx}_bold.nii.gz"
        p.write_bytes(b"")
        (tmp_path / f"sub-01_task-rest_echo-{idx}_bold.json").write_text(
            json.dumps({"EchoTime": te, "RepetitionTime": 1.5}),
            encoding="utf-8",
        )
        me_paths.append(p)

    tes = detect_bids_echo_times(me_paths)
    assert tes == pytest.approx([0.014, 0.032, 0.050])
    mode_me, _ = resolve_auto_mode(me_paths, requested_mode="auto")
    assert mode_me == "cross_echo"

    # 2) Shared EchoTime values across runs -> cross_run
    run_paths: list[Path] = []
    for idx in range(1, 4):
        p = tmp_path / f"sub-01_task-movie_run-0{idx}_bold.nii.gz"
        p.write_bytes(b"")
        (tmp_path / f"sub-01_task-movie_run-0{idx}_bold.json").write_text(
            json.dumps({"EchoTime": 0.030, "RepetitionTime": 1.2}),
            encoding="utf-8",
        )
        run_paths.append(p)

    mode_runs, _ = resolve_auto_mode(run_paths, requested_mode="auto")
    assert mode_runs == "cross_run"

    # 3) No sidecars with >=2 inputs -> cross_run; 1 input -> j_invariant
    noside_a = tmp_path / "run_a.nii.gz"
    noside_b = tmp_path / "run_b.nii.gz"
    noside_a.write_bytes(b"")
    noside_b.write_bytes(b"")
    assert detect_bids_echo_times([noside_a, noside_b]) is None
    mode_noside, _ = resolve_auto_mode([noside_a, noside_b], requested_mode="auto")
    assert mode_noside == "cross_run"

    mode_single, _ = resolve_auto_mode([noside_a], requested_mode="auto")
    assert mode_single == "j_invariant"


def test_auto_brain_mask_excludes_air_and_auto_reads_tr(tmp_path: Path) -> None:
    """auto_brain_mask excludes noisy background air and extract_tr_from_header reads TR."""
    rng = np.random.default_rng(5)
    t_len, nz, ny, nx = 24, 16, 16, 16
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, nz),
        np.linspace(-1.0, 1.0, ny),
        np.linspace(-1.0, 1.0, nx),
        indexing="ij",
    )
    brain_sphere = (zz**2 + yy**2 + xx**2) <= 0.42**2

    # Background air has small non-zero Rician-like noise (~15 +/- 4), brain has ~1000 +/- 15
    vol = np.abs(15.0 + 4.0 * rng.standard_normal((t_len, nz, ny, nx))).astype(np.float32)
    vol[:, brain_sphere] = (
        1000.0 + 15.0 * rng.standard_normal((t_len, int(brain_sphere.sum())))
    ).astype(np.float32)

    mask = auto_brain_mask(torch.from_numpy(vol))
    assert mask.shape == (nz, ny, nx)
    # Corner air voxels must be excluded; interior brain voxels must be included
    assert not bool(mask[0, 0, 0].item())
    assert not bool(mask[nz - 1, ny - 1, nx - 1].item())
    assert bool(mask[nz // 2, ny // 2, nx // 2].item())
    assert float(mask[~brain_sphere].float().mean().item()) < 0.05
    assert float(mask[brain_sphere].float().mean().item()) > 0.70

    # Save 4D NIfTI with explicit TR = 1.75 s in header and verify auto-TR extraction
    nifti_path = tmp_path / "bold_tr175.nii.gz"
    img = nib.Nifti1Image(vol.transpose(3, 2, 1, 0), np.diag([2.0, 2.0, 2.0, 1.0]))
    img.header.set_zooms((2.0, 2.0, 2.0, 1.75))
    nib.save(img, str(nifti_path))

    _, hdr = load_image(nifti_path, device=CPU)
    assert extract_tr_from_header(hdr) == pytest.approx(1.75)
    assert extract_tr_from_header(hdr, override_tr=0.8) == pytest.approx(0.8)


def test_cli_end_to_end_nifti_and_ribbon_surface_output(tmp_path: Path) -> None:
    """End-to-end CLI with synthetic 4D NIfTI + -white_mesh/-pial_mesh writes NIfTI and .func.gii."""
    noisy_runs, _, _, _ = make_synthetic_fmri_4d(
        shape=(32, 10, 10, 10),
        n_runs=1,
        snr=0.8,
        ar1_rho=0.35,
        seed=17,
    )
    vol_tzyx = noisy_runs[0].numpy()
    affine = np.diag([2.0, 2.0, 2.0, 1.0]).astype(np.float64)
    in_nii = tmp_path / "sub-01_task-rest_bold.nii.gz"
    img = nib.Nifti1Image(vol_tzyx.transpose(3, 2, 1, 0), affine)
    img.header.set_zooms((2.0, 2.0, 2.0, 1.5))
    nib.save(img, str(in_nii))

    # Build a small synthetic cortical sheet (white & pial) inside the brain volume in scanner mm
    # Volume spans [0, 18] mm along X, Y, Z; place sheet around [6..12] mm
    white_verts = np.array(
        [
            [6.0, 6.0, 8.0],
            [12.0, 6.0, 8.0],
            [12.0, 12.0, 8.0],
            [6.0, 12.0, 8.0],
            [9.0, 9.0, 8.0],
        ],
        dtype=np.float32,
    )
    pial_verts = white_verts + np.array([0.0, 0.0, 2.0], dtype=np.float32)
    faces = np.array(
        [
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
        ],
        dtype=np.int32,
    )
    white_gii = tmp_path / "lh.white.surf.gii"
    pial_gii = tmp_path / "lh.pial.surf.gii"
    save_gifti_surface(white_gii, white_verts, faces)
    save_gifti_surface(pial_gii, pial_verts, faces)

    out_prefix = tmp_path / "out_blind"
    fig_dir = tmp_path / "qc_figs"
    rc = cli_main(
        [
            "-input",
            str(in_nii),
            "-out",
            str(out_prefix),
            "-white_mesh",
            str(white_gii),
            "-pial_mesh",
            str(pial_gii),
            "-depth_frac",
            "0.5",
            "-epochs",
            "6",
            "-hidden_channels",
            "16",
            "-device",
            "cpu",
            "-fig_dir",
            str(fig_dir),
        ]
    )
    assert rc == 0

    out_nii = tmp_path / "out_blind.nii.gz"
    out_gii = tmp_path / "out_blind.lh.func.gii"
    assert out_nii.is_file()
    assert out_gii.is_file()
    assert (fig_dir / "blind_denoise_summary.png").is_file()

    den_vol, den_hdr = load_image(out_nii, device=CPU)
    assert tuple(den_vol.shape) == (32, 10, 10, 10)
    assert extract_tr_from_header(den_hdr) == pytest.approx(1.5)

    surf_data, surf_meta = load_gifti_data(out_gii)
    assert surf_data.shape == (5, 32)
    assert np.all(np.isfinite(surf_data))
    assert float(np.abs(surf_data).mean()) > 100.0
    assert surf_meta.get("hemisphere") == "lh"
    assert surf_meta.get("tr") == "1.5"
