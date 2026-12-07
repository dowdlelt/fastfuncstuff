"""Tests for Hilbert analytic signal, CPCA, Complex FastICA, TICA, and depth propagation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.signal import hilbert as scipy_hilbert

from fastfuncstuff.decomposition.complex import (
    compute_depth_propagation,
    fit_complex_ica,
    fit_cpca,
    fit_tica,
    reconstruct_phase_bins,
    reconstruct_phase_cycle,
)
from fastfuncstuff.dynamics.hilbert import (
    CorticalDepthData,
    analytic_signal,
    depth_fractions,
    instantaneous_phase,
)


@pytest.mark.parametrize("n_t", [64, 65, 128, 129])
def test_analytic_signal_matches_scipy(n_t: int) -> None:
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((12, n_t))
    ref = scipy_hilbert(x_np, axis=1)

    got = analytic_signal(torch.as_tensor(x_np, dtype=torch.float64), dim=1, chunk_rows=5).numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)

    got_conj = analytic_signal(
        torch.as_tensor(x_np, dtype=torch.float64), dim=1, conjugate=True
    ).numpy()
    np.testing.assert_allclose(got_conj, ref.conj(), rtol=1e-11, atol=1e-11)


def test_instantaneous_phase_trims_edges() -> None:
    t = np.arange(100, dtype=np.float64)
    sig = np.cos(2.0 * np.pi * 0.05 * t)[None, :]
    ph = instantaneous_phase(torch.as_tensor(sig), dim=1, trim_edges=2).numpy()
    assert ph.shape == (1, 96)


def test_cpca_recovers_traveling_wave_phase_order() -> None:
    """Lagging voxels must have strictly larger phase (Bolt et al. convention)."""
    rng = np.random.default_rng(123)
    n_v, n_t, tr = 80, 300, 1.0
    t = np.arange(n_t, dtype=np.float64) * tr
    freq = 0.05  # 20 s period
    # True lag increases linearly from 0 to 4 s across voxels (0 to 0.4*pi rad).
    true_lag_s = np.linspace(0.0, 4.0, n_v)
    true_phase = 2.0 * np.pi * freq * true_lag_s

    wave = np.cos(2.0 * np.pi * freq * t[None, :] - true_phase[:, None])
    data = (wave + 0.15 * rng.standard_normal((n_v, n_t))).astype(np.float32)

    res = fit_cpca(data, n_components=3, tr=tr, device=torch.device("cpu"))
    assert res.explained_variance_ratio[0] > 0.80
    assert abs(res.dominant_freq_hz[0] - freq) < 0.005

    # Phase difference relative to voxel 0 should match true_phase closely.
    est_rel = np.angle(res.loadings[0] * np.conj(res.loadings[0, 0]))
    err = np.angle(np.exp(1j * (est_rel - true_phase)))
    assert float(np.median(np.abs(err))) < 0.08

    # Phase cycle wave crest should move forward in voxel index as theta advances.
    frames, angles = reconstruct_phase_cycle(res.loadings[0], n_frames=24)
    assert frames.shape == (24, n_v)
    assert angles.shape == (24,)
    bins, centers = reconstruct_phase_bins(res.scores[:, 0], res.loadings[0], n_bins=12)
    assert bins.shape == (12, n_v) and centers.shape == (12,)


@pytest.mark.parametrize("rotate", ["varimax", "promax"])
def test_cpca_rotation_concentrates_sparse_modes(rotate: str) -> None:
    rng = np.random.default_rng(42)
    n_v, n_t = 120, 240
    t = np.arange(n_t, dtype=np.float64)
    # Two spatially disjoint networks with distinct frequencies.
    a1 = np.zeros(n_v)
    a1[:60] = 1.0
    a2 = np.zeros(n_v)
    a2[60:] = 1.0
    s1 = np.cos(2.0 * np.pi * 0.04 * t)
    s2 = np.cos(2.0 * np.pi * 0.07 * t)
    x = (
        a1[:, None] * s1[None, :]
        + a2[:, None] * s2[None, :]
        + 0.1 * rng.standard_normal((n_v, n_t))
    ).astype(np.float32)

    unrot = fit_cpca(x, n_components=2, rotate=None, device=torch.device("cpu"))
    res = fit_cpca(x, n_components=2, rotate=rotate, device=torch.device("cpu"))
    unrot_ratio = max(
        float(unrot.magnitude[0, :60].mean()), float(unrot.magnitude[0, 60:].mean())
    ) / max(min(float(unrot.magnitude[0, :60].mean()), float(unrot.magnitude[0, 60:].mean())), 1e-6)
    mags = res.magnitude  # (2, 120)
    # Each rotated component should localize strongly onto one half of the brain.
    for k in range(2):
        h1 = float(mags[k, :60].mean())
        h2 = float(mags[k, 60:].mean())
        ratio = max(h1, h2) / max(min(h1, h2), 1e-6)
        assert ratio > 3.0 * unrot_ratio
        assert ratio > 3.0


def test_complex_fastica_separates_two_traveling_waves() -> None:
    rng = np.random.default_rng(99)
    n_v, n_t = 160, 250
    t = np.arange(n_t, dtype=np.float64)

    # Two independent spatially localized traveling waves.
    x = 0.08 * rng.standard_normal((n_v, n_t))
    phi1 = np.linspace(0.0, 1.2, 60)
    x[:60] += 1.5 * np.cos(2.0 * np.pi * 0.045 * t[None, :] - phi1[:, None])
    phi2 = np.linspace(0.0, 1.5, 60)
    x[80:140] += 1.5 * np.cos(2.0 * np.pi * 0.085 * t[None, :] - phi2[:, None])

    res = fit_complex_ica(
        x.astype(np.float32), n_components=2, nonlinearity="log", seed=7, device=torch.device("cpu")
    )
    assert res.converged
    mags = res.magnitude
    # Each IC should cleanly isolate one of the two 60-voxel patches.
    patch_scores = np.array([[mags[k, :60].mean(), mags[k, 80:140].mean()] for k in range(2)])
    # One IC dominates patch 1, the other dominates patch 2.
    best_patch = np.argmax(patch_scores, axis=1)
    assert set(best_patch.tolist()) == {0, 1}
    for k in range(2):
        dom = patch_scores[k, best_patch[k]]
        other = patch_scores[k, 1 - best_patch[k]]
        assert dom / max(other, 1e-6) > 5.0


def test_tica_recovers_slow_autocorrelated_mode() -> None:
    rng = np.random.default_rng(11)
    n_v, n_t = 50, 300
    # Slow AR(1) latent signal in first 20 voxels; white noise everywhere else.
    latent = np.zeros(n_t)
    for i in range(1, n_t):
        latent[i] = 0.92 * latent[i - 1] + rng.standard_normal()
    w_true = np.zeros(n_v)
    w_true[:20] = 1.0
    x = (w_true[:, None] * latent[None, :] + 0.5 * rng.standard_normal((n_v, n_t))).astype(
        np.float32
    )

    res = fit_tica(x, n_components=3, lag=2, device=torch.device("cpu"))
    # Top TICA spatial map should correlate strongly with w_true.
    r = abs(float(np.corrcoef(np.real(res.loadings[0]), w_true)[0, 1]))
    assert r > 0.90


def test_depth_propagation_classifies_vascular_vs_sync_vs_nonmonotonic() -> None:
    """Verify cross-depth lag recovery and 3-way CortiLag-style classification."""
    rng = np.random.default_rng(2026)
    n_v, n_d, n_t, tr = 90, 3, 400, 0.5
    t = np.arange(n_t, dtype=np.float64) * tr
    f1, f2, f3 = 0.05, 0.08, 0.11

    # (V, D, T):
    # - Vertices 0..29: monotonic deep->pial lag of 0, 0.6, 1.2 s (vascular BOLD)
    # - Vertices 30..59: zero lag across depths (synchronous artifact)
    # - Vertices 60..89: mid-layer leads deep & pial by 0.8 s (non-monotonic laminar)
    arr = 0.05 * rng.standard_normal((n_v, n_d, n_t))
    lags_vasc = [0.0, 0.6, 1.2]
    for d, lag_s in enumerate(lags_vasc):
        arr[0:30, d, :] += 2.0 * np.cos(2.0 * np.pi * f1 * (t - lag_s))[None, :]
    for d in range(n_d):
        arr[30:60, d, :] += 2.0 * np.cos(2.0 * np.pi * f2 * t)[None, :]
    lags_nonmono = [0.8, 0.0, 0.8]
    for d, lag_s in enumerate(lags_nonmono):
        arr[60:90, d, :] += 2.0 * np.cos(2.0 * np.pi * f3 * (t - lag_s))[None, :]

    stacked = arr.reshape(n_v * n_d, n_t).astype(np.float32)
    res = fit_complex_ica(stacked, n_components=3, seed=4, tr=tr, device=torch.device("cpu"))
    dp = compute_depth_propagation(
        res.loadings, res.scores, n_vertices=n_v, n_depths=n_d, tr=tr, mag_percentile=70.0
    )

    # All three classes should be recovered cleanly.
    assert "bold_vascular_lag" in dp.classification
    assert "non_bold_sync" in dp.classification
    assert "laminar_nonmonotonic" in dp.classification

    vasc_idx = dp.classification.index("bold_vascular_lag")
    assert dp.spearman_r[vasc_idx] > 0.9
    assert 0.85 < dp.lag_span_s[vasc_idx] < 1.55  # true span = 1.2 s


def test_cortical_depth_data_pack_unpack_roundtrip() -> None:
    runs = [np.arange(10 * 3 * 5, dtype=np.float32).reshape(10, 3, 5)]
    valid = np.array([True, True, False, True, True, True, False, True, True, True])
    cdd = CorticalDepthData(
        runs=runs,
        depths=depth_fractions(3),
        depth_names=["deep", "mid", "superficial"],
        method="equivolume",
        hemis=[
            {"hemi": "lh", "start": 0, "stop": 5, "cortex": np.ones(5, bool)},
            {"hemi": "rh", "start": 5, "stop": 10, "cortex": np.ones(5, bool)},
        ],
        valid_mask=valid,
        tr=1.0,
    )
    stacked = cdd.stacked_runs(valid_only=True)
    assert stacked[0].shape == (8 * 3, 5)
    fake_loadings = np.ones((2, 8 * 3), dtype=np.complex64)
    unpacked = cdd.unpack_vertex_depth(fake_loadings, valid_only=True)
    assert unpacked["lh"].shape == (5, 3, 2)
    assert unpacked["rh"].shape == (5, 3, 2)
    assert np.all(unpacked["lh"][2] == 0)
    assert np.all(unpacked["rh"][1] == 0)


def test_phase_r2_share_distinguishes_standing_vs_traveling_wave() -> None:
    """Zero-lag standing wave has phase_r2_share ~ 0; full 2*pi traveling wave has ~ 0.5."""
    n_v, n_t = 60, 200
    t = np.arange(n_t, dtype=np.float64)
    # 1) Pure standing wave (all voxels in phase).
    standing = np.cos(2.0 * np.pi * 0.05 * t)[None, :].repeat(n_v, axis=0).astype(np.float32)
    res_stand = fit_cpca(standing, n_components=1, device=torch.device("cpu"))
    assert res_stand.phase_r2_share[0] < 0.02

    # 2) Pure circular traveling wave spanning [0, 2*pi).
    phi = np.linspace(0.0, 2.0 * np.pi, n_v, endpoint=False)
    traveling = np.cos(2.0 * np.pi * 0.05 * t[None, :] - phi[:, None]).astype(np.float32)
    res_trav = fit_cpca(traveling, n_components=1, device=torch.device("cpu"))
    assert res_trav.phase_r2_share[0] > 0.45
