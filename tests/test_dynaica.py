"""Tests for sliding-window dFC, exact rank-2 LEiDA, k-means, FCD, and laminar depth coupling."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.signal import hilbert as scipy_hilbert

from fastfuncstuff.dynamics.dfc import (
    compute_fcd_matrix,
    compute_laminar_state_coupling,
    fit_dynamic_fc,
    leida_eigenvectors,
    sliding_window_fc,
)


def _brute_force_leida(signals_nt: np.ndarray, trim_edges: int = 1) -> np.ndarray:
    """Reference O(N^3 T) LEiDA via explicit cos(theta_i - theta_j) and eigh."""
    phase = np.angle(scipy_hilbert(signals_nt, axis=1))
    if trim_edges > 0:
        phase = phase[:, trim_edges:-trim_edges]
    n, t = phase.shape
    out = np.zeros((t, n), dtype=np.float64)
    for ti in range(t):
        diff = phase[:, ti : ti + 1] - phase[None, :, ti]
        p_mat = np.cos(diff)
        evals, evecs = np.linalg.eigh(p_mat)
        v = evecs[:, np.argmax(evals)]
        pos_frac = np.mean(v > 0)
        if pos_frac > 0.5 or (pos_frac == 0.5 and v[v > 0].sum() > -v[v < 0].sum()):
            v = -v
        out[ti] = v
    return out


def test_rank2_leida_matches_bruteforce_exactly() -> None:
    rng = np.random.default_rng(17)
    x = rng.standard_normal((24, 90))
    ref = _brute_force_leida(x, trim_edges=1)
    eigs_list, centers_list = leida_eigenvectors([x], trim_edges=1, device=torch.device("cpu"))
    got = eigs_list[0]
    assert got.shape == (88, 24)
    assert centers_list[0][0] == 1.0 and centers_list[0][-1] == 88.0
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_sliding_window_recovers_two_switching_fc_states() -> None:
    rng = np.random.default_rng(5)
    n_nodes, n_t = 12, 320
    # True state sequence: 0 for [0:80], 1 for [80:160], 0 for [160:240], 1 for [240:320].
    true_state = np.array(([0] * 80 + [1] * 80) * 2)
    x = np.zeros((n_nodes, n_t), dtype=np.float32)

    # State 0: strong correlation within [0..5] and within [6..11].
    # State 1: strong correlation between even and odd nodes.
    for seg_start in range(0, n_t, 80):
        st = true_state[seg_start]
        sl = slice(seg_start, seg_start + 80)
        if st == 0:
            z1 = rng.standard_normal(80)
            z2 = rng.standard_normal(80)
            x[:6, sl] = z1[None, :] + 0.25 * rng.standard_normal((6, 80))
            x[6:, sl] = z2[None, :] + 0.25 * rng.standard_normal((6, 80))
        else:
            z1 = rng.standard_normal(80)
            z2 = rng.standard_normal(80)
            x[0::2, sl] = z1[None, :] + 0.25 * rng.standard_normal((6, 80))
            x[1::2, sl] = z2[None, :] + 0.25 * rng.standard_normal((6, 80))

    res = fit_dynamic_fc(
        [x],
        method="window",
        n_states=2,
        window_len=24,
        step=2,
        taper="gaussian",
        distance="l1",
        tr=1.0,
        seed=3,
        device=torch.device("cpu"),
    )
    assert res.n_states == 2
    assert res.state_matrices.shape == (2, n_nodes, n_nodes)
    assert res.fcd_matrix.shape[0] == len(res.run_labels[0])

    # Evaluate accuracy at window centers (up to label permutation).
    centers = np.round(res.run_centers_tr[0]).astype(int)
    gt = true_state[centers]
    pred = res.run_labels[0]
    acc = max(float(np.mean(pred == gt)), float(np.mean(pred != gt)))
    assert acc > 0.85
    assert 1.8 < res.effective_states <= 2.01
    assert np.all(res.mean_lifetime_s > 20.0)


def test_leida_auto_k_recovers_phase_locking_states() -> None:
    rng = np.random.default_rng(19)
    n_nodes, n_t = 16, 300
    t = np.arange(n_t, dtype=np.float64)
    freq = 0.06
    # State 0 (first half): all nodes in phase.
    # State 1 (second half): a 4-node subnetwork shifted by pi (asymmetric, like a real RSN).
    x = np.zeros((n_nodes, n_t), dtype=np.float64)
    x[:, :150] = np.cos(2.0 * np.pi * freq * t[:150])[None, :]
    x[:12, 150:] = np.cos(2.0 * np.pi * freq * t[150:])[None, :]
    x[12:, 150:] = np.cos(2.0 * np.pi * freq * t[150:] + np.pi)[None, :]
    x += 0.12 * rng.standard_normal((n_nodes, n_t))

    res = fit_dynamic_fc(
        [x.astype(np.float32)],
        method="leida",
        n_states="auto",
        k_range=(2, 5),
        tr=1.0,
        seed=1,
        device=torch.device("cpu"),
    )
    assert res.n_states == 2
    gt = (res.run_centers_tr[0] >= 150).astype(int)
    pred = res.run_labels[0]
    acc = max(float(np.mean(pred == gt)), float(np.mean(pred != gt)))
    assert acc > 0.90


@pytest.mark.parametrize("metric", ["corr", "fisherz", "partial"])
def test_sliding_window_metrics_and_oas_shrinkage(metric: str) -> None:
    rng = np.random.default_rng(31)
    x = rng.standard_normal((10, 80)).astype(np.float32)
    mats, edges, centers = sliding_window_fc(
        [x], window_len=20, step=5, shrink_lw=-1.0, metric=metric, device=torch.device("cpu")
    )
    assert mats[0].shape == (13, 10, 10)
    assert edges[0].shape == (13, 45)
    assert np.all(np.isfinite(mats[0]))
    assert np.allclose(mats[0], np.swapaxes(mats[0], 1, 2), atol=1e-5)


def test_laminar_state_coupling_distinguishes_intra_vs_inter_depth() -> None:
    n_roi, n_d = 4, 3
    n = n_roi * n_d
    # State 0: strong coupling only within the same depth across ROIs.
    m0 = np.eye(n, dtype=np.float32)
    # State 1: strong coupling across different depths across ROIs.
    m1 = np.eye(n, dtype=np.float32)
    for r1 in range(n_roi):
        for r2 in range(n_roi):
            if r1 == r2:
                continue
            for d1 in range(n_d):
                for d2 in range(n_d):
                    m0[r1 * n_d + d1, r2 * n_d + d2] = 0.8 if d1 == d2 else 0.1
                    m1[r1 * n_d + d1, r2 * n_d + d2] = 0.2 if d1 == d2 else 0.7

    dc, ratio = compute_laminar_state_coupling(np.stack([m0, m1]), n_depths=n_d)
    assert dc.shape == (2, 3, 3)
    assert ratio[0] < 0.25  # intra-depth dominated
    assert ratio[1] > 2.5  # inter-depth dominated


def test_fcd_matrix_symmetry_and_diagonal() -> None:
    rng = np.random.default_rng(9)
    feats = rng.standard_normal((40, 20)).astype(np.float32)
    fcd = compute_fcd_matrix(feats, metric="pearson")
    assert fcd.shape == (40, 40)
    np.testing.assert_allclose(fcd, fcd.T, atol=1e-6)
    np.testing.assert_allclose(np.diag(fcd), 1.0, atol=1e-5)
