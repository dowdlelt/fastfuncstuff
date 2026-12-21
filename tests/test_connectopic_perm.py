"""Unit tests for within-subject connectopic permutation testing & single-trial Nyström maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fastfuncstuff.design.spec import ContrastSpec
from fastfuncstuff.topography.connectopic_perm import (
    connectopic_permutation_test,
    extract_single_trial_connectopic,
    extract_single_trial_gradients,
    gradient_permutation_test,
    single_trial_connectopic_permutation_test,
    single_trial_gradient_permutation_test,
)
from fastfuncstuff.viz.dfc_plots import plot_connectopic_contrast


def _make_ab_weights(n_t: int, block_len: int = 16, gap: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Pseudo-randomized A/B blocks separated by a brief ITI gap (12+ distinct blocks)."""
    wa = np.zeros(n_t, dtype=np.float32)
    wb = np.zeros(n_t, dtype=np.float32)
    stride = block_len + gap
    starts = list(range(0, n_t - block_len + 1, stride))
    n_blocks = len(starts)
    rng = np.random.default_rng(77)
    order = rng.permutation(np.array([0] * (n_blocks // 2) + [1] * (n_blocks - n_blocks // 2)))
    for s0, lbl in zip(starts, order, strict=True):
        if lbl == 0:
            wa[s0 : s0 + block_len] = 1.0
        else:
            wb[s0 : s0 + block_len] = 1.0
    return wa, wb


@pytest.mark.parametrize("perm_mode", ["block", "shift"])
def test_connectopic_permutation_detects_topography_shift_and_tsm(
    perm_mode: str, tmp_path: Path
) -> None:
    """When ROI's posterior half switches target network during A, disparity, voxels, and TSM detect it."""
    rng = np.random.default_rng(12)
    n_roi, n_out, n_t = 30, 60, 240
    wa, wb = _make_ab_weights(n_t, block_len=20)

    # Three orthogonal latent target networks in the outside brain.
    z1 = rng.standard_normal(n_t)
    z2 = rng.standard_normal(n_t)
    z3 = rng.standard_normal(n_t)
    outside = 0.4 * rng.standard_normal((n_out, n_t))
    outside[:20] += 1.5 * z1[None, :]
    outside[20:40] += 1.5 * z2[None, :]
    outside[40:] += 1.5 * z3[None, :]

    # ROI has a clean linear gradient along x in B (anterior -> z1, posterior -> z2),
    # while in A the posterior half merges into z1 AND the spatial gradient shifts
    # (genuine internal topography reorganization, not just an orthogonal target swap).
    x = np.linspace(-1.0, 1.0, n_roi)
    coords = np.column_stack([x, np.zeros(n_roi), np.zeros(n_roi)])
    roi = 0.35 * rng.standard_normal((n_roi, n_t))
    w_ant = np.clip(0.5 * (1.0 - x), 0.0, 1.0)[:, None]
    w_post = np.clip(0.5 * (1.0 + x), 0.0, 1.0)[:, None]
    roi += 1.4 * w_ant * z1[None, :]
    roi += (
        1.4
        * w_post
        * (wb[None, :] * z2[None, :] + wa[None, :] * (0.2 * z2[None, :] + 1.1 * z1[None, :]))
    )
    # Give anterior tip a secondary z3 component during A so Gradient 1 actually reorganizes.
    roi[:10] += 1.4 * wa[None, :] * z3[None, :]

    res = connectopic_permutation_test(
        [roi.astype(np.float32)],
        [outside.astype(np.float32)],
        [wa],
        [wb],
        n_components=2,
        max_target_dims=20,
        perm_mode=perm_mode,
        n_perm=120,
        coords=coords,
        tsm_order=2,
        seed=5,
        device=torch.device("cpu"),
    )
    assert res.p_global_disparity < 0.05
    assert float(res.p_fwe_fingerprint.min()) < 0.05
    assert res.tsm_p_fwe is not None and float(res.tsm_p_fwe.min()) < 0.05

    fig = plot_connectopic_contrast(res, tmp_path / f"conn_{perm_mode}.png")
    assert fig.is_file()


def test_connectopic_permutation_null_calibrated_under_stationary_topography() -> None:
    """Stationary ROI topography (identical in A and B) must not trigger global disparity."""
    rng = np.random.default_rng(44)
    n_roi, n_out, n_t = 24, 40, 240
    wa, wb = _make_ab_weights(n_t, block_len=20)

    z1 = rng.standard_normal(n_t)
    z2 = rng.standard_normal(n_t)
    outside = 0.5 * rng.standard_normal((n_out, n_t))
    outside[:20] += 1.5 * z1[None, :]
    outside[20:] += 1.5 * z2[None, :]

    x = np.linspace(0.0, 1.0, n_roi)[:, None]
    roi = 0.4 * rng.standard_normal((n_roi, n_t)) + (1.0 - x) * z1[None, :] + x * z2[None, :]

    res = connectopic_permutation_test(
        [roi.astype(np.float32)],
        [outside.astype(np.float32)],
        [wa],
        [wb],
        n_components=2,
        max_target_dims=20,
        perm_mode="block",
        n_perm=100,
        seed=9,
        device=torch.device("cpu"),
    )
    assert res.p_global_disparity > 0.05
    assert int((res.p_fwe_fingerprint < 0.05).sum()) == 0


def test_single_trial_connectopic_six_run_stim_toml() -> None:
    """6 runs (3 stim, 3 nostim) x 3 events (E1, E2, E3) single-trial connectopic TOML contrasts."""
    rng = np.random.default_rng(2026)
    n_runs, n_roi, n_out, n_t, tr = 6, 20, 40, 180, 1.0
    run_groups = ["stim", "stim", "stim", "nostim", "nostim", "nostim"]
    conds = ["E1", "E2", "E3"]

    roi_runs: list[np.ndarray] = []
    out_runs: list[np.ndarray] = []
    all_onsets: list[list[np.ndarray]] = [[[] for _ in range(n_runs)] for _ in conds]  # type: ignore[misc]

    for r in range(n_runs):
        z1 = rng.standard_normal(n_t)
        z2 = rng.standard_normal(n_t)
        out = 0.4 * rng.standard_normal((n_out, n_t))
        out[:20] += 1.5 * z1[None, :]
        out[20:] += 1.5 * z2[None, :]
        roi = 0.4 * rng.standard_normal((n_roi, n_t))
        roi[:10] += 1.0 * z1[None, :]
        roi[10:] += 1.0 * z2[None, :]

        per_c: list[list[float]] = [[], [], []]
        for i in range(9):
            c_idx = i % 3
            on = 10.0 + 18.0 * i
            per_c[c_idx].append(on)
            s0 = int(on + 3)
            s1 = min(n_t, int(on + 12))
            # During STIM runs, second half of ROI couples strongly to z1 instead of z2!
            if run_groups[r] == "stim":
                roi[10:, s0:s1] += 2.2 * z1[None, s0:s1]

        for c_idx in range(3):
            all_onsets[c_idx][r] = np.array(per_c[c_idx], dtype=np.float64)
        roi_runs.append(roi.astype(np.float32))
        out_runs.append(out.astype(np.float32))

    st_conn = extract_single_trial_connectopic(
        roi_runs,
        out_runs,
        all_onsets,
        [4.0, 4.0, 4.0],
        conds,
        tr=tr,
        run_groups=run_groups,
        n_components=2,
        max_target_dims=20,
        device=torch.device("cpu"),
    )
    assert st_conn.trial_maps.shape == (54, n_roi, 2)

    # 1) Stim vs No-Stim: strong global disparity + fingerprint shift!
    c_stim = ContrastSpec(label="stim_vs_nostim", sym="+1*stim__* -1*nostim__*")
    res_stim = single_trial_connectopic_permutation_test(
        st_conn, c_stim, n_perm=300, seed=1, device=torch.device("cpu")
    )
    assert res_stim.perm_mode == "trial_across_runs"
    assert res_stim.p_global_disparity < 0.05
    assert float(res_stim.p_fwe_fingerprint[10:].min()) < 0.05

    # 2) E1 vs E2 (no event difference injected) -> calibrated null!
    c_ev = ContrastSpec(label="E1_vs_E2", sym="+1**__E1 -1**__E2")
    res_ev = single_trial_connectopic_permutation_test(
        st_conn, c_ev, n_perm=300, seed=2, device=torch.device("cpu")
    )
    assert res_ev.perm_mode == "trial_within_run"
    assert res_ev.p_global_disparity > 0.05


def test_whole_brain_gradient_permutation_and_single_trial_toml() -> None:
    """Whole-brain gradient permutation detects hierarchy shift under block and single-trial TOML."""
    rng = np.random.default_rng(314)
    n_nodes, n_t = 40, 240
    wa, wb = _make_ab_weights(n_t, block_len=20)

    # Two macroscale networks forming Gradient 1; during A, nodes 15..24 shift strongly toward Net 1.
    z1 = rng.standard_normal(n_t)
    z2 = rng.standard_normal(n_t)
    y = 0.4 * rng.standard_normal((n_nodes, n_t))
    y[:15] += 1.6 * z1[None, :]
    y[25:] += 1.6 * z2[None, :]
    y[15:25] += 1.6 * (wa[None, :] * z1[None, :] + wb[None, :] * z2[None, :])

    res = gradient_permutation_test(
        [y.astype(np.float32)],
        [wa],
        [wb],
        n_components=1,
        keep=0.3,
        perm_mode="block",
        n_perm=150,
        seed=7,
        device=torch.device("cpu"),
    )
    assert res.p_global_disparity < 0.05
    assert float(res.p_fwe_map[15:25, 0].min()) < 0.05

    # Single-trial whole-brain gradient TOML test across 6 runs (3 stim, 3 nostim).
    n_runs = 6
    run_groups = ["stim", "stim", "stim", "nostim", "nostim", "nostim"]
    conds = ["E1", "E2"]
    runs_list: list[np.ndarray] = []
    all_onsets: list[list[np.ndarray]] = [[[] for _ in range(n_runs)] for _ in conds]  # type: ignore[misc]
    for r in range(n_runs):
        z1_r = rng.standard_normal(160)
        z2_r = rng.standard_normal(160)
        yr = 0.4 * rng.standard_normal((n_nodes, 160))
        yr[:15] += 1.5 * z1_r[None, :]
        yr[25:] += 1.5 * z2_r[None, :]
        yr[15:25] += 0.6 * z2_r[None, :]
        o1, o2 = [], []
        for i in range(8):
            on = 8.0 + 18.0 * i
            (o1 if i % 2 == 0 else o2).append(on)
            s0, s1 = int(on + 3), min(160, int(on + 12))
            if run_groups[r] == "stim":
                yr[15:25, s0:s1] += 2.2 * z1_r[None, s0:s1]
        all_onsets[0][r] = np.array(o1, dtype=np.float64)
        all_onsets[1][r] = np.array(o2, dtype=np.float64)
        runs_list.append(yr.astype(np.float32))

    st_grad = extract_single_trial_gradients(
        runs_list,
        all_onsets,
        [4.0, 4.0],
        conds,
        tr=1.0,
        run_groups=run_groups,
        n_components=2,
        keep=0.3,
        device=torch.device("cpu"),
    )
    assert st_grad.trial_maps.shape == (48, n_nodes, 2)
    c_stim = ContrastSpec(label="stim_vs_nostim", sym="+1*stim__* -1*nostim__*")
    res_st = single_trial_gradient_permutation_test(
        st_grad, c_stim, n_perm=200, seed=3, device=torch.device("cpu")
    )
    assert res_st.p_global_disparity < 0.05
    assert float(res_st.p_fwe_map[15:25, 0].min()) < 0.05
