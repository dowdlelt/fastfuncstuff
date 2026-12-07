"""Tests for task-weighted FC and within-subject permutation testing (block, shift, run, NBS)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fastfuncstuff.cli.dynaica import main as dynaica_main
from fastfuncstuff.dynamics.task_fc import (
    build_condition_weights_from_events,
    task_fc_permutation_test,
)
from fastfuncstuff.viz.dfc_plots import plot_task_fc_contrast


def _ar1_noise(rng: np.random.Generator, n_nodes: int, n_t: int, rho: float = 0.7) -> np.ndarray:
    """Temporally autocorrelated AR(1) noise (N, T)."""
    eps = rng.standard_normal((n_nodes, n_t))
    out = np.zeros_like(eps)
    out[:, 0] = eps[:, 0]
    scale = np.sqrt(max(1.0 - rho * rho, 1e-6))
    for t in range(1, n_t):
        out[:, t] = rho * out[:, t - 1] + scale * eps[:, t]
    return out


def _make_ab_block_weights(n_t: int, block_len: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Aperiodic pseudo-randomized A/B block design (avoids strictly periodic shift aliasing)."""
    wa = np.zeros(n_t, dtype=np.float32)
    wb = np.zeros(n_t, dtype=np.float32)
    n_blocks = (n_t + block_len - 1) // block_len
    rng = np.random.default_rng(1234)
    order = rng.permutation(np.array([0] * (n_blocks // 2) + [1] * (n_blocks - n_blocks // 2)))
    for idx, s0 in enumerate(range(0, n_t, block_len)):
        s1 = min(s0 + block_len, n_t)
        if order[idx] == 0:
            wa[s0:s1] = 1.0
        else:
            wb[s0:s1] = 1.0
    return wa, wb


@pytest.mark.parametrize("perm_mode", ["block", "shift"])
def test_task_fc_detects_modulated_subnetwork_and_nbs(perm_mode: str) -> None:
    rng = np.random.default_rng(7)
    n_nodes, n_t = 12, 320
    wa, wb = _make_ab_block_weights(n_t, block_len=20)  # 8 A blocks, 8 B blocks

    # Autocorrelated background noise; nodes 0..3 share a strong latent fluctuation ONLY during A.
    y = _ar1_noise(rng, n_nodes, n_t, rho=0.6)
    shared = _ar1_noise(rng, 1, n_t, rho=0.5)[0]
    y[:4] += (2.2 * wa * shared)[None, :]

    res = task_fc_permutation_test(
        [y.astype(np.float32)],
        [wa],
        [wb],
        cond_a="TaskA",
        cond_b="TaskB",
        perm_mode=perm_mode,
        n_perm=400,
        min_shift_s=15.0,
        nbs_thresh=2.5,
        tr=1.0,
        seed=3,
        device=torch.device("cpu"),
    )
    # Edges inside the 4-node clique (0..3) should show strong positive Delta Z and pass FWE + NBS.
    sub_p_fwe = res.p_fwe[:4, :4][np.triu_indices(4, k=1)]
    assert np.all(sub_p_fwe < 0.05)
    assert res.nbs_sig_mask[:4, :4][np.triu_indices(4, k=1)].sum() == 6
    # Outside the clique (nodes 4..11), no false positives at FWE 0.05.
    out_p_fwe = res.p_fwe[4:, 4:][np.triu_indices(8, k=1)]
    assert int((out_p_fwe < 0.05).sum()) == 0


def test_task_fc_null_calibrated_under_strong_ar1_noise() -> None:
    """Strongly autocorrelated noise with NO coupling change must not trip FWE."""
    rng = np.random.default_rng(101)
    n_nodes, n_t = 10, 320
    wa, wb = _make_ab_block_weights(n_t, block_len=20)
    y = _ar1_noise(rng, n_nodes, n_t, rho=0.85).astype(np.float32)

    res = task_fc_permutation_test(
        [y],
        [wa],
        [wb],
        perm_mode="block",
        n_perm=300,
        seed=11,
        device=torch.device("cpu"),
    )
    tri_u = np.triu_indices(n_nodes, k=1)
    assert int((res.p_fwe[tri_u] < 0.05).sum()) == 0
    assert int(res.nbs_sig_mask[tri_u].sum()) == 0


def test_evoked_removal_eliminates_spurious_coactivation_fc() -> None:
    """Two independent nodes with identical evoked HRF responses should have Delta Z ~ 0 after removal."""
    rng = np.random.default_rng(55)
    n_t, tr = 300, 1.0
    onsets_a = np.arange(10.0, 270.0, 40.0)
    onsets_b = np.arange(30.0, 290.0, 40.0)
    weights, evoked = build_condition_weights_from_events(
        [[onsets_a], [onsets_b]],
        [10.0, 10.0],
        ["A", "B"],
        [n_t],
        tr=tr,
        weight_mode="hrf",
    )

    # Independent noise + strong identical evoked response to A in nodes 0 and 1.
    y = rng.standard_normal((6, n_t)).astype(np.float32)
    y[0] += 4.0 * evoked[0][:, 0]
    y[1] += 4.0 * evoked[0][:, 0]

    kept = task_fc_permutation_test(
        [y],
        weights["A"],
        weights["B"],
        evoked_by_run=evoked,
        remove_evoked=False,
        perm_mode="shift",
        n_perm=100,
        device=torch.device("cpu"),
    )
    removed = task_fc_permutation_test(
        [y],
        weights["A"],
        weights["B"],
        evoked_by_run=evoked,
        remove_evoked=True,
        perm_mode="shift",
        n_perm=100,
        device=torch.device("cpu"),
    )
    assert kept.delta_z[0, 1] > 0.4  # spurious co-activation inflation
    assert abs(removed.delta_z[0, 1]) < 0.25  # gone once evoked mean is projected out
    assert removed.evoked_removed is True


def test_run_signflip_mode_detects_consistent_contrast() -> None:
    rng = np.random.default_rng(88)
    n_runs, n_nodes, n_t = 8, 8, 120
    wa, wb = _make_ab_block_weights(n_t, block_len=15)
    sessions = []
    for _ in range(n_runs):
        y = rng.standard_normal((n_nodes, n_t)).astype(np.float32)
        z = rng.standard_normal(n_t).astype(np.float32)
        y[0] += 2.0 * wa * z
        y[1] += 2.0 * wa * z
        sessions.append(y)

    res = task_fc_permutation_test(
        sessions,
        [wa] * n_runs,
        [wb] * n_runs,
        perm_mode="run",
        n_perm=500,
        seed=5,
        device=torch.device("cpu"),
    )
    assert res.perm_mode == "run"
    assert res.p_fwe[0, 1] < 0.05


def test_laminar_depth_contrast_and_plot(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n_roi, n_d, n_t = 4, 3, 240
    n_nodes = n_roi * n_d
    wa, wb = _make_ab_block_weights(n_t, block_len=20)
    y = rng.standard_normal((n_nodes, n_t)).astype(np.float32)
    # During A, superficial depth (d=2) couples strongly across all 4 ROIs.
    sup_sig = rng.standard_normal(n_t).astype(np.float32)
    for r in range(n_roi):
        y[r * n_d + 2] += 2.2 * wa * sup_sig

    res = task_fc_permutation_test(
        [y],
        [wa],
        [wb],
        perm_mode="block",
        n_perm=250,
        n_depths=n_d,
        seed=2,
        device=torch.device("cpu"),
    )
    assert res.depth_delta_z is not None and res.depth_p_fwe is not None
    assert res.depth_delta_z[2, 2] > 0.5
    assert res.depth_p_fwe[2, 2] < 0.05

    fig_path = plot_task_fc_contrast(res, tmp_path / "laminar_contrast.png")
    assert fig_path.is_file()


def test_dynaica_cli_task_fc_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(33)
    n_nodes, n_t = 8, 240
    wa, wb = _make_ab_block_weights(n_t, block_len=20)
    y = rng.standard_normal((n_nodes, n_t)).astype(np.float32)
    shared = rng.standard_normal(n_t).astype(np.float32)
    y[:3] += (2.5 * wa * shared)[None, :]

    ts_path = tmp_path / "rois.npy"
    w_path = tmp_path / "weights.1D"
    np.save(ts_path, y)
    np.savetxt(w_path, np.column_stack([wa, wb]), fmt="%.4f")

    prefix = tmp_path / "task_test"
    rc = dynaica_main(
        [
            "-input",
            str(ts_path),
            "-method",
            "leida",
            "-n_states",
            "2",
            "-weight_corr",
            str(w_path),
            "-contrast",
            "1",
            "2",
            "-perm_mode",
            "block",
            "-n_perm",
            "200",
            "-device",
            "cpu",
            "-prefix",
            str(prefix),
        ]
    )
    assert rc == 0
    assert (tmp_path / "task_test_taskfc_col1_vs_col2.npz").is_file()
    assert (tmp_path / "task_test_taskfc_col1_vs_col2_edges.tsv").is_file()
    assert (tmp_path / "task_test_taskfc_col1_vs_col2.png").is_file()
    summary = json.loads((tmp_path / "task_test_taskfc_col1_vs_col2_summary.json").read_text())
    assert summary["n_sig_fwe"] >= 3
    assert summary["n_sig_nbs"] >= 3


def test_six_run_stim_x_three_events_toml_and_single_trial(tmp_path: Path) -> None:
    """6 runs (3 stim, 3 nostim) x 3 events (E1, E2, E3) via reml-style [[contrasts]] TOML."""
    rng = np.random.default_rng(2026)
    n_runs, n_nodes, n_t, tr = 6, 8, 180, 1.0
    run_groups = ["stim", "stim", "stim", "nostim", "nostim", "nostim"]
    conds = ["E1", "E2", "E3"]

    # 3 trials per condition per run = 54 single trials total.
    ts_paths: list[str] = []
    ev_paths: list[str] = []
    for r in range(n_runs):
        y = rng.standard_normal((n_nodes, n_t)).astype(np.float32)
        rows = ["onset\tduration\ttrial_type"]
        # Spaced onsets across the run so trials are cleanly separable.
        trial_plan = [(10.0 + 18.0 * i, 4.0, conds[i % 3]) for i in range(9)]
        for on, dur, tt in trial_plan:
            rows.append(f"{on:.1f}\t{dur:.1f}\t{tt}")
            s0 = int(on + 3)
            s1 = min(n_t, int(on + dur + 9))
            # Inject 1) Stim main effect on clique (0, 1, 2) across all events in stim runs:
            if run_groups[r] == "stim":
                z_stim = rng.standard_normal(s1 - s0).astype(np.float32)
                y[0:3, s0:s1] += 2.2 * z_stim[None, :]
            # Inject 2) E1 > E2 event effect on edge (4, 5) in ALL runs:
            if tt == "E1":
                z_e1 = rng.standard_normal(s1 - s0).astype(np.float32)
                y[4:6, s0:s1] += 2.4 * z_e1[None, :]

        tp = tmp_path / f"run{r + 1}.npy"
        ep = tmp_path / f"run{r + 1}_events.tsv"
        np.save(tp, y)
        ep.write_text("\n".join(rows) + "\n")
        ts_paths.append(str(tp))
        ev_paths.append(str(ep))

    toml_path = tmp_path / "contrasts.toml"
    toml_path.write_text(
        '[[contrasts]]\nlabel = "stim_vs_nostim"\nsym = "+1*stim__* -1*nostim__*"\n\n'
        '[[contrasts]]\nlabel = "E1_vs_E2"\nsym = "+1**__E1 -1**__E2"\n\n'
        '[[contrasts]]\nlabel = "stim_x_E1_vs_E2"\n'
        'sym = "+1*stim__E1 -1*stim__E2 -1*nostim__E1 +1*nostim__E2"\n'
    )

    prefix = tmp_path / "stim_study"
    rc = dynaica_main(
        [
            "-input",
            *ts_paths,
            "-events",
            *ev_paths,
            "-run_groups",
            *run_groups,
            "-contrasts_toml",
            str(toml_path),
            "-single_trial",
            "-method",
            "leida",
            "-n_states",
            "2",
            "-n_perm",
            "300",
            "-tr",
            str(tr),
            "-device",
            "cpu",
            "-prefix",
            str(prefix),
        ]
    )
    assert rc == 0
    trial_fc = np.load(tmp_path / "stim_study_trial_fc.npy")
    assert trial_fc.shape == (54, 28)  # 54 trials x (8*7/2) edges
    assert (tmp_path / "stim_study_trials.tsv").is_file()

    # 1) Stim vs No-Stim: clique (0,1,2) detected at FWE < 0.05 & NBS, perm_mode = trial_across_runs.
    stim_npz = np.load(tmp_path / "stim_study_taskfc_stim_vs_nostim.npz")
    stim_sum = json.loads((tmp_path / "stim_study_taskfc_stim_vs_nostim_summary.json").read_text())
    assert stim_sum["perm_mode"] == "trial_across_runs"
    assert np.all(stim_npz["p_fwe"][:3, :3][np.triu_indices(3, k=1)] < 0.05)
    assert (tmp_path / "stim_study_taskfc_stim_vs_nostim.png").is_file()

    # 2) E1 vs E2: edge (4,5) detected at FWE < 0.05 with exact within-run stratification!
    ev_npz = np.load(tmp_path / "stim_study_taskfc_E1_vs_E2.npz")
    ev_sum = json.loads((tmp_path / "stim_study_taskfc_E1_vs_E2_summary.json").read_text())
    assert ev_sum["perm_mode"] == "trial_within_run"
    assert ev_npz["p_fwe"][4, 5] < 0.05

    # 3) Stim x (E1 - E2) interaction: no interaction was injected -> 0 FWE false positives!
    int_sum = json.loads((tmp_path / "stim_study_taskfc_stim_x_E1_vs_E2_summary.json").read_text())
    assert int_sum["perm_mode"] == "trial_within_run"
    assert int_sum["n_sig_fwe"] == 0


def test_ffs_fc_events_contrast_and_censor(tmp_path: Path) -> None:
    """ffs_fc -events computes per-condition CC_<cond>/FZ_<cond> and runs permutation contrasts with -censor."""
    import nibabel as nib

    from fastfuncstuff.cli.fc import main as fc_main

    rng = np.random.default_rng(77)
    n_t, tr = 160, 1.0
    # 6 ROIs packed into a tiny (6, 2, 2) NIfTI volume (4 voxels per ROI).
    atlas = np.zeros((6, 2, 2), dtype=np.int16)
    for r in range(6):
        atlas[r, :, :] = r + 1
    aff = np.eye(4, dtype=np.float32)
    atlas_path = tmp_path / "atlas.nii.gz"
    nib.save(nib.Nifti1Image(atlas, aff), str(atlas_path))

    # Build 4-D functional run with strong A > B coupling on ROIs (0, 1, 2).
    vol = rng.standard_normal((6, 2, 2, n_t)).astype(np.float32) * 0.4 + 100.0
    rows = ["onset\tduration\ttrial_type"]
    for i in range(8):
        on = 6.0 + 18.0 * i
        tt = "A" if i % 2 == 0 else "B"
        rows.append(f"{on:.1f}\t12.0\t{tt}")
        if tt == "A":
            s0 = int(on + 4)
            s1 = min(n_t, int(on + 16))
            shared = rng.standard_normal(s1 - s0).astype(np.float32) * 2.5
            vol[0:3, :, :, s0:s1] += shared[None, None, None, :]

    func_path = tmp_path / "run1.nii.gz"
    nib.save(nib.Nifti1Image(vol, aff), str(func_path))
    ev_path = tmp_path / "run1_events.tsv"
    ev_path.write_text("\n".join(rows) + "\n")

    # Censor a few TRs to verify censoring + events alignment.
    censor = np.ones(n_t, dtype=np.int32)
    censor[[0, 1, 50, 100]] = 0
    censor_path = tmp_path / "censor.1D"
    np.savetxt(censor_path, censor, fmt="%d")

    prefix = tmp_path / "fc_task"
    rc = fc_main(
        [
            "-input",
            str(func_path),
            "-atlas",
            str(atlas_path),
            "-censor",
            str(censor_path),
            "-events",
            str(ev_path),
            "-contrast",
            "A",
            "B",
            "-n_perm",
            "200",
            "-tr",
            str(tr),
            "-plot",
            "-device",
            "cpu",
            "-prefix",
            str(prefix),
        ]
    )
    assert rc == 0

    # Per-condition weighted FC matrices are written alongside overall CC/FZ.
    fc_npz = np.load(tmp_path / "fc_task_fc.npz")
    assert "CC" in fc_npz and "CC_A" in fc_npz and "CC_B" in fc_npz
    assert "FZ_A" in fc_npz and "FZ_B" in fc_npz
    assert float(fc_npz["CC_A"][0, 1]) > float(fc_npz["CC_B"][0, 1]) + 0.25

    # Within-subject permutation contrast detects the (0, 1, 2) clique.
    c_npz = np.load(tmp_path / "fc_task_taskfc_A_vs_B.npz")
    c_sum = json.loads((tmp_path / "fc_task_taskfc_A_vs_B_summary.json").read_text())
    assert c_sum["n_sig_fwe"] >= 3
    assert np.all(c_npz["p_fwe"][:3, :3][np.triu_indices(3, k=1)] < 0.05)
    assert (tmp_path / "fc_task_taskfc_A_vs_B_edges.tsv").is_file()
    assert (tmp_path / "fc_task_taskfc_A_vs_B.png").is_file()
