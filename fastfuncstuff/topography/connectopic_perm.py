"""Within-subject permutation testing for task-weighted & single-trial connectopic maps.

Extends :mod:`fastfuncstuff.topography.gradients` (Haak et al. 2018 connectopic
mapping via ``eta^2`` similarity + Laplacian eigenmaps) with:

1. **Condition-weighted connectopic maps** — compares internal ROI topography
   ``G_A`` vs ``G_B`` (Procrustes-aligned to the pooled reference embedding
   ``G_ref`` so sign flips and axis swaps never masquerade as topography shifts).
2. **Within-subject autocorrelation-safe permutation testing** — reuses the
   ``block``, ``shift``, and ``run`` nulls from :mod:`fastfuncstuff.dynamics.task_fc`
   (with mean evoked responses removed by default for background connectivity)
   to test:
   * **Global topography shift**: Procrustes disparity ``||G_A - G_B||_F``,
     per-gradient dissimilarity ``1 - r(G_A, G_B)``, and gradient range/dispersion.
   * **Local voxel/vertex-wise shift**: ``Delta G_k(v)`` with exact max-stat FWE
     and BH-FDR inside the ROI.
   * **Model-free fingerprint reorganization**: ``||F_A(v) - F_B(v)||_2`` (no
     eigensolve required inside the permutation loop when only fingerprint shift
     is needed).
   * **Trend-Surface Model (TSM)** polynomial coefficient shifts (Haak et al.
     2018) when 3-D ROI coordinates are provided.
3. **Single-trial connectopic elements + ``ffs_reml`` TOML contrasts** — projects
   each individual trial's HRF-weighted fingerprint onto the shared connectopic
   embedding (Nyström extension) so low-run-count designs (e.g. 3 Stim vs 3
   No-Stim runs x 3 events) can test arbitrary ``[[contrasts]]`` TOML specs at
   the trial level in a single GPU GEMM.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.connectivity.edge import zscore_rows
from fastfuncstuff.design.spec import ContrastSpec, resolve_contrast_row
from fastfuncstuff.dynamics.task_fc import (
    _bh_fdr,
    _extract_blocks,
    _generate_permuted_weights,
    build_condition_weights_from_events,
    remove_evoked_responses,
)
from fastfuncstuff.topography.gradients import (
    connectivity_gradients,
    laplacian_eigenmaps,
    orient_signs,
    procrustes_align,
)
from fastfuncstuff.utils import linalg_device


@dataclass
class ConnectopicContrastResult:
    """Observed connectopic topography contrast and within-subject permutation stats."""

    cond_a: str
    cond_b: str | None
    perm_mode: str
    n_perm: int
    n_roi: int
    n_components: int
    evoked_removed: bool
    # Pooled reference and Procrustes-aligned condition embeddings, shape (N_roi, K).
    g_ref: np.ndarray
    g_a: np.ndarray
    g_b: np.ndarray
    delta_g: np.ndarray  # g_a - g_b, (N_roi, K)
    # Voxel-wise permutation stats on delta_g, shape (N_roi, K).
    p_uncorr_map: np.ndarray
    p_fwe_map: np.ndarray
    q_fdr_map: np.ndarray
    # Global scalar topography stats.
    global_disparity: float
    p_global_disparity: float
    null_global_disparity: np.ndarray  # (n_perm,)
    grad_dissimilarity: np.ndarray  # (K,) 1 - corr(G_A, G_B)
    p_grad_dissimilarity: np.ndarray  # (K,)
    delta_range: np.ndarray  # (K,) range(G_A) - range(G_B)
    p_delta_range: np.ndarray  # (K,)
    # Model-free whole-brain fingerprint shift per ROI voxel, shape (N_roi,).
    fingerprint_shift: np.ndarray
    p_fwe_fingerprint: np.ndarray
    null_max_fingerprint: np.ndarray  # (n_perm,)
    # Optional Trend-Surface Model (TSM) polynomial contrast when coords are given.
    tsm_names: list[str] | None = None
    tsm_delta: np.ndarray | None = None  # (P_tsm, K)
    tsm_p_fwe: np.ndarray | None = None  # (P_tsm, K)


@dataclass
class SingleTrialConnectopicResult:
    """Per-trial Nyström-projected connectopic maps and fingerprints."""

    # (M, N_roi, K) float32 trial-level connectopic coordinates aligned to g_ref.
    trial_maps: np.ndarray
    # (M, N_roi, D_target) float32 per-trial ROI-to-target fingerprints.
    trial_fingerprints: np.ndarray
    g_ref: np.ndarray  # (N_roi, K)
    trials: list[dict]
    n_roi: int
    n_components: int
    evoked_removed: bool
    coords: np.ndarray | None = None

    @property
    def labels(self) -> list[str]:
        return sorted({t["full_label"] for t in self.trials})


def compress_outside_target(
    outside_runs: list[np.ndarray],
    *,
    max_components: int = 100,
    device: torch.device | None = None,
) -> list[np.ndarray]:
    """Compress outside-ROI brain time series to top ``M`` orthogonal target modes per run.

    Preserves the exact ``F F^T`` Gram geometry of whole-brain fingerprints while
    shrinking ``N_out`` (up to 300k) to ``M <= max_components`` so thousands of
    connectopic permutations run in seconds.
    """
    dev = device or torch.device("cpu")
    lin_dev = linalg_device(dev)
    n_out = int(outside_runs[0].shape[0])
    if n_out <= max_components:
        return [np.asarray(r, dtype=np.float32) for r in outside_runs]

    # Standardize each outside voxel per run, concatenate along time, and take top-M SVD.
    std_runs = [
        zscore_rows(torch.as_tensor(r, device=dev, dtype=torch.float32)) for r in outside_runs
    ]
    lengths = [int(r.shape[1]) for r in std_runs]
    y_all = torch.cat(std_runs, dim=1)  # (N_out, T_tot)
    n_t = int(y_all.shape[1])
    k = min(int(max_components), n_t - 1, n_out)

    # Gram matrix in time (T_tot x T_tot) when T_tot < N_out (always true for fMRI).
    gram = (y_all.T @ y_all).to(lin_dev).to(torch.float64)
    gram = 0.5 * (gram + gram.T)
    evals, evecs = plinalg.eigh(gram)
    idx = torch.argsort(evals, descending=True)[:k]
    s = torch.sqrt(evals[idx].clamp_min(0.0))  # (K,)
    # Target time courses (K, T_tot) = diag(s) @ V_k^T.
    t_all = (s.unsqueeze(1) * evecs[:, idx].T).to(torch.float32).cpu().numpy()

    out: list[np.ndarray] = []
    offset = 0
    for ln in lengths:
        out.append(t_all[:, offset : offset + ln])
        offset += ln
    return out


def _weighted_fingerprint(roi_nt: Tensor, target_mt: Tensor, w_t: Tensor) -> Tensor:
    """Weighted Pearson correlation fingerprint ``(N_roi, M)`` between ROI and target."""
    w = w_t / w_t.sum().clamp_min(1e-12)
    sqrt_w = torch.sqrt(w.clamp_min(0.0))

    r_mu = (roi_nt * w.unsqueeze(0)).sum(dim=1, keepdim=True)
    r_c = (roi_nt - r_mu) * sqrt_w.unsqueeze(0)
    r_norm = torch.linalg.vector_norm(r_c, dim=1, keepdim=True).clamp_min(1e-12)
    r_u = r_c / r_norm

    t_mu = (target_mt * w.unsqueeze(0)).sum(dim=1, keepdim=True)
    t_c = (target_mt - t_mu) * sqrt_w.unsqueeze(0)
    t_norm = torch.linalg.vector_norm(t_c, dim=1, keepdim=True).clamp_min(1e-12)
    t_u = t_c / t_norm

    return (r_u @ t_u.T).clamp(-1.0, 1.0)  # (N_roi, M)


def _eta2_from_fingerprint(f_nm: Tensor) -> Tensor:
    """Exact ``eta^2`` similarity ``(N_roi, N_roi)`` from fingerprint matrix ``F (N_roi, M)``."""
    m = float(f_nm.shape[1])
    f64 = f_nm.to(torch.float64)
    gram = f64 @ f64.T
    sq = torch.diagonal(gram)
    rsum = f64.sum(dim=1)
    num = 0.5 * (sq[:, None] + sq[None, :] - 2.0 * gram)
    grand = (rsum[:, None] + rsum[None, :]) / (2.0 * m)
    den = sq[:, None] + sq[None, :] - 2.0 * m * grand * grand
    return (1.0 - num / den.clamp_min(1e-30)).to(torch.float32)


def _build_tsm_basis(coords: np.ndarray, order: int = 3) -> tuple[np.ndarray, list[str]]:
    """Polynomial Trend-Surface Model design matrix (Haak et al. 2018) on centered ``(x,y,z)``."""
    c = np.asarray(coords, dtype=np.float64)
    c = c - c.mean(axis=0, keepdims=True)
    scale = np.maximum(np.std(c, axis=0, keepdims=True), 1e-8)
    c = c / scale
    x, y, z = c[:, 0], c[:, 1], c[:, 2]

    cols = [np.ones(c.shape[0], dtype=np.float64)]
    names = ["intercept"]
    for deg in range(1, order + 1):
        for name, vec in (("x", x), ("y", y), ("z", z)):
            cols.append(vec**deg)
            names.append(f"{name}^{deg}" if deg > 1 else name)
    return np.column_stack(cols), names


def _fit_tsm(basis: np.ndarray, g_nk: np.ndarray) -> np.ndarray:
    """Least-squares TSM polynomial coefficients ``(P_tsm, K)``."""
    coef, _, _, _ = np.linalg.lstsq(basis, g_nk, rcond=None)
    return coef


def _embed_and_align(
    roi_nt: Tensor,
    target_mt: Tensor,
    w_t: Tensor,
    *,
    n_components: int,
    knn: int | None,
    g_ref: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted fingerprint, eta^2 Laplacian eigenmap, and Procrustes-align to ``g_ref``."""
    fp = _weighted_fingerprint(roi_nt, target_mt, w_t)
    sim = _eta2_from_fingerprint(fp)
    maps, _ = laplacian_eigenmaps(sim, n_components=n_components, knn=knn)
    if g_ref is not None:
        maps = procrustes_align(maps, g_ref)
        maps = orient_signs(maps, g_ref)
    else:
        maps = orient_signs(maps, None)
    return maps.astype(np.float32), fp.cpu().numpy().astype(np.float32)


def _grad_dissimilarity(g_a: np.ndarray, g_b: np.ndarray) -> np.ndarray:
    """Per-gradient ``1 - Pearson r(G_A, G_B)`` (length K)."""
    k = g_a.shape[1]
    out = np.zeros(k, dtype=np.float64)
    for ci in range(k):
        a = g_a[:, ci] - g_a[:, ci].mean()
        b = g_b[:, ci] - g_b[:, ci].mean()
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        r = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
        out[ci] = 1.0 - np.clip(r, -1.0, 1.0)
    return out


def connectopic_permutation_test(
    roi_runs: list[np.ndarray],
    outside_runs: list[np.ndarray],
    wa_runs: list[np.ndarray],
    wb_runs: list[np.ndarray] | None = None,
    *,
    cond_a: str = "A",
    cond_b: str | None = "B",
    n_components: int = 3,
    knn: int | None = None,
    max_target_dims: int = 100,
    evoked_by_run: list[np.ndarray] | None = None,
    remove_evoked: bool = True,
    perm_mode: str = "auto",
    n_perm: int = 1000,
    min_shift_s: float = 15.0,
    tr: float = 1.0,
    coords: np.ndarray | None = None,
    tsm_order: int = 3,
    seed: int = 42,
    device: torch.device | None = None,
) -> ConnectopicContrastResult:
    """Within-subject permutation test for condition-weighted connectopic topography shifts."""
    dev = device or torch.device("cpu")
    n_runs = len(roi_runs)
    n_roi = int(roi_runs[0].shape[0])

    if wb_runs is None:
        wb_runs = [np.clip(1.0 - np.asarray(w, dtype=np.float32), 0.0, 1.0) for w in wa_runs]
        cond_b_name: str | None = None
    else:
        wb_runs = [np.asarray(w, dtype=np.float32) for w in wb_runs]
        cond_b_name = cond_b or "B"
    wa_runs = [np.asarray(w, dtype=np.float32) for w in wa_runs]

    # Compress outside brain once so every permutation works on (N_roi, M).
    target_runs = compress_outside_target(outside_runs, max_components=max_target_dims, device=dev)

    evoked_removed = False
    work_roi = roi_runs
    work_target = target_runs
    if remove_evoked and evoked_by_run is not None:
        work_roi = remove_evoked_responses(roi_runs, evoked_by_run, device=dev)
        work_target = remove_evoked_responses(target_runs, evoked_by_run, device=dev)
        evoked_removed = True

    mode = perm_mode.lower()
    if mode == "auto":
        if n_runs >= 8:
            mode = "run"
        else:
            n_blk = sum(len(_extract_blocks(a, b)) for a, b in zip(wa_runs, wb_runs, strict=True))
            mode = "block" if n_blk >= 4 else "shift"
    if mode not in ("block", "shift", "run"):
        raise ValueError(f"perm_mode must be auto, block, shift, or run; got {perm_mode!r}")

    roi_all = torch.as_tensor(np.concatenate(work_roi, axis=1), device=dev, dtype=torch.float32)
    tgt_all = torch.as_tensor(np.concatenate(work_target, axis=1), device=dev, dtype=torch.float32)
    t_tot = int(roi_all.shape[1])

    # Shared reference embedding from all TRs pooled.
    w_all = torch.ones(t_tot, device=dev, dtype=torch.float32)
    g_ref, _ = _embed_and_align(
        roi_all, tgt_all, w_all, n_components=n_components, knn=knn, g_ref=None
    )

    tsm_basis: np.ndarray | None = None
    tsm_names: list[str] | None = None
    if coords is not None:
        tsm_basis, tsm_names = _build_tsm_basis(coords, order=tsm_order)

    if mode == "run":
        if n_runs < 4:
            raise ValueError(f"perm_mode='run' requires >= 4 runs, got {n_runs}")
        run_ga = []
        run_gb = []
        run_fa = []
        run_fb = []
        for r_arr, t_arr, wa, wb in zip(work_roi, work_target, wa_runs, wb_runs, strict=True):
            rt = torch.as_tensor(r_arr, device=dev, dtype=torch.float32)
            tt = torch.as_tensor(t_arr, device=dev, dtype=torch.float32)
            ga_r, fa_r = _embed_and_align(
                rt,
                tt,
                torch.as_tensor(wa, device=dev),
                n_components=n_components,
                knn=knn,
                g_ref=g_ref,
            )
            gb_r, fb_r = _embed_and_align(
                rt,
                tt,
                torch.as_tensor(wb, device=dev),
                n_components=n_components,
                knn=knn,
                g_ref=g_ref,
            )
            run_ga.append(ga_r)
            run_gb.append(gb_r)
            run_fa.append(fa_r)
            run_fb.append(fb_r)
        run_ga_arr = np.stack(run_ga, axis=0)  # (R, N_roi, K)
        run_gb_arr = np.stack(run_gb, axis=0)
        run_d_arr = run_ga_arr - run_gb_arr
        run_df_arr = np.stack(run_fa, axis=0) - np.stack(run_fb, axis=0)  # (R, N_roi, M)

        g_a = run_ga_arr.mean(axis=0)
        g_b = run_gb_arr.mean(axis=0)
        delta_g = g_a - g_b
        fp_shift = np.linalg.norm(run_df_arr.mean(axis=0), axis=1)

        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_perm, n_runs))
        null_delta = np.einsum("pr,rnk->pnk", signs, run_d_arr) / float(n_runs)
        null_disp = np.linalg.norm(null_delta.reshape(n_perm, -1), axis=1)
        # Approximate per-gradient dissimilarity & range null from signed run pairs.
        null_dissim = np.zeros((n_perm, n_components), dtype=np.float64)
        null_drange = np.zeros((n_perm, n_components), dtype=np.float64)
        null_fp_max = np.zeros(n_perm, dtype=np.float64)
        for p in range(n_perm):
            s = signs[p][:, None, None]
            ga_p = np.where(s > 0, run_ga_arr, run_gb_arr).mean(axis=0)
            gb_p = np.where(s > 0, run_gb_arr, run_ga_arr).mean(axis=0)
            null_dissim[p] = _grad_dissimilarity(ga_p, gb_p)
            null_drange[p] = (ga_p.max(0) - ga_p.min(0)) - (gb_p.max(0) - gb_p.min(0))
            df_p = np.tensordot(signs[p], run_df_arr, axes=(0, 0)) / float(n_runs)
            null_fp_max[p] = float(np.linalg.norm(df_p, axis=1).max())
    else:
        wa_cat = torch.as_tensor(np.concatenate(wa_runs), device=dev, dtype=torch.float32)
        wb_cat = torch.as_tensor(np.concatenate(wb_runs), device=dev, dtype=torch.float32)
        g_a, fp_a = _embed_and_align(
            roi_all, tgt_all, wa_cat, n_components=n_components, knn=knn, g_ref=g_ref
        )
        g_b, fp_b = _embed_and_align(
            roi_all, tgt_all, wb_cat, n_components=n_components, knn=knn, g_ref=g_ref
        )
        delta_g = g_a - g_b
        fp_shift = np.linalg.norm(fp_a - fp_b, axis=1)

        min_shift_trs = max(1, int(round(min_shift_s / max(tr, 1e-3))))
        wa_p, wb_p = _generate_permuted_weights(
            wa_runs,
            wb_runs,
            perm_mode=mode,
            n_perm=n_perm,
            min_shift_trs=min_shift_trs,
            seed=seed,
        )
        null_delta = np.zeros((n_perm, n_roi, n_components), dtype=np.float32)
        null_disp = np.zeros(n_perm, dtype=np.float64)
        null_dissim = np.zeros((n_perm, n_components), dtype=np.float64)
        null_drange = np.zeros((n_perm, n_components), dtype=np.float64)
        null_fp_max = np.zeros(n_perm, dtype=np.float64)

        for p in range(n_perm):
            ga_p, fa_p = _embed_and_align(
                roi_all,
                tgt_all,
                torch.as_tensor(wa_p[p], device=dev),
                n_components=n_components,
                knn=knn,
                g_ref=g_ref,
            )
            gb_p, fb_p = _embed_and_align(
                roi_all,
                tgt_all,
                torch.as_tensor(wb_p[p], device=dev),
                n_components=n_components,
                knn=knn,
                g_ref=g_ref,
            )
            dg_p = ga_p - gb_p
            null_delta[p] = dg_p
            null_disp[p] = float(np.linalg.norm(dg_p))
            null_dissim[p] = _grad_dissimilarity(ga_p, gb_p)
            null_drange[p] = (ga_p.max(0) - ga_p.min(0)) - (gb_p.max(0) - gb_p.min(0))
            null_fp_max[p] = float(np.linalg.norm(fa_p - fb_p, axis=1).max())

    # Global stats.
    obs_disp = float(np.linalg.norm(delta_g))
    p_disp = float(((null_disp >= obs_disp).sum() + 1) / float(n_perm + 1))

    obs_dissim = _grad_dissimilarity(g_a, g_b)
    p_dissim = ((null_dissim >= obs_dissim[None, :]).sum(axis=0) + 1.0) / float(n_perm + 1)

    obs_drange = (g_a.max(0) - g_a.min(0)) - (g_b.max(0) - g_b.min(0))
    p_drange = ((np.abs(null_drange) >= np.abs(obs_drange)[None, :]).sum(axis=0) + 1.0) / float(
        n_perm + 1
    )

    # Voxel-wise stats (exact max-stat FWE across ROI voxels per gradient).
    p_uncorr_map = ((np.abs(null_delta) >= np.abs(delta_g)[None, :, :]).sum(axis=0) + 1.0) / float(
        n_perm + 1
    )
    null_max_vox = np.max(np.abs(null_delta), axis=1)  # (P, K)
    p_fwe_map = (
        (null_max_vox[:, None, :] >= np.abs(delta_g)[None, :, :]).sum(axis=0) + 1.0
    ) / float(n_perm + 1)
    q_fdr_map = np.column_stack([_bh_fdr(p_uncorr_map[:, ci]) for ci in range(n_components)])

    # Model-free fingerprint max-stat FWE.
    p_fwe_fp = ((null_fp_max[:, None] >= fp_shift[None, :]).sum(axis=0) + 1.0) / float(n_perm + 1)

    # Optional TSM polynomial coefficient FWE.
    tsm_delta = None
    tsm_p_fwe = None
    if tsm_basis is not None:
        tsm_delta = _fit_tsm(tsm_basis, delta_g)  # (P_tsm, K)
        null_tsm = np.stack([_fit_tsm(tsm_basis, null_delta[p]) for p in range(n_perm)], axis=0)
        null_tsm_max = np.max(np.abs(null_tsm), axis=1)  # (P, K)
        tsm_p_fwe = (
            (null_tsm_max[:, None, :] >= np.abs(tsm_delta)[None, :, :]).sum(axis=0) + 1.0
        ) / float(n_perm + 1)

    return ConnectopicContrastResult(
        cond_a=cond_a,
        cond_b=cond_b_name,
        perm_mode=mode,
        n_perm=n_perm,
        n_roi=n_roi,
        n_components=n_components,
        evoked_removed=evoked_removed,
        g_ref=g_ref,
        g_a=g_a,
        g_b=g_b,
        delta_g=delta_g.astype(np.float32),
        p_uncorr_map=p_uncorr_map.astype(np.float32),
        p_fwe_map=p_fwe_map.astype(np.float32),
        q_fdr_map=q_fdr_map.astype(np.float32),
        global_disparity=obs_disp,
        p_global_disparity=p_disp,
        null_global_disparity=null_disp,
        grad_dissimilarity=obs_dissim,
        p_grad_dissimilarity=p_dissim,
        delta_range=obs_drange,
        p_delta_range=p_drange,
        fingerprint_shift=fp_shift.astype(np.float32),
        p_fwe_fingerprint=p_fwe_fp.astype(np.float32),
        null_max_fingerprint=null_fp_max,
        tsm_names=tsm_names,
        tsm_delta=tsm_delta,
        tsm_p_fwe=tsm_p_fwe,
    )


def extract_single_trial_connectopic(
    roi_runs: list[np.ndarray],
    outside_runs: list[np.ndarray],
    all_onsets: list[list[np.ndarray]],
    durations: list[float],
    condition_names: list[str],
    tr: float,
    *,
    run_groups: list[str] | None = None,
    n_components: int = 3,
    knn: int | None = None,
    max_target_dims: int = 100,
    weight_mode: str = "hrf",
    hrf_delay_s: float = 5.0,
    remove_evoked: bool = True,
    coords: np.ndarray | None = None,
    device: torch.device | None = None,
) -> SingleTrialConnectopicResult:
    """Extract per-trial Nyström-projected connectopic maps and fingerprints.

    Fixes the shared reference embedding ``G_ref`` and reference fingerprint
    ``F_ref`` across all runs, computes each trial's HRF-weighted ROI-to-target
    co-fluctuation fingerprint ``F^(m)``, and projects each ROI voxel onto the
    connectopic basis via row-normalized cosine similarity to ``F_ref``
    (out-of-sample Nyström extension).
    """
    dev = device or torch.device("cpu")
    n_runs = len(roi_runs)
    n_roi = int(roi_runs[0].shape[0])
    run_lengths = [int(r.shape[1]) for r in roi_runs]
    if run_groups is not None and len(run_groups) != n_runs:
        raise ValueError(f"run_groups has {len(run_groups)} entries for {n_runs} runs")

    target_runs = compress_outside_target(outside_runs, max_components=max_target_dims, device=dev)
    evoked_removed = False
    work_roi = roi_runs
    work_target = target_runs
    if remove_evoked:
        _, evoked_by_run = build_condition_weights_from_events(
            all_onsets, durations, condition_names, run_lengths, tr=tr, weight_mode="hrf"
        )
        work_roi = remove_evoked_responses(roi_runs, evoked_by_run, device=dev)
        work_target = remove_evoked_responses(target_runs, evoked_by_run, device=dev)
        evoked_removed = True

    roi_all = torch.as_tensor(np.concatenate(work_roi, axis=1), device=dev, dtype=torch.float32)
    tgt_all = torch.as_tensor(np.concatenate(work_target, axis=1), device=dev, dtype=torch.float32)
    w_all = torch.ones(int(roi_all.shape[1]), device=dev, dtype=torch.float32)
    g_ref, f_ref_np = _embed_and_align(
        roi_all, tgt_all, w_all, n_components=n_components, knn=knn, g_ref=None
    )

    f_ref_t = torch.as_tensor(f_ref_np, device=dev, dtype=torch.float32)
    f_ref_u = f_ref_t / torch.linalg.vector_norm(f_ref_t, dim=1, keepdim=True).clamp_min(1e-12)
    g_ref_t = torch.as_tensor(g_ref, device=dev, dtype=torch.float32)  # (N_roi, K)

    from fastfuncstuff.design.hrf import get_canonical_hrf
    from fastfuncstuff.design.matrices import convolve_hrf

    hrfs = [
        get_canonical_hrf(max(float(durations[c]), 0.0), tr, device=torch.device("cpu"))
        for c in range(len(condition_names))
    ]

    trial_maps_list: list[np.ndarray] = []
    trial_fps_list: list[np.ndarray] = []
    trial_meta: list[dict] = []
    trial_counter = 0

    for r_idx, (r_arr, t_arr, t_r) in enumerate(
        zip(work_roi, work_target, run_lengths, strict=True)
    ):
        r_group = run_groups[r_idx] if run_groups is not None else ""
        run_trials: list[tuple[float, int, float]] = []
        for c_idx in range(len(condition_names)):
            dur = float(durations[c_idx]) if c_idx < len(durations) else 0.0
            for on in np.asarray(all_onsets[c_idx][r_idx], dtype=np.float64).ravel():
                run_trials.append((float(on), c_idx, dur))
        run_trials.sort(key=lambda item: item[0])
        if not run_trials:
            continue

        z_r = zscore_rows(torch.as_tensor(r_arr, device=dev, dtype=torch.float32))  # (N_roi, T_r)
        z_t = zscore_rows(torch.as_tensor(t_arr, device=dev, dtype=torch.float32))  # (M, T_r)

        for on, c_idx, dur in run_trials:
            if weight_mode == "hrf":
                onset_vec = torch.zeros(t_r, dtype=torch.float32)
                frame = int(round(on / tr))
                if 0 <= frame < t_r:
                    onset_vec[frame] = 1.0
                reg = convolve_hrf(onset_vec, hrfs[c_idx], t_r, device=torch.device("cpu"))
                w = np.maximum(reg.squeeze().numpy()[:t_r], 0.0)
            else:
                w = np.zeros(t_r, dtype=np.float32)
                s0 = max(0, int(round((on + hrf_delay_s) / tr)))
                s1 = min(t_r, int(round((on + hrf_delay_s + max(dur, tr)) / tr)))
                if s1 > s0:
                    w[s0:s1] = 1.0
            w_sum = float(w.sum())
            w_norm = (w / w_sum) if w_sum > 1e-12 else np.full(t_r, 1.0 / t_r, dtype=np.float32)
            w_t = torch.as_tensor(w_norm, device=dev, dtype=torch.float32)

            # Single-trial ROI-to-target fingerprint: sum_t w_m(t) z_r(t) z_t(t)^T.
            fp_m = (z_r * w_t.unsqueeze(0)) @ z_t.T  # (N_roi, M)
            fp_u = fp_m / torch.linalg.vector_norm(fp_m, dim=1, keepdim=True).clamp_min(1e-12)
            # Nyström affinity to reference fingerprints (shifted cosine in [0, 1], row-normalized).
            aff = (0.5 * (fp_u @ f_ref_u.T + 1.0)).clamp_min(0.0)
            aff = aff / aff.sum(dim=1, keepdim=True).clamp_min(1e-12)
            g_m = aff @ g_ref_t  # (N_roi, K)

            trial_maps_list.append(g_m.cpu().numpy().astype(np.float32))
            trial_fps_list.append(fp_m.cpu().numpy().astype(np.float32))
            cname = condition_names[c_idx]
            trial_meta.append(
                {
                    "trial_idx": trial_counter,
                    "run": r_idx + 1,
                    "run_group": r_group or f"run{r_idx + 1}",
                    "condition": cname,
                    "full_label": f"{r_group}__{cname}" if r_group else cname,
                    "onset": on,
                    "duration": dur,
                }
            )
            trial_counter += 1

    if not trial_maps_list:
        raise ValueError("No trials found in events across any run")

    return SingleTrialConnectopicResult(
        trial_maps=np.stack(trial_maps_list, axis=0),
        trial_fingerprints=np.stack(trial_fps_list, axis=0),
        g_ref=g_ref,
        trials=trial_meta,
        n_roi=n_roi,
        n_components=n_components,
        evoked_removed=evoked_removed,
        coords=coords,
    )


def single_trial_connectopic_permutation_test(
    st_conn: SingleTrialConnectopicResult,
    contrast: ContrastSpec,
    *,
    n_perm: int = 2000,
    tsm_order: int = 3,
    seed: int = 42,
    device: torch.device | None = None,
) -> ConnectopicContrastResult:
    """Test a ``ffs_reml``-style ``ContrastSpec`` on single-trial connectopic maps in one GPU GEMM."""
    if isinstance(contrast.sym, list):
        raise ValueError("Multi-row F-test contrasts are not supported; pass a single-row sym")

    dev = device or torch.device("cpu")
    resolved = resolve_contrast_row(contrast.sym, st_conn.labels, balance=contrast.balance)
    label_weights = {lbl: float(w) for lbl, (w, _rng) in resolved.items() if abs(float(w)) > 1e-12}
    if not label_weights:
        raise ValueError(f"Contrast {contrast.label!r} ({contrast.sym!r}) resolved to all zeros")

    n_trials = len(st_conn.trials)
    raw_w = np.array(
        [label_weights.get(t["full_label"], 0.0) for t in st_conn.trials], dtype=np.float64
    )
    pos_mask = raw_w > 0
    neg_mask = raw_w < 0
    if not np.any(pos_mask):
        raise ValueError(f"Contrast {contrast.label!r} matched no positive-weight trials")

    w_a = np.where(pos_mask, raw_w, 0.0)
    w_a /= float(w_a.sum())
    if np.any(neg_mask):
        w_b = np.where(neg_mask, -raw_w, 0.0)
        w_b /= float(w_b.sum())
        cond_b_name: str | None = "neg"
    else:
        rem = ~pos_mask
        w_b = np.where(rem, 1.0, 0.0)
        if w_b.sum() > 0:
            w_b /= float(w_b.sum())
        cond_b_name = None

    c_obs = (w_a - w_b).astype(np.float32)
    active_idx = np.flatnonzero((w_a > 0) | (w_b > 0))
    runs_arr = np.array([t["run"] for t in st_conn.trials], dtype=np.int64)
    unique_runs = np.unique(runs_arr[active_idx])

    within_run_possible = True
    run_active: list[np.ndarray] = []
    for r in unique_runs:
        r_idx = active_idx[runs_arr[active_idx] == r]
        run_active.append(r_idx)
        if not (np.any(w_a[r_idx] > 0) and np.any(w_b[r_idx] > 0)):
            within_run_possible = False

    perm_mode = "trial_within_run" if within_run_possible else "trial_across_runs"
    rng = np.random.default_rng(seed)
    c_perm = np.zeros((n_perm, n_trials), dtype=np.float32)
    if within_run_possible:
        for p in range(n_perm):
            for r_idx in run_active:
                c_perm[p, r_idx] = rng.permutation(c_obs[r_idx])
    else:
        for p in range(n_perm):
            c_perm[p, active_idx] = rng.permutation(c_obs[active_idx])

    n_roi, k = st_conn.n_roi, st_conn.n_components
    maps_flat = torch.as_tensor(
        st_conn.trial_maps.reshape(n_trials, n_roi * k), device=dev, dtype=torch.float32
    )
    wa_t = torch.as_tensor(w_a.astype(np.float32), device=dev)
    wb_t = torch.as_tensor(w_b.astype(np.float32), device=dev)
    g_a = (wa_t @ maps_flat).cpu().numpy().reshape(n_roi, k)
    g_b = (wb_t @ maps_flat).cpu().numpy().reshape(n_roi, k)
    delta_g = g_a - g_b

    c_perm_t = torch.as_tensor(c_perm, device=dev, dtype=torch.float32)
    null_delta = (c_perm_t @ maps_flat).cpu().numpy().reshape(n_perm, n_roi, k)

    # Model-free fingerprint shift in one GEMM as well!
    m_dim = int(st_conn.trial_fingerprints.shape[2])
    fps_flat = torch.as_tensor(
        st_conn.trial_fingerprints.reshape(n_trials, n_roi * m_dim), device=dev, dtype=torch.float32
    )
    df_obs = ((wa_t - wb_t) @ fps_flat).cpu().numpy().reshape(n_roi, m_dim)
    fp_shift = np.linalg.norm(df_obs, axis=1)
    null_df = (c_perm_t @ fps_flat).cpu().numpy().reshape(n_perm, n_roi, m_dim)
    null_fp_max = np.linalg.norm(null_df, axis=2).max(axis=1)

    obs_disp = float(np.linalg.norm(delta_g))
    null_disp = np.linalg.norm(null_delta.reshape(n_perm, -1), axis=1)
    p_disp = float(((null_disp >= obs_disp).sum() + 1) / float(n_perm + 1))

    obs_dissim = _grad_dissimilarity(g_a, g_b)
    # Reconstruct permuted g_a, g_b for dissimilarity / range null.
    obs_drange = (g_a.max(0) - g_a.min(0)) - (g_b.max(0) - g_b.min(0))
    null_dissim = np.zeros((n_perm, k), dtype=np.float64)
    null_drange = np.zeros((n_perm, k), dtype=np.float64)
    mid_g = 0.5 * (g_a + g_b)
    for p in range(n_perm):
        ga_p = mid_g + 0.5 * null_delta[p]
        gb_p = mid_g - 0.5 * null_delta[p]
        null_dissim[p] = _grad_dissimilarity(ga_p, gb_p)
        null_drange[p] = (ga_p.max(0) - ga_p.min(0)) - (gb_p.max(0) - gb_p.min(0))

    p_dissim = ((null_dissim >= obs_dissim[None, :]).sum(axis=0) + 1.0) / float(n_perm + 1)
    p_drange = ((np.abs(null_drange) >= np.abs(obs_drange)[None, :]).sum(axis=0) + 1.0) / float(
        n_perm + 1
    )

    p_uncorr_map = ((np.abs(null_delta) >= np.abs(delta_g)[None, :, :]).sum(axis=0) + 1.0) / float(
        n_perm + 1
    )
    null_max_vox = np.max(np.abs(null_delta), axis=1)
    p_fwe_map = (
        (null_max_vox[:, None, :] >= np.abs(delta_g)[None, :, :]).sum(axis=0) + 1.0
    ) / float(n_perm + 1)
    q_fdr_map = np.column_stack([_bh_fdr(p_uncorr_map[:, ci]) for ci in range(k)])
    p_fwe_fp = ((null_fp_max[:, None] >= fp_shift[None, :]).sum(axis=0) + 1.0) / float(n_perm + 1)

    tsm_names = None
    tsm_delta = None
    tsm_p_fwe = None
    if st_conn.coords is not None:
        tsm_basis, tsm_names = _build_tsm_basis(st_conn.coords, order=tsm_order)
        tsm_delta = _fit_tsm(tsm_basis, delta_g)
        null_tsm = np.stack([_fit_tsm(tsm_basis, null_delta[p]) for p in range(n_perm)], axis=0)
        null_tsm_max = np.max(np.abs(null_tsm), axis=1)
        tsm_p_fwe = (
            (null_tsm_max[:, None, :] >= np.abs(tsm_delta)[None, :, :]).sum(axis=0) + 1.0
        ) / float(n_perm + 1)

    return ConnectopicContrastResult(
        cond_a=contrast.label,
        cond_b=cond_b_name,
        perm_mode=perm_mode,
        n_perm=n_perm,
        n_roi=n_roi,
        n_components=k,
        evoked_removed=st_conn.evoked_removed,
        g_ref=st_conn.g_ref,
        g_a=g_a.astype(np.float32),
        g_b=g_b.astype(np.float32),
        delta_g=delta_g.astype(np.float32),
        p_uncorr_map=p_uncorr_map.astype(np.float32),
        p_fwe_map=p_fwe_map.astype(np.float32),
        q_fdr_map=q_fdr_map.astype(np.float32),
        global_disparity=obs_disp,
        p_global_disparity=p_disp,
        null_global_disparity=null_disp,
        grad_dissimilarity=obs_dissim,
        p_grad_dissimilarity=p_dissim,
        delta_range=obs_drange,
        p_delta_range=p_drange,
        fingerprint_shift=fp_shift.astype(np.float32),
        p_fwe_fingerprint=p_fwe_fp.astype(np.float32),
        null_max_fingerprint=null_fp_max,
        tsm_names=tsm_names,
        tsm_delta=tsm_delta,
        tsm_p_fwe=tsm_p_fwe,
    )


# ---------------------------------------------------------------------------
# Whole-brain connectivity gradient permutation & single-trial projection
# ---------------------------------------------------------------------------


@dataclass
class SingleTrialGradientResult:
    """Per-trial whole-brain gradient maps projected onto a shared ``G_ref``."""

    trial_maps: np.ndarray  # (M, N, K) float32
    g_ref: np.ndarray  # (N, K) float32
    trials: list[dict]
    n_nodes: int
    n_components: int
    evoked_removed: bool
    coords: np.ndarray | None = None

    @property
    def labels(self) -> list[str]:
        return sorted({t["full_label"] for t in self.trials})


def _gradient_mode_timeseries(z_nt: Tensor, g_ref_nk: Tensor) -> Tensor:
    """Project standardized data ``Z (N, T)`` onto reference gradients ``G_ref (N, K)`` -> ``(K, T)``."""
    g_c = g_ref_nk - g_ref_nk.mean(dim=0, keepdim=True)
    g_u = g_c / torch.linalg.vector_norm(g_c, dim=0, keepdim=True).clamp_min(1e-12)
    return g_u.T @ z_nt  # (K, T)


def _weighted_gradient_map(
    z_nt: Tensor,
    h_kt: Tensor,
    w_t: Tensor,
    g_ref_np: np.ndarray,
) -> np.ndarray:
    """Weighted correlation of every node ``Z (N, T)`` with gradient drives ``H (K, T)`` -> ``(N, K)``."""
    g_w = _weighted_fingerprint(z_nt, h_kt, w_t).cpu().numpy()  # (N, K)
    g_w = procrustes_align(g_w, g_ref_np)
    g_w = orient_signs(g_w, g_ref_np)
    return g_w.astype(np.float32)


def gradient_permutation_test(
    runs: list[np.ndarray],
    wa_runs: list[np.ndarray],
    wb_runs: list[np.ndarray] | None = None,
    *,
    cond_a: str = "A",
    cond_b: str | None = "B",
    n_components: int = 3,
    keep: float = 0.1,
    alpha_diff: float = 0.5,
    diffusion_time: float = 0.0,
    g_ref: np.ndarray | None = None,
    evoked_by_run: list[np.ndarray] | None = None,
    remove_evoked: bool = True,
    perm_mode: str = "auto",
    n_perm: int = 1000,
    min_shift_s: float = 15.0,
    tr: float = 1.0,
    coords: np.ndarray | None = None,
    tsm_order: int = 3,
    seed: int = 42,
    device: torch.device | None = None,
) -> ConnectopicContrastResult:
    """Within-subject permutation test for whole-brain connectivity gradient shifts.

    Computes (or accepts precomputed) reference diffusion-map gradients ``G_ref``
    once on all runs pooled, extracts the ``K`` gradient temporal drives
    ``H(t) = G_ref^T Z(t)``, and evaluates condition-weighted gradient maps
    ``G_A``, ``G_B`` and all ``n_perm`` permutations in ``O(N K T)`` — scaling
    cleanly from parcellations to 300k-vertex whole-cortex surfaces.
    """
    dev = device or torch.device("cpu")
    n_runs = len(runs)
    n_nodes = int(runs[0].shape[0])

    if wb_runs is None:
        wb_runs = [np.clip(1.0 - np.asarray(w, dtype=np.float32), 0.0, 1.0) for w in wa_runs]
        cond_b_name: str | None = None
    else:
        wb_runs = [np.asarray(w, dtype=np.float32) for w in wb_runs]
        cond_b_name = cond_b or "B"
    wa_runs = [np.asarray(w, dtype=np.float32) for w in wa_runs]

    evoked_removed = False
    work_runs = runs
    if remove_evoked and evoked_by_run is not None:
        work_runs = remove_evoked_responses(runs, evoked_by_run, device=dev)
        evoked_removed = True

    mode = perm_mode.lower()
    if mode == "auto":
        if n_runs >= 8:
            mode = "run"
        else:
            n_blk = sum(len(_extract_blocks(a, b)) for a, b in zip(wa_runs, wb_runs, strict=True))
            mode = "block" if n_blk >= 4 else "shift"
    if mode not in ("block", "shift", "run"):
        raise ValueError(f"perm_mode must be auto, block, shift, or run; got {perm_mode!r}")

    z_runs = [zscore_rows(torch.as_tensor(r, device=dev, dtype=torch.float32)) for r in work_runs]
    z_all = torch.cat(z_runs, dim=1)  # (N, T_tot)

    if g_ref is None:
        emb = connectivity_gradients(
            z_all,
            n_components=n_components,
            keep=keep,
            alpha=alpha_diff,
            diffusion_time=diffusion_time,
            device=dev,
            verbose=False,
        )
        g_ref_np = orient_signs(emb.gradients).astype(np.float32)
    else:
        g_ref_np = np.asarray(g_ref, dtype=np.float32)[:, :n_components]

    g_ref_t = torch.as_tensor(g_ref_np, device=dev, dtype=torch.float32)
    h_all = _gradient_mode_timeseries(z_all, g_ref_t)  # (K, T_tot)

    if mode == "run":
        if n_runs < 4:
            raise ValueError(f"perm_mode='run' requires >= 4 runs, got {n_runs}")
        run_ga = []
        run_gb = []
        for z_r, wa, wb in zip(z_runs, wa_runs, wb_runs, strict=True):
            h_r = _gradient_mode_timeseries(z_r, g_ref_t)
            run_ga.append(
                _weighted_gradient_map(z_r, h_r, torch.as_tensor(wa, device=dev), g_ref_np)
            )
            run_gb.append(
                _weighted_gradient_map(z_r, h_r, torch.as_tensor(wb, device=dev), g_ref_np)
            )
        run_ga_arr = np.stack(run_ga, axis=0)
        run_gb_arr = np.stack(run_gb, axis=0)
        run_d_arr = run_ga_arr - run_gb_arr
        g_a = run_ga_arr.mean(axis=0)
        g_b = run_gb_arr.mean(axis=0)
        delta_g = g_a - g_b

        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_perm, n_runs))
        null_delta = np.einsum("pr,rnk->pnk", signs, run_d_arr) / float(n_runs)
        null_disp = np.linalg.norm(null_delta.reshape(n_perm, -1), axis=1)
        null_dissim = np.zeros((n_perm, n_components), dtype=np.float64)
        null_drange = np.zeros((n_perm, n_components), dtype=np.float64)
        for p in range(n_perm):
            s = signs[p][:, None, None]
            ga_p = np.where(s > 0, run_ga_arr, run_gb_arr).mean(axis=0)
            gb_p = np.where(s > 0, run_gb_arr, run_ga_arr).mean(axis=0)
            null_dissim[p] = _grad_dissimilarity(ga_p, gb_p)
            null_drange[p] = (ga_p.max(0) - ga_p.min(0)) - (gb_p.max(0) - gb_p.min(0))
    else:
        wa_cat = torch.as_tensor(np.concatenate(wa_runs), device=dev, dtype=torch.float32)
        wb_cat = torch.as_tensor(np.concatenate(wb_runs), device=dev, dtype=torch.float32)
        g_a = _weighted_gradient_map(z_all, h_all, wa_cat, g_ref_np)
        g_b = _weighted_gradient_map(z_all, h_all, wb_cat, g_ref_np)
        delta_g = g_a - g_b

        min_shift_trs = max(1, int(round(min_shift_s / max(tr, 1e-3))))
        wa_p, wb_p = _generate_permuted_weights(
            wa_runs, wb_runs, perm_mode=mode, n_perm=n_perm, min_shift_trs=min_shift_trs, seed=seed
        )
        null_delta = np.zeros((n_perm, n_nodes, n_components), dtype=np.float32)
        null_disp = np.zeros(n_perm, dtype=np.float64)
        null_dissim = np.zeros((n_perm, n_components), dtype=np.float64)
        null_drange = np.zeros((n_perm, n_components), dtype=np.float64)
        for p in range(n_perm):
            ga_p = _weighted_gradient_map(
                z_all, h_all, torch.as_tensor(wa_p[p], device=dev), g_ref_np
            )
            gb_p = _weighted_gradient_map(
                z_all, h_all, torch.as_tensor(wb_p[p], device=dev), g_ref_np
            )
            dg_p = ga_p - gb_p
            null_delta[p] = dg_p
            null_disp[p] = float(np.linalg.norm(dg_p))
            null_dissim[p] = _grad_dissimilarity(ga_p, gb_p)
            null_drange[p] = (ga_p.max(0) - ga_p.min(0)) - (gb_p.max(0) - gb_p.min(0))

    obs_disp = float(np.linalg.norm(delta_g))
    p_disp = float(((null_disp >= obs_disp).sum() + 1) / float(n_perm + 1))
    obs_dissim = _grad_dissimilarity(g_a, g_b)
    p_dissim = ((null_dissim >= obs_dissim[None, :]).sum(axis=0) + 1.0) / float(n_perm + 1)
    obs_drange = (g_a.max(0) - g_a.min(0)) - (g_b.max(0) - g_b.min(0))
    p_drange = ((np.abs(null_drange) >= np.abs(obs_drange)[None, :]).sum(axis=0) + 1.0) / float(
        n_perm + 1
    )

    p_uncorr_map = ((np.abs(null_delta) >= np.abs(delta_g)[None, :, :]).sum(axis=0) + 1.0) / float(
        n_perm + 1
    )
    null_max_vox = np.max(np.abs(null_delta), axis=1)
    p_fwe_map = (
        (null_max_vox[:, None, :] >= np.abs(delta_g)[None, :, :]).sum(axis=0) + 1.0
    ) / float(n_perm + 1)
    q_fdr_map = np.column_stack([_bh_fdr(p_uncorr_map[:, ci]) for ci in range(n_components)])

    # Node-wise multi-gradient Euclidean shift ||Delta G(v)||_2 as the summary shift map.
    fp_shift = np.linalg.norm(delta_g, axis=1)
    null_fp_max = np.linalg.norm(null_delta, axis=2).max(axis=1)
    p_fwe_fp = ((null_fp_max[:, None] >= fp_shift[None, :]).sum(axis=0) + 1.0) / float(n_perm + 1)

    tsm_names = None
    tsm_delta = None
    tsm_p_fwe = None
    if coords is not None:
        tsm_basis, tsm_names = _build_tsm_basis(coords, order=tsm_order)
        tsm_delta = _fit_tsm(tsm_basis, delta_g)
        null_tsm = np.stack([_fit_tsm(tsm_basis, null_delta[p]) for p in range(n_perm)], axis=0)
        null_tsm_max = np.max(np.abs(null_tsm), axis=1)
        tsm_p_fwe = (
            (null_tsm_max[:, None, :] >= np.abs(tsm_delta)[None, :, :]).sum(axis=0) + 1.0
        ) / float(n_perm + 1)

    return ConnectopicContrastResult(
        cond_a=cond_a,
        cond_b=cond_b_name,
        perm_mode=mode,
        n_perm=n_perm,
        n_roi=n_nodes,
        n_components=n_components,
        evoked_removed=evoked_removed,
        g_ref=g_ref_np,
        g_a=g_a.astype(np.float32),
        g_b=g_b.astype(np.float32),
        delta_g=delta_g.astype(np.float32),
        p_uncorr_map=p_uncorr_map.astype(np.float32),
        p_fwe_map=p_fwe_map.astype(np.float32),
        q_fdr_map=q_fdr_map.astype(np.float32),
        global_disparity=obs_disp,
        p_global_disparity=p_disp,
        null_global_disparity=null_disp,
        grad_dissimilarity=obs_dissim,
        p_grad_dissimilarity=p_dissim,
        delta_range=obs_drange,
        p_delta_range=p_drange,
        fingerprint_shift=fp_shift.astype(np.float32),
        p_fwe_fingerprint=p_fwe_fp.astype(np.float32),
        null_max_fingerprint=null_fp_max,
        tsm_names=tsm_names,
        tsm_delta=tsm_delta,
        tsm_p_fwe=tsm_p_fwe,
    )


def extract_single_trial_gradients(
    runs: list[np.ndarray],
    all_onsets: list[list[np.ndarray]],
    durations: list[float],
    condition_names: list[str],
    tr: float,
    *,
    run_groups: list[str] | None = None,
    n_components: int = 3,
    keep: float = 0.1,
    alpha_diff: float = 0.5,
    diffusion_time: float = 0.0,
    g_ref: np.ndarray | None = None,
    weight_mode: str = "hrf",
    hrf_delay_s: float = 5.0,
    remove_evoked: bool = True,
    coords: np.ndarray | None = None,
    device: torch.device | None = None,
) -> SingleTrialGradientResult:
    """Extract per-trial whole-brain gradient maps ``(M, N, K)`` projected onto ``G_ref``."""
    dev = device or torch.device("cpu")
    n_runs = len(runs)
    n_nodes = int(runs[0].shape[0])
    run_lengths = [int(r.shape[1]) for r in runs]
    if run_groups is not None and len(run_groups) != n_runs:
        raise ValueError(f"run_groups has {len(run_groups)} entries for {n_runs} runs")

    evoked_removed = False
    work_runs = runs
    if remove_evoked:
        _, evoked_by_run = build_condition_weights_from_events(
            all_onsets, durations, condition_names, run_lengths, tr=tr, weight_mode="hrf"
        )
        work_runs = remove_evoked_responses(runs, evoked_by_run, device=dev)
        evoked_removed = True

    z_runs = [zscore_rows(torch.as_tensor(r, device=dev, dtype=torch.float32)) for r in work_runs]
    z_all = torch.cat(z_runs, dim=1)

    if g_ref is None:
        emb = connectivity_gradients(
            z_all,
            n_components=n_components,
            keep=keep,
            alpha=alpha_diff,
            diffusion_time=diffusion_time,
            device=dev,
            verbose=False,
        )
        g_ref_np = orient_signs(emb.gradients).astype(np.float32)
    else:
        g_ref_np = np.asarray(g_ref, dtype=np.float32)[:, :n_components]
    g_ref_t = torch.as_tensor(g_ref_np, device=dev, dtype=torch.float32)

    from fastfuncstuff.design.hrf import get_canonical_hrf
    from fastfuncstuff.design.matrices import convolve_hrf

    hrfs = [
        get_canonical_hrf(max(float(durations[c]), 0.0), tr, device=torch.device("cpu"))
        for c in range(len(condition_names))
    ]

    trial_maps_list: list[np.ndarray] = []
    trial_meta: list[dict] = []
    trial_counter = 0

    for r_idx, (z_r, t_r) in enumerate(zip(z_runs, run_lengths, strict=True)):
        r_group = run_groups[r_idx] if run_groups is not None else ""
        run_trials: list[tuple[float, int, float]] = []
        for c_idx in range(len(condition_names)):
            dur = float(durations[c_idx]) if c_idx < len(durations) else 0.0
            for on in np.asarray(all_onsets[c_idx][r_idx], dtype=np.float64).ravel():
                run_trials.append((float(on), c_idx, dur))
        run_trials.sort(key=lambda item: item[0])
        if not run_trials:
            continue

        h_r = _gradient_mode_timeseries(z_r, g_ref_t)  # (K, T_r)
        h_r_z = zscore_rows(h_r)  # (K, T_r)

        for on, c_idx, dur in run_trials:
            if weight_mode == "hrf":
                onset_vec = torch.zeros(t_r, dtype=torch.float32)
                frame = int(round(on / tr))
                if 0 <= frame < t_r:
                    onset_vec[frame] = 1.0
                reg = convolve_hrf(onset_vec, hrfs[c_idx], t_r, device=torch.device("cpu"))
                w = np.maximum(reg.squeeze().numpy()[:t_r], 0.0)
            else:
                w = np.zeros(t_r, dtype=np.float32)
                s0 = max(0, int(round((on + hrf_delay_s) / tr)))
                s1 = min(t_r, int(round((on + hrf_delay_s + max(dur, tr)) / tr)))
                if s1 > s0:
                    w[s0:s1] = 1.0
            w_sum = float(w.sum())
            w_norm = (w / w_sum) if w_sum > 1e-12 else np.full(t_r, 1.0 / t_r, dtype=np.float32)
            w_t = torch.as_tensor(w_norm, device=dev, dtype=torch.float32)

            # Single-trial gradient loading: sum_t w_m(t) z_r(t) h_r_z(t)^T -> (N, K).
            g_m = (z_r * w_t.unsqueeze(0)) @ h_r_z.T
            trial_maps_list.append(g_m.cpu().numpy().astype(np.float32))
            cname = condition_names[c_idx]
            trial_meta.append(
                {
                    "trial_idx": trial_counter,
                    "run": r_idx + 1,
                    "run_group": r_group or f"run{r_idx + 1}",
                    "condition": cname,
                    "full_label": f"{r_group}__{cname}" if r_group else cname,
                    "onset": on,
                    "duration": dur,
                }
            )
            trial_counter += 1

    if not trial_maps_list:
        raise ValueError("No trials found in events across any run")

    return SingleTrialGradientResult(
        trial_maps=np.stack(trial_maps_list, axis=0),
        g_ref=g_ref_np,
        trials=trial_meta,
        n_nodes=n_nodes,
        n_components=n_components,
        evoked_removed=evoked_removed,
        coords=coords,
    )


def single_trial_gradient_permutation_test(
    st_grad: SingleTrialGradientResult,
    contrast: ContrastSpec,
    *,
    n_perm: int = 2000,
    tsm_order: int = 3,
    seed: int = 42,
    device: torch.device | None = None,
) -> ConnectopicContrastResult:
    """Test a ``ffs_reml``-style ``ContrastSpec`` over single-trial whole-brain gradients."""
    # Reuse the exact single-trial permutation machinery by wrapping into SingleTrialConnectopicResult.
    wrapped = SingleTrialConnectopicResult(
        trial_maps=st_grad.trial_maps,
        trial_fingerprints=st_grad.trial_maps,
        g_ref=st_grad.g_ref,
        trials=st_grad.trials,
        n_roi=st_grad.n_nodes,
        n_components=st_grad.n_components,
        evoked_removed=st_grad.evoked_removed,
        coords=st_grad.coords,
    )
    return single_trial_connectopic_permutation_test(
        wrapped, contrast, n_perm=n_perm, tsm_order=tsm_order, seed=seed, device=device
    )
