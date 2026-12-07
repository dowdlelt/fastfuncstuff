"""Task-weighted functional connectivity and within-subject permutation testing.

Computes condition-weighted connectivity matrices (``FC_A`` vs ``FC_B`` or
condition vs rest) and tests ``Delta Z = atanh(r_A) - atanh(r_B)`` within a
single subject using autocorrelation-respecting nonparametric nulls on GPU/CPU:

1. **Block / trial-label permutation** (``perm_mode="block"``): keeps BOLD
   autocorrelation and block timing intact, permuting only which contiguous
   blocks belong to A vs B (stratified within each run).
2. **Circular time-shift** (``perm_mode="shift"``): independently shifts each
   run's weight vector by a random offset ``|delta| >= min_shift_trs``,
   preserving the exact power spectrum and autocorrelation of both signals.
3. **Run-level sign-flip** (``perm_mode="run"``): computes per-run contrasts
   ``Delta Z_r`` and flips signs across runs (for multi-run dense datasets).

Multiple-comparisons control across all ``N(N-1)/2`` edges includes:
* Exact **max-stat FWE** across all edges.
* **NBS (Network-Based Statistic, Zalesky et al. 2010)** connected-component
  extent FWE across permutations.
* **Benjamini-Hochberg FDR** (``q_fdr``).

By default, mean evoked task responses are projected out per run before
computing weighted FC (background connectivity, Cole et al. 2019) so shared
mean activation does not masquerade as functional coupling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.connectivity.edge import zscore_rows
from fastfuncstuff.design.spec import (
    ContrastSpec,
    parse_contrasts_text,
    resolve_contrast_row,
)
from fastfuncstuff.dynamics.task import events_to_design
from fastfuncstuff.memory import get_available_memory


@dataclass
class TaskFCContrastResult:
    """Observed task-weighted FC contrast and within-subject permutation statistics."""

    cond_a: str
    cond_b: str | None  # None = cond_a vs rest (1 - w_a)
    perm_mode: str
    n_perm: int
    n_nodes: int
    node_names: list[str]
    evoked_removed: bool
    weight_overlap_frac: float
    # Observed (N, N) matrices.
    fc_a: np.ndarray  # Fisher-z (or r) for condition A
    fc_b: np.ndarray  # Fisher-z (or r) for condition B / rest
    delta_z: np.ndarray  # fc_a - fc_b (symmetric, 0 on diagonal)
    # Standardized contrast score per edge: (delta_z - null_mean) / null_sd, (N, N).
    z_score: np.ndarray
    # Edgewise p-values, (N, N) symmetric, 1.0 on diagonal.
    p_uncorr: np.ndarray
    p_fwe: np.ndarray
    q_fdr: np.ndarray
    # Null distributions, shape (n_perm,).
    null_max_abs: np.ndarray
    null_nbs_max_extent: np.ndarray
    # NBS results at primary threshold ``nbs_thresh`` (on |z_score|).
    nbs_thresh: float
    nbs_components: list[dict]  # [{"nodes": [...], "n_edges": int, "p_fwe": float, "sign": +1|-1}]
    nbs_sig_mask: np.ndarray  # (N, N) bool edges belonging to FWE-significant NBS components
    # Optional laminar (D, D) contrast & FWE p-values when n_depths > 1.
    n_depths: int = 1
    depth_delta_z: np.ndarray | None = None
    depth_p_fwe: np.ndarray | None = None


def build_condition_weights_from_events(
    all_onsets: list[list[np.ndarray]],
    durations: list[float],
    condition_names: list[str],
    run_lengths: list[int],
    tr: float,
    *,
    weight_mode: str = "hrf",
    hrf_delay_s: float = 5.0,
) -> tuple[dict[str, list[np.ndarray]], list[np.ndarray]]:
    """Build per-condition weight vectors and evoked HRF regressors from BIDS events.

    Parameters
    ----------
    all_onsets : list[list[ndarray]]
        ``all_onsets[cond_idx][run_idx]`` onset times in seconds (from ``parse_bids_events``).
    durations : list[float]
        Per-condition event duration in seconds.
    condition_names : list[str]
        Names matching ``all_onsets``.
    run_lengths : list[int]
        Number of TRs in each run.
    tr : float
        Repetition time in seconds.
    weight_mode : {"hrf", "block"}
        ``hrf`` uses the canonical HRF-convolved regressor clamped to ``>= 0``
        (normalized to peak 1); ``block`` uses a binary boxcar shifted by ``hrf_delay_s``.

    Returns
    -------
    weights_by_cond : dict[str, list[ndarray]]
        Each entry is a list of per-run ``(T_r,)`` nonnegative float32 weight arrays.
    evoked_by_run : list[ndarray]
        Each entry is ``(T_r, n_cond)`` HRF-convolved design matrix for removing
        mean evoked responses (background connectivity).
    """
    if weight_mode not in ("hrf", "block"):
        raise ValueError(f"weight_mode must be 'hrf' or 'block', got {weight_mode!r}")

    designs = events_to_design(all_onsets, durations, run_lengths, tr, device=torch.device("cpu"))
    evoked_by_run: list[np.ndarray] = [d.cpu().numpy().astype(np.float32) for d in designs]
    weights_by_cond: dict[str, list[np.ndarray]] = {nm: [] for nm in condition_names}

    for c_idx, cname in enumerate(condition_names):
        dur = float(durations[c_idx]) if c_idx < len(durations) else 0.0
        for r_idx, t_r in enumerate(run_lengths):
            if weight_mode == "hrf":
                w = np.maximum(evoked_by_run[r_idx][:, c_idx], 0.0)
                mx = float(w.max()) if w.size else 0.0
                if mx > 1e-12:
                    w = w / mx
            else:
                onsets = np.asarray(all_onsets[c_idx][r_idx], dtype=np.float64).ravel()
                w = np.zeros(t_r, dtype=np.float32)
                for on in onsets:
                    s0 = max(0, int(round((float(on) + hrf_delay_s) / tr)))
                    s1 = min(t_r, int(round((float(on) + hrf_delay_s + max(dur, tr)) / tr)))
                    if s1 > s0:
                        w[s0:s1] = 1.0
            weights_by_cond[cname].append(w)

    return weights_by_cond, evoked_by_run


def remove_evoked_responses(
    sessions: list[np.ndarray],
    evoked_by_run: list[np.ndarray],
    *,
    device: torch.device | None = None,
) -> list[np.ndarray]:
    """Project out per-run mean evoked HRF regressors (background connectivity)."""
    dev = device or torch.device("cpu")
    out: list[np.ndarray] = []
    for sess, x_ev in zip(sessions, evoked_by_run, strict=True):
        y = torch.as_tensor(sess, device=dev, dtype=torch.float32)  # (N, T)
        x = torch.as_tensor(x_ev, device=dev, dtype=torch.float32)  # (T, C)
        if x.ndim == 1:
            x = x.unsqueeze(1)
        # Add intercept column so projection is mean-safe.
        ones = torch.ones((x.shape[0], 1), device=dev, dtype=torch.float32)
        design = torch.cat([ones, x], dim=1)  # (T, C+1)
        # Orthonormal basis via SVD in float64 on CPU/CUDA (safe for rank-deficient designs).
        u, s, _ = plinalg.svd(design.to(torch.float64), full_matrices=False)
        keep = s > 1e-6 * s[0].clamp_min(1e-12)
        q = u[:, keep].to(torch.float32)  # (T, r)
        resid = y - (y @ q) @ q.T
        out.append(resid.cpu().numpy().astype(np.float32, copy=False))
    return out


def _weighted_fisherz_batch(
    y_nt: Tensor,
    w_pt: Tensor,
) -> Tensor:
    """Compute weighted Fisher-z FC matrices ``(P, N, N)`` for ``P`` nonnegative weight rows.

    ``y_nt`` has shape ``(N, T)`` and ``w_pt`` has shape ``(P, T)`` (each row
    normalized to sum to 1). Chunks over ``P`` using available device memory.
    """
    n_nodes, n_t = int(y_nt.shape[0]), int(y_nt.shape[1])
    n_p = int(w_pt.shape[0])
    dev = y_nt.device
    # Workspace per permutation: (N, T) centered + (N, N) covariance ≈ 4*(N*T + 2*N*N) bytes.
    bytes_per_perm = max(1, 4 * (n_nodes * n_t * 2 + n_nodes * n_nodes * 3))
    avail = max(get_available_memory(dev), bytes_per_perm)
    chunk = max(1, min(n_p, int(avail // bytes_per_perm)))

    out = torch.empty((n_p, n_nodes, n_nodes), device=dev, dtype=torch.float32)
    eye = torch.eye(n_nodes, device=dev, dtype=torch.float32).unsqueeze(0)

    for start in range(0, n_p, chunk):
        end = min(start + chunk, n_p)
        w = w_pt[start:end]  # (B, T)
        w_sum = w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        wn = w / w_sum  # (B, T)
        # Weighted mean per node: mu = wn @ y^T -> (B, N, 1).
        mu = (wn @ y_nt.T).unsqueeze(2)  # (B, N, 1)
        # Weighted centered series: (B, N, T) = (y[None] - mu) * sqrt(wn)[:, None, :].
        xc = (y_nt.unsqueeze(0) - mu) * torch.sqrt(wn.clamp_min(0.0)).unsqueeze(1)
        cov = torch.bmm(xc, xc.transpose(1, 2))  # (B, N, N)
        diag = torch.diagonal(cov, dim1=1, dim2=2).clamp_min(1e-12)
        inv_sd = torch.rsqrt(diag)
        corr = (cov * inv_sd.unsqueeze(2) * inv_sd.unsqueeze(1)).clamp(-0.9995, 0.9995)
        fz = torch.atanh(corr) * (1.0 - eye)
        out[start:end] = fz
    return out


def weighted_fc_matrix(
    sessions: list[np.ndarray],
    weights_per_run: list[np.ndarray],
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    """Compute a single weighted Fisher-z FC matrix ``(N, N)`` pooled across runs."""
    dev = device or torch.device("cpu")
    y_all = torch.as_tensor(np.concatenate(sessions, axis=1), device=dev, dtype=torch.float32)
    w_all = torch.as_tensor(
        np.concatenate(weights_per_run, axis=0), device=dev, dtype=torch.float32
    ).unsqueeze(0)
    return _weighted_fisherz_batch(y_all, w_all)[0].cpu().numpy()


def _extract_blocks(
    wa: np.ndarray, wb: np.ndarray, thresh: float = 0.2
) -> list[tuple[int, int, int]]:
    """Find contiguous active blocks of A (label 0) and B (label 1) in one run.

    Each block is ``(start, stop, label)`` where label 0 means ``wa > wb`` and
    label 1 means ``wb > wa`` above ``thresh``.
    """
    n_t = wa.size
    active_a = (wa >= thresh) & (wa >= wb)
    active_b = (wb >= thresh) & (wb > wa)
    state = np.full(n_t, -1, dtype=np.int8)
    state[active_a] = 0
    state[active_b] = 1

    blocks: list[tuple[int, int, int]] = []
    i = 0
    while i < n_t:
        if state[i] < 0:
            i += 1
            continue
        lbl = int(state[i])
        j = i + 1
        while j < n_t and state[j] == lbl:
            j += 1
        blocks.append((i, j, lbl))
        i = j
    return blocks


def _generate_permuted_weights(
    wa_runs: list[np.ndarray],
    wb_runs: list[np.ndarray],
    *,
    perm_mode: str,
    n_perm: int,
    min_shift_trs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ``(n_perm, T_tot)`` permuted weight pairs ``(W_a_perm, W_b_perm)``."""
    rng = np.random.default_rng(seed)
    t_tot = sum(w.size for w in wa_runs)
    wa_perm = np.zeros((n_perm, t_tot), dtype=np.float32)
    wb_perm = np.zeros((n_perm, t_tot), dtype=np.float32)

    if perm_mode == "block":
        # Pre-extract blocks per run.
        run_blocks = [_extract_blocks(wa, wb) for wa, wb in zip(wa_runs, wb_runs, strict=True)]
        total_blocks = sum(len(b) for b in run_blocks)
        if total_blocks < 4:
            raise ValueError(
                f"perm_mode='block' found only {total_blocks} blocks across runs; "
                "need >= 4 blocks (or use perm_mode='shift')"
            )
        for p in range(n_perm):
            offset = 0
            for wa, wb, blocks in zip(wa_runs, wb_runs, run_blocks, strict=True):
                t_r = wa.size
                if len(blocks) >= 2:
                    labels = np.array([b[2] for b in blocks], dtype=np.int8)
                    perm_lbls = rng.permutation(labels)
                    # Build permuted weights by swapping block shapes into their new labels.
                    pa = np.zeros(t_r, dtype=np.float32)
                    pb = np.zeros(t_r, dtype=np.float32)
                    for (s0, s1, orig_lbl), new_lbl in zip(blocks, perm_lbls, strict=True):
                        shape_vec = wa[s0:s1] if orig_lbl == 0 else wb[s0:s1]
                        if new_lbl == 0:
                            pa[s0:s1] = shape_vec
                        else:
                            pb[s0:s1] = shape_vec
                    wa_perm[p, offset : offset + t_r] = pa
                    wb_perm[p, offset : offset + t_r] = pb
                else:
                    wa_perm[p, offset : offset + t_r] = wa
                    wb_perm[p, offset : offset + t_r] = wb
                offset += t_r
    elif perm_mode == "shift":
        for p in range(n_perm):
            offset = 0
            for wa, wb in zip(wa_runs, wb_runs, strict=True):
                t_r = wa.size
                lo = min(max(1, min_shift_trs), max(1, t_r // 4))
                hi = max(lo + 1, t_r - lo)
                shift = int(rng.integers(lo, hi))
                wa_perm[p, offset : offset + t_r] = np.roll(wa, shift)
                wb_perm[p, offset : offset + t_r] = np.roll(wb, shift)
                offset += t_r
    else:
        raise ValueError(f"Unsupported weight permutation mode: {perm_mode!r}")

    return wa_perm, wb_perm


def _largest_nbs_component(
    z_mat: np.ndarray,
    thresh: float,
) -> tuple[float, list[dict]]:
    """Find connected components in ``|z_mat| > thresh`` separately for + and - edges.

    Scores each component by Zalesky et al. (2010) **NBS intensity**
    (``sum(|z| - thresh)`` over component edges) so strong cliques do not tie
    with barely-suprathreshold partial-overlap permutations.

    Returns ``(max_intensity, components_list)``.
    """
    comps: list[dict] = []
    max_score = 0.0
    for sign in (1, -1):
        adj = (z_mat > thresh) if sign == 1 else (z_mat < -thresh)
        np.fill_diagonal(adj, False)
        if not np.any(adj):
            continue
        n_comp, labels = connected_components(csr_matrix(adj), directed=False)
        for cid in range(n_comp):
            nodes = np.flatnonzero(labels == cid)
            if nodes.size < 2:
                continue
            sub_adj = adj[np.ix_(nodes, nodes)]
            n_edges = int(sub_adj.sum() // 2)
            if n_edges > 0:
                sub_z = np.abs(z_mat[np.ix_(nodes, nodes)])
                intensity = float(np.sum((sub_z - thresh) * sub_adj) * 0.5)
                max_score = max(max_score, intensity)
                comps.append(
                    {
                        "nodes": nodes.tolist(),
                        "n_edges": n_edges,
                        "intensity": intensity,
                        "sign": sign,
                    }
                )
    return max_score, comps


def _bh_fdr(p_vals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values for a 1-D p-value array."""
    m = p_vals.size
    if m == 0:
        return p_vals.copy()
    order = np.argsort(p_vals)
    ranked = p_vals[order]
    q = ranked * float(m) / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def task_fc_permutation_test(
    sessions: list[np.ndarray],
    wa_runs: list[np.ndarray],
    wb_runs: list[np.ndarray] | None = None,
    *,
    cond_a: str = "A",
    cond_b: str | None = "B",
    evoked_by_run: list[np.ndarray] | None = None,
    remove_evoked: bool = True,
    perm_mode: str = "auto",
    n_perm: int = 2000,
    min_shift_s: float = 15.0,
    nbs_thresh: float = 2.5,
    alpha: float = 0.05,
    tr: float = 1.0,
    node_names: list[str] | None = None,
    n_depths: int = 1,
    seed: int = 42,
    device: torch.device | None = None,
) -> TaskFCContrastResult:
    """Run GPU-accelerated within-subject permutation testing on task-weighted FC.

    Parameters
    ----------
    sessions : list of ``(N, T_r)`` arrays
        Cleaned ROI (or ROI x depth) time series per run.
    wa_runs : list of ``(T_r,)`` nonnegative arrays
        Condition A weights per run.
    wb_runs : list of ``(T_r,)`` nonnegative arrays, optional
        Condition B weights per run. If None, contrasts Condition A against
        complement/rest weights ``1 - w_a``.
    evoked_by_run : list of ``(T_r, C)`` arrays, optional
        HRF regressors projected out before FC when ``remove_evoked=True``.
    perm_mode : {"auto", "block", "shift", "run"}
        ``auto`` picks ``run`` if >= 8 runs, else ``block`` if >= 4 blocks exist,
        else ``shift`` (within-run circular time-shift).
    """
    dev = device or torch.device("cpu")
    n_runs = len(sessions)
    n_nodes = int(sessions[0].shape[0])
    names = node_names if node_names is not None else [f"node_{i + 1}" for i in range(n_nodes)]

    if wb_runs is None:
        wb_runs = [np.clip(1.0 - np.asarray(w, dtype=np.float32), 0.0, 1.0) for w in wa_runs]
        cond_b_name: str | None = None
    else:
        wb_runs = [np.asarray(w, dtype=np.float32) for w in wb_runs]
        cond_b_name = cond_b or "B"
    wa_runs = [np.asarray(w, dtype=np.float32) for w in wa_runs]

    # Measure weight overlap diagnostic (helpful warning for overlapping rapid events).
    wa_cat = np.concatenate(wa_runs)
    wb_cat = np.concatenate(wb_runs)
    denom = float(np.sqrt(np.sum(wa_cat**2) * np.sum(wb_cat**2))) or 1.0
    overlap_frac = float(np.sum(wa_cat * wb_cat) / denom)

    # Optionally remove mean evoked task response (background connectivity).
    evoked_removed = False
    work_sessions = sessions
    if remove_evoked and evoked_by_run is not None:
        work_sessions = remove_evoked_responses(sessions, evoked_by_run, device=dev)
        evoked_removed = True

    # Resolve permutation mode.
    mode = perm_mode.lower()
    if mode == "auto":
        if n_runs >= 8:
            mode = "run"
        else:
            n_blk = sum(len(_extract_blocks(a, b)) for a, b in zip(wa_runs, wb_runs, strict=True))
            mode = "block" if n_blk >= 4 else "shift"
    if mode not in ("block", "shift", "run"):
        raise ValueError(f"perm_mode must be auto, block, shift, or run; got {perm_mode!r}")

    tri_r, tri_c = np.triu_indices(n_nodes, k=1)
    n_edges = int(tri_r.size)

    if mode == "run":
        if n_runs < 4:
            raise ValueError(f"perm_mode='run' requires >= 4 runs, got {n_runs}")
        # Per-run contrasts Delta Z_r (R, E).
        run_fc_a = np.stack(
            [
                weighted_fc_matrix([s], [wa], device=dev)
                for s, wa in zip(work_sessions, wa_runs, strict=True)
            ]
        )
        run_fc_b = np.stack(
            [
                weighted_fc_matrix([s], [wb], device=dev)
                for s, wb in zip(work_sessions, wb_runs, strict=True)
            ]
        )
        fc_a_obs = run_fc_a.mean(axis=0)
        fc_b_obs = run_fc_b.mean(axis=0)
        run_deltas = (run_fc_a - run_fc_b)[:, tri_r, tri_c]  # (R, E)
        obs_edges = run_deltas.mean(axis=0)

        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_perm, n_runs))
        rd_t = torch.as_tensor(run_deltas, device=dev, dtype=torch.float32)  # (R, E)
        s_t = torch.as_tensor(signs, device=dev, dtype=torch.float32)  # (P, R)
        null_edges = ((s_t @ rd_t) / float(n_runs)).cpu().numpy()  # (P, E)
    else:
        y_all = torch.as_tensor(
            np.concatenate(work_sessions, axis=1), device=dev, dtype=torch.float32
        )  # (N, T_tot)
        w_obs = torch.as_tensor(np.stack([wa_cat, wb_cat], axis=0), device=dev, dtype=torch.float32)
        fc_obs = _weighted_fisherz_batch(y_all, w_obs).cpu().numpy()
        fc_a_obs, fc_b_obs = fc_obs[0], fc_obs[1]
        obs_edges = (fc_a_obs - fc_b_obs)[tri_r, tri_c]

        min_shift_trs = max(1, int(round(min_shift_s / max(tr, 1e-3))))
        wa_p, wb_p = _generate_permuted_weights(
            wa_runs,
            wb_runs,
            perm_mode=mode,
            n_perm=n_perm,
            min_shift_trs=min_shift_trs,
            seed=seed,
        )
        # Compute permuted deltas in GPU chunks so memory stays bounded.
        null_edges = np.empty((n_perm, n_edges), dtype=np.float32)
        step = min(n_perm, 256)
        for s0 in range(0, n_perm, step):
            s1 = min(s0 + step, n_perm)
            fa = _weighted_fisherz_batch(y_all, torch.as_tensor(wa_p[s0:s1], device=dev))
            fb = _weighted_fisherz_batch(y_all, torch.as_tensor(wb_p[s0:s1], device=dev))
            diff = (fa - fb).cpu().numpy()
            null_edges[s0:s1] = diff[:, tri_r, tri_c]

    # Center by null mean and scale by the POOLED (median across edges) null SD.
    # Dividing each edge by its *own* null SD is a classic trap in within-subject
    # block permutation: a huge true effect inflates that edge's own permutation
    # variance and crushes its z-score relative to noise edges. Fisher-z is already
    # variance-stabilized across edges, so one pooled scale preserves exact FWE.
    null_mean = null_edges.mean(axis=0)
    obs_centered = obs_edges - null_mean
    null_centered = null_edges - null_mean[None, :]
    pooled_sd = max(float(np.median(null_centered.std(axis=0))), 1e-8)
    obs_z_edges = obs_centered / pooled_sd
    null_z_edges = null_centered / pooled_sd

    # Uncorrected two-sided edgewise p-values (Phipson & Smyth +1 rule).
    ge_uncorr = (np.abs(null_centered) >= np.abs(obs_centered)[None, :]).sum(axis=0)
    p_uncorr_e = (ge_uncorr + 1.0) / float(n_perm + 1)

    # Exact max-stat FWE across all edges (in pooled-scale Fisher-z units).
    null_max_abs = np.max(np.abs(null_z_edges), axis=1)  # (P,)
    ge_fwe = (null_max_abs[:, None] >= np.abs(obs_z_edges)[None, :]).sum(axis=0)
    p_fwe_e = (ge_fwe + 1.0) / float(n_perm + 1)
    q_fdr_e = _bh_fdr(p_uncorr_e)

    # Unpack symmetric (N, N) matrices.
    def _unpack(vec: np.ndarray, diag_val: float) -> np.ndarray:
        m = np.full((n_nodes, n_nodes), diag_val, dtype=np.float32)
        m[tri_r, tri_c] = vec.astype(np.float32)
        m[tri_c, tri_r] = vec.astype(np.float32)
        return m

    delta_z_mat = _unpack(obs_edges, 0.0)
    z_score_mat = _unpack(obs_z_edges, 0.0)
    p_uncorr_mat = _unpack(p_uncorr_e, 1.0)
    p_fwe_mat = _unpack(p_fwe_e, 1.0)
    q_fdr_mat = _unpack(q_fdr_e, 1.0)

    # NBS connected-component FWE (intensity-scored).
    _, obs_comps = _largest_nbs_component(z_score_mat, nbs_thresh)
    null_nbs_max = np.zeros(n_perm, dtype=np.float32)
    tmp_mat = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for p in range(n_perm):
        tmp_mat.fill(0.0)
        tmp_mat[tri_r, tri_c] = null_z_edges[p]
        tmp_mat[tri_c, tri_r] = null_z_edges[p]
        null_nbs_max[p], _ = _largest_nbs_component(tmp_mat, nbs_thresh)

    nbs_sig_mask = np.zeros((n_nodes, n_nodes), dtype=bool)
    for comp in obs_comps:
        score = float(comp["intensity"])
        p_nbs = float(((null_nbs_max >= score).sum() + 1) / float(n_perm + 1))
        comp["p_fwe"] = p_nbs
        if p_nbs <= alpha:
            nodes = comp["nodes"]
            sign = comp["sign"]
            sub_z = z_score_mat[np.ix_(nodes, nodes)]
            sub_hit = (sub_z > nbs_thresh) if sign == 1 else (sub_z < -nbs_thresh)
            np.fill_diagonal(sub_hit, False)
            nbs_sig_mask[np.ix_(nodes, nodes)] |= sub_hit

    # Optional laminar (D, D) contrast & max-stat FWE p-values.
    depth_delta = None
    depth_p_fwe = None
    if n_depths > 1 and n_nodes % n_depths == 0:
        from fastfuncstuff.dynamics.dfc import compute_laminar_state_coupling

        obs_dc, _ = compute_laminar_state_coupling(delta_z_mat[None, :, :], n_depths)
        depth_delta = obs_dc[0]  # (D, D)
        null_dc = np.zeros((n_perm, n_depths, n_depths), dtype=np.float64)
        for p in range(n_perm):
            tmp_mat.fill(0.0)
            tmp_mat[tri_r, tri_c] = null_edges[p]
            tmp_mat[tri_c, tri_r] = null_edges[p]
            dc_p, _ = compute_laminar_state_coupling(tmp_mat[None, :, :], n_depths)
            null_dc[p] = dc_p[0]
        null_d_max = np.max(np.abs(null_dc), axis=(1, 2))  # (P,)
        depth_p_fwe = np.zeros((n_depths, n_depths), dtype=np.float64)
        for d1 in range(n_depths):
            for d2 in range(n_depths):
                ge = int((null_d_max >= abs(depth_delta[d1, d2])).sum())
                depth_p_fwe[d1, d2] = (ge + 1.0) / float(n_perm + 1)

    return TaskFCContrastResult(
        cond_a=cond_a,
        cond_b=cond_b_name,
        perm_mode=mode,
        n_perm=n_perm,
        n_nodes=n_nodes,
        node_names=names,
        evoked_removed=evoked_removed,
        weight_overlap_frac=overlap_frac,
        fc_a=fc_a_obs,
        fc_b=fc_b_obs,
        delta_z=delta_z_mat,
        z_score=z_score_mat,
        p_uncorr=p_uncorr_mat,
        p_fwe=p_fwe_mat,
        q_fdr=q_fdr_mat,
        null_max_abs=null_max_abs,
        null_nbs_max_extent=null_nbs_max,
        nbs_thresh=nbs_thresh,
        nbs_components=obs_comps,
        nbs_sig_mask=nbs_sig_mask,
        n_depths=n_depths,
        depth_delta_z=depth_delta,
        depth_p_fwe=depth_p_fwe,
    )


# ---------------------------------------------------------------------------
# Single-trial connectivity elements & reml-style TOML contrasts
# ---------------------------------------------------------------------------


@dataclass
class SingleTrialFCResult:
    """Per-trial connectivity vectors (connectivity twin of single-trial GLM betas)."""

    # (M, E) float32 upper-triangle edge co-fluctuations per trial (k=1 order).
    trial_edges: np.ndarray
    # Length-M list of dicts: trial_idx, run, run_group, condition, full_label, onset, duration.
    trials: list[dict]
    n_nodes: int
    node_names: list[str]
    evoked_removed: bool
    n_depths: int = 1

    @property
    def labels(self) -> list[str]:
        """Sorted unique condition (or ``group__condition``) labels present across trials."""
        return sorted({t["full_label"] for t in self.trials})


def extract_single_trial_fc(
    sessions: list[np.ndarray],
    all_onsets: list[list[np.ndarray]],
    durations: list[float],
    condition_names: list[str],
    tr: float,
    *,
    run_groups: list[str] | None = None,
    weight_mode: str = "hrf",
    hrf_delay_s: float = 5.0,
    remove_evoked: bool = True,
    keep_by_run: list[np.ndarray] | None = None,
    node_names: list[str] | None = None,
    n_depths: int = 1,
    device: torch.device | None = None,
) -> SingleTrialFCResult:
    """Extract one ``(E,)`` edge-connectivity vector per individual trial.

    For each run, optionally removes the mean evoked HRF response (background
    connectivity), z-scores every node, forms the instantaneous edge co-fluctuation
    series ``e_ij(t) = z_i(t) z_j(t)``, and computes each trial's HRF-weighted
    average ``c_ij^(m) = sum_t w_m(t) e_ij(t) / sum_t w_m(t)``.

    This is always well-defined even for short single events (where a per-trial
    correlation over 4-6 TRs would be noisy or singular), and its unweighted
    average over a run recovers Pearson ``r`` exactly.
    """
    dev = device or torch.device("cpu")
    n_runs = len(sessions)
    n_nodes = int(sessions[0].shape[0])
    names = node_names if node_names is not None else [f"node_{i + 1}" for i in range(n_nodes)]
    run_lengths = [int(s.shape[1]) for s in sessions]

    if run_groups is not None and len(run_groups) != n_runs:
        raise ValueError(f"run_groups has {len(run_groups)} entries for {n_runs} runs")

    # Optionally project out condition-mean evoked responses per run first.
    evoked_removed = False
    work_sessions = sessions
    if remove_evoked:
        _, evoked_by_run = build_condition_weights_from_events(
            all_onsets,
            durations,
            condition_names,
            run_lengths,
            tr=tr,
            weight_mode="hrf",
        )
        if keep_by_run is not None:
            evoked_by_run = [
                ev * np.asarray(k_r, dtype=np.float32)[:, None]
                for ev, k_r in zip(evoked_by_run, keep_by_run, strict=True)
            ]
        work_sessions = remove_evoked_responses(sessions, evoked_by_run, device=dev)
        evoked_removed = True

    from fastfuncstuff.design.hrf import get_canonical_hrf
    from fastfuncstuff.design.matrices import convolve_hrf

    tri_r, tri_c = np.triu_indices(n_nodes, k=1)
    trial_edge_rows: list[np.ndarray] = []
    trial_meta: list[dict] = []
    trial_counter = 0

    # Precompute one canonical HRF per condition duration.
    hrfs = [
        get_canonical_hrf(max(float(durations[c]), 0.0), tr, device=torch.device("cpu"))
        for c in range(len(condition_names))
    ]

    for r_idx, (sess, t_r) in enumerate(zip(work_sessions, run_lengths, strict=True)):
        r_group = run_groups[r_idx] if run_groups is not None else ""
        # Collect all trials in this run sorted by onset.
        run_trials: list[tuple[float, int, float]] = []
        for c_idx in range(len(condition_names)):
            dur = float(durations[c_idx]) if c_idx < len(durations) else 0.0
            for on in np.asarray(all_onsets[c_idx][r_idx], dtype=np.float64).ravel():
                run_trials.append((float(on), c_idx, dur))
        run_trials.sort(key=lambda item: item[0])
        if not run_trials:
            continue

        # Build (M_r, T_r) normalized per-trial weights.
        w_mat = np.zeros((len(run_trials), t_r), dtype=np.float32)
        for m_i, (on, c_idx, dur) in enumerate(run_trials):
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
            if keep_by_run is not None:
                w = w * np.asarray(keep_by_run[r_idx], dtype=np.float32)
            w_sum = float(w.sum())
            if w_sum > 1e-12:
                w_mat[m_i] = w / w_sum

        # Compute (M_r, N, N) weighted edge co-fluctuations in one batched GPU call:
        # C_m = (Z * sqrt(w_m)) @ (Z * sqrt(w_m))^T = sum_t w_m(t) z(t) z(t)^T.
        s_t = torch.as_tensor(sess, device=dev, dtype=torch.float32)  # (N, T_r)
        if keep_by_run is not None:
            k_mask = torch.as_tensor(keep_by_run[r_idx], device=dev, dtype=torch.bool)
            z_t = torch.zeros_like(s_t)
            if bool(k_mask.any()):
                z_t[:, k_mask] = zscore_rows(s_t[:, k_mask])
        else:
            z_t = zscore_rows(s_t)
        w_t = torch.as_tensor(w_mat, device=dev, dtype=torch.float32)  # (M_r, T_r)
        # Use einsum: (M_r, T_r) x (N, T_r) -> (M_r, N, N) via chunked bmm.
        sqrt_w = torch.sqrt(w_t.clamp_min(0.0))
        zw = z_t.unsqueeze(0) * sqrt_w.unsqueeze(1)  # (M_r, N, T_r)
        c_mats = torch.bmm(zw, zw.transpose(1, 2)).cpu().numpy()  # (M_r, N, N)
        trial_edge_rows.append(c_mats[:, tri_r, tri_c].astype(np.float32, copy=False))

        for on, c_idx, dur in run_trials:
            cname = condition_names[c_idx]
            full_lbl = f"{r_group}__{cname}" if r_group else cname
            trial_meta.append(
                {
                    "trial_idx": trial_counter,
                    "run": r_idx + 1,
                    "run_group": r_group or f"run{r_idx + 1}",
                    "condition": cname,
                    "full_label": full_lbl,
                    "onset": on,
                    "duration": dur,
                }
            )
            trial_counter += 1

    if not trial_edge_rows:
        raise ValueError("No trials found in events across any run")

    return SingleTrialFCResult(
        trial_edges=np.concatenate(trial_edge_rows, axis=0),
        trials=trial_meta,
        n_nodes=n_nodes,
        node_names=names,
        evoked_removed=evoked_removed,
        n_depths=n_depths,
    )


def parse_fc_contrasts(
    *,
    toml_path: str | None = None,
    sym_specs: list[str] | None = None,
) -> list[ContrastSpec]:
    """Parse ``ffs_reml``-style ``[[contrasts]]`` TOML file and/or inline symbolic contrasts.

    Inline entries accept either ``"label: +1*A -1*B"`` or bare ``"+1*A -1*B"``.
    """
    specs: list[ContrastSpec] = []
    if toml_path is not None:
        with open(toml_path) as fh:
            specs.extend(parse_contrasts_text(fh.read(), source=toml_path))
    if sym_specs:
        for i, raw in enumerate(sym_specs):
            if ":" in raw:
                lbl, sym = raw.split(":", 1)
                specs.append(ContrastSpec(label=lbl.strip(), sym=sym.strip()))
            else:
                specs.append(ContrastSpec(label=f"contrast_{i + 1}", sym=raw.strip()))
    return specs


def single_trial_fc_permutation_test(
    trial_fc: SingleTrialFCResult,
    contrast: ContrastSpec,
    *,
    n_perm: int = 2000,
    nbs_thresh: float = 2.5,
    alpha: float = 0.05,
    seed: int = 42,
    device: torch.device | None = None,
) -> TaskFCContrastResult:
    """Test a ``reml``-style ``ContrastSpec`` over single-trial connectivity elements on GPU.

    Uses :func:`fastfuncstuff.design.spec.resolve_contrast_row` so wildcards
    (``+1*stim__* -1*nostim__*``), ``ALLOTHERS``, and ``balance`` work identically
    to ``ffs_reml``.

    Automatically stratifies trial permutations **within each run** when every
    run contains both positive- and negative-weighted trials (exact for within-run
    event contrasts and Stim x Event interactions), and permutes across runs when
    the contrast compares run-nested groups (e.g. ``stim__*`` vs ``nostim__*``).
    """
    if isinstance(contrast.sym, list):
        raise ValueError(
            "F-test multi-row contrasts are not yet supported for FC; pass a single-row sym"
        )

    dev = device or torch.device("cpu")
    avail_labels = trial_fc.labels
    resolved = resolve_contrast_row(contrast.sym, avail_labels, balance=contrast.balance)
    label_weights = {lbl: float(w) for lbl, (w, _rng) in resolved.items() if abs(float(w)) > 1e-12}
    if not label_weights:
        raise ValueError(f"Contrast {contrast.label!r} ({contrast.sym!r}) resolved to all zeros")

    # Map each trial to its contrast weight (normalized within + and - sides).
    n_trials = len(trial_fc.trials)
    raw_w = np.array(
        [label_weights.get(t["full_label"], 0.0) for t in trial_fc.trials], dtype=np.float64
    )
    pos_mask = raw_w > 0
    neg_mask = raw_w < 0
    if not np.any(pos_mask):
        raise ValueError(f"Contrast {contrast.label!r} matched no positive-weight trials")

    # Build unit-sum weights for the + side (A) and - side (B; or complement if 1-sided).
    w_a = np.where(pos_mask, raw_w, 0.0)
    w_a /= float(w_a.sum())
    if np.any(neg_mask):
        w_b = np.where(neg_mask, -raw_w, 0.0)
        w_b /= float(w_b.sum())
        cond_b_name: str | None = "neg"
    else:
        # One-sided contrast against all remaining trials (or zero if all trials positive).
        rem = ~pos_mask
        w_b = np.where(rem, 1.0, 0.0)
        if w_b.sum() > 0:
            w_b /= float(w_b.sum())
        cond_b_name = None

    c_obs = (w_a - w_b).astype(np.float32)  # (M,)
    active_idx = np.flatnonzero((w_a > 0) | (w_b > 0))
    runs_arr = np.array([t["run"] for t in trial_fc.trials], dtype=np.int64)

    # Check whether every run with active trials has both positive and negative weights.
    unique_runs = np.unique(runs_arr[active_idx])
    within_run_possible = True
    run_active_indices: list[np.ndarray] = []
    for r in unique_runs:
        r_idx = active_idx[runs_arr[active_idx] == r]
        run_active_indices.append(r_idx)
        if not (np.any(w_a[r_idx] > 0) and np.any(w_b[r_idx] > 0)):
            within_run_possible = False

    perm_mode = "trial_within_run" if within_run_possible else "trial_across_runs"

    # Build (n_perm, M) permuted contrast weight matrix and evaluate ALL permutations in ONE GEMM.
    rng = np.random.default_rng(seed)
    c_perm = np.zeros((n_perm, n_trials), dtype=np.float32)
    if within_run_possible:
        for p in range(n_perm):
            for r_idx in run_active_indices:
                c_perm[p, r_idx] = rng.permutation(c_obs[r_idx])
    else:
        for p in range(n_perm):
            c_perm[p, active_idx] = rng.permutation(c_obs[active_idx])

    e_t = torch.as_tensor(trial_fc.trial_edges, device=dev, dtype=torch.float32)  # (M, E)
    wa_t = torch.as_tensor(w_a.astype(np.float32), device=dev)  # (M,)
    wb_t = torch.as_tensor(w_b.astype(np.float32), device=dev)  # (M,)
    fc_a_e = (wa_t @ e_t).cpu().numpy()
    fc_b_e = (wb_t @ e_t).cpu().numpy()
    obs_edges = fc_a_e - fc_b_e

    c_perm_t = torch.as_tensor(c_perm, device=dev, dtype=torch.float32)  # (P, M)
    null_edges = (c_perm_t @ e_t).cpu().numpy()  # (P, E) — single GPU GEMM!

    # Pooled-SD standardization & exact max-stat FWE + intensity-scored NBS.
    n_nodes = trial_fc.n_nodes
    tri_r, tri_c = np.triu_indices(n_nodes, k=1)
    null_mean = null_edges.mean(axis=0)
    obs_centered = obs_edges - null_mean
    null_centered = null_edges - null_mean[None, :]
    pooled_sd = max(float(np.median(null_centered.std(axis=0))), 1e-8)
    obs_z_edges = obs_centered / pooled_sd
    null_z_edges = null_centered / pooled_sd

    ge_uncorr = (np.abs(null_centered) >= np.abs(obs_centered)[None, :]).sum(axis=0)
    p_uncorr_e = (ge_uncorr + 1.0) / float(n_perm + 1)
    null_max_abs = np.max(np.abs(null_z_edges), axis=1)
    ge_fwe = (null_max_abs[:, None] >= np.abs(obs_z_edges)[None, :]).sum(axis=0)
    p_fwe_e = (ge_fwe + 1.0) / float(n_perm + 1)
    q_fdr_e = _bh_fdr(p_uncorr_e)

    def _unpack(vec: np.ndarray, diag_val: float) -> np.ndarray:
        m = np.full((n_nodes, n_nodes), diag_val, dtype=np.float32)
        m[tri_r, tri_c] = vec.astype(np.float32)
        m[tri_c, tri_r] = vec.astype(np.float32)
        return m

    fc_a_mat = _unpack(fc_a_e, 1.0)
    fc_b_mat = _unpack(fc_b_e, 1.0)
    delta_z_mat = _unpack(obs_edges, 0.0)
    z_score_mat = _unpack(obs_z_edges, 0.0)
    p_uncorr_mat = _unpack(p_uncorr_e, 1.0)
    p_fwe_mat = _unpack(p_fwe_e, 1.0)
    q_fdr_mat = _unpack(q_fdr_e, 1.0)

    _, obs_comps = _largest_nbs_component(z_score_mat, nbs_thresh)
    null_nbs_max = np.zeros(n_perm, dtype=np.float32)
    tmp_mat = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for p in range(n_perm):
        tmp_mat.fill(0.0)
        tmp_mat[tri_r, tri_c] = null_z_edges[p]
        tmp_mat[tri_c, tri_r] = null_z_edges[p]
        null_nbs_max[p], _ = _largest_nbs_component(tmp_mat, nbs_thresh)

    nbs_sig_mask = np.zeros((n_nodes, n_nodes), dtype=bool)
    for comp in obs_comps:
        score = float(comp["intensity"])
        p_nbs = float(((null_nbs_max >= score).sum() + 1) / float(n_perm + 1))
        comp["p_fwe"] = p_nbs
        if p_nbs <= alpha:
            nodes = comp["nodes"]
            sign = comp["sign"]
            sub_z = z_score_mat[np.ix_(nodes, nodes)]
            sub_hit = (sub_z > nbs_thresh) if sign == 1 else (sub_z < -nbs_thresh)
            np.fill_diagonal(sub_hit, False)
            nbs_sig_mask[np.ix_(nodes, nodes)] |= sub_hit

    depth_delta = None
    depth_p_fwe = None
    if trial_fc.n_depths > 1 and n_nodes % trial_fc.n_depths == 0:
        from fastfuncstuff.dynamics.dfc import compute_laminar_state_coupling

        obs_dc, _ = compute_laminar_state_coupling(delta_z_mat[None, :, :], trial_fc.n_depths)
        depth_delta = obs_dc[0]
        null_dc = np.zeros((n_perm, trial_fc.n_depths, trial_fc.n_depths), dtype=np.float64)
        for p in range(n_perm):
            tmp_mat.fill(0.0)
            tmp_mat[tri_r, tri_c] = null_edges[p]
            tmp_mat[tri_c, tri_r] = null_edges[p]
            dc_p, _ = compute_laminar_state_coupling(tmp_mat[None, :, :], trial_fc.n_depths)
            null_dc[p] = dc_p[0]
        null_d_max = np.max(np.abs(null_dc), axis=(1, 2))
        depth_p_fwe = np.zeros((trial_fc.n_depths, trial_fc.n_depths), dtype=np.float64)
        for d1 in range(trial_fc.n_depths):
            for d2 in range(trial_fc.n_depths):
                ge = int((null_d_max >= abs(depth_delta[d1, d2])).sum())
                depth_p_fwe[d1, d2] = (ge + 1.0) / float(n_perm + 1)

    return TaskFCContrastResult(
        cond_a=contrast.label,
        cond_b=cond_b_name,
        perm_mode=perm_mode,
        n_perm=n_perm,
        n_nodes=n_nodes,
        node_names=trial_fc.node_names,
        evoked_removed=trial_fc.evoked_removed,
        weight_overlap_frac=0.0,
        fc_a=fc_a_mat,
        fc_b=fc_b_mat,
        delta_z=delta_z_mat,
        z_score=z_score_mat,
        p_uncorr=p_uncorr_mat,
        p_fwe=p_fwe_mat,
        q_fdr=q_fdr_mat,
        null_max_abs=null_max_abs,
        null_nbs_max_extent=null_nbs_max,
        nbs_thresh=nbs_thresh,
        nbs_components=obs_comps,
        nbs_sig_mask=nbs_sig_mask,
        n_depths=trial_fc.n_depths,
        depth_delta_z=depth_delta,
        depth_p_fwe=depth_p_fwe,
    )


# ---------------------------------------------------------------------------
# Shared CLI argument registration & contrast runner (used by ffs_fc & ffs_dynaica)
# ---------------------------------------------------------------------------


def add_task_fc_args(
    parser,
    *,
    include_weight_corr: bool = True,
    include_seed: bool = False,
):
    """Register task-weighted FC & within-subject permutation flags on an argument parser."""
    task = parser.add_argument_group("Task-weighted FC & within-subject permutation")
    task.add_argument(
        "-events",
        nargs="+",
        default=None,
        metavar="TSV",
        help="BIDS events.tsv file(s), one per run, for task-weighted FC & permutation testing.",
    )
    if include_weight_corr:
        task.add_argument(
            "-weight_corr",
            nargs="+",
            default=None,
            metavar="FILE",
            help="Custom per-TR weight file(s) (.1D/.tsv/.npy, shape T x C), one per run, instead of -events.",
        )
    task.add_argument(
        "-contrast",
        nargs="+",
        default=None,
        metavar="COND",
        help="Simple condition contrast: '-contrast A B' (A minus B) or '-contrast A' (A minus rest). "
        "With -weight_corr, pass 1-based column indices (e.g. '-contrast 1 2').",
    )
    task.add_argument(
        "-contrasts_toml",
        default=None,
        metavar="TOML",
        help="ffs_reml-style [[contrasts]] TOML file (supports wildcards, ALLOTHERS, balance).",
    )
    task.add_argument(
        "-contrast_sym",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="Inline ffs_reml symbolic contrast(s), e.g. 'stim_vs_nostim: +1*stim__* -1*nostim__*'.",
    )
    task.add_argument(
        "-run_groups",
        nargs="+",
        default=None,
        metavar="GROUP",
        help="Optional per-run group label (e.g. 'stim stim stim nostim nostim nostim'); "
        "prefixes trial labels as '<group>__<condition>' for TOML contrasts.",
    )
    task.add_argument(
        "-single_trial",
        action="store_true",
        default=False,
        help="Extract per-trial connectivity vectors (*_trial_fc.npy + *_trials.tsv) and test "
        "TOML/symbolic contrasts at the trial level (automatic when -contrasts_toml/-contrast_sym is given).",
    )
    task.add_argument(
        "-weight_mode",
        choices=("hrf", "block"),
        default="hrf",
        help="How -events builds condition weights: hrf (canonical HRF >=0, default) or block (HRF-shifted boxcar).",
    )
    task.add_argument(
        "-keep_evoked",
        action="store_true",
        default=False,
        help="Keep mean evoked task response in the series (default: regress it out for background FC).",
    )
    task.add_argument(
        "-n_perm",
        type=int,
        default=2000,
        help="Number of within-subject permutations for task-weighted FC (default: 2000).",
    )
    task.add_argument(
        "-perm_mode",
        choices=("auto", "block", "shift", "run"),
        default="auto",
        help="Within-subject null: auto (default), block (trial/block labels), shift (circular within-run), or run (sign-flip).",
    )
    task.add_argument(
        "-min_shift_s",
        type=float,
        default=15.0,
        help="Minimum circular shift (seconds) for -perm_mode shift (default: 15.0).",
    )
    task.add_argument(
        "-nbs_thresh",
        type=float,
        default=2.5,
        help="Primary |z| threshold for NBS connected-component FWE (default: 2.5).",
    )
    task.add_argument(
        "-alpha",
        type=float,
        default=0.05,
        help="Significance level for FWE / NBS reporting (default: 0.05).",
    )
    if include_seed:
        task.add_argument(
            "-seed",
            type=int,
            default=42,
            help="Random seed for permutation testing (default: 42).",
        )
    return task


def run_task_fc_contrasts(
    args,
    sessions: list[np.ndarray],
    *,
    tr: float,
    node_names: list[str],
    prefix: str,
    device: torch.device,
    n_depths: int = 1,
    keep_by_run: list[np.ndarray] | None = None,
    weight_mats_by_run: list[np.ndarray] | None = None,
    want_plot: bool = True,
    verbose: bool = True,
) -> list[str]:
    """Run task-weighted / single-trial FC contrasts & write standard outputs.

    Shared by ``ffs_fc`` and ``ffs_dynaica``. ``sessions`` must have original per-run
    lengths ``(N, T_r)``; when TRs are censored, pass ``keep_by_run`` (boolean masks
    of length ``T_r``) so censored TRs get zero weight.
    """
    import json

    written: list[str] = []
    want_single_trial = bool(
        args.single_trial or args.contrasts_toml or args.contrast_sym or args.run_groups
    )

    def _log(msg: str) -> None:
        if verbose:
            print(msg)

    def _save_contrast(
        t_res: TaskFCContrastResult, tag: str, extra_sum: dict | None = None
    ) -> None:
        tri_r, tri_c = np.triu_indices(t_res.n_nodes, k=1)
        c_npz: dict[str, np.ndarray] = {
            "fc_a": t_res.fc_a,
            "fc_b": t_res.fc_b,
            "delta_z": t_res.delta_z,
            "z_score": t_res.z_score,
            "p_uncorr": t_res.p_uncorr,
            "p_fwe": t_res.p_fwe,
            "q_fdr": t_res.q_fdr,
            "nbs_sig_mask": t_res.nbs_sig_mask,
            "null_max_abs": t_res.null_max_abs,
            "null_nbs_max_extent": t_res.null_nbs_max_extent,
        }
        if t_res.depth_delta_z is not None and t_res.depth_p_fwe is not None:
            c_npz["depth_delta_z"] = t_res.depth_delta_z
            c_npz["depth_p_fwe"] = t_res.depth_p_fwe
        npz_p = f"{prefix}_taskfc_{tag}.npz"
        np.savez(npz_p, **c_npz)
        written.append(npz_p)

        order = np.argsort(-np.abs(t_res.z_score[tri_r, tri_c]))
        tsv_p = f"{prefix}_taskfc_{tag}_edges.tsv"
        with open(tsv_p, "w") as fh:
            fh.write("node_i\tnode_j\tdelta_z\tz_score\tp_uncorr\tp_fwe\tq_fdr\tnbs_sig\n")
            for idx_e in order:
                i, j = int(tri_r[idx_e]), int(tri_c[idx_e])
                fh.write(
                    f"{t_res.node_names[i]}\t{t_res.node_names[j]}\t"
                    f"{t_res.delta_z[i, j]:.5f}\t{t_res.z_score[i, j]:.4f}\t"
                    f"{t_res.p_uncorr[i, j]:.6f}\t{t_res.p_fwe[i, j]:.6f}\t"
                    f"{t_res.q_fdr[i, j]:.6f}\t{int(t_res.nbs_sig_mask[i, j])}\n"
                )
        written.append(tsv_p)

        c_sum: dict = {
            "cond_a": t_res.cond_a,
            "cond_b": t_res.cond_b,
            "perm_mode": t_res.perm_mode,
            "n_perm": t_res.n_perm,
            "evoked_removed": t_res.evoked_removed,
            "weight_overlap_frac": round(t_res.weight_overlap_frac, 4),
            "n_sig_fwe": int((t_res.p_fwe[tri_r, tri_c] <= args.alpha).sum()),
            "n_sig_fdr": int((t_res.q_fdr[tri_r, tri_c] <= args.alpha).sum()),
            "n_sig_nbs": int(t_res.nbs_sig_mask[tri_r, tri_c].sum()),
            "nbs_components": t_res.nbs_components,
        }
        if extra_sum:
            c_sum.update(extra_sum)
        sum_p = f"{prefix}_taskfc_{tag}_summary.json"
        with open(sum_p, "w") as fh:
            json.dump(c_sum, fh, indent=2)
        written.append(sum_p)

        if want_plot:
            from fastfuncstuff.viz.dfc_plots import plot_task_fc_contrast

            p_c = str(plot_task_fc_contrast(t_res, f"{prefix}_taskfc_{tag}.png", alpha=args.alpha))
            written.append(p_c)
            _log(
                f"  Wrote contrast figure: {p_c} "
                f"(FWE={c_sum['n_sig_fwe']}, NBS={c_sum['n_sig_nbs']} edges)"
            )

    if want_single_trial:
        if not args.events:
            raise SystemExit("-single_trial / -contrasts_toml / -contrast_sym require -events")
        from fastfuncstuff.design.bids_events import parse_bids_events

        if len(args.events) != len(sessions):
            raise SystemExit(
                f"-events count ({len(args.events)}) must match -input run count ({len(sessions)})"
            )
        all_onsets, durations, cond_names = parse_bids_events(args.events)
        st_fc = extract_single_trial_fc(
            sessions,
            all_onsets,
            durations,
            cond_names,
            tr=tr,
            run_groups=args.run_groups,
            weight_mode=args.weight_mode,
            remove_evoked=not args.keep_evoked,
            keep_by_run=keep_by_run,
            node_names=node_names,
            n_depths=n_depths,
            device=device,
        )
        npy_p = f"{prefix}_trial_fc.npy"
        np.save(npy_p, st_fc.trial_edges)
        written.append(npy_p)
        trials_p = f"{prefix}_trials.tsv"
        with open(trials_p, "w") as fh:
            fh.write("trial_idx\trun\trun_group\tcondition\tfull_label\tonset_s\tduration_s\n")
            for row in st_fc.trials:
                fh.write(
                    f"{row['trial_idx']}\t{row['run']}\t{row['run_group']}\t"
                    f"{row['condition']}\t{row['full_label']}\t{row['onset']:.4f}\t{row['duration']:.4f}\n"
                )
        written.append(trials_p)
        _log(
            f"  Wrote single-trial FC: {npy_p} "
            f"({st_fc.trial_edges.shape[0]} trials x {st_fc.trial_edges.shape[1]} edges), "
            f"labels={st_fc.labels}"
        )

        specs = parse_fc_contrasts(
            toml_path=args.contrasts_toml,
            sym_specs=args.contrast_sym,
        )
        for c_spec in specs:
            _log(
                f"  Testing contrast '{c_spec.label}' ({c_spec.sym}) with {args.n_perm} permutations..."
            )
            t_res = single_trial_fc_permutation_test(
                st_fc,
                c_spec,
                n_perm=args.n_perm,
                nbs_thresh=args.nbs_thresh,
                alpha=args.alpha,
                seed=args.seed,
                device=device,
            )
            if t_res.perm_mode == "trial_across_runs":
                _log(
                    f"  Note: '{c_spec.label}' contrasts run-nested groups; permuting trials across runs "
                    "(within-session trial-exchangeable null)."
                )
            tag = c_spec.label.replace(" ", "_")
            _save_contrast(
                t_res,
                tag,
                extra_sum={
                    "label": c_spec.label,
                    "sym": c_spec.sym,
                    "n_trials": int(st_fc.trial_edges.shape[0]),
                },
            )
        return written

    # Condition-level or weight-column contrast.
    run_lengths = [int(s.shape[1]) for s in sessions]
    evoked_by_run: list[np.ndarray] | None = None

    if args.events:
        from fastfuncstuff.design.bids_events import parse_bids_events

        if len(args.events) != len(sessions):
            raise SystemExit(
                f"-events count ({len(args.events)}) must match -input run count ({len(sessions)})"
            )
        all_onsets, durations, cond_names = parse_bids_events(args.events)
        weights_by_cond, evoked_by_run = build_condition_weights_from_events(
            all_onsets,
            durations,
            cond_names,
            run_lengths,
            tr=tr,
            weight_mode=args.weight_mode,
        )
        if args.contrast:
            cond_a = args.contrast[0]
            cond_b = args.contrast[1] if len(args.contrast) > 1 else None
        else:
            cond_a = cond_names[0]
            cond_b = cond_names[1] if len(cond_names) > 1 else None
        if cond_a not in weights_by_cond:
            raise SystemExit(f"Condition {cond_a!r} not in events ({cond_names})")
        if cond_b is not None and cond_b not in weights_by_cond:
            raise SystemExit(f"Condition {cond_b!r} not in events ({cond_names})")
        wa_runs = weights_by_cond[cond_a]
        wb_runs = weights_by_cond[cond_b] if cond_b is not None else None
    elif weight_mats_by_run is not None:
        n_cols = weight_mats_by_run[0].shape[1]
        c_a = int(args.contrast[0]) - 1 if args.contrast else 0
        c_b = (
            int(args.contrast[1]) - 1
            if (args.contrast and len(args.contrast) > 1)
            else (1 if n_cols > 1 else None)
        )
        cond_a = f"col{c_a + 1}"
        cond_b = f"col{c_b + 1}" if c_b is not None else None
        wa_runs = [m[:, c_a] for m in weight_mats_by_run]
        wb_runs = [m[:, c_b] for m in weight_mats_by_run] if c_b is not None else None
    else:
        return written

    # Slice to kept TRs when censored.
    work_sessions = sessions
    if keep_by_run is not None:
        work_sessions = [s[:, k_r] for s, k_r in zip(sessions, keep_by_run, strict=True)]
        wa_runs = [w[k_r] for w, k_r in zip(wa_runs, keep_by_run, strict=True)]
        if wb_runs is not None:
            wb_runs = [w[k_r] for w, k_r in zip(wb_runs, keep_by_run, strict=True)]
        if evoked_by_run is not None:
            evoked_by_run = [ev[k_r] for ev, k_r in zip(evoked_by_run, keep_by_run, strict=True)]

    _log(
        f"  Running task-weighted FC contrast ({cond_a} vs {cond_b or 'rest'}, "
        f"perm_mode={args.perm_mode}, n_perm={args.n_perm})..."
    )
    t_res = task_fc_permutation_test(
        work_sessions,
        wa_runs,
        wb_runs,
        cond_a=cond_a,
        cond_b=cond_b,
        evoked_by_run=evoked_by_run,
        remove_evoked=not args.keep_evoked,
        perm_mode=args.perm_mode,
        n_perm=args.n_perm,
        min_shift_s=args.min_shift_s,
        nbs_thresh=args.nbs_thresh,
        alpha=args.alpha,
        tr=tr,
        node_names=node_names,
        n_depths=n_depths,
        seed=args.seed,
        device=device,
    )
    if t_res.weight_overlap_frac > 0.35:
        _log(
            f"  ⚠  High HRF weight overlap ({t_res.weight_overlap_frac:.2f}) between {cond_a} "
            f"and {cond_b or 'rest'}; fast event-related designs have less contrast power than block designs."
        )
    tag = f"{cond_a}_vs_{cond_b or 'rest'}".replace(" ", "_")
    _save_contrast(t_res, tag)
    return written
