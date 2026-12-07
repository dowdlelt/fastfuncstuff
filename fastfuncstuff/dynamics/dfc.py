"""Dynamic functional connectivity: sliding-window dFC/dFNC and GPU LEiDA (``ffs_dynaica``).

Provides two complementary dynamic-FC engines sharing one state-clustering,
kinetics, FCD, and laminar-depth summary pipeline:

1. **Sliding-window dFC / dFNC** (Allen et al. 2014 / GIFT): GPU-batched
   tapered sliding-window correlation (with optional Ledoit-Wolf shrinkage or
   partial correlation), clustered via k-means (L1/L2/cosine) with automatic
   ``K`` selection and optional ICA/PCA meta-state decomposition.
2. **LEiDA** (Cabral et al. 2017): instantaneous Hilbert phase coherence
   ``P_ij(t) = cos(theta_i(t) - theta_j(t))`` solved via an **exact rank-2
   closed-form eigendecomposition** (``O(N T)`` instead of ``O(N^3 T)``),
   matching ``pyleida``'s leading eigenvectors and sign convention while
   scaling effortlessly to thousands of parcels or whole-cortex vertices.

State kinetics (fractional occupancy, mean lifetime, dwell-time distributions,
empirical transition matrices, effective state count) are computed directly via
:mod:`fastfuncstuff.dynamics.states`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.connectivity.edge import rss as compute_edge_rss
from fastfuncstuff.connectivity.edge import zscore_rows
from fastfuncstuff.dynamics.hilbert import _tukey_window, instantaneous_phase
from fastfuncstuff.dynamics.states import (
    dwell_times,
    effective_state_count,
    empirical_transition_matrix,
    fractional_occupancy,
    mean_lifetime,
)
from fastfuncstuff.utils import linalg_device


@dataclass
class DynamicFCResult:
    """Unified output of sliding-window dFC or LEiDA state analysis."""

    method: str  # "window" or "leida"
    n_nodes: int
    n_states: int
    tr: float
    node_names: list[str]
    # Per-state symmetric FC / phase-coherence matrices (K, N, N).
    state_matrices: np.ndarray
    # Cluster centroids in feature space: (K, E) for window, (K, N) for leida.
    state_vectors: np.ndarray
    # Per-run state assignments, each (W_r,) int64 in 0..K-1.
    run_labels: list[np.ndarray]
    # Per-run window-center TR index (float64), each (W_r,).
    run_centers_tr: list[np.ndarray]
    # Per-run co-fluctuation RSS trace, each (T_r,).
    run_rss: list[np.ndarray]
    # Time-by-time FCD similarity matrix (W_tot, W_tot).
    fcd_matrix: np.ndarray
    # Concatenated feature vectors (W_tot, F) for trajectory / movie rendering.
    features: np.ndarray
    # Group-level kinetics (reusing dynamics.states).
    occupancy: np.ndarray  # (K,)
    mean_lifetime_s: np.ndarray  # (K,)
    dwell_distributions_s: list[np.ndarray]  # length K
    transition_matrix: np.ndarray  # (K, K)
    effective_states: float
    # Per-run kinetics.
    run_occupancy: list[np.ndarray]
    run_mean_lifetime_s: list[np.ndarray]
    # K-selection diagnostics: {k: {"inertia": ..., "silhouette": ...}}.
    k_metrics: dict[int, dict[str, float]] = field(default_factory=dict)
    # Optional laminar depth x depth coupling (K, D, D) when nodes are ROI x D.
    n_depths: int = 1
    depth_coupling: np.ndarray | None = None
    depth_inter_intra_ratio: np.ndarray | None = None


def make_window_weights(
    window_len: int,
    *,
    taper: str = "gaussian",
    sigma: float | None = None,
) -> np.ndarray:
    """Normalized positive window weights summing to 1.0 (length ``window_len``)."""
    if window_len < 3:
        raise ValueError(f"window_len must be >= 3, got {window_len}")
    taper = taper.lower()
    if taper == "rect":
        w = np.ones(window_len, dtype=np.float64)
    elif taper == "hann":
        w = np.hanning(window_len + 2)[1:-1]
    elif taper == "tukey":
        w = _tukey_window(window_len, alpha=0.5)
    elif taper == "gaussian":
        # Allen et al. (2014) tapered window: boxcar convolved with Gaussian(sigma).
        sig = float(sigma) if sigma is not None else max(window_len / 6.0, 1.0)
        half = int(np.ceil(3.0 * sig))
        grid = np.arange(-half, half + 1, dtype=np.float64)
        kern = np.exp(-0.5 * (grid / max(sig, 1e-6)) ** 2)
        kern /= kern.sum()
        # Convolve a slightly narrower boxcar so tails taper smoothly inside window_len.
        inner = max(window_len - 2 * half, 1)
        box = np.ones(inner, dtype=np.float64)
        w = np.convolve(box, kern, mode="full")
        if w.size > window_len:
            start = (w.size - window_len) // 2
            w = w[start : start + window_len]
        elif w.size < window_len:
            # Pure Gaussian fallback when window_len is very short.
            idx = np.linspace(-2.0, 2.0, window_len, dtype=np.float64)
            w = np.exp(-0.5 * idx * idx)
    else:
        raise ValueError(f"Unknown taper {taper!r}; choose gaussian, tukey, hann, or rect")
    w = np.maximum(w, 0.0)
    return w / float(w.sum())


def sliding_window_fc(
    sessions: list[Tensor | np.ndarray],
    *,
    window_len: int = 30,
    step: int = 1,
    taper: str = "gaussian",
    sigma: float | None = None,
    shrink_lw: float = 0.0,
    metric: str = "corr",
    device: torch.device | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Compute GPU-batched tapered sliding-window FC matrices per run.

    Parameters
    ----------
    sessions : list of ``(N, T_r)`` arrays
        Cleaned ROI or ICA-component time series per run.
    window_len : int, default 30
        Window length in TRs.
    step : int, default 1
        Stride between consecutive windows in TRs.
    taper : str, default "gaussian"
        Window taper: ``gaussian``, ``tukey``, ``hann``, or ``rect``.
    shrink_lw : float, default 0.0
        Optional shrinkage ``alpha in [0, 1)`` toward identity ``(1-a)R + a I``.
        Set ``-1.0`` for automatic analytical Ledoit-Wolf shrinkage per window.
    metric : str, default "corr"
        ``corr`` (Pearson r), ``fisherz`` (atanh(r)), or ``partial`` (shrunk precision).

    Returns
    -------
    run_matrices : list of ``(W_r, N, N)`` float32
    run_edges : list of ``(W_r, E)`` float32 (upper triangle ``k=1``)
    run_centers : list of ``(W_r,)`` float64 window-centre TR indices
    """
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    if metric not in ("corr", "fisherz", "partial"):
        raise ValueError(f"metric must be 'corr', 'fisherz', or 'partial', got {metric!r}")

    dev = device or torch.device("cpu")
    w_np = make_window_weights(window_len, taper=taper, sigma=sigma)
    w_t = torch.as_tensor(w_np, device=dev, dtype=torch.float32)  # (L,)
    sqrt_w = torch.sqrt(w_t)  # (L,)

    run_mats: list[np.ndarray] = []
    run_edges: list[np.ndarray] = []
    run_centers: list[np.ndarray] = []

    for sess in sessions:
        x = torch.as_tensor(sess, device=dev, dtype=torch.float32)  # (N, T)
        if x.ndim != 2:
            raise ValueError(f"Expected 2-D (N, T) session, got {tuple(x.shape)}")
        n_nodes, n_t = int(x.shape[0]), int(x.shape[1])
        if n_t < window_len:
            raise ValueError(f"Session length {n_t} is shorter than window_len={window_len}")

        # Unfold -> (N, W, L) -> permute to (W, N, L).
        windows = x.unfold(1, window_len, step).permute(1, 0, 2).contiguous()  # (W, N, L)
        n_win = int(windows.shape[0])

        # Weighted mean and weighted covariance per window.
        mu = torch.sum(windows * w_t.view(1, 1, -1), dim=2, keepdim=True)
        xc = (windows - mu) * sqrt_w.view(1, 1, -1)
        cov = torch.bmm(xc, xc.transpose(1, 2))  # (W, N, N)

        diag = torch.diagonal(cov, dim1=1, dim2=2).clamp_min(1e-12)
        inv_sd = torch.rsqrt(diag)
        corr = cov * inv_sd.unsqueeze(2) * inv_sd.unsqueeze(1)
        corr = corr.clamp(-1.0, 1.0)

        # Enforce exact 1.0 on diagonal (guarding constant-in-window nodes).
        eye = torch.eye(n_nodes, device=dev, dtype=torch.float32).unsqueeze(0)
        corr = corr * (1.0 - eye) + eye

        if shrink_lw != 0.0:
            if shrink_lw < 0.0:
                # Analytical Oracle Approximating Shrinkage (OAS) per window.
                tr_r2 = torch.sum(corr * corr, dim=(1, 2))  # (W,)
                p = float(n_nodes)
                n_eff = 1.0 / float(np.sum(w_np * w_np))
                num = (1.0 - 2.0 / p) * tr_r2 + p * p
                den = (n_eff + 1.0 - 2.0 / p) * (tr_r2 - p)
                alpha = torch.clamp(num / den.clamp_min(1e-12), 0.0, 1.0).view(-1, 1, 1)
            else:
                alpha = float(min(max(shrink_lw, 0.0), 0.99))
            corr = (1.0 - alpha) * corr + alpha * eye

        if metric == "partial":
            lin_dev = linalg_device(dev)
            c64 = corr.to(lin_dev).to(torch.float64)
            # Small ridge floor guarantees invertibility even if shrink_lw == 0.
            reg = 1e-4 * torch.eye(n_nodes, device=lin_dev, dtype=torch.float64).unsqueeze(0)
            prec = plinalg.inv(c64 + reg)
            p_diag = torch.diagonal(prec, dim1=1, dim2=2).clamp_min(1e-12)
            p_inv = torch.rsqrt(p_diag)
            pcorr = -prec * p_inv.unsqueeze(2) * p_inv.unsqueeze(1)
            eye64 = torch.eye(n_nodes, device=lin_dev, dtype=torch.float64).unsqueeze(0)
            pcorr = (pcorr * (1.0 - eye64) + eye64).clamp(-1.0, 1.0)
            mats = pcorr.to(torch.float32).cpu().numpy()
        elif metric == "fisherz":
            mats = torch.atanh(corr.clamp(-0.9999, 0.9999)).cpu().numpy()
        else:
            mats = corr.cpu().numpy()

        tri_r, tri_c = np.triu_indices(n_nodes, k=1)
        edges = mats[:, tri_r, tri_c].astype(np.float32, copy=False)
        starts = np.arange(n_win, dtype=np.float64) * step
        centers = starts + 0.5 * (window_len - 1)

        run_mats.append(mats.astype(np.float32, copy=False))
        run_edges.append(edges)
        run_centers.append(centers)

    return run_mats, run_edges, run_centers


def leida_eigenvectors(
    sessions: list[Tensor | np.ndarray],
    *,
    trim_edges: int = 1,
    taper_frac: float = 0.0,
    device: torch.device | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract LEiDA leading eigenvectors in ``O(N T)`` via exact rank-2 eigensolve.

    At each timepoint ``t``, the instantaneous phase-coherence matrix
    ``P_ij(t) = cos(theta_i(t) - theta_j(t)) = c_i c_j + s_i s_j = U U^T``
    where ``U = [cos(theta), sin(theta)]`` has rank at most 2. Solving the
    2 x 2 Gram matrix ``U^T U`` yields the exact leading eigenvector of ``P(t)``
    without ever materializing the ``N x N`` matrix.

    Applies Cabral's majority-negative sign convention (matching ``pyleida``).

    Returns
    -------
    run_eigs : list of ``(T_kept, N)`` float32 leading eigenvectors
    run_centers : list of ``(T_kept,)`` float64 TR indices
    """
    dev = device or torch.device("cpu")
    run_eigs: list[np.ndarray] = []
    run_centers: list[np.ndarray] = []

    for sess in sessions:
        x = torch.as_tensor(sess, device=dev, dtype=torch.float64)  # (N, T)
        if x.ndim != 2:
            raise ValueError(f"Expected 2-D (N, T) session, got {tuple(x.shape)}")

        phase = instantaneous_phase(x, dim=1, trim_edges=trim_edges, taper_frac=taper_frac)
        t_kept = int(phase.shape[1])

        c = torch.cos(phase)  # (N, T_kept)
        s = torch.sin(phase)  # (N, T_kept)

        # 2x2 Gram matrix M(t) = [[a, b], [b, d]] per TR.
        a = (c * c).sum(dim=0)  # (T_kept,)
        b = (c * s).sum(dim=0)
        d = (s * s).sum(dim=0)

        # Closed-form largest eigenvalue and eigenvector of 2x2 symmetric M(t).
        diff = a - d
        disc = torch.sqrt(diff * diff + 4.0 * b * b)
        lam1 = 0.5 * (a + d + disc)

        # Robust eigenvector [qx, qy] avoiding cancellation when b ~ 0.
        use_first = a >= d
        qx = torch.where(use_first, lam1 - d, b)
        qy = torch.where(use_first, b, lam1 - a)
        # Degenerate isotropic case (a == d and b == 0): pick [1, 0].
        q_norm = torch.sqrt(qx * qx + qy * qy)
        qx = torch.where(q_norm > 1e-15, qx / q_norm.clamp_min(1e-15), torch.ones_like(qx))
        qy = torch.where(q_norm > 1e-15, qy / q_norm.clamp_min(1e-15), torch.zeros_like(qy))

        # Lift back to N-dimensional leading eigenvector v1(t) = qx*c + qy*s, unit norm.
        v1 = c * qx.unsqueeze(0) + s * qy.unsqueeze(0)  # (N, T_kept)
        v_norm = torch.linalg.norm(v1, dim=0, keepdim=True).clamp_min(1e-15)
        v1 = v1 / v_norm  # (N, T_kept)

        # Cabral / pyleida sign convention: majority of entries negative.
        pos = v1 > 0
        pos_frac = pos.to(torch.float64).mean(dim=0)
        pos_sum = torch.where(pos, v1, torch.zeros_like(v1)).sum(dim=0)
        neg_sum = torch.where(v1 < 0, -v1, torch.zeros_like(v1)).sum(dim=0)
        flip = (pos_frac > 0.5) | ((pos_frac == 0.5) & (pos_sum > neg_sum))
        v1 = torch.where(flip.unsqueeze(0), -v1, v1)

        eigs_tn = v1.T.to(torch.float32).cpu().numpy()  # (T_kept, N)
        centers = np.arange(trim_edges, trim_edges + t_kept, dtype=np.float64)
        run_eigs.append(eigs_tn)
        run_centers.append(centers)

    return run_eigs, run_centers


def _pairwise_distances(a: Tensor, b: Tensor, distance: str) -> Tensor:
    """Pairwise distances ``(M, K)`` between rows of ``a (M, F)`` and ``b (K, F)``."""
    if distance == "euclidean":
        return torch.cdist(a, b, p=2.0) ** 2
    if distance == "l1":
        return torch.cdist(a, b, p=1.0)
    if distance == "cosine":
        an = a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)
        bn = b / b.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return (1.0 - an @ bn.T).clamp_min(0.0)
    raise ValueError(f"Unknown distance {distance!r}; choose euclidean, l1, or cosine")


def kmeans_gpu(
    features: np.ndarray | Tensor,
    k: int,
    *,
    distance: str = "euclidean",
    n_init: int = 20,
    max_iter: int = 100,
    tol: float = 1e-5,
    seed: int = 42,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic GPU/CPU k-means++ supporting euclidean, l1, and cosine distance.

    Returns ``(labels (M,), centroids (K, F), best_inertia)``.
    """
    dev = device or torch.device("cpu")
    x = torch.as_tensor(features, device=dev, dtype=torch.float32)
    n_samples = int(x.shape[0])
    if k < 1 or k > n_samples:
        raise ValueError(f"k={k} out of range for {n_samples} samples")

    rng = np.random.default_rng(seed)
    best_inertia = float("inf")
    best_labels: Tensor | None = None
    best_centroids: Tensor | None = None

    for _ in range(max(n_init, 1)):
        # k-means++ seeding.
        first = int(rng.integers(0, n_samples))
        chosen = [first]
        centroids = x[first : first + 1].clone()
        min_d = _pairwise_distances(x, centroids, distance).squeeze(1)
        for _ in range(1, k):
            probs = min_d.detach().cpu().numpy().astype(np.float64)
            probs = np.maximum(probs, 0.0)
            total = probs.sum()
            if total <= 1e-15 or not np.isfinite(total):
                nxt = int(rng.integers(0, n_samples))
            else:
                nxt = int(rng.choice(n_samples, p=probs / total))
            chosen.append(nxt)
            d_new = _pairwise_distances(x, x[nxt : nxt + 1], distance).squeeze(1)
            min_d = torch.minimum(min_d, d_new)
        centroids = x[chosen].clone()

        labels = torch.zeros(n_samples, device=dev, dtype=torch.long)
        for _ in range(max_iter):
            dists = _pairwise_distances(x, centroids, distance)
            new_labels = torch.argmin(dists, dim=1)
            new_centroids = centroids.clone()
            for ci in range(k):
                mask = new_labels == ci
                if mask.any():
                    pts = x[mask]
                    if distance == "l1":
                        new_centroids[ci] = pts.median(dim=0).values
                    elif distance == "cosine":
                        c_mean = pts.mean(dim=0)
                        new_centroids[ci] = c_mean / c_mean.norm().clamp_min(1e-12)
                    else:
                        new_centroids[ci] = pts.mean(dim=0)
                else:
                    # Re-seed empty cluster to farthest point.
                    far = int(torch.argmax(dists.min(dim=1).values).item())
                    new_centroids[ci] = x[far]

            shift = float(torch.linalg.norm(new_centroids - centroids).item())
            centroids = new_centroids
            if torch.equal(new_labels, labels) and shift < tol:
                break
            labels = new_labels

        final_d = _pairwise_distances(x, centroids, distance)
        inertia = float(final_d[torch.arange(n_samples, device=dev), labels].sum().item())
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.clone()
            best_centroids = centroids.clone()

    assert best_labels is not None and best_centroids is not None
    # Sort states by descending occupancy for reproducible state numbering.
    labels_np = best_labels.cpu().numpy().astype(np.int64)
    centroids_np = best_centroids.cpu().numpy().astype(np.float32)
    counts = np.bincount(labels_np, minlength=k)
    order = np.argsort(-counts, kind="stable")
    inv_order = np.empty(k, dtype=np.int64)
    inv_order[order] = np.arange(k, dtype=np.int64)
    return inv_order[labels_np], centroids_np[order], best_inertia


def silhouette_score_gpu(
    features: np.ndarray | Tensor,
    labels: np.ndarray,
    *,
    distance: str = "euclidean",
    max_samples: int = 2000,
    device: torch.device | None = None,
) -> float:
    """Mean silhouette score (subsampled cleanly if ``M > max_samples``)."""
    n_samples = int(len(labels))
    unique = np.unique(labels)
    if unique.size < 2 or unique.size >= n_samples:
        return 0.0

    if n_samples > max_samples:
        idx = np.linspace(0, n_samples - 1, max_samples, dtype=np.int64)
        feats = features[idx]
        labs = labels[idx]
    else:
        feats = features
        labs = labels

    dev = device or torch.device("cpu")
    x = torch.as_tensor(feats, device=dev, dtype=torch.float32)
    if distance == "euclidean":
        dmat = torch.cdist(x, x, p=2.0)
    elif distance == "l1":
        dmat = torch.cdist(x, x, p=1.0)
    else:
        xn = x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
        dmat = (1.0 - xn @ xn.T).clamp_min(0.0)

    d_np = dmat.cpu().numpy()
    m = len(labs)
    sil = np.zeros(m, dtype=np.float64)
    for i in range(m):
        c = labs[i]
        same = labs == c
        n_same = int(same.sum()) - 1
        a_i = float(d_np[i, same].sum() / n_same) if n_same > 0 else 0.0
        b_i = float("inf")
        for other in unique:
            if other == c:
                continue
            omask = labs == other
            if np.any(omask):
                b_i = min(b_i, float(d_np[i, omask].mean()))
        denom = max(a_i, b_i)
        sil[i] = (b_i - a_i) / denom if denom > 1e-12 and np.isfinite(b_i) else 0.0
    return float(sil.mean())


def compute_fcd_matrix(
    features: np.ndarray | Tensor,
    *,
    metric: str = "pearson",
    device: torch.device | None = None,
) -> np.ndarray:
    """Time-by-time Functional Connectivity Dynamics (FCD) similarity matrix ``(W, W)``."""
    dev = device or torch.device("cpu")
    x = torch.as_tensor(features, device=dev, dtype=torch.float32)
    if metric == "pearson":
        x = x - x.mean(dim=1, keepdim=True)
    elif metric != "cosine":
        raise ValueError(f"FCD metric must be 'pearson' or 'cosine', got {metric!r}")
    norm = x.norm(dim=1, keepdim=True).clamp_min(1e-12)
    xn = x / norm
    fcd = (xn @ xn.T).clamp(-1.0, 1.0)
    return fcd.cpu().numpy().astype(np.float32)


def compute_laminar_state_coupling(
    state_matrices: np.ndarray,
    n_depths: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Summarize ``(K, N_roi*D, N_roi*D)`` state matrices into ``(K, D, D)`` depth coupling.

    Assumes node ordering is ROI-major: node ``r * D + d`` is ROI ``r`` at depth ``d``.
    Returns ``(depth_coupling (K, D, D), inter_intra_ratio (K,))``.
    """
    k, n, _ = state_matrices.shape
    if n_depths < 2 or n % n_depths != 0:
        raise ValueError(f"Cannot fold N={n} nodes into n_depths={n_depths}")
    n_roi = n // n_depths
    # Reshape to (K, R, D, R, D).
    folded = state_matrices.reshape(k, n_roi, n_depths, n_roi, n_depths)
    # Exclude self-ROI diagonal (r1 == r2) so coupling reflects inter-regional depth FC.
    off_mask = ~np.eye(n_roi, dtype=bool)
    depth_mat = np.zeros((k, n_depths, n_depths), dtype=np.float64)
    inter_intra = np.zeros(k, dtype=np.float64)
    for ci in range(k):
        for d1 in range(n_depths):
            for d2 in range(n_depths):
                block = folded[ci, :, d1, :, d2]
                vals = block[off_mask] if n_roi > 1 else block.ravel()
                depth_mat[ci, d1, d2] = float(np.mean(vals))
        diag_mean = float(np.mean(np.abs(np.diag(depth_mat[ci]))))
        off_d = ~np.eye(n_depths, dtype=bool)
        off_mean = float(np.mean(np.abs(depth_mat[ci][off_d])))
        inter_intra[ci] = off_mean / max(diag_mean, 1e-8)
    return depth_mat, inter_intra


def _edges_to_symmetric(edges: np.ndarray, n_nodes: int) -> np.ndarray:
    """Unpack ``(K, E)`` upper-triangle vectors into ``(K, N, N)`` symmetric matrices."""
    k = edges.shape[0]
    mats = np.zeros((k, n_nodes, n_nodes), dtype=np.float32)
    tri_r, tri_c = np.triu_indices(n_nodes, k=1)
    for ci in range(k):
        m = np.eye(n_nodes, dtype=np.float32)
        m[tri_r, tri_c] = edges[ci]
        m[tri_c, tri_r] = edges[ci]
        mats[ci] = m
    return mats


def fit_dynamic_fc(
    sessions: list[Tensor | np.ndarray],
    *,
    method: str = "window",
    n_states: int | str = 4,
    k_range: tuple[int, int] = (2, 8),
    window_len: int = 30,
    step: int = 1,
    taper: str = "gaussian",
    sigma: float | None = None,
    shrink_lw: float = 0.0,
    metric: str = "corr",
    distance: str | None = None,
    trim_edges: int = 1,
    n_init: int = 20,
    seed: int = 42,
    tr: float = 1.0,
    node_names: list[str] | None = None,
    n_depths: int = 1,
    device: torch.device | None = None,
) -> DynamicFCResult:
    """End-to-end dynamic FC state discovery via sliding-window dFC or LEiDA."""
    if method not in ("window", "leida"):
        raise ValueError(f"method must be 'window' or 'leida', got {method!r}")
    if not sessions:
        raise ValueError("sessions must be a non-empty list of (N, T) arrays")

    dev = device or torch.device("cpu")
    n_nodes = int(np.asarray(sessions[0]).shape[0])
    names = node_names if node_names is not None else [f"node_{i + 1}" for i in range(n_nodes)]

    # Co-fluctuation RSS trace per run (reuses connectivity/edge.py).
    run_rss: list[np.ndarray] = []
    for sess in sessions:
        z = zscore_rows(torch.as_tensor(sess, device=dev, dtype=torch.float32))
        run_rss.append(compute_edge_rss(z).astype(np.float32))

    if method == "window":
        _, run_feats, run_centers = sliding_window_fc(
            sessions,
            window_len=window_len,
            step=step,
            taper=taper,
            sigma=sigma,
            shrink_lw=shrink_lw,
            metric=metric,
            device=dev,
        )
        dist = distance or "l1"
        dt_step = float(tr) * float(step)
    else:
        run_feats, run_centers = leida_eigenvectors(sessions, trim_edges=trim_edges, device=dev)
        dist = distance or "euclidean"
        dt_step = float(tr)

    lengths = [int(f.shape[0]) for f in run_feats]
    all_feats = np.concatenate(run_feats, axis=0)  # (W_tot, F)
    w_tot = int(all_feats.shape[0])

    k_metrics: dict[int, dict[str, float]] = {}
    if isinstance(n_states, str):
        if n_states != "auto":
            raise ValueError(f"n_states must be an int or 'auto', got {n_states!r}")
        k_lo = max(2, int(k_range[0]))
        k_hi = min(int(k_range[1]), max(w_tot - 1, 2))
        best_k = k_lo
        best_sil = -2.0
        best_pack: tuple[np.ndarray, np.ndarray, float] | None = None
        for kc in range(k_lo, k_hi + 1):
            labs_c, cents_c, inert_c = kmeans_gpu(
                all_feats, kc, distance=dist, n_init=n_init, seed=seed, device=dev
            )
            sil_c = silhouette_score_gpu(all_feats, labs_c, distance=dist, device=dev)
            k_metrics[kc] = {"inertia": inert_c, "silhouette": sil_c}
            if sil_c > best_sil:
                best_sil = sil_c
                best_k = kc
                best_pack = (labs_c, cents_c, inert_c)
        assert best_pack is not None
        all_labels, centroids, _ = best_pack
        k_final = best_k
    else:
        k_final = int(n_states)
        all_labels, centroids, inert = kmeans_gpu(
            all_feats, k_final, distance=dist, n_init=n_init, seed=seed, device=dev
        )
        sil = silhouette_score_gpu(all_feats, all_labels, distance=dist, device=dev)
        k_metrics[k_final] = {"inertia": inert, "silhouette": sil}

    # Unpack labels per run.
    run_labels: list[np.ndarray] = []
    offset = 0
    for ln in lengths:
        run_labels.append(all_labels[offset : offset + ln])
        offset += ln

    # Build (K, N, N) state connectivity matrices.
    if method == "window":
        state_mats = _edges_to_symmetric(centroids, n_nodes)
    else:
        # Outer product v_k v_k^T of each LEiDA state centroid (matches pyleida centroid2matrix).
        state_mats = np.einsum("ki,kj->kij", centroids, centroids).astype(np.float32)

    # Kinetics via fastfuncstuff.dynamics.states (avoiding cross-run artificial transitions).
    occ = fractional_occupancy(all_labels, k_final)
    run_occ = [fractional_occupancy(rl, k_final) for rl in run_labels]
    run_lt = [mean_lifetime(rl, k_final, tr=dt_step) for rl in run_labels]

    # Pool dwell segments and transition counts cleanly across runs without bridging boundaries.
    pooled_dwells: list[list[np.ndarray]] = [[] for _ in range(k_final)]
    trans_counts = np.zeros((k_final, k_final), dtype=np.float64)
    for rl in run_labels:
        d_run = dwell_times(rl, k_final, tr=dt_step)
        for ci in range(k_final):
            if d_run[ci].size:
                pooled_dwells[ci].append(d_run[ci])
        for a, b in zip(rl[:-1], rl[1:], strict=True):
            trans_counts[a, b] += 1.0
    dwell_dists = [
        np.concatenate(parts) if parts else np.array([], dtype=np.float64)
        for parts in pooled_dwells
    ]
    mean_lt = np.array([float(d.mean()) if d.size else 0.0 for d in dwell_dists], dtype=np.float64)
    row_sums = trans_counts.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    trans_mat = trans_counts / row_sums
    if len(run_labels) == 1:
        trans_mat = empirical_transition_matrix(run_labels[0], k_final)

    eff_k = effective_state_count(occ)
    fcd = compute_fcd_matrix(
        all_feats, metric="pearson" if method == "window" else "cosine", device=dev
    )

    depth_coupling = None
    depth_ratio = None
    if n_depths > 1 and n_nodes % n_depths == 0:
        depth_coupling, depth_ratio = compute_laminar_state_coupling(state_mats, n_depths)

    return DynamicFCResult(
        method=method,
        n_nodes=n_nodes,
        n_states=k_final,
        tr=float(tr),
        node_names=names,
        state_matrices=state_mats,
        state_vectors=centroids,
        run_labels=run_labels,
        run_centers_tr=run_centers,
        run_rss=run_rss,
        fcd_matrix=fcd,
        features=all_feats,
        occupancy=occ,
        mean_lifetime_s=mean_lt,
        dwell_distributions_s=dwell_dists,
        transition_matrix=trans_mat,
        effective_states=eff_k,
        run_occupancy=run_occ,
        run_mean_lifetime_s=run_lt,
        k_metrics=k_metrics,
        n_depths=n_depths,
        depth_coupling=depth_coupling,
        depth_inter_intra_ratio=depth_ratio,
    )
