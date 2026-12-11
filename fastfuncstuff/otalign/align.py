"""Pairwise alignment, multi-subject barycenters, and CV evaluation for FUGW."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from tqdm.auto import tqdm

from fastfuncstuff.otalign.sinkhorn import (
    FUGWResult,
    TiledPlan,
    fugw_align,
    fugw_coarse_to_fine,
    tiled_plan_expected_distance,
)
from fastfuncstuff.otalign.spectral import (
    align_spectral_embeddings,
    compute_laplace_beltrami_eigenmodes,
    spectral_distance_embedding,
)


@dataclass
class OTAlignResult:
    """Result of pairwise subject alignment via :func:`align_subjects`."""

    plan: np.ndarray | None  # (N_s, N_t) dense plan, or None in implicit tiled mode
    aligned_features: np.ndarray  # (N_t, T) source transported into target space
    source_marginal: np.ndarray  # (N_s,) P 1
    target_marginal: np.ndarray  # (N_t,) P^T 1
    source_mass_ratio: np.ndarray  # (N_s,) (P 1) / a
    target_mass_ratio: np.ndarray  # (N_t,) (P^T 1) / b
    log2_area_ratio_source: np.ndarray  # (N_s,) log2((P 1) / a)
    log2_area_ratio_target: np.ndarray  # (N_t,) log2((P^T 1) / b)
    displacement_source: np.ndarray | None  # (N_s,) expected anatomical displacement
    displacement_target: np.ndarray | None  # (N_t,) expected anatomical displacement
    loss_history: list[float]
    alpha: float
    rho: float | None
    eps: float
    converged: bool
    tiled_plan: TiledPlan | None = None


@dataclass
class BarycenterResult:
    """Result of multi-subject functional-geometric barycenter estimation."""

    barycenter_features: np.ndarray  # (N_b, T)
    barycenter_geometry: np.ndarray | None  # (N_b, d) or (N_b, N_b)
    plans: list[np.ndarray | TiledPlan]
    aligned_subjects: list[np.ndarray]
    loss_history: list[float]


@dataclass
class CVEvaluationResult:
    """Split-half / held-out cross-validation metrics for functional alignment."""

    anatomical_isc: np.ndarray | None
    aligned_isc: np.ndarray
    pure_functional_isc: np.ndarray | None
    mean_anatomical_isc: float | None
    mean_aligned_isc: float
    mean_pure_functional_isc: float | None
    retrieval_acc_anatomical: float | None
    retrieval_acc_aligned: float
    retrieval_acc_pure_functional: float | None
    topological_preservation: float
    alpha: float
    align_result: OTAlignResult


@dataclass
class ParetoPoint:
    """One operating point on the FUGW alpha Pareto frontier."""

    alpha: float
    mean_heldout_isc: float
    retrieval_acc: float
    topological_preservation: float
    mean_displacement: float | None
    is_pareto: bool = False
    is_sweet_spot: bool = False


def compute_feature_cost(
    feat_s: torch.Tensor,
    feat_t: torch.Tensor,
    *,
    metric: str = "correlation",
) -> torch.Tensor:
    """Compute ``(N_s, N_t)`` normalized functional dissimilarity matrix."""
    if metric == "correlation":
        fs = feat_s - feat_s.mean(dim=1, keepdim=True)
        ft = feat_t - feat_t.mean(dim=1, keepdim=True)
        ns = torch.linalg.vector_norm(fs, dim=1, keepdim=True).clamp_min(1e-8)
        nt = torch.linalg.vector_norm(ft, dim=1, keepdim=True).clamp_min(1e-8)
        corr = (fs / ns) @ (ft / nt).T
        # Scale [0, 2] -> [0, 1] so feature and normalized GW terms share scale.
        return (1.0 - corr).clamp_min(0.0) * 0.5
    if metric == "euclidean":
        dist_sq = torch.cdist(feat_s, feat_t, p=2.0).pow(2)
        scale = max(float(dist_sq.mean().item()), 1e-8)
        return dist_sq / scale
    raise ValueError(f"Unknown feature metric {metric!r}; expected 'correlation' or 'euclidean'")


def transport_features(
    plan: np.ndarray | torch.Tensor | TiledPlan,
    feat_s: np.ndarray | torch.Tensor,
    *,
    eps_mass: float = 1e-12,
) -> np.ndarray:
    """Barycentric transport of source features ``(N_s, T)`` into target space ``(N_t, T)``."""
    if isinstance(plan, TiledPlan):
        f_t = torch.as_tensor(feat_s).to(plan.u.device).to(plan.u.dtype)
        _, p_t = plan.marginals()
        num = plan.apply(f_t, transpose=True)
        out_t = num / p_t.clamp_min(eps_mass).unsqueeze(1)
        return out_t.detach().cpu().numpy().astype(np.float32)
    p = np.asarray(plan, dtype=np.float64)
    f = np.asarray(feat_s, dtype=np.float64)
    target_mass = np.maximum(p.sum(axis=0), eps_mass)
    out = (p.T @ f) / target_mass[:, None]
    return out.astype(np.float32)


def _row_pearson_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row Pearson correlation between ``x`` and ``y`` of shape ``(N, T)``."""
    xc = x - x.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    nx = np.linalg.norm(xc, axis=1)
    ny = np.linalg.norm(yc, axis=1)
    denom = np.maximum(nx * ny, 1e-12)
    return (np.sum(xc * yc, axis=1) / denom).astype(np.float32)


def _retrieval_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """Top-1 timepoint/condition retrieval accuracy across vertices ``(N, T_test)``."""
    pc = pred - pred.mean(axis=0, keepdims=True)
    tc = target - target.mean(axis=0, keepdims=True)
    pn = np.maximum(np.linalg.norm(pc, axis=0, keepdims=True), 1e-12)
    tn = np.maximum(np.linalg.norm(tc, axis=0, keepdims=True), 1e-12)
    corr_mat = (pc / pn).T @ (tc / tn)  # (T_test, T_test)
    matched = np.argmax(corr_mat, axis=1)
    return float(np.mean(matched == np.arange(corr_mat.shape[0])))


def _topological_preservation(
    plan: np.ndarray | TiledPlan,
    geom_s: np.ndarray | None,
    geom_t: np.ndarray | None,
    dist_s: np.ndarray | None,
    dist_t: np.ndarray | None,
    max_samples: int = 192,
) -> float:
    """Correlation between source pairwise distances and transported target distances."""
    n_s, _n_t = plan.shape
    step = max(1, n_s // max_samples)
    idx = np.arange(0, n_s, step)[:max_samples]

    if dist_s is not None:
        ds = np.asarray(dist_s, dtype=np.float64)[np.ix_(idx, idx)]
    elif geom_s is not None:
        gs = np.asarray(geom_s, dtype=np.float64)[idx]
        ds = np.linalg.norm(gs[:, None, :] - gs[None, :, :], axis=-1)
    else:
        return float("nan")

    # Map each sampled source vertex to its barycentric target image.
    if isinstance(plan, TiledPlan):
        if geom_t is not None:
            gt_t = torch.as_tensor(geom_t).to(plan.u.device).to(plan.u.dtype)
            p_s, _ = plan.marginals()
            y_all = plan.apply(gt_t, transpose=False)
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=plan.u.device)
            y_bar = (
                (y_all[idx_t] / p_s[idx_t].clamp_min(1e-12).unsqueeze(1))
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            dt = np.linalg.norm(y_bar[:, None, :] - y_bar[None, :, :], axis=-1)
        elif dist_t is not None:
            p_mat = plan.materialize().detach().cpu().numpy().astype(np.float64)
            p_sub = p_mat[idx]
            row_mass = np.maximum(p_sub.sum(axis=1, keepdims=True), 1e-12)
            w = p_sub / row_mass
            dt = w @ np.asarray(dist_t, dtype=np.float64) @ w.T
        else:
            return float("nan")
    else:
        p_sub = plan[idx].astype(np.float64)
        row_mass = np.maximum(p_sub.sum(axis=1, keepdims=True), 1e-12)
        w = p_sub / row_mass  # (K, N_t)

        if geom_t is not None:
            gt = np.asarray(geom_t, dtype=np.float64)
            y_bar = w @ gt  # (K, d)
            dt = np.linalg.norm(y_bar[:, None, :] - y_bar[None, :, :], axis=-1)
        elif dist_t is not None:
            # Expected target distance between images of source vertices i and k:
            # E[D_t(Y_i, Y_k)] = (w D_t w^T)_{ik}.
            dt = w @ np.asarray(dist_t, dtype=np.float64) @ w.T
        else:
            return float("nan")

    iu = np.triu_indices(len(idx), k=1)
    a = ds[iu]
    b = dt[iu]
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 1.0
    return float(np.corrcoef(a, b)[0, 1])


def _expected_displacement(
    plan: np.ndarray | TiledPlan,
    coords_s: np.ndarray,
    coords_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expected Euclidean displacement per source and target vertex."""
    if isinstance(plan, TiledPlan):
        cs_t = torch.as_tensor(coords_s).to(plan.u.device).to(plan.u.dtype)
        ct_t = torch.as_tensor(coords_t).to(plan.u.device).to(plan.u.dtype)
        disp_s_t, disp_t_t = tiled_plan_expected_distance(plan, cs_t, ct_t)
        return (
            disp_s_t.detach().cpu().numpy().astype(np.float32),
            disp_t_t.detach().cpu().numpy().astype(np.float32),
        )
    cs = np.asarray(coords_s, dtype=np.float64)
    ct = np.asarray(coords_t, dtype=np.float64)
    dist = np.linalg.norm(cs[:, None, :] - ct[None, :, :], axis=-1)
    p = np.asarray(plan, dtype=np.float64)
    ps = np.maximum(p.sum(axis=1), 1e-12)
    pt = np.maximum(p.sum(axis=0), 1e-12)
    disp_s = (p * dist).sum(axis=1) / ps
    disp_t = (p * dist).sum(axis=0) / pt
    return disp_s.astype(np.float32), disp_t.astype(np.float32)


def align_subjects(
    feat_s: np.ndarray | torch.Tensor,
    feat_t: np.ndarray | torch.Tensor,
    *,
    geom_s: np.ndarray | torch.Tensor | None = None,
    geom_t: np.ndarray | torch.Tensor | None = None,
    dist_s: np.ndarray | torch.Tensor | None = None,
    dist_t: np.ndarray | torch.Tensor | None = None,
    vertices_s: np.ndarray | None = None,
    faces_s: np.ndarray | None = None,
    vertices_t: np.ndarray | None = None,
    faces_t: np.ndarray | None = None,
    coords_s: np.ndarray | None = None,
    coords_t: np.ndarray | None = None,
    n_spectral_modes: int = 16,
    alpha: float = 0.5,
    rho: float | None = 1.0,
    eps: float = 0.05,
    metric: str = "correlation",
    max_iter: int = 40,
    sinkhorn_max_iter: int = 200,
    coarse_landmarks: int | None = None,
    max_dense_elements: int = 4_000_000,
    device: torch.device | None = None,
    verbose: bool = False,
) -> OTAlignResult:
    """Align source subject functional features and cortical geometry to target.

    Geometry may be supplied in any of four ways (checked in order):
    1. Dense pairwise distance matrices ``(dist_s, dist_t)``.
    2. Low-rank geometric embeddings ``(geom_s, geom_t)``.
    3. Surface meshes ``(vertices_s, faces_s, vertices_t, faces_t)`` ->
       computes Laplace-Beltrami spectral embeddings and aligns eigenmode signs
       via functional-guided Procrustes.
    4. Vertex coordinates ``(coords_s, coords_t)``.
    """
    dev = device if device is not None else torch.device("cpu")
    fs = torch.as_tensor(feat_s, dtype=torch.float32).to(dev)
    ft = torch.as_tensor(feat_t, dtype=torch.float32).to(dev)
    if fs.ndim != 2 or ft.ndim != 2:
        raise ValueError(
            f"Expected 2-D feature matrices, got {tuple(fs.shape)} and {tuple(ft.shape)}"
        )
    if fs.shape[1] != ft.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {fs.shape[1]} vs {ft.shape[1]}")

    n_s, n_t = fs.shape[0], ft.shape[0]
    disp_coords_s = coords_s
    disp_coords_t = coords_t

    # Derive spectral embeddings automatically when meshes are provided.
    if (
        dist_s is None
        and geom_s is None
        and vertices_s is not None
        and faces_s is not None
        and vertices_t is not None
        and faces_t is not None
    ):
        evals_s, evecs_s = compute_laplace_beltrami_eigenmodes(
            vertices_s, faces_s, n_modes=n_spectral_modes, device=dev
        )
        evals_t, evecs_t = compute_laplace_beltrami_eigenmodes(
            vertices_t, faces_t, n_modes=n_spectral_modes, device=dev
        )
        phi_s = spectral_distance_embedding(evals_s, evecs_s)
        phi_t = spectral_distance_embedding(evals_t, evecs_t)
        phi_s_aligned, _ = align_spectral_embeddings(phi_s, phi_t, feat_s=fs, feat_t=ft, device=dev)
        geom_s = phi_s_aligned
        geom_t = phi_t
        if disp_coords_s is None:
            disp_coords_s = vertices_s
        if disp_coords_t is None:
            disp_coords_t = vertices_t
    elif dist_s is None and geom_s is None and coords_s is not None and coords_t is not None:
        geom_s = coords_s
        geom_t = coords_t

    use_coarse = (
        coarse_landmarks is not None
        and geom_s is not None
        and geom_t is not None
        and max(n_s, n_t) > coarse_landmarks
    )

    if use_coarse:
        assert geom_s is not None and geom_t is not None and coarse_landmarks is not None
        # Standardize features so Euclidean distance in coarse solver matches correlation.
        if metric == "correlation":
            fs_n = fs - fs.mean(dim=1, keepdim=True)
            fs_n = fs_n / torch.linalg.vector_norm(fs_n, dim=1, keepdim=True).clamp_min(1e-8)
            ft_n = ft - ft.mean(dim=1, keepdim=True)
            ft_n = ft_n / torch.linalg.vector_norm(ft_n, dim=1, keepdim=True).clamp_min(1e-8)
        else:
            fs_n, ft_n = fs, ft
        res: FUGWResult = fugw_coarse_to_fine(
            fs_n,
            ft_n,
            torch.as_tensor(geom_s, dtype=torch.float32).to(dev),
            torch.as_tensor(geom_t, dtype=torch.float32).to(dev),
            n_landmarks=coarse_landmarks,
            alpha=alpha,
            rho=rho,
            eps=eps,
            max_iter=max_iter,
            max_dense_elements=max_dense_elements,
            device=dev,
            verbose=verbose,
        )
    else:
        c_feat = compute_feature_cost(fs, ft, metric=metric)
        res = fugw_align(
            c_feat,
            d_x=torch.as_tensor(dist_s, dtype=torch.float32).to(dev)
            if dist_s is not None
            else None,
            d_y=torch.as_tensor(dist_t, dtype=torch.float32).to(dev)
            if dist_t is not None
            else None,
            geom_x=torch.as_tensor(geom_s, dtype=torch.float32).to(dev)
            if geom_s is not None
            else None,
            geom_y=torch.as_tensor(geom_t, dtype=torch.float32).to(dev)
            if geom_t is not None
            else None,
            alpha=alpha,
            rho=rho,
            eps=eps,
            max_iter=max_iter,
            sinkhorn_max_iter=sinkhorn_max_iter,
            device=dev,
            verbose=verbose,
        )

    if res.plan is not None:
        plan_dense = res.plan.detach().cpu().numpy().astype(np.float32)
        plan_np: np.ndarray | None = plan_dense
        plan_op: np.ndarray | TiledPlan = plan_dense
        aligned = transport_features(plan_dense, fs.detach().cpu().numpy())
        p_s = plan_dense.sum(axis=1)
        p_t = plan_dense.sum(axis=0)
    else:
        assert res.tiled_plan is not None
        plan_np = None
        plan_op = res.tiled_plan
        aligned = transport_features(res.tiled_plan, fs)
        p_s_t, p_t_t = res.tiled_plan.marginals()
        p_s = p_s_t.detach().cpu().numpy().astype(np.float32)
        p_t = p_t_t.detach().cpu().numpy().astype(np.float32)

    a_unif = 1.0 / n_s
    b_unif = 1.0 / n_t
    ratio_s = (p_s / a_unif).astype(np.float32)
    ratio_t = (p_t / b_unif).astype(np.float32)
    log2_s = np.log2(np.maximum(ratio_s, 1e-6)).astype(np.float32)
    log2_t = np.log2(np.maximum(ratio_t, 1e-6)).astype(np.float32)

    disp_s = disp_t = None
    if disp_coords_s is not None and disp_coords_t is not None:
        disp_s, disp_t = _expected_displacement(plan_op, disp_coords_s, disp_coords_t)

    return OTAlignResult(
        plan=plan_np,
        aligned_features=aligned,
        source_marginal=p_s,
        target_marginal=p_t,
        source_mass_ratio=ratio_s,
        target_mass_ratio=ratio_t,
        log2_area_ratio_source=log2_s,
        log2_area_ratio_target=log2_t,
        displacement_source=disp_s,
        displacement_target=disp_t,
        loss_history=res.loss_history,
        alpha=alpha,
        rho=rho,
        eps=eps,
        converged=res.converged,
        tiled_plan=res.tiled_plan,
    )


def fugw_barycenter(
    features_list: list[np.ndarray | torch.Tensor],
    *,
    geometries_list: list[np.ndarray | torch.Tensor] | None = None,
    distances_list: list[np.ndarray | torch.Tensor] | None = None,
    alpha: float = 0.5,
    rho: float | None = 1.0,
    eps: float = 0.05,
    metric: str = "correlation",
    n_iter: int = 6,
    fugw_max_iter: int = 25,
    coarse_landmarks: int | None = None,
    max_dense_elements: int = 4_000_000,
    device: torch.device | None = None,
    verbose: bool = False,
) -> BarycenterResult:
    """Compute a multi-subject functional-geometric FUGW barycenter template.

    Alternates between:
    1. Aligning each subject ``s`` to the current barycenter via FUGW.
    2. Updating the barycenter functional features (and geometry/distances) as
       the mass-weighted barycentric average of transported subjects.
    """
    n_subj = len(features_list)
    if n_subj < 2:
        raise ValueError(f"Need at least 2 subjects for a barycenter, got {n_subj}")

    dev = device if device is not None else torch.device("cpu")
    feats = [np.asarray(f, dtype=np.float32) for f in features_list]
    geoms = (
        [np.asarray(g, dtype=np.float32) for g in geometries_list]
        if geometries_list is not None
        else None
    )
    dists = (
        [np.asarray(d, dtype=np.float32) for d in distances_list]
        if distances_list is not None
        else None
    )

    # Initialize template from subject 0 (preserving its vertex count N_b).
    bary_feat = feats[0].copy()
    bary_geom = geoms[0].copy() if geoms is not None else None
    bary_dist = dists[0].copy() if dists is not None else None

    plans: list[np.ndarray | TiledPlan] = []
    aligned: list[np.ndarray] = []
    loss_history: list[float] = []

    iterator = tqdm(range(n_iter), desc="FUGW barycenter", leave=True, disable=not verbose)
    for _ in iterator:
        plans = []
        aligned = []
        total_loss = 0.0
        feat_num = np.zeros_like(bary_feat, dtype=np.float64)
        mass_den = np.zeros(bary_feat.shape[0], dtype=np.float64)
        geom_num = np.zeros_like(bary_geom, dtype=np.float64) if bary_geom is not None else None
        dist_num = np.zeros_like(bary_dist, dtype=np.float64) if bary_dist is not None else None
        dist_den = np.zeros_like(bary_dist, dtype=np.float64) if bary_dist is not None else None

        for s in range(n_subj):
            res = align_subjects(
                feats[s],
                bary_feat,
                geom_s=geoms[s] if geoms is not None else None,
                geom_t=bary_geom,
                dist_s=dists[s] if dists is not None else None,
                dist_t=bary_dist,
                alpha=alpha,
                rho=rho,
                eps=eps,
                metric=metric,
                max_iter=fugw_max_iter,
                coarse_landmarks=coarse_landmarks,
                max_dense_elements=max_dense_elements,
                device=dev,
                verbose=False,
            )
            aligned.append(res.aligned_features)
            total_loss += res.loss_history[-1]

            if res.plan is not None:
                p = res.plan.astype(np.float64)
                plans.append(res.plan)
                pt = p.sum(axis=0)
                feat_num += p.T @ feats[s].astype(np.float64)
                mass_den += pt
                if geom_num is not None and geoms is not None:
                    geom_num += p.T @ geoms[s].astype(np.float64)
                if dist_num is not None and dist_den is not None and dists is not None:
                    dist_num += p.T @ dists[s].astype(np.float64) @ p
                    dist_den += np.outer(pt, pt)
            else:
                assert res.tiled_plan is not None
                tp = res.tiled_plan
                plans.append(tp)
                pt = res.target_marginal.astype(np.float64)
                feat_s_t = torch.as_tensor(feats[s]).to(tp.u.device).to(tp.u.dtype)
                feat_num += (
                    tp.apply(feat_s_t, transpose=True).detach().cpu().numpy().astype(np.float64)
                )
                mass_den += pt
                if geom_num is not None and geoms is not None:
                    geom_s_t = torch.as_tensor(geoms[s]).to(tp.u.device).to(tp.u.dtype)
                    geom_num += (
                        tp.apply(geom_s_t, transpose=True).detach().cpu().numpy().astype(np.float64)
                    )

        safe_den = np.maximum(mass_den, 1e-12)
        bary_feat = (feat_num / safe_den[:, None]).astype(np.float32)
        if geom_num is not None:
            bary_geom = (geom_num / safe_den[:, None]).astype(np.float32)
        if dist_num is not None and dist_den is not None:
            bary_dist = (dist_num / np.maximum(dist_den, 1e-12)).astype(np.float32)
            bary_dist = 0.5 * (bary_dist + bary_dist.T)
            np.fill_diagonal(bary_dist, 0.0)

        loss_history.append(total_loss / n_subj)

    return BarycenterResult(
        barycenter_features=bary_feat,
        barycenter_geometry=bary_geom if bary_geom is not None else bary_dist,
        plans=plans,
        aligned_subjects=aligned,
        loss_history=loss_history,
    )


def evaluate_alignment_cv(
    feat_s: np.ndarray | torch.Tensor,
    feat_t: np.ndarray | torch.Tensor,
    *,
    geom_s: np.ndarray | torch.Tensor | None = None,
    geom_t: np.ndarray | torch.Tensor | None = None,
    dist_s: np.ndarray | torch.Tensor | None = None,
    dist_t: np.ndarray | torch.Tensor | None = None,
    coords_s: np.ndarray | None = None,
    coords_t: np.ndarray | None = None,
    alpha: float = 0.5,
    rho: float | None = 1.0,
    eps: float = 0.05,
    metric: str = "correlation",
    split_frac: float = 0.5,
    run_lengths: Sequence[int] | None = None,
    max_iter: int = 35,
    coarse_landmarks: int | None = None,
    max_dense_elements: int = 4_000_000,
    compare_pure_functional: bool = True,
    device: torch.device | None = None,
) -> CVEvaluationResult:
    """Split-half cross-validated ISC and timepoint-retrieval evaluation.

    Fits the transport plan on the first ``split_frac`` of timepoints/conditions
    (or on the first half of runs when ``run_lengths`` has >= 2 runs) and
    evaluates inter-subject correlation (ISC) and top-1 condition retrieval
    accuracy on the held-out remainder.
    """
    fs = np.asarray(feat_s, dtype=np.float32)
    ft = np.asarray(feat_t, dtype=np.float32)
    n_time = fs.shape[1]
    if run_lengths is not None and len(run_lengths) >= 2 and sum(run_lengths) == n_time:
        cum = np.cumsum(run_lengths[:-1])
        target_split = n_time * split_frac
        split = int(cum[int(np.argmin(np.abs(cum - target_split)))])
    else:
        split = int(round(n_time * split_frac))
    if split < 2 or n_time - split < 2:
        raise ValueError(
            f"Need at least 2 train and 2 test timepoints, got T={n_time}, split={split}"
        )

    fs_tr, fs_te = fs[:, :split], fs[:, split:]
    ft_tr, ft_te = ft[:, :split], ft[:, split:]

    align_res = align_subjects(
        fs_tr,
        ft_tr,
        geom_s=geom_s,
        geom_t=geom_t,
        dist_s=dist_s,
        dist_t=dist_t,
        coords_s=coords_s,
        coords_t=coords_t,
        alpha=alpha,
        rho=rho,
        eps=eps,
        metric=metric,
        max_iter=max_iter,
        coarse_landmarks=coarse_landmarks,
        max_dense_elements=max_dense_elements,
        device=device,
    )

    align_op = align_res.plan if align_res.plan is not None else align_res.tiled_plan
    assert align_op is not None
    transported_te = transport_features(align_op, fs_te)
    aligned_isc = _row_pearson_corr(transported_te, ft_te)
    ret_aligned = _retrieval_accuracy(transported_te, ft_te)

    anat_isc = None
    mean_anat = None
    ret_anat = None
    if fs.shape[0] == ft.shape[0]:
        anat_isc = _row_pearson_corr(fs_te, ft_te)
        mean_anat = float(np.mean(anat_isc))
        ret_anat = _retrieval_accuracy(fs_te, ft_te)

    pf_isc = None
    mean_pf = None
    ret_pf = None
    if compare_pure_functional:
        pf_res = align_subjects(
            fs_tr,
            ft_tr,
            geom_s=geom_s if coarse_landmarks is not None else None,
            geom_t=geom_t if coarse_landmarks is not None else None,
            alpha=0.0,
            rho=rho,
            eps=eps,
            metric=metric,
            max_iter=max_iter,
            coarse_landmarks=coarse_landmarks,
            max_dense_elements=max_dense_elements,
            device=device,
        )
        pf_op = pf_res.plan if pf_res.plan is not None else pf_res.tiled_plan
        assert pf_op is not None
        pf_te = transport_features(pf_op, fs_te)
        pf_isc = _row_pearson_corr(pf_te, ft_te)
        mean_pf = float(np.mean(pf_isc))
        ret_pf = _retrieval_accuracy(pf_te, ft_te)

    g_s_np = np.asarray(geom_s) if geom_s is not None else coords_s
    g_t_np = np.asarray(geom_t) if geom_t is not None else coords_t
    d_s_np = np.asarray(dist_s) if dist_s is not None else None
    d_t_np = np.asarray(dist_t) if dist_t is not None else None
    topo = _topological_preservation(align_op, g_s_np, g_t_np, d_s_np, d_t_np)

    return CVEvaluationResult(
        anatomical_isc=anat_isc,
        aligned_isc=aligned_isc,
        pure_functional_isc=pf_isc,
        mean_anatomical_isc=mean_anat,
        mean_aligned_isc=float(np.mean(aligned_isc)),
        mean_pure_functional_isc=mean_pf,
        retrieval_acc_anatomical=ret_anat,
        retrieval_acc_aligned=ret_aligned,
        retrieval_acc_pure_functional=ret_pf,
        topological_preservation=topo,
        alpha=alpha,
        align_result=align_res,
    )


def sweep_alpha_pareto(
    feat_s: np.ndarray | torch.Tensor,
    feat_t: np.ndarray | torch.Tensor,
    *,
    geom_s: np.ndarray | torch.Tensor | None = None,
    geom_t: np.ndarray | torch.Tensor | None = None,
    dist_s: np.ndarray | torch.Tensor | None = None,
    dist_t: np.ndarray | torch.Tensor | None = None,
    coords_s: np.ndarray | None = None,
    coords_t: np.ndarray | None = None,
    alphas: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
    rho: float | None = 1.0,
    eps: float = 0.05,
    metric: str = "correlation",
    split_frac: float = 0.5,
    run_lengths: Sequence[int] | None = None,
    max_iter: int = 30,
    coarse_landmarks: int | None = None,
    device: torch.device | None = None,
) -> list[ParetoPoint]:
    """Sweep ``alpha`` in ``[0, 1]`` to map the functional-vs-topological Pareto frontier."""
    points: list[ParetoPoint] = []
    for alpha in alphas:
        cv = evaluate_alignment_cv(
            feat_s,
            feat_t,
            geom_s=geom_s,
            geom_t=geom_t,
            dist_s=dist_s,
            dist_t=dist_t,
            coords_s=coords_s,
            coords_t=coords_t,
            alpha=float(alpha),
            rho=rho,
            eps=eps,
            metric=metric,
            split_frac=split_frac,
            run_lengths=run_lengths,
            max_iter=max_iter,
            coarse_landmarks=coarse_landmarks,
            compare_pure_functional=False,
            device=device,
        )
        mean_disp = (
            float(np.mean(cv.align_result.displacement_source))
            if cv.align_result.displacement_source is not None
            else None
        )
        points.append(
            ParetoPoint(
                alpha=float(alpha),
                mean_heldout_isc=cv.mean_aligned_isc,
                retrieval_acc=cv.retrieval_acc_aligned,
                topological_preservation=cv.topological_preservation,
                mean_displacement=mean_disp,
            )
        )

    # Mark non-dominated Pareto points (maximizing both ISC and topological preservation).
    for i, pi in enumerate(points):
        dominated = False
        for j, pj in enumerate(points):
            if i == j:
                continue
            if (
                pj.mean_heldout_isc >= pi.mean_heldout_isc
                and pj.topological_preservation >= pi.topological_preservation
                and (
                    pj.mean_heldout_isc > pi.mean_heldout_isc
                    or pj.topological_preservation > pi.topological_preservation
                )
            ):
                dominated = True
                break
        pi.is_pareto = not dominated

    # Highlight sweet spot: point closest to utopia (1, 1) in normalized (ISC, topo) space.
    iscs = np.array([p.mean_heldout_isc for p in points], dtype=np.float64)
    topos = np.array([p.topological_preservation for p in points], dtype=np.float64)
    isc_span = max(float(iscs.max() - iscs.min()), 1e-8)
    topo_span = max(float(topos.max() - topos.min()), 1e-8)
    isc_n = (iscs - iscs.min()) / isc_span
    topo_n = (topos - topos.min()) / topo_span
    dist_to_utopia = np.sqrt((1.0 - isc_n) ** 2 + (1.0 - topo_n) ** 2)
    best_idx = int(np.argmin(dist_to_utopia))
    points[best_idx].is_sweet_spot = True
    return points
