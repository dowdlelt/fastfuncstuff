"""Fused Unbalanced Gromov-Wasserstein (FUGW) & SpectralOT hyperalignment."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastfuncstuff._lazy import lazy_getattr

_LAZY: dict[str, str] = {
    "BarycenterResult": ".align",
    "CVEvaluationResult": ".align",
    "OTAlignResult": ".align",
    "ParetoPoint": ".align",
    "align_subjects": ".align",
    "compute_feature_cost": ".align",
    "evaluate_alignment_cv": ".align",
    "fugw_barycenter": ".align",
    "sweep_alpha_pareto": ".align",
    "transport_features": ".align",
    "SubjectSurfaceData": ".io",
    "expand_to_full_mesh": ".io",
    "load_subject_from_ribbon": ".io",
    "save_barycenter_gifti": ".io",
    "save_otalign_giftis": ".io",
    "plot_alpha_pareto": ".plots",
    "plot_otalign_summary": ".plots",
    "FUGWResult": ".sinkhorn",
    "SinkhornResult": ".sinkhorn",
    "TiledPlan": ".sinkhorn",
    "TiledSinkhornResult": ".sinkhorn",
    "apply_tiled_plan": ".sinkhorn",
    "fugw_align": ".sinkhorn",
    "fugw_coarse_to_fine": ".sinkhorn",
    "materialize_plan": ".sinkhorn",
    "sinkhorn_log": ".sinkhorn",
    "sinkhorn_log_tiled": ".sinkhorn",
    "tiled_plan_marginals": ".sinkhorn",
    "align_spectral_embeddings": ".spectral",
    "compute_laplace_beltrami_eigenmodes": ".spectral",
    "cotangent_laplacian": ".spectral",
    "spectral_distance_embedding": ".spectral",
}

if TYPE_CHECKING:
    from fastfuncstuff.otalign.align import (
        BarycenterResult,
        CVEvaluationResult,
        OTAlignResult,
        ParetoPoint,
        align_subjects,
        compute_feature_cost,
        evaluate_alignment_cv,
        fugw_barycenter,
        sweep_alpha_pareto,
        transport_features,
    )
    from fastfuncstuff.otalign.io import (
        SubjectSurfaceData,
        expand_to_full_mesh,
        load_subject_from_ribbon,
        save_barycenter_gifti,
        save_otalign_giftis,
    )
    from fastfuncstuff.otalign.plots import plot_alpha_pareto, plot_otalign_summary
    from fastfuncstuff.otalign.sinkhorn import (
        FUGWResult,
        SinkhornResult,
        TiledPlan,
        TiledSinkhornResult,
        apply_tiled_plan,
        fugw_align,
        fugw_coarse_to_fine,
        materialize_plan,
        sinkhorn_log,
        sinkhorn_log_tiled,
        tiled_plan_marginals,
    )
    from fastfuncstuff.otalign.spectral import (
        align_spectral_embeddings,
        compute_laplace_beltrami_eigenmodes,
        cotangent_laplacian,
        spectral_distance_embedding,
    )

__all__ = list(_LAZY)


def __getattr__(name: str):
    return lazy_getattr(__name__, globals(), _LAZY, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
