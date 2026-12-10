"""Fused Unbalanced Gromov-Wasserstein (FUGW) & SpectralOT hyperalignment."""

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
from fastfuncstuff.otalign.plots import plot_alpha_pareto, plot_otalign_summary
from fastfuncstuff.otalign.sinkhorn import (
    FUGWResult,
    SinkhornResult,
    fugw_align,
    fugw_coarse_to_fine,
    sinkhorn_log,
)
from fastfuncstuff.otalign.spectral import (
    align_spectral_embeddings,
    compute_laplace_beltrami_eigenmodes,
    cotangent_laplacian,
    spectral_distance_embedding,
)

__all__ = [
    "BarycenterResult",
    "CVEvaluationResult",
    "FUGWResult",
    "OTAlignResult",
    "ParetoPoint",
    "SinkhornResult",
    "align_spectral_embeddings",
    "align_subjects",
    "compute_feature_cost",
    "compute_laplace_beltrami_eigenmodes",
    "cotangent_laplacian",
    "evaluate_alignment_cv",
    "fugw_align",
    "fugw_barycenter",
    "fugw_coarse_to_fine",
    "plot_alpha_pareto",
    "plot_otalign_summary",
    "sinkhorn_log",
    "spectral_distance_embedding",
    "sweep_alpha_pareto",
    "transport_features",
]
