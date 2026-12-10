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
    "SubjectSurfaceData",
    "align_spectral_embeddings",
    "align_subjects",
    "compute_feature_cost",
    "compute_laplace_beltrami_eigenmodes",
    "cotangent_laplacian",
    "evaluate_alignment_cv",
    "expand_to_full_mesh",
    "fugw_align",
    "fugw_barycenter",
    "fugw_coarse_to_fine",
    "load_subject_from_ribbon",
    "plot_alpha_pareto",
    "plot_otalign_summary",
    "save_barycenter_gifti",
    "save_otalign_giftis",
    "sinkhorn_log",
    "spectral_distance_embedding",
    "sweep_alpha_pareto",
    "transport_features",
]
