"""Cortical wave mechanics: geometric eigenmodes, Helmholtz-Hodge flow, and neural field PDE inversion."""

from __future__ import annotations

from fastfuncstuff.waves.eigenmodes import (
    CotangentLaplacian,
    DispersionResult,
    EigenmodeBasis,
    build_cotangent_laplacian,
    compute_dispersion_relation,
    compute_geometric_eigenmodes,
    compute_mode_r2_curve,
    project_eigenmodes,
    reconstruct_from_eigenmodes,
)
from fastfuncstuff.waves.helmholtz import (
    HelmholtzResult,
    VortexEvent,
    analyze_wave_flow,
    compute_phase_velocity,
    detect_critical_points,
    helmholtz_hodge_decompose,
    hilbert_phase,
)
from fastfuncstuff.waves.neural_field import (
    NeuralFieldResult,
    fit_neural_field,
    simulate_neural_field,
)
from fastfuncstuff.waves.plots import (
    plot_eigenmode_dispersion,
    plot_neural_field_fit,
    plot_wave_helmholtz_summary,
)
from fastfuncstuff.waves.preprocess import (
    extract_nifti_tr,
    preprocess_surface_timeseries,
    project_volume_to_ribbon,
)

__all__ = [
    "CotangentLaplacian",
    "DispersionResult",
    "EigenmodeBasis",
    "HelmholtzResult",
    "NeuralFieldResult",
    "VortexEvent",
    "analyze_wave_flow",
    "build_cotangent_laplacian",
    "compute_dispersion_relation",
    "compute_geometric_eigenmodes",
    "compute_mode_r2_curve",
    "compute_phase_velocity",
    "detect_critical_points",
    "extract_nifti_tr",
    "fit_neural_field",
    "helmholtz_hodge_decompose",
    "hilbert_phase",
    "plot_eigenmode_dispersion",
    "plot_neural_field_fit",
    "plot_wave_helmholtz_summary",
    "preprocess_surface_timeseries",
    "project_eigenmodes",
    "project_volume_to_ribbon",
    "reconstruct_from_eigenmodes",
    "simulate_neural_field",
]
