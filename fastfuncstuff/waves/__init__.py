"""Cortical wave mechanics: geometric eigenmodes, Helmholtz-Hodge flow, and neural field PDE inversion."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastfuncstuff._lazy import lazy_getattr

_LAZY: dict[str, str] = {
    "CotangentLaplacian": ".eigenmodes",
    "DispersionResult": ".eigenmodes",
    "EigenmodeBasis": ".eigenmodes",
    "build_cotangent_laplacian": ".eigenmodes",
    "compute_dispersion_relation": ".eigenmodes",
    "compute_geometric_eigenmodes": ".eigenmodes",
    "compute_mode_r2_curve": ".eigenmodes",
    "project_eigenmodes": ".eigenmodes",
    "reconstruct_from_eigenmodes": ".eigenmodes",
    "HelmholtzResult": ".helmholtz",
    "VortexEvent": ".helmholtz",
    "analyze_wave_flow": ".helmholtz",
    "compute_phase_velocity": ".helmholtz",
    "detect_critical_points": ".helmholtz",
    "helmholtz_hodge_decompose": ".helmholtz",
    "hilbert_phase": ".helmholtz",
    "NeuralFieldResult": ".neural_field",
    "fit_neural_field": ".neural_field",
    "simulate_neural_field": ".neural_field",
    "plot_eigenmode_dispersion": ".plots",
    "plot_neural_field_fit": ".plots",
    "plot_wave_helmholtz_summary": ".plots",
    "extract_nifti_tr": ".preprocess",
    "preprocess_surface_timeseries": ".preprocess",
    "project_volume_to_ribbon": ".preprocess",
}

if TYPE_CHECKING:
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

__all__ = list(_LAZY)


def __getattr__(name: str):
    return lazy_getattr(__name__, globals(), _LAZY, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
