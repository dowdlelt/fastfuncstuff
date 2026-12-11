"""Unified Complex 5D Multi-Echo Physics Tensor Unmixing."""

from fastfuncstuff.complex_me.io import (
    auto_brain_mask,
    discover_echo_times_ms,
    ensure_phase_radians,
    extract_tr_from_nifti,
    project_complex_me_to_surface,
)
from fastfuncstuff.complex_me.physics import (
    ComplexMEFit,
    SyntheticComplexME,
    complex_me_forward,
    fit_complex_me_parameters,
    normalize_tes_seconds,
    simulate_complex_me_volume,
)
from fastfuncstuff.complex_me.plots import (
    plot_complex_phasor_diagnostics,
    plot_unmixing_maps,
)
from fastfuncstuff.complex_me.unmix import (
    ComplexMEConfig,
    ComplexMEResult,
    Nordic5DSummary,
    denoise_complex_5d_nordic,
    mp_median,
    unmix_complex_5d,
)

__all__ = [
    "ComplexMEConfig",
    "ComplexMEFit",
    "ComplexMEResult",
    "Nordic5DSummary",
    "SyntheticComplexME",
    "auto_brain_mask",
    "complex_me_forward",
    "denoise_complex_5d_nordic",
    "discover_echo_times_ms",
    "ensure_phase_radians",
    "extract_tr_from_nifti",
    "fit_complex_me_parameters",
    "mp_median",
    "normalize_tes_seconds",
    "plot_complex_phasor_diagnostics",
    "plot_unmixing_maps",
    "project_complex_me_to_surface",
    "simulate_complex_me_volume",
    "unmix_complex_5d",
]
