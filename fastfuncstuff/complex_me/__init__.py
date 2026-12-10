"""Unified Complex 5D Multi-Echo Physics Tensor Unmixing."""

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
    "complex_me_forward",
    "denoise_complex_5d_nordic",
    "fit_complex_me_parameters",
    "mp_median",
    "normalize_tes_seconds",
    "plot_complex_phasor_diagnostics",
    "plot_unmixing_maps",
    "simulate_complex_me_volume",
    "unmix_complex_5d",
]
