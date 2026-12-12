"""Unified Complex 5D Multi-Echo Physics Tensor Unmixing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastfuncstuff._lazy import lazy_getattr

_LAZY: dict[str, str] = {
    "auto_brain_mask": ".io",
    "discover_echo_times_ms": ".io",
    "ensure_phase_radians": ".io",
    "extract_tr_from_nifti": ".io",
    "project_complex_me_to_surface": ".io",
    "ComplexMEFit": ".physics",
    "SyntheticComplexME": ".physics",
    "complex_me_forward": ".physics",
    "fit_complex_me_parameters": ".physics",
    "normalize_tes_seconds": ".physics",
    "simulate_complex_me_volume": ".physics",
    "plot_complex_phasor_diagnostics": ".plots",
    "plot_unmixing_maps": ".plots",
    "ComplexMEConfig": ".unmix",
    "ComplexMEResult": ".unmix",
    "Nordic5DSummary": ".unmix",
    "denoise_complex_5d_nordic": ".unmix",
    "mp_median": ".unmix",
    "unmix_complex_5d": ".unmix",
}

if TYPE_CHECKING:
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

__all__ = list(_LAZY)


def __getattr__(name: str):
    return lazy_getattr(__name__, globals(), _LAZY, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
