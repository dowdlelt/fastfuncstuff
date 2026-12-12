"""Denoising: sequential PC selection and combinatorial subset evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastfuncstuff._lazy import lazy_getattr

# Eager re-exports pulled denoise.nordic (scipy.signal, scipy.stats) and
# denoise.blind whenever any caller imported only denoise.sequential (~0.5 s).
_LAZY: dict[str, str] = {
    "BlindDenoiseConfig": ".blind",
    "BlindDenoiseResult": ".blind",
    "BlindSpot4DNet": ".blind",
    "run_blind_denoise": ".blind",
    "NordicConfig": ".nordic",
    "NordicOutputs": ".nordic",
    "run_nordic": ".nordic",
    "SaunaConfig": ".sauna",
    "SaunaOutputs": ".sauna",
    "run_sauna": ".sauna",
    "DenoiseResults": ".sequential",
    "compute_full_brain_pc_loadings": ".sequential",
    "cross_validate_noise_pcs": ".sequential",
    "extract_noise_pcs_per_run": ".sequential",
    "fit_denoising_model": ".sequential",
    "select_noise_pool_voxels": ".sequential",
}

if TYPE_CHECKING:
    from fastfuncstuff.denoise.blind import (
        BlindDenoiseConfig,
        BlindDenoiseResult,
        BlindSpot4DNet,
        run_blind_denoise,
    )
    from fastfuncstuff.denoise.nordic import NordicConfig, NordicOutputs, run_nordic
    from fastfuncstuff.denoise.sauna import SaunaConfig, SaunaOutputs, run_sauna
    from fastfuncstuff.denoise.sequential import (
        DenoiseResults,
        compute_full_brain_pc_loadings,
        cross_validate_noise_pcs,
        extract_noise_pcs_per_run,
        fit_denoising_model,
        select_noise_pool_voxels,
    )

__all__ = list(_LAZY)


def __getattr__(name: str):
    return lazy_getattr(__name__, globals(), _LAZY, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
