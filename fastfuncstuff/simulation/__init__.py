"""Simulation: noise generation, fMRI experiment simulation, design metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastfuncstuff._lazy import lazy_getattr

_LAZY: dict[str, str] = {
    "create_parametric_voxels": ".core",
    "save_simulation_outputs": ".core",
    "simulate_fmri_experiment": ".core",
    "simulate_fmri_run": ".core",
    "write_afni_onset_files": ".core",
    "write_nifti_files": ".core",
    "add_drift": ".noise",
    "add_motion_artifacts": ".noise",
    "estimate_noise_parameters_from_data": ".noise",
    "estimate_sfnr": ".noise",
    "generate_ar1_noise": ".noise",
    "generate_ar_noise": ".noise",
    "generate_arma_noise": ".noise",
    "generate_fmri_noise": ".noise",
    "generate_fmri_noise_batch": ".noise",
}

if TYPE_CHECKING:
    from fastfuncstuff.simulation.core import (
        create_parametric_voxels,
        save_simulation_outputs,
        simulate_fmri_experiment,
        simulate_fmri_run,
        write_afni_onset_files,
        write_nifti_files,
    )
    from fastfuncstuff.simulation.noise import (
        add_drift,
        add_motion_artifacts,
        estimate_noise_parameters_from_data,
        estimate_sfnr,
        generate_ar1_noise,
        generate_ar_noise,
        generate_arma_noise,
        generate_fmri_noise,
        generate_fmri_noise_batch,
    )

__all__ = list(_LAZY)


def __getattr__(name: str):
    return lazy_getattr(__name__, globals(), _LAZY, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
