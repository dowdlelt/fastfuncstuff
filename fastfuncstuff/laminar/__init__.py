"""
Laminar BOLD generative model (LBR-DCM).

A depth-resolved physiological forward model -- neuronal activity at N cortical
depths, through neurovascular coupling, into a venule + ascending-vein
compartment network at K vascular depths, out as laminar BOLD -- plus the
machinery to invert it.

The point is model-based deveining: recovering laminar *neuronal* activity from
depth-sampled GE-BOLD by inverting physiology, rather than by static spatial
deconvolution or vein masking. The ascending vein carries dHb and CBV changes
unidirectionally toward the pial surface, so every superficial depth's signal
contains everything below it; the leakage is activity- and physiology-dependent,
which is precisely what a fixed PSF cannot capture.

This module is shaped unlike the rest of the toolbox: ~10 depth bins x ~50 time
points against 40-60 coupled ODE states. It is float64 and CPU by default, and
batch-first throughout, because the GPU pays off only across the combinatorics
(models x vascular resolutions x subjects x restarts), never within one fit.

See ``../fmri_wiki/concepts/Laminar generative model.md``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastfuncstuff._lazy import lazy_getattr

_LAZY: dict[str, str] = {
    "P0": ".params",
    "ModelSpec": ".params",
    "zero_params": ".params",
    "DeveinedResult": ".devein",
    "apply_deveining": ".devein",
    "depth_bin_map": ".devein",
    "deveined_timecourses": ".devein",
    "deveining_fidelity": ".devein",
    "laminar_impulse_response": ".devein",
    "local_contribution": ".devein",
    "static_deveining_matrix": ".devein",
    "RecoveryResult": ".recovery",
    "noise_sd_from_hyperparameters": ".recovery",
    "recover_model_space": ".recovery",
    "recover_with_fixed_s_d": ".recovery",
    "s_d_misspecification_profile": ".recovery",
    "simulate_laminar_data": ".recovery",
    "Priors": ".inversion",
    "VLResult": ".inversion",
    "variational_laplace": ".inversion",
    "variational_laplace_lockstep": ".inversion",
    "bayesian_parameter_average": ".experiment",
    "depth_inclusion_probabilities": ".experiment",
    "drive_model_names": ".experiment",
    "drive_model_targets": ".experiment",
    "drive_priors": ".experiment",
    "faes_priors": ".experiment",
    "fit_independent": ".experiment",
    "fit_model_space": ".experiment",
    "layer_model_names": ".experiment",
    "layer_model_targets": ".experiment",
    "posterior_model_probabilities": ".experiment",
    "depth_bin_centres": ".layers",
    "estimate_depth_psf": ".layers",
    "label_mean": ".layers",
    "voxels_to_layers": ".layers",
    "apply_depth_psf": ".forward",
    "baseline_hemodynamics": ".forward",
    "f_ode": ".forward",
    "g_obs": ".forward",
    "neuronal_to_vascular": ".forward",
    "build_input": ".integrate",
    "integrate": ".integrate",
}

if TYPE_CHECKING:
    from fastfuncstuff.laminar.devein import (
        DeveinedResult,
        apply_deveining,
        depth_bin_map,
        deveined_timecourses,
        deveining_fidelity,
        laminar_impulse_response,
        local_contribution,
        static_deveining_matrix,
    )
    from fastfuncstuff.laminar.experiment import (
        bayesian_parameter_average,
        depth_inclusion_probabilities,
        drive_model_names,
        drive_model_targets,
        drive_priors,
        faes_priors,
        fit_independent,
        fit_model_space,
        layer_model_names,
        layer_model_targets,
        posterior_model_probabilities,
    )
    from fastfuncstuff.laminar.forward import (
        apply_depth_psf,
        baseline_hemodynamics,
        f_ode,
        g_obs,
        neuronal_to_vascular,
    )
    from fastfuncstuff.laminar.integrate import build_input, integrate
    from fastfuncstuff.laminar.inversion import (
        Priors,
        VLResult,
        variational_laplace,
        variational_laplace_lockstep,
    )
    from fastfuncstuff.laminar.layers import (
        depth_bin_centres,
        estimate_depth_psf,
        label_mean,
        voxels_to_layers,
    )
    from fastfuncstuff.laminar.params import P0, ModelSpec, zero_params
    from fastfuncstuff.laminar.recovery import (
        RecoveryResult,
        noise_sd_from_hyperparameters,
        recover_model_space,
        recover_with_fixed_s_d,
        s_d_misspecification_profile,
        simulate_laminar_data,
    )

__all__ = list(_LAZY)


def __getattr__(name: str):
    return lazy_getattr(__name__, globals(), _LAZY, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
