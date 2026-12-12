"""GLM engine: fitting, cross-validation, ridge regression, ARMA prewhitening, output."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastfuncstuff._lazy import lazy_getattr

_LAZY: dict[str, str] = {
    "GLMResults": ".core",
    "fit_glm": ".core",
    "fit_glm_hrf_library": ".core",
    "percent_bold_change": ".core",
    "slice_glm_results": ".outputs",
    "write_afni_bucket": ".outputs",
    "write_glm_bucket_as_nifti": ".outputs",
    "write_glm_results_nifti": ".outputs",
    "write_ols_arma_comparison": ".outputs",
    "RidgeResults": ".ridge",
    "create_single_trial_design": ".ridge",
    "fit_ridge_single_trial": ".ridge",
    "ARMA11Results": ".arma",
    "batch_reml_grid_search": ".arma",
    "build_arma11_covariance": ".arma",
    "compare_ols_vs_arma11": ".arma",
    "compute_arma_lambda": ".arma",
    "fit_glm_arma11": ".arma",
    "load_arma_params": ".arma",
    "prewhiten_with_arma11": ".arma",
    "reml_grid_search": ".arma",
    "save_arma_rvar": ".arma",
    "build_ljung_box_tau": ".arma",
    "compute_ljung_box_statistic": ".arma",
    "ljung_box_max_lag": ".arma",
}

if TYPE_CHECKING:
    from fastfuncstuff.glm.arma import (
        ARMA11Results,
        batch_reml_grid_search,
        build_arma11_covariance,
        build_ljung_box_tau,
        compare_ols_vs_arma11,
        compute_arma_lambda,
        compute_ljung_box_statistic,
        fit_glm_arma11,
        ljung_box_max_lag,
        load_arma_params,
        prewhiten_with_arma11,
        reml_grid_search,
        save_arma_rvar,
    )
    from fastfuncstuff.glm.core import (
        GLMResults,
        fit_glm,
        fit_glm_hrf_library,
        percent_bold_change,
    )
    from fastfuncstuff.glm.outputs import (
        slice_glm_results,
        write_afni_bucket,
        write_glm_bucket_as_nifti,
        write_glm_results_nifti,
        write_ols_arma_comparison,
    )
    from fastfuncstuff.glm.ridge import (
        RidgeResults,
        create_single_trial_design,
        fit_ridge_single_trial,
    )

__all__ = list(_LAZY)


def __getattr__(name: str):
    return lazy_getattr(__name__, globals(), _LAZY, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
