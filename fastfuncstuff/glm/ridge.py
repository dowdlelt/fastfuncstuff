"""
Ridge regression for fMRI with single-trial estimation

This module implements GPU-accelerated ridge regression using fracridge,
with support for:
- Single-trial beta estimation (one beta per event)
- Per-voxel HRF selection (from HRFoptfast output)
- Noise regressor integration (from Denoisefast output)
- Cross-validated ridge fraction selection
- Non-TR-locked onsets and variable durations

Design philosophy:
- Reproduces GLMsingle functionality but GPU-accelerated
- Compatible with existing fastfuncstuff HRF and denoising pipelines
- Supports flexible timing (non-TR-locked, variable durations)

References
----------
fracridge:
    Rokem A & Kay KN (2020). Fractional ridge regression: a fast, interpretable
    reparameterization of ridge regression. PLOS ONE 15(11): e0241943.
    https://github.com/nrdg/fracridge

GLMsingle (Type-D ridge):
    Prince JS, Charest I, Kurzawski JW, Pyles JA, Tarr MJ, Kay KN.
    Improving the accuracy of single-trial fMRI response estimates using GLMsingle.
    eLife (2022). https://github.com/cvnlab/GLMsingle
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from fastfuncstuff import policy_linalg as plinalg

# Import for R² metric computation
from fastfuncstuff.glm.xval import compute_r2_metric
from fastfuncstuff.memory import estimate_chunk_size
from fastfuncstuff.utils import cpu_if_mps


def autoscale_to_ols(chosen: torch.Tensor, ols: torch.Tensor, n_trials: int) -> torch.Tensor:
    """Undo ridge shrinkage GLMsingle's way: per voxel, regress the unregularized (OLS)
    trial betas on the chosen ridge betas with a scale and an offset, and apply that line
    to the ridge betas; a negative scale leaves them as they are.

    chosen, ols: (n_voxels, n_cols), the first ``n_trials`` columns trials; any later
    (stimulus vector) columns pass through. Fitting the time series instead (the old
    -autoscale) left betas 0.7-1.5x off GLMsingle's (bench, 12-06).
    """
    x = chosen[:, :n_trials]
    y = ols[:, :n_trials].to(x.dtype)
    xm = x.mean(1, keepdim=True)
    ym = y.mean(1, keepdim=True)
    sxx = ((x - xm) ** 2).sum(1)
    a = torch.where(
        sxx > 0, ((x - xm) * (y - ym)).sum(1) / sxx.clamp_min(1e-30), torch.ones_like(sxx)
    )
    b = ym[:, 0] - a * xm[:, 0]
    keep = a < 0
    a = torch.where(keep, torch.ones_like(a), a)
    b = torch.where(keep, torch.zeros_like(b), b)
    out = chosen.clone()
    out[:, :n_trials] = x * a[:, None] + b[:, None]
    return out


def _gpu_interp_fracs(
    newlen_flipped: torch.Tensor,
    log_alphagrid: torch.Tensor,
    fracs: torch.Tensor,
) -> torch.Tensor:
    """Vectorized GPU linear interpolation replacing the per-target np.interp loop.

    newlen_flipped : (n_alphas, n_targets) monotonically increasing columns, on device
    log_alphagrid  : (n_alphas,) corresponding log10(alpha) values, on device
    fracs          : (n_fracs,) desired fraction query points, on device

    Returns (n_fracs, n_targets) log-alpha values on the same device.
    """
    n_alphas, n_targets = newlen_flipped.shape
    xp = newlen_flipped.T.contiguous()  # (n_targets, n_alphas)
    xi = fracs.unsqueeze(0).expand(n_targets, -1)  # (n_targets, n_fracs)
    idx = torch.searchsorted(xp, xi.contiguous()).clamp(1, n_alphas - 1)
    idx0 = idx - 1
    x0 = xp.gather(1, idx0)  # (n_targets, n_fracs)
    x1 = xp.gather(1, idx)
    y0 = log_alphagrid[idx0]  # (n_targets, n_fracs)
    y1 = log_alphagrid[idx]
    t = ((xi - x0) / (x1 - x0 + 1e-30)).clamp(0.0, 1.0)
    return (y0 + t * (y1 - y0)).T  # (n_fracs, n_targets)


def _ridge_svd(X: torch.Tensor, device: torch.device):
    # Match design_pinv. A missing trial can have a nonzero float32 singular
    # value on CPU, and dividing by it can inflate betas by millions.
    factor_device = cpu_if_mps(device, "svd")
    U, S, Vt = plinalg.svd(X.to(factor_device), full_matrices=False)

    tol = max(X.shape) * torch.finfo(X.dtype).eps * S[0]
    rank = int((S > tol).sum().item())
    return U[:, :rank], S[:rank], Vt[:rank], factor_device


@torch.inference_mode()
def _fit_ridge_svd_factors(
    X: torch.Tensor,
    y: torch.Tensor,
    fracs: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Factor ``X`` via truncated SVD and solve per-target ridge alphas for ``fracs``.

    Returns ``(Vt, S_sq, ols_coef_rotated, targetalphas_all)`` where:
    - ``Vt``: ``(n_valid_rank, n_features)``
    - ``S_sq``: ``(n_valid_rank,)``
    - ``ols_coef_rotated``: ``(n_valid_rank, n_targets)`` = ``(U.T @ y) / S``
    - ``targetalphas_all``: ``(n_fracs, n_targets)``

    Returns ``None`` if ``X`` has zero valid singular values.
    """
    X = X.to(device)
    y = y.to(device)

    U, S, Vt, factor_device = _ridge_svd(X, device)
    if len(S) == 0:
        return None

    S_min_sq = S[-1].item() ** 2
    S_max_sq = S[0].item() ** 2
    if factor_device != device:
        U = U.to(device)
        S = S.to(device)
        Vt = Vt.to(device)

    S_sq = S * S
    SMALL_BIAS = 10e-3
    BIG_BIAS = 10e3
    val2 = SMALL_BIAS if S_min_sq == 0 else SMALL_BIAS * S_min_sq
    val1 = BIG_BIAS * S_max_sq
    log_min = np.floor(np.log10(val2))
    log_max = np.ceil(np.log10(val1))
    if (log_max - log_min) > 25:
        log_min = log_max - 25

    alphagrid = torch.cat(
        [
            torch.tensor([0.0], device=device, dtype=X.dtype),
            torch.tensor(10 ** np.arange(log_min, log_max, 0.2), device=device, dtype=X.dtype),
        ]
    )
    sclg = S_sq.unsqueeze(0) / (S_sq.unsqueeze(0) + alphagrid.unsqueeze(1))
    sclg_sq = sclg * sclg

    _ALPHA_FLOOR = 1e-30
    log_alphagrid_dev = torch.log10(alphagrid.flip(0) + _ALPHA_FLOOR)
    fracs_dev = torch.tensor(fracs, device=device, dtype=X.dtype)

    Uty = U.T @ y
    ols_coef_rotated = Uty / S.unsqueeze(1)
    newlen = torch.sqrt(sclg_sq @ (ols_coef_rotated * ols_coef_rotated))
    ols_len = newlen[0:1, :]
    newlen = newlen / (ols_len + 1e-10)

    zero_variance = ols_len.squeeze(0) < 1e-8
    if zero_variance.any():
        newlen[:, zero_variance] = 1.0

    log_target_alphas_all = _gpu_interp_fracs(newlen.flip(0), log_alphagrid_dev, fracs_dev)
    targetalphas_all = (10.0**log_target_alphas_all - _ALPHA_FLOOR).clamp(min=0.0)
    if torch.isnan(targetalphas_all).any() or torch.isinf(targetalphas_all).any():
        targetalphas_all = torch.nan_to_num(targetalphas_all, nan=0.0, posinf=1e10, neginf=0.0)
    return Vt, S_sq, ols_coef_rotated, targetalphas_all


@torch.inference_mode()
def _fit_ridge_multiple_fracs(
    X: torch.Tensor,
    y: torch.Tensor,
    fracs: np.ndarray,
    device: torch.device,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """
    Fit ridge regression for multiple fractions using fracridge algorithm

    Implements proper fractional ridge where frac represents the fraction
    of unregularized (OLS) coefficient norm to retain:
    - frac=1.0 → keep 100% of OLS norm → alpha≈0 → no regularization
    - frac=0.0 → keep 0% of OLS norm → alpha→∞ → maximum regularization

    This matches the fracridge library implementation.

    Parameters
    ----------
    X : torch.Tensor, shape (n_samples, n_features)
        Design matrix
    y : torch.Tensor, shape (n_samples, n_targets)
        Target data (multiple targets).  When chunk_size is given, y may
        remain on CPU; the function streams chunks to the device internally.
    fracs : np.ndarray, shape (n_fracs,)
        Ridge fractions (1 = OLS, 0 = maximum regularization)
    device : torch.device
        Device for computation
    chunk_size : int, optional
        When provided, process targets in chunks of this size.  y is kept on
        its original device (CPU) and only small chunks are moved to the
        compute device.  The returned tensor lives on CPU.  When None
        (default), the original single-pass GPU path is used and the returned
        tensor lives on ``device``.

    Returns
    -------
    coefs : torch.Tensor, shape (n_features, n_fracs, n_targets)
        Coefficients for each fraction and target.
        Device: same as ``device`` when chunk_size is None; CPU otherwise.
    """
    n_samples, n_features = X.shape
    n_targets = y.shape[1]
    n_fracs = len(fracs)
    chunk_mode = chunk_size is not None

    if not chunk_mode:
        factors = _fit_ridge_svd_factors(X, y, fracs, device)
        if factors is None:
            return torch.zeros(n_features, n_fracs, n_targets, device=device)
        Vt, S_sq, ols_coef_rotated, targetalphas_all = factors
        n_valid_rank = Vt.shape[0]
        sc_all = S_sq.unsqueeze(1).unsqueeze(2) / (
            S_sq.unsqueeze(1).unsqueeze(2) + targetalphas_all.unsqueeze(0)
        )
        ridge_coef_rotated_all = sc_all * ols_coef_rotated.unsqueeze(1)
        ridge_flat = ridge_coef_rotated_all.reshape(n_valid_rank, n_fracs * n_targets)
        coefs_flat = Vt.T @ ridge_flat
        return coefs_flat.reshape(n_features, n_fracs, n_targets)

    X = X.to(device)
    U, S, Vt, factor_device = _ridge_svd(X, device)
    n_valid_rank = len(S)
    if n_valid_rank == 0:
        return torch.zeros(n_features, n_fracs, n_targets)

    S_min_sq = S[-1].item() ** 2
    S_max_sq = S[0].item() ** 2
    if factor_device != device:
        U = U.to(device)
        S = S.to(device)
        Vt = Vt.to(device)

    S_sq = S * S
    SMALL_BIAS = 10e-3
    BIG_BIAS = 10e3
    val2 = SMALL_BIAS if S_min_sq == 0 else SMALL_BIAS * S_min_sq
    val1 = BIG_BIAS * S_max_sq
    log_min = np.floor(np.log10(val2))
    log_max = np.ceil(np.log10(val1))
    if (log_max - log_min) > 25:
        log_min = log_max - 25

    alphagrid = torch.cat(
        [
            torch.tensor([0.0], device=device, dtype=X.dtype),
            torch.tensor(10 ** np.arange(log_min, log_max, 0.2), device=device, dtype=X.dtype),
        ]
    )
    sclg = S_sq.unsqueeze(0) / (S_sq.unsqueeze(0) + alphagrid.unsqueeze(1))
    sclg_sq = sclg * sclg
    _ALPHA_FLOOR = 1e-30
    log_alphagrid_dev = torch.log10(alphagrid.flip(0) + _ALPHA_FLOOR)
    fracs_dev = torch.tensor(fracs, device=device, dtype=X.dtype)

    coefs_cpu = torch.zeros(n_features, n_fracs, n_targets)
    assert chunk_size is not None
    for c0 in range(0, n_targets, chunk_size):
        c1 = min(c0 + chunk_size, n_targets)
        chunk = c1 - c0
        y_chunk = y[:, c0:c1].to(device)
        Uty_chunk = U.T @ y_chunk
        ols_chunk = Uty_chunk / S.unsqueeze(1)
        newlen_chunk = torch.sqrt(sclg_sq @ (ols_chunk * ols_chunk))
        ols_len_chunk = newlen_chunk[0:1, :]
        newlen_chunk = newlen_chunk / (ols_len_chunk + 1e-10)
        zero_variance = ols_len_chunk.squeeze(0) < 1e-8
        if zero_variance.any():
            newlen_chunk[:, zero_variance] = 1.0
        log_target_alphas = _gpu_interp_fracs(newlen_chunk.flip(0), log_alphagrid_dev, fracs_dev)
        targetalphas = (10.0**log_target_alphas - _ALPHA_FLOOR).clamp(min=0.0)
        if torch.isnan(targetalphas).any() or torch.isinf(targetalphas).any():
            targetalphas = torch.nan_to_num(targetalphas, nan=0.0, posinf=1e10, neginf=0.0)
        sc_chunk = S_sq.unsqueeze(1).unsqueeze(2) / (
            S_sq.unsqueeze(1).unsqueeze(2) + targetalphas.unsqueeze(0)
        )
        ridge_chunk = sc_chunk * ols_chunk.unsqueeze(1)
        ridge_flat = ridge_chunk.reshape(n_valid_rank, n_fracs * chunk)
        coefs_flat = Vt.T @ ridge_flat
        coefs_cpu[:, :, c0:c1] = coefs_flat.reshape(n_features, n_fracs, chunk).cpu()

    return coefs_cpu


@dataclass
class RidgeResults:
    """Results from ridge regression GLM fitting

    Attributes
    ----------
    betas_single_trial : torch.Tensor, shape (n_voxels, n_trials)
        Single-trial beta estimates at optimal ridge fraction
    r2 : torch.Tensor, shape (n_voxels,)
        R² for each voxel at optimal fraction (in-sample)
    r2_initial : torch.Tensor, shape (n_voxels,)
        Initial R² without ridge regularization (OLS)
    xval_r2 : torch.Tensor, shape (n_voxels,)
        Cross-validated R² at optimal fraction
    optimal_fracs : torch.Tensor, shape (n_voxels,)
        Optimal ridge fraction per voxel (selected via CV)
    r2_by_frac : torch.Tensor, shape (n_voxels, n_fracs)
        Cross-validated R² for each ridge fraction
    trial_labels : List[str]
        Labels for each trial (condition + trial number)
    metadata : Dict
        Processing metadata
    """

    betas_single_trial: torch.Tensor
    r2: torch.Tensor
    r2_initial: torch.Tensor
    xval_r2: torch.Tensor
    optimal_fracs: torch.Tensor
    r2_by_frac: torch.Tensor
    trial_labels: list[str]
    metadata: dict


def create_single_trial_design(
    onsets_by_condition: list[list[np.ndarray]],
    durations: list[float],
    run_starts: list[int],
    tr: float,
    n_timepoints: int,
    hrf_library: list[torch.Tensor] | None = None,
    hrf_index_per_voxel: torch.Tensor | None = None,
    microtime_dt: float = 0.1,
    condition_labels: list[str] | None = None,
    device: torch.device | None = None,
    hrf_model_name: str = "spmg1",
    n_basis: int = 1,
    microtime_onset: int = 0,
) -> tuple[torch.Tensor, list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Create single-trial design matrix with optional per-voxel HRFs

    Each trial (event) gets its own regressor, allowing estimation of
    trial-specific beta weights. This is the core of GLMsingle-style analysis.

    Parameters
    ----------
    onsets_by_condition : list of list of np.ndarray
        Onsets organized as [condition][run] -> np.ndarray of onset times (seconds)
    durations : list of float
        Duration in seconds for each condition
    run_starts : list of int
        Starting timepoint index for each run
    tr : float
        Repetition time in seconds
    n_timepoints : int
        Total number of timepoints
    hrf_library : list of torch.Tensor, optional
        Library of HRF shapes. Each tensor has shape (hrf_length,).
        If None, uses canonical HRF.
    hrf_index_per_voxel : torch.Tensor, optional
        HRF index for each voxel (0-indexed). Shape (n_voxels,).
        If provided, creates per-voxel design matrices.
    microtime_onset : int, default=0
        Microtime bin each TR is sampled at (the within-TR sample time as a
        bin index; see ``cli_utils.microtime_offset_bins``).
    microtime_dt : float, default=0.1
        Microtime resolution in seconds for non-TR-locked onsets
    condition_labels : list of str, optional
        Labels for each condition (for trial naming)
    device : torch.device, optional
        Device for computation
    hrf_model_name : str, default="spmg1"
        HRF model name (e.g., "spmg1", "spmg2", "spmg3", "glmsingle")
        Used to determine which HRF to use
    n_basis : int, default=1
        Number of basis functions per trial:
        - 1: Single HRF (SPMG1, glmsingle)
        - 2: Canonical + temporal derivative (SPMG2)
        - 3: Canonical + time + dispersion derivatives (SPMG3)

    Returns
    -------
    design_matrix : torch.Tensor
        If hrf_index_per_voxel is None: (n_timepoints, n_trials * n_basis)
        If hrf_index_per_voxel provided: (n_unique_hrfs, n_timepoints, n_trials * n_basis)
        For SPMG2/3, columns are interleaved: trial1_canonical, trial1_timederiv, ..., trial2_canonical, ...
    trial_labels : list of str
        Label for each column (e.g., "face_001_canonical", "face_001_timederiv")
        Length: n_trials * n_basis
    trial_condition_ids : torch.Tensor, shape (n_trials * n_basis,)
        Condition index (0-indexed) for each column
    trial_run_ids : torch.Tensor, shape (n_trials * n_basis,)
        Run index (0-indexed) for each column
    condition_design : torch.Tensor, shape (n_timepoints, n_conditions * n_basis)
        Condition-level design (sum of trials per condition, with basis functions)
    """
    from fastfuncstuff.design.hrf import get_canonical_hrf

    device = device or torch.device("cpu")
    n_conditions = len(onsets_by_condition)

    if condition_labels is None:
        condition_labels = [f"cond{i + 1:02d}" for i in range(n_conditions)]

    # Count total trials across all conditions and runs
    trial_info = []  # (condition_idx, run_idx, trial_idx_in_run, onset_time)

    for cond_idx, runs_onsets in enumerate(onsets_by_condition):
        for run_idx, run_onsets in enumerate(runs_onsets):
            for trial_idx, onset_time in enumerate(run_onsets):
                trial_info.append((cond_idx, run_idx, trial_idx, onset_time))

    # Sort trials chronologically by absolute onset time
    # This matches GLMsingle's convention and makes betas directly comparable
    trial_info.sort(key=lambda x: run_starts[x[1]] * tr + x[3])

    # Generate trial labels and condition IDs
    # Track repeat number per condition (how many times we've seen each condition)
    trial_labels = []
    repeat_counter = {}  # condition_idx -> current repeat number

    for cond_idx, _run_idx, _trial_idx, _onset_time in trial_info:
        # Get the repeat number for this condition (starting from 1)
        if cond_idx not in repeat_counter:
            repeat_counter[cond_idx] = 0
        repeat_counter[cond_idx] += 1
        repeat_num = repeat_counter[cond_idx]

        label = f"{condition_labels[cond_idx]}_{repeat_num:03d}"
        trial_labels.append(label)

    from fastfuncstuff.design.matrices import (
        build_event_design_microtime,
        run_lengths_from_starts,
    )

    n_timepoints_per_run = run_lengths_from_starts(run_starts, n_timepoints)
    expected_condition_order = [cond_idx for cond_idx, _, _, _ in trial_info]

    def _build(hrf_bases: torch.Tensor):
        result = build_event_design_microtime(
            all_onsets=onsets_by_condition,
            durations=durations,
            hrf_bases=hrf_bases,
            n_timepoints_per_run=n_timepoints_per_run,
            tr=tr,
            microtime_dt=microtime_dt,
            microtime_onset=microtime_onset,
            device=device,
            return_single_trials=True,
        )
        assert isinstance(result, tuple)
        # trial_labels come from the sort above; the columns come from
        # build_event_design_microtime's own sort. They agree today, but a
        # label attached to the wrong beta is a silent, unrecoverable error,
        # so check rather than trust. n_basis columns share each trial.
        n_per_trial = result[1].shape[1] // len(expected_condition_order)
        if result[2][::n_per_trial].tolist() != expected_condition_order:
            raise RuntimeError(
                "single-trial column order disagrees with trial_labels order; "
                "the two trial sorts have drifted apart"
            )
        return result

    # Apply HRF convolution (with optional derivatives for SPMG2/SPMG3)
    if hrf_index_per_voxel is None:
        # Single design matrix for all voxels
        is_spm_deriv = hrf_model_name.upper() in ("SPMG2", "SPMG3")

        if is_spm_deriv:
            # SPMG2/SPMG3: Use SPM canonical with derivatives
            from fastfuncstuff.design.hrf import get_spm_hrf_with_derivatives

            hrf_set = get_spm_hrf_with_derivatives(
                microtime_dt=microtime_dt,
                hrf_duration=32.0,
                n_basis=n_basis,
                device=device,
            )  # Shape: (n_basis, hrf_length)

            condition_design, design_matrix, trial_condition_ids, trial_run_ids = _build(hrf_set)

            # Expand trial labels with basis suffixes
            basis_suffixes = {
                2: ["_canonical", "_timederiv"],
                3: ["_canonical", "_timederiv", "_dispderiv"],
            }
            suffixes = basis_suffixes[n_basis]

            expanded_trial_labels = []
            for label in trial_labels:
                for suffix in suffixes:
                    expanded_trial_labels.append(label + suffix)

            trial_labels = expanded_trial_labels

        else:
            # Standard single-basis (SPMG1, glmsingle)
            if hrf_library is None or len(hrf_library) == 0:
                # Use canonical HRF at microtime resolution (NOT TR resolution!)
                hrf = get_canonical_hrf(
                    stim_duration=0.0, tr=microtime_dt, duration=32.0, device=device
                )
            else:
                # Use first HRF from library (should already be at microtime resolution)
                hrf = hrf_library[0].to(device)

            condition_design, design_matrix, trial_condition_ids, trial_run_ids = _build(hrf)

        return design_matrix, trial_labels, trial_condition_ids, trial_run_ids, condition_design

    else:
        # Per-voxel design matrices
        _n_voxels = hrf_index_per_voxel.shape[0]
        n_hrfs = len(hrf_library) if hrf_library is not None else 0

        if n_hrfs == 0:
            raise ValueError("hrf_library must be provided when using per-voxel HRFs")

        # Check incompatibility
        if n_basis > 1:
            raise ValueError(
                f"SPMG2/SPMG3 (n_basis={n_basis}) is incompatible with per-voxel HRFs. "
                "Use either SPM derivatives OR per-voxel HRF library, not both."
            )

        # Pre-compute convolved designs for each HRF
        designs_by_hrf = []
        condition_design = None
        for hrf_idx in range(n_hrfs):
            hrf = hrf_library[hrf_idx].to(device)
            cond_design, design_tr, ids, run_ids = _build(hrf)
            if condition_design is None:
                condition_design = cond_design
                trial_condition_ids = ids
                trial_run_ids = run_ids
            designs_by_hrf.append(design_tr)

        # Stack: (n_hrfs, n_timepoints, n_trials)
        designs_stacked = torch.stack(designs_by_hrf, dim=0)

        # Return per-HRF designs — NOT expanded to per-voxel!
        # Downstream code groups voxels by hrf_index and uses designs_stacked[hrf_idx]

        assert condition_design is not None
        return designs_stacked, trial_labels, trial_condition_ids, trial_run_ids, condition_design


def _fit_ridge_chunk(
    data_chunk: torch.Tensor,
    design_matrix: torch.Tensor,
    run_starts: list[int],
    nuisance_per_run: list[torch.Tensor],
    fracs: np.ndarray,
    cv_splits: list[tuple[list[int], list[int]]],
    trial_condition_ids: torch.Tensor,
    condition_design: torch.Tensor,
    autoscale: bool,
    device: torch.device,
    trial_run_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """
    Fit ridge regression for a chunk of voxels with a SINGLE design matrix

    Implements GLMsingle-style cross-validation:
    1. For each CV fold:
       - Project polynomials from train data and design
       - Fit single-trial betas on cleaned train data
       - Average betas within conditions to get condition-average betas
       - Project polynomials from test data
       - Predict test using CONDITION design × condition-average betas
       - Compute R² on cleaned test data
    2. Accumulate predictions across folds
    3. Compute R² for each fraction
    4. Select optimal fraction per voxel
    5. Refit on full cleaned data with optimal fraction

    Parameters
    ----------
    data_chunk : torch.Tensor, shape (chunk_voxels, n_timepoints)
        Data for this chunk
    design_matrix : torch.Tensor, shape (n_timepoints, n_trials)
        Single-trial design matrix (task only, no nuisance) - shared by all voxels
    run_starts : list of int
        Starting timepoint for each run
    nuisance_per_run : list of torch.Tensor
        Nuisance regressors per run (e.g., Legendre polynomials)
    fracs : np.ndarray
        Ridge fractions to test (1 = OLS, 0 = maximum regularization).
        Represents fraction of unregularized coefficient norm to retain.
    cv_splits : list of tuples
        CV splits as (train_runs, test_runs)
    trial_condition_ids : torch.Tensor, shape (n_trials,)
        Condition index (0-indexed) for each trial
    condition_design : torch.Tensor, shape (n_timepoints, n_conditions)
        Condition-level design matrix (sum of all trials per condition)
    autoscale : bool
        If True, apply GLMsingle-style post-hoc scaling to undo shrinkage bias.
        Fits scale+offset to match unregularized (OLS) beta distribution.
    device : torch.device
        Device for computation
    trial_run_ids : torch.Tensor, shape (n_trials,), optional
        Run index (0-indexed) for each trial. When provided, condition-average
        betas are computed only from training-run trials (not test-run trials
        whose regressors are near-zero in training data → garbage betas).

    Returns
    -------
    results : dict
        - betas: (chunk_voxels, n_trials) final betas at optimal fraction
        - r2_initial: (chunk_voxels,) OLS R² (no ridge)
        - r2_final: (chunk_voxels,) R² at optimal fraction
        - xval_r2: (chunk_voxels,) cross-validated R²
        - optimal_fracs: (chunk_voxels,) optimal fraction per voxel
        - r2_by_frac: (chunk_voxels, n_fracs) R² for each fraction
        - r2_by_frac: (chunk_voxels, n_fracs) CV R² for each fraction
    """
    from .xval import _cod_ratio, compute_qr_projectors, project_out_nuisance_per_run

    chunk_voxels, n_timepoints = data_chunk.shape
    n_trials = design_matrix.shape[1]
    n_fracs = len(fracs)
    n_runs = len(run_starts)

    if len(run_starts) != n_runs:
        raise ValueError(
            f"run_starts has {len(run_starts)} elements but n_runs={n_runs}. "
            f"run_starts should have exactly n_runs elements (starting TR for each run), "
            f"not including the total timepoints."
        )

    run_lengths = np.diff(run_starts + [n_timepoints])
    design_dev = design_matrix.to(device)
    cond_design_dev = condition_design.to(device)
    trial_cond_dev = trial_condition_ids.to(device)
    trial_run_dev = trial_run_ids.to(device) if trial_run_ids is not None else None

    # Per-run nuisance projection is strictly run-local (block-diagonal), so
    # projecting each run's data, single-trial design, and condition design once
    # before the CV loop is mathematically identical to re-projecting inside
    # every fold and in the final refit (zero cross-run leakage).
    q_factors = compute_qr_projectors(nuisance_per_run, run_starts, device=device)
    data_clean, design_clean = project_out_nuisance_per_run(
        data_chunk,
        design_dev,
        nuisance_per_run,
        run_starts,
        device=device,
        precomputed_q_factors=q_factors,
    )
    cond_proj_runs = []
    for run_idx in range(n_runs):
        s_tp = run_starts[run_idx]
        e_tp = s_tp + int(run_lengths[run_idx])
        c_run = cond_design_dev[s_tp:e_tp, :]
        Q = q_factors[run_idx]
        cond_proj_runs.append(c_run - Q @ (Q.T @ c_run) if Q is not None else c_run)
    cond_design_clean = torch.cat(cond_proj_runs, dim=0)

    # Standard LORO CV partitions all timepoints disjointly across test folds;
    # in that case SSE accumulates directly per fold with zero (F, V, T) buffer.
    all_test_tps: list[int] = []
    for _tr, te in cv_splits:
        for run_idx in te:
            s_tp = run_starts[run_idx]
            all_test_tps.extend(range(s_tp, s_tp + int(run_lengths[run_idx])))
    is_partition = len(all_test_tps) == n_timepoints and len(set(all_test_tps)) == n_timepoints

    if is_partition:
        ss_res_by_frac = torch.zeros(chunk_voxels, n_fracs, device=device, dtype=data_clean.dtype)
        predictions_by_frac: list[torch.Tensor] = []
        actual_test_clean = data_clean
    else:
        ss_res_by_frac = torch.empty(0, device=device)
        predictions_by_frac = [
            torch.zeros(chunk_voxels, n_timepoints, device=device, dtype=data_clean.dtype)
            for _ in range(n_fracs)
        ]
        actual_test_clean = torch.zeros(
            chunk_voxels, n_timepoints, device=device, dtype=data_clean.dtype
        )

    n_conditions = int(cond_design_clean.shape[1])

    with torch.inference_mode():
        for train_runs, test_runs in cv_splits:
            train_tps: list[int] = []
            for run_idx in train_runs:
                s_tp = run_starts[run_idx]
                train_tps.extend(range(s_tp, s_tp + int(run_lengths[run_idx])))
            test_tps: list[int] = []
            for run_idx in test_runs:
                s_tp = run_starts[run_idx]
                test_tps.extend(range(s_tp, s_tp + int(run_lengths[run_idx])))

            if trial_run_dev is not None:
                train_runs_t = torch.tensor(train_runs, dtype=trial_run_dev.dtype, device=device)
                train_trial_mask = torch.isin(trial_run_dev, train_runs_t)
            else:
                train_trial_mask = torch.ones(
                    trial_cond_dev.shape[0], dtype=torch.bool, device=device
                )

            train_tps_t = torch.tensor(train_tps, dtype=torch.long, device=device)
            test_tps_t = torch.tensor(test_tps, dtype=torch.long, device=device)

            train_data_clean = data_clean[:, train_tps_t]
            train_design_clean = design_clean[train_tps_t][:, train_trial_mask]
            test_data_clean = data_clean[:, test_tps_t]
            test_cond_design_clean = cond_design_clean[test_tps_t, :]

            if not is_partition:
                actual_test_clean[:, test_tps_t] = test_data_clean

            factors = _fit_ridge_svd_factors(train_design_clean, train_data_clean.T, fracs, device)
            y_test_t = test_data_clean.T  # (n_test_tps, chunk_voxels)
            if factors is None:
                if is_partition:
                    ss_res_by_frac += (y_test_t * y_test_t).sum(dim=0).unsqueeze(1)
                continue

            Vt_tr, S_sq_tr, ols_rot_tr, targetalphas_tr = factors
            # Fold condition-averaging A and test condition design into the SVD
            # right-singular subspace: y_pred = ((X_test_cond @ A) @ Vt.T) @ W_rot.
            # This avoids materialising (n_train_trials, n_fracs, chunk_voxels)
            # single-trial betas and the per-condition Python averaging loop.
            train_cond_ids = trial_cond_dev[train_trial_mask]
            n_tr_trials = int(train_cond_ids.numel())
            A = torch.zeros(
                n_conditions, n_tr_trials, dtype=train_design_clean.dtype, device=device
            )
            if n_tr_trials > 0:
                valid_c = (train_cond_ids >= 0) & (train_cond_ids < n_conditions)
                c_ids = train_cond_ids[valid_c]
                tr_cols = torch.arange(n_tr_trials, device=device)[valid_c]
                counts = torch.bincount(c_ids, minlength=n_conditions).to(train_design_clean.dtype)
                A[c_ids, tr_cols] = 1.0 / counts[c_ids].clamp(min=1.0)
            if is_partition and 0 < n_conditions < test_cond_design_clean.shape[0]:
                # Exact Pythagorean QR reduction: col(X_test_cond) = col(Q_c) has
                # dim r <= n_conditions < T_test, so projecting y_test and M onto
                # Q_c shrinks all n_fracs GEMMs and residual sums by T_test / r.
                Q_c, R_c = plinalg.qr(test_cond_design_clean, mode="reduced")
                y_tilde = Q_c.T @ y_test_t  # (r, chunk_voxels)
                y_perp = y_test_t - Q_c @ y_tilde
                ss_perp = (y_perp * y_perp).sum(dim=0)  # (chunk_voxels,)
                M_tilde = (R_c @ A) @ Vt_tr.T  # (r, n_valid_rank)
                for frac_idx in range(n_fracs):
                    sc_f = S_sq_tr.unsqueeze(1) / (
                        S_sq_tr.unsqueeze(1) + targetalphas_tr[frac_idx : frac_idx + 1, :]
                    )
                    diff = y_tilde - M_tilde @ (sc_f * ols_rot_tr)
                    ss_res_by_frac[:, frac_idx] += ss_perp + (diff * diff).sum(dim=0)
            else:
                M = (test_cond_design_clean @ A) @ Vt_tr.T  # (n_test_tps, n_valid_rank)
                for frac_idx in range(n_fracs):
                    sc_f = S_sq_tr.unsqueeze(1) / (
                        S_sq_tr.unsqueeze(1) + targetalphas_tr[frac_idx : frac_idx + 1, :]
                    )
                    yp_f = M @ (sc_f * ols_rot_tr)  # (n_test_tps, chunk_voxels)
                    if is_partition:
                        diff = y_test_t - yp_f
                        ss_res_by_frac[:, frac_idx] += (diff * diff).sum(dim=0)
                    else:
                        predictions_by_frac[frac_idx][:, test_tps_t] = yp_f.T

        if is_partition:
            y_mean = data_clean.mean(dim=1, keepdim=True)
            ss_tot = ((data_clean - y_mean) ** 2).sum(dim=1)
            r2_by_frac = _cod_ratio(ss_res_by_frac, ss_tot.unsqueeze(1)).float()
        else:
            r2_by_frac = torch.zeros(chunk_voxels, n_fracs, device=device)
            for frac_idx in range(n_fracs):
                r2_by_frac[:, frac_idx] = compute_r2_metric(
                    actual_test_clean, predictions_by_frac[frac_idx], metric="cod"
                )

        xval_r2, best_frac_idx = r2_by_frac.max(dim=1)
        fracs_dev = torch.tensor(fracs, device=device, dtype=torch.float32)
        optimal_fracs = fracs_dev[best_frac_idx]

        # Refit on full already-projected data/design, reconstructing ONLY the
        # selected fraction per voxel (+ OLS when autoscale=True) instead of
        # multiplying Vt.T across all n_fracs fractions.
        factors_final = _fit_ridge_svd_factors(design_clean, data_clean.T, fracs, device)
        voxel_indices = torch.arange(chunk_voxels, device=device)
        if factors_final is None:
            betas_final = torch.zeros(chunk_voxels, n_trials, device=device, dtype=data_clean.dtype)
            betas_ols = betas_final
        else:
            Vt_f, S_sq_f, ols_rot_f, targetalphas_f = factors_final
            alpha_best = targetalphas_f[best_frac_idx, voxel_indices]
            sc_best = S_sq_f.unsqueeze(1) / (S_sq_f.unsqueeze(1) + alpha_best.unsqueeze(0))
            betas_final = (Vt_f.T @ (sc_best * ols_rot_f)).T
            if autoscale:
                frac_ols_idx = int(np.argmin(np.abs(fracs - 1.0)))
                alpha_ols = targetalphas_f[frac_ols_idx, :]
                sc_ols = S_sq_f.unsqueeze(1) / (S_sq_f.unsqueeze(1) + alpha_ols.unsqueeze(0))
                betas_ols = (Vt_f.T @ (sc_ols * ols_rot_f)).T
            else:
                betas_ols = betas_final

        # Compute final in-sample R² before autoscaling (see note below).
        y_pred_final = betas_final @ design_clean.T
        r2_final = compute_r2_metric(data_clean, y_pred_final, metric="cod")

        if autoscale:
            needs_scaling = optimal_fracs < 0.99
            n_scale = int(needs_scaling.sum().item())
            if n_scale > 0:
                regularized_batch = betas_final[needs_scaling, :]
                ols_batch = betas_ols[needs_scaling, :]
                reg_centered = regularized_batch - regularized_batch.mean(dim=1, keepdim=True)
                reg_var = torch.mean(reg_centered**2, dim=1)
                valid_variance = reg_var > 1e-8

                ones = torch.ones(
                    n_scale, n_trials, 1, dtype=regularized_batch.dtype, device=device
                )
                X_batch = torch.cat([regularized_batch.unsqueeze(2), ones], dim=2)
                XtX = torch.bmm(X_batch.transpose(1, 2), X_batch)
                Xty = torch.bmm(X_batch.transpose(1, 2), ols_batch.unsqueeze(2)).squeeze(2)
                XtX = XtX + 1e-10 * torch.eye(2, device=device).unsqueeze(0)
                scale_offset_batch = plinalg.solve(XtX, Xty)
                scales = scale_offset_batch[:, 0]
                offsets = scale_offset_batch[:, 1]

                finite_mask = torch.isfinite(scales) & torch.isfinite(offsets)
                in_range_mask = (scales > 0.0) & (scales < 100.0)
                valid_mask = valid_variance & finite_mask & in_range_mask
                invalid_mask = ~valid_mask
                scales[invalid_mask] = 1.0
                offsets[invalid_mask] = 0.0
                betas_final[needs_scaling, :] = scales.unsqueeze(
                    1
                ) * regularized_batch + offsets.unsqueeze(1)

        frac_ols_idx = n_fracs - 1
        r2_initial = r2_by_frac[:, frac_ols_idx]

    return {
        "betas": betas_final,
        "r2_initial": r2_initial,
        "r2_final": r2_final,
        "xval_r2": xval_r2,
        "optimal_fracs": optimal_fracs,
        "r2_by_frac": r2_by_frac,
    }


def _fit_ridge_chunk_with_per_voxel_designs(
    data_chunk: torch.Tensor,
    design_per_voxel: list[torch.Tensor],
    run_starts: list[int],
    nuisance_per_run: list[torch.Tensor],
    fracs: np.ndarray,
    cv_splits: list[tuple[list[int], list[int]]],
    trial_condition_ids: torch.Tensor,
    condition_design: torch.Tensor,
    autoscale: bool,
    device: torch.device,
    trial_run_ids: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """
    Fit ridge regression for a chunk with per-voxel design matrices

    Groups voxels by unique design matrices and processes each group in batch.
    This is efficient when many voxels share the same HRF/design.

    Parameters: same as _fit_ridge_chunk, except design_per_voxel is a list
    """
    chunk_voxels = data_chunk.shape[0]
    n_trials = design_per_voxel[0].shape[1]
    n_fracs = len(fracs)

    # Group voxels by exactly equal designs. A cheaper key (the design's sum)
    # let two different HRFs with equal mass share one fit.
    designs_stacked = torch.stack(design_per_voxel, dim=0)  # (chunk_voxels, n_timepoints, n_trials)
    _, design_ids = plinalg.unique_rows(designs_stacked.flatten(1), return_inverse=True)
    groups: dict[int, list[int]] = {}
    for i, gid in enumerate(design_ids.tolist()):
        groups.setdefault(gid, []).append(i)

    # Allocate output arrays
    betas_all = torch.zeros(chunk_voxels, n_trials, device=device)
    r2_initial_all = torch.zeros(chunk_voxels, device=device)
    r2_final_all = torch.zeros(chunk_voxels, device=device)
    xval_r2_all = torch.zeros(chunk_voxels, device=device)
    # A selected fraction in [0,1], not an accumulator: float32 like its source
    # (optimal_fracs is forced f32 for MPS) so the index_put scatter dtypes match.
    optimal_fracs_all = torch.zeros(chunk_voxels, device=device)
    r2_by_frac_all = torch.zeros(chunk_voxels, n_fracs, device=device)

    # Process each group
    for _hash_val, voxel_indices in groups.items():
        # Get data and design for this group
        group_data = data_chunk[voxel_indices, :]
        group_design = design_per_voxel[voxel_indices[0]]  # All have same design

        # Call single-design function
        group_results = _fit_ridge_chunk(
            group_data,
            group_design,
            run_starts,
            nuisance_per_run,
            fracs,
            cv_splits,
            trial_condition_ids,
            condition_design,
            autoscale,
            device,
            trial_run_ids=trial_run_ids,
        )

        # Scatter results back to output arrays (vectorized)
        idx = torch.tensor(voxel_indices, device=betas_all.device)
        betas_all[idx] = group_results["betas"]
        r2_initial_all[idx] = group_results["r2_initial"]
        r2_final_all[idx] = group_results["r2_final"]
        xval_r2_all[idx] = group_results["xval_r2"]
        optimal_fracs_all[idx] = group_results["optimal_fracs"]
        r2_by_frac_all[idx] = group_results["r2_by_frac"]

    return {
        "betas": betas_all,
        "r2_initial": r2_initial_all,
        "r2_final": r2_final_all,
        "xval_r2": xval_r2_all,
        "optimal_fracs": optimal_fracs_all,
        "r2_by_frac": r2_by_frac_all,
    }


def fit_ridge_single_trial(
    data: torch.Tensor,
    design_matrix: torch.Tensor,
    run_starts: list[int],
    tr: float,
    trial_condition_ids: torch.Tensor,
    condition_design: torch.Tensor,
    fracs: np.ndarray | None = None,
    nuisance: torch.Tensor | list[torch.Tensor] | None = None,
    polort: int | list[int] | None = None,
    cv_splits: list[tuple[list[int], list[int]]] | None = None,
    trial_labels: list[str] | None = None,
    trial_run_ids: torch.Tensor | None = None,
    autoscale: bool = True,
    chunk_size: int | None = None,
    device: torch.device | None = None,
    verbose: bool = False,
) -> RidgeResults:
    """
    Fit ridge regression with single-trial design using fracridge

    Uses cross-validation to select optimal ridge fraction per voxel.
    Supports per-voxel design matrices for HRF-specific regressors.

    Parameters
    ----------
    data : torch.Tensor, shape (n_voxels, n_timepoints)
        fMRI data
    design_matrix : torch.Tensor
        Single design: (n_timepoints, n_trials)
        Per-voxel designs: (n_voxels, n_timepoints, n_trials) for per-voxel HRFs
    run_starts : list of int
        Starting timepoint for each run
    tr : float
        Repetition time in seconds (for auto-determining polort)
    trial_condition_ids : torch.Tensor, shape (n_trials,)
        Condition index (0-indexed) for each trial. Used for CV prediction
        where single-trial betas are averaged within conditions.
    condition_design : torch.Tensor, shape (n_timepoints, n_conditions)
        Condition-level design matrix (sum of all trials per condition).
        Used for CV prediction of held-out runs.
    fracs : np.ndarray, optional
        Ridge fractions to test (1 = OLS, 0 = maximum regularization).
        Represents fraction of unregularized coefficient norm to retain.
        Default: np.arange(0.05, 1.05, 0.05) tests from heavy to light regularization.
    nuisance : list of torch.Tensor, optional
        Nuisance regressors per run (e.g., motion, noise PCs).
        Per-run format: list of (n_timepoints_run, n_nuisance)
        If None and polort is None, Legendre polynomials are added automatically.
    polort : int or list of int, optional
        Polynomial order for drift modeling: one for every run or one per run.
        If None (and no ``nuisance``), each run gets its own automatic degree
        (``cli_utils.auto_polort_per_run``). Set to -1 to disable polynomial drift.
    cv_splits : list of tuples, optional
        Cross-validation splits as (train_runs, test_runs).
        Default: leave-one-run-out
    trial_labels : list of str, optional
        Labels for each trial
    trial_run_ids : torch.Tensor, shape (n_trials,), optional
        Run index (0-indexed) for each trial. Returned by create_single_trial_design.
        When provided, CV condition-average betas are computed only from training-run
        trials, preventing contamination from test-run trial betas (which are
        undefined in training data and inflate cross-validated R² errors).
    autoscale : bool, default=True
        Apply GLMsingle-style post-hoc scaling to undo shrinkage bias.
        Fits a scale and offset transformation to match the unregularized (OLS)
        beta distribution. Recommended to keep True.
    chunk_size : int, default=10000
        Number of voxels to process at once
    device : torch.device, optional
        Device for computation
    verbose : bool, default=False
        Print progress

    Returns
    -------
    results : RidgeResults
        Ridge regression results with per-trial betas

    Notes
    -----
    This function implements the GLMsingle ridge regression approach:
    1. Build design matrix with trials + nuisance per run
    2. Cross-validate ridge fractions using LORO
    3. Select optimal fraction per voxel via CV R²
    4. Refit with optimal fraction for final beta estimates
    """
    from .core import construct_polynomial_matrix

    device = device or torch.device("cpu")
    n_voxels, n_timepoints = data.shape
    n_runs = len(run_starts)

    # Default ridge fractions (similar to GLMsingle)
    if fracs is None:
        fracs = np.arange(0.05, 1.05, 0.05)
    n_fracs = len(fracs)

    # Generate CV splits if not provided (LORO by default)
    if cv_splits is None:
        from .xval import generate_cv_splits

        cv_splits = generate_cv_splits(n_runs, strategy=1, n_perms=n_runs)

    # Determine if we have per-voxel designs
    per_voxel_design = isinstance(design_matrix, torch.Tensor) and design_matrix.ndim == 3

    if per_voxel_design:
        # Check if this is per-voxel (n_voxels, n_tp, n_trials) or per-HRF (n_hrfs, n_tp, n_trials)
        # Per-HRF designs are returned by create_single_trial_design when hrf_library is provided
        if design_matrix.shape[0] == n_voxels:
            # Per-voxel designs (each voxel has its own design matrix)
            n_trials = design_matrix.shape[2]
            design_per_voxel_list = [design_matrix[i, :, :] for i in range(n_voxels)]
            if verbose:
                n_unique_hrfs = len(plinalg.unique_rows(design_matrix[:100].flatten(1)))
                print(
                    f"  Per-voxel HRF designs detected (~{n_unique_hrfs} unique designs in first 100 voxels)"
                )
        else:
            # Per-HRF designs (n_hrfs, n_tp, n_trials) - not yet supported directly
            # Users should expand per-HRF designs to per-voxel before calling fit_ridge_single_trial
            raise ValueError(
                f"Per-HRF design matrix detected with shape {design_matrix.shape}, but "
                f"fit_ridge_single_trial expects either a single design matrix (n_timepoints, n_trials) "
                f"or per-voxel designs (n_voxels, n_timepoints, n_trials). "
                f"When using create_single_trial_design with hrf_library, you must provide "
                f"hrf_index_per_voxel and expand the designs to per-voxel before calling this function. "
                f"See create_single_trial_design documentation for per-voxel HRF handling."
            )
    else:
        n_trials = design_matrix.shape[1]
        design_per_voxel_list = None  # Will use single design for all voxels

    # Calculate run lengths (needed for nuisance splitting regardless of polort)
    run_lengths = np.diff(run_starts + [n_timepoints])

    from fastfuncstuff.cli_utils import auto_polort_per_run, polort_per_run, polort_summary

    # Auto-determine polort if needed: each run its own degree.
    if polort is None and nuisance is None:
        polort = auto_polort_per_run(run_lengths.tolist(), tr)

    # Build nuisance regressors per run
    # Following GLMsingle: combine [polynomials, extra_regressors] like combinedmatrix
    nuisance_per_run = []

    # First, build polynomial regressors if needed
    poly_per_run = []
    if polort is not None:
        for run_idx, run_polort in enumerate(polort_per_run(polort, n_runs)):
            run_length = run_lengths[run_idx]
            poly = construct_polynomial_matrix(int(run_length), run_polort, device=device)
            poly_per_run.append(poly)

    # Second, get user-provided nuisance (e.g., noise PCs, motion, etc.)
    extra_per_run = []
    if nuisance is not None:
        if isinstance(nuisance, list):
            extra_per_run = nuisance
        else:
            # Split by runs
            for run_idx in range(n_runs):
                start_tp = run_starts[run_idx]
                run_length = run_lengths[run_idx]
                extra_per_run.append(nuisance[start_tp : start_tp + run_length, :])

    # Combine polynomials + extra regressors (like GLMsingle's combinedmatrix)
    for run_idx in range(n_runs):
        run_length = run_lengths[run_idx]

        regressors_for_run = []
        if poly_per_run:
            regressors_for_run.append(poly_per_run[run_idx])
        if extra_per_run:
            regressors_for_run.append(extra_per_run[run_idx])

        if regressors_for_run:
            combined = torch.cat([r.to(device) for r in regressors_for_run], dim=1)
            nuisance_per_run.append(combined)
        else:
            # No nuisance at all
            nuisance_per_run.append(torch.zeros((run_length, 0), device=device))

    n_nuisance = nuisance_per_run[0].shape[1] if len(nuisance_per_run) > 0 else 0
    n_polys = poly_per_run[0].shape[1] if poly_per_run else 0
    n_extra = extra_per_run[0].shape[1] if extra_per_run else 0

    if verbose:
        print("\nRidge regression single-trial estimation")
        print(f"  Voxels: {n_voxels:,}")
        print(f"  Timepoints: {n_timepoints}")
        print(f"  Trials: {n_trials}")
        nuisance_desc = []
        if n_polys > 0:
            nuisance_desc.append(f"{n_polys} polys (polort={polort_summary(polort)})")
        if n_extra > 0:
            nuisance_desc.append(f"{n_extra} extra")
        if nuisance_desc:
            print(f"  Nuisance per run: {n_nuisance} total ({', '.join(nuisance_desc)})")
        else:
            print("  Nuisance per run: none")
        print(f"  Ridge fractions: {n_fracs} ({fracs[0]:.2f} to {fracs[-1]:.2f})")
        print(f"  CV strategy: {len(cv_splits)} folds")
        print()

    # Determine chunk size (memory-aware if not specified)
    if chunk_size is None:
        # Per-voxel designs: size for the max trials across voxels.
        n_regressors = n_trials if per_voxel_design else design_matrix.shape[1]
        # "ridge_cv", not "ridge": unless the folds test every run exactly once, a
        # chunk holds a full-length prediction timeseries per fraction.
        tested = sorted(r for _, te in cv_splits for r in te)
        partition = tested == list(range(len(run_starts)))
        chunk_size = estimate_chunk_size(
            n_voxels=n_voxels,
            n_timepoints=n_timepoints,
            n_regressors=n_regressors,
            device=device,
            operation="ridge_cv",
            n_fractions=n_fracs,
            n_runs=len(run_starts),
            n_splits=len(run_starts) if partition else 0,
        )
        if verbose:
            print(f"  Auto-determined chunk size: {chunk_size:,} voxels")

    # Process in chunks
    n_chunks = (n_voxels + chunk_size - 1) // chunk_size

    # Output accumulators
    betas_single_trial = torch.zeros(n_voxels, n_trials, device="cpu")
    r2_initial = torch.zeros(n_voxels, device="cpu")
    r2_final = torch.zeros(n_voxels, device="cpu")
    xval_r2 = torch.zeros(n_voxels, device="cpu")
    optimal_fracs_per_voxel = torch.zeros(n_voxels, device="cpu")
    r2_by_frac = torch.zeros(n_voxels, n_fracs, device="cpu")

    if verbose:
        try:
            from tqdm import tqdm

            chunk_iter = tqdm(range(n_chunks), desc="Ridge fitting", unit="chunk")
        except ImportError:
            chunk_iter = range(n_chunks)
            print(f"Processing {n_chunks} chunks...")
    else:
        chunk_iter = range(n_chunks)

    for chunk_idx in chunk_iter:
        chunk_start = chunk_idx * chunk_size
        chunk_end = min(chunk_start + chunk_size, n_voxels)

        # Get chunk data
        data_chunk = data[chunk_start:chunk_end, :].to(device)

        # Fit ridge for this chunk
        trial_run_ids_dev = trial_run_ids.to(device) if trial_run_ids is not None else None

        if per_voxel_design:
            # Per-voxel designs: extract designs for this chunk
            chunk_designs = design_per_voxel_list[chunk_start:chunk_end]
            chunk_results = _fit_ridge_chunk_with_per_voxel_designs(
                data_chunk=data_chunk,
                design_per_voxel=chunk_designs,
                run_starts=run_starts,
                nuisance_per_run=nuisance_per_run,
                fracs=fracs,
                cv_splits=cv_splits,
                trial_condition_ids=trial_condition_ids.to(device),
                condition_design=condition_design.to(device),
                autoscale=autoscale,
                device=device,
                trial_run_ids=trial_run_ids_dev,
            )
        else:
            # Single design: use directly
            chunk_results = _fit_ridge_chunk(
                data_chunk=data_chunk,
                design_matrix=design_matrix,
                run_starts=run_starts,
                nuisance_per_run=nuisance_per_run,
                fracs=fracs,
                cv_splits=cv_splits,
                trial_condition_ids=trial_condition_ids.to(device),
                condition_design=condition_design.to(device),
                autoscale=autoscale,
                device=device,
                trial_run_ids=trial_run_ids_dev,
            )

        # Store results
        betas_single_trial[chunk_start:chunk_end, :] = chunk_results["betas"].cpu()
        r2_initial[chunk_start:chunk_end] = chunk_results["r2_initial"].cpu()
        r2_final[chunk_start:chunk_end] = chunk_results["r2_final"].cpu()
        xval_r2[chunk_start:chunk_end] = chunk_results["xval_r2"].cpu()
        optimal_fracs_per_voxel[chunk_start:chunk_end] = chunk_results["optimal_fracs"].cpu()
        r2_by_frac[chunk_start:chunk_end, :] = chunk_results["r2_by_frac"].cpu()

    if verbose:
        print()
        print("Ridge regression complete")
        print(f"  Initial R² (OLS): {r2_initial.median():.4f} (median)")
        print(f"  Final R² (ridge): {r2_final.median():.4f} (median)")
        print(f"  CV R²: {xval_r2.median():.4f} (median)")
        print(f"  Improvement: {(r2_final.median() - r2_initial.median()):.4f}")
        print()

    # Build metadata
    metadata = {
        "n_voxels": n_voxels,
        "n_timepoints": n_timepoints,
        "n_trials": n_trials,
        "n_nuisance": n_nuisance,
        "polort": polort,
        "n_fracs": n_fracs,
        "fracs": fracs.tolist(),
        "cv_folds": len(cv_splits),
        "tr": tr,
    }

    return RidgeResults(
        betas_single_trial=betas_single_trial,
        r2=r2_final,
        r2_initial=r2_initial,
        xval_r2=xval_r2,
        optimal_fracs=optimal_fracs_per_voxel,
        r2_by_frac=r2_by_frac,
        trial_labels=trial_labels or [f"trial_{i:03d}" for i in range(n_trials)],
        metadata=metadata,
    )


def load_hrf_indices(hrf_index_file: str, mask: np.ndarray | None = None) -> torch.Tensor:
    """
    Load HRF indices from HRFoptfast output

    Parameters
    ----------
    hrf_index_file : str
        Path to {prefix}_hrf_index.nii.gz from HRFoptfast
    mask : np.ndarray, optional
        Boolean mask to apply (if data was masked)

    Returns
    -------
    hrf_indices : torch.Tensor, shape (n_voxels,)
        HRF index per voxel (0-indexed, converted from 1-indexed NIFTI).  Voxels
        ffs_hrfopt never assigned come back as -1, which indexes the LAST curve:
        resolve them with ``cli_utils.assign_unassigned_hrf`` before use.
    """
    from fastfuncstuff.io.afni import load_nifti

    img = load_nifti(hrf_index_file)
    hrf_data = img.get_fdata()

    # ffs_hrfopt writes hrf_index as 4D with two sub-briks:
    # [0] = chosen HRF index (1..N_HRFS) — the actual per-voxel pick
    # [1] = per-voxel quality/score
    # Older runs and other writers produce a 3D single-volume file. Accept
    # both shapes; always read sub-brik 0 from a 4D file.
    if hrf_data.ndim == 4:
        hrf_data = hrf_data[..., 0]

    # Convert from 1-indexed (NIFTI) to 0-indexed (Python)
    hrf_data = hrf_data - 1.0

    if mask is not None:
        hrf_data = hrf_data.reshape(-1)[np.asarray(mask).reshape(-1)]
    else:
        hrf_data = hrf_data.flatten()

    return torch.from_numpy(hrf_data).long()


def load_noise_pcs(
    noise_pc_file: str, run_starts: list[int], n_timepoints: int
) -> list[torch.Tensor]:
    """
    Load noise PCs from Denoisefast output

    Parameters
    ----------
    noise_pc_file : str
        Path to {prefix}_noise_pcs.xmat.1D from Denoisefast
    run_starts : list of int
        Starting timepoint for each run
    n_timepoints : int
        Total number of timepoints

    Returns
    -------
    noise_pcs_per_run : list of torch.Tensor
        List of per-run noise PC matrices, each (n_timepoints_run, n_pcs)
    """
    # Load PC timecourses
    pcs = np.loadtxt(noise_pc_file)  # (n_timepoints, n_pcs)
    pcs_tensor = torch.from_numpy(pcs).float()

    # Split by run
    n_runs = len(run_starts)
    pcs_per_run = []

    # Compute run lengths using the same pattern as slice_by_runs
    run_lengths = np.diff(run_starts + [n_timepoints])

    for run_idx in range(n_runs):
        start_tp = run_starts[run_idx]
        run_length = run_lengths[run_idx]
        pcs_per_run.append(pcs_tensor[start_tp : start_tp + run_length, :])

    return pcs_per_run
