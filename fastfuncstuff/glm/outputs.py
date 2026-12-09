"""Utilities for exporting GLM analysis results to neuroimaging formats."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

try:
    import nibabel as nib
except ImportError as exc:  # pragma: no cover - nibabel should be installed alongside package
    raise ImportError(
        "nibabel is required to write GLM results as NIfTI files. Install it with `pip install nibabel`."
    ) from exc

from fastfuncstuff.io.afni import save_nifti

from .arma import ARMA11Results
from .core import GLMResults

ResultsLike = GLMResults | ARMA11Results


def extract_onset_times_from_design(
    design_matrix: np.ndarray, column_indices: list[int]
) -> list[int]:
    """
    Extract onset times for stimulus columns from design matrix.

    For each stimulus column, finds the first timepoint where the column becomes non-zero.
    This represents the onset time of that stimulus.

    Parameters
    ----------
    design_matrix : np.ndarray
        Design matrix (n_timepoints, n_regressors)
    column_indices : list of int
        Column indices to extract onset times for

    Returns
    -------
    onset_times : list of int
        Onset timepoint for each column (same length as column_indices)
    """
    onset_times = []

    for col_idx in column_indices:
        column = design_matrix[:, col_idx]

        # Find first non-zero timepoint
        nonzero_indices = np.nonzero(column)[0]

        if len(nonzero_indices) > 0:
            onset_time = int(nonzero_indices[0])
        else:
            # Column is all zeros - use large value to sort to end
            onset_time = len(column) + col_idx  # Add col_idx to maintain stable sort

        onset_times.append(onset_time)

    return onset_times


def single_trial_order(
    design_matrix: np.ndarray,
    stim_indices: list[int],
    stim_labels: list[str] | None,
    n_stim_keep: int | None = None,
) -> tuple[list[int], list[str] | None, list[int], list[int]]:
    """Trial columns in presentation order: ``(order, labels, onsets, stim_indices)``.

    ``order`` indexes the (truncated) stimulus columns; ``labels`` is already
    reordered, ``onsets`` (TR of first non-zero) and ``stim_indices`` are not.
    Ties keep column order. ``n_stim_keep`` drops trailing non-trial columns, as in
    :func:`write_single_trials_output`.
    """
    if n_stim_keep is not None:
        stim_indices = list(stim_indices)[:n_stim_keep]
        if stim_labels is not None:
            stim_labels = list(stim_labels)[:n_stim_keep]
    onset_times = extract_onset_times_from_design(design_matrix, stim_indices)
    order = sorted(range(len(onset_times)), key=lambda i: (onset_times[i], i))
    labels = [stim_labels[i] for i in order] if stim_labels else None
    return order, labels, onset_times, list(stim_indices)


def write_single_trials_output(
    results: ResultsLike,
    output_path: str | Path,
    design_matrix: np.ndarray,
    stim_indices: list[int],
    stim_labels: list[str] | None,
    n_stim_keep: int | None = None,
) -> Path:
    """
    Write single-trial betas reordered by presentation time.

    Parameters
    ----------
    results : GLMResults or ARMA11Results
        Results object with betas attribute
    output_path : str or Path
        Output file path (e.g., "ols_single.nii.gz")
    design_matrix : np.ndarray
        Full design matrix (n_timepoints, n_regressors)
    stim_indices : list of int
        Column indices for stimulus regressors
    stim_labels : list of str, optional
        Labels for stimulus regressors
    n_stim_keep : int, optional
        Keep only the first N stimulus columns. The task block can end in
        columns that are not trials -- a continuous ``-stim_event_vec``
        background, say -- and those have no onset time to sort by and no row
        in the companion trial table, so they must not reach a file whose whole
        contract is "one sub-brick per trial, in presentation order".

    Returns
    -------
    output_path : Path
        Path to written file
    """
    sort_indices, labels_reordered, onset_times, stim_indices = single_trial_order(
        design_matrix, stim_indices, stim_labels, n_stim_keep
    )

    # Reorder betas by onset time
    # Task columns lead the design, so beta column i is stim column i whether
    # `results` holds the full beta set or only the stimulus ones.
    betas_np = _ensure_numpy(results.betas)
    betas_reordered = betas_np[:, sort_indices]  # (n_voxels, n_stimuli)

    # Reshape to volume
    affine = getattr(results, "affine", np.eye(4))
    volume_shape = _resolve_shape(results, None)
    voxel_mask = _get_voxel_mask(results)
    betas_vol = _reshape_parameter_map(betas_reordered, volume_shape, voxel_mask)

    # Write NIfTI file with complete header preservation
    tr = getattr(results, "tr", None)
    img = _create_nifti_with_header(betas_vol, affine, results, tr)
    # Honour whichever NIfTI extension the caller asked for, defaulting to
    # .nii.gz when there is none. The old "ensure .nii.gz" branch only
    # recognised .nii/.nii.gz, so a -prefix of out.nii.zst fell through to the
    # else and was written as out.nii.zst.nii.gz.
    from fastfuncstuff.cli_utils import parse_prefix

    prefix_info = parse_prefix(str(output_path))
    output_path = Path(prefix_info.stem + prefix_info.nifti_ext)
    save_nifti(
        np.asarray(img.dataobj),
        output_path=output_path,
        affine=img.affine,
        tr=tr,
        header=img.header,
    )

    # Write labels as JSON sidecar
    if labels_reordered:
        json_path = Path(prefix_info.stem + ".json")
        with json_path.open("w") as f:
            json.dump(
                {
                    "Description": "Single-trial betas reordered by presentation time (onset order)",
                    "Labels": labels_reordered,
                    "OnsetTimes": [onset_times[i] for i in sort_indices],
                    "OriginalColumnIndices": [stim_indices[i] for i in sort_indices],
                },
                f,
                indent=2,
            )

    return output_path


def _ensure_numpy(array: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert torch tensors to numpy arrays (float32)."""
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy().astype(np.float32, copy=False)
    if array.dtype != np.float32:
        return array.astype(np.float32, copy=False)
    return array


def _resolve_shape(results: ResultsLike, volume_shape: Sequence[int] | None) -> Sequence[int]:
    """Resolve spatial shape from results metadata or caller fallback.

    Parameters
    ----------
    results : ResultsLike
        GLM-like results object containing optional shape metadata.
    volume_shape : sequence of int or None
        Optional fallback shape ``(nx, ny, nz)``.

    Returns
    -------
    Sequence[int]
        Resolved 3D spatial shape.
    """
    if results.original_shape is not None:
        return results.original_shape
    full_shape = getattr(results, "full_shape", None)
    if full_shape is not None:
        return tuple(int(dim) for dim in full_shape)
    if volume_shape is None:
        raise ValueError(
            "GLM results do not contain spatial shape information. Provide `volume_shape=(nx, ny, nz)`"
        )
    if len(volume_shape) != 3:
        raise ValueError("volume_shape must be a 3-tuple (nx, ny, nz)")
    return tuple(int(dim) for dim in volume_shape)


def reconstruct_partial_timeseries(
    betas: np.ndarray | torch.Tensor,
    design: np.ndarray | torch.Tensor,
    column_indices: Sequence[int] | np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Reconstruct the fitted signal explained by a subset of design columns.

    Returns ``betas[:, column_indices] @ design[:, column_indices].T`` as a
    ``(n_voxels, n_timepoints)`` float32 array — the timeseries the model
    attributes to those columns alone. Splitting the design into nuisance and
    task columns lets a caller rebuild the nuisance-only fit (for -save_nuisance)
    or the task-only fit (the task half of -save_clean) without re-running the
    GLM. ``betas`` is ``(n_voxels, n_regressors)`` and ``design`` is
    ``(n_timepoints, n_regressors)`` over the *full* fitted design.
    """
    b = _ensure_numpy(betas)
    x = _ensure_numpy(design)
    idx = np.asarray(
        column_indices.tolist() if isinstance(column_indices, torch.Tensor) else column_indices,
        dtype=np.int64,
    )
    return b[:, idx] @ x[:, idx].T


def recover_full_betas(
    task_betas: np.ndarray | torch.Tensor,
    predicted: np.ndarray | torch.Tensor,
    design: np.ndarray | torch.Tensor,
    task_indices: Sequence[int],
) -> np.ndarray:
    """Rebuild full-design betas from a fit that stored only the task columns.

    A StimBots/StimTops fit solves the *full* design and keeps only the task
    betas, so the nuisance betas are gone but the full fitted signal
    ``predicted = X @ beta`` is not. The nuisance part of it,
    ``predicted - X_task @ beta_task``, lies in the column space of ``X_nuis``,
    so ``pinv(X_nuis)`` recovers ``beta_nuis`` exactly when ``X_nuis`` has full
    column rank, and the minimum-norm betas with the same fitted signal when it
    does not. One ``(n_nuis, n_time)`` pseudo-inverse, no refit.
    """
    b_task = _ensure_numpy(task_betas).astype(np.float64)
    pred = _ensure_numpy(predicted)
    x = _ensure_numpy(design).astype(np.float64)
    n_vox, p = pred.shape[0], x.shape[1]
    task = np.asarray(list(task_indices), dtype=np.int64)
    nuis = np.setdiff1d(np.arange(p), task)
    full = np.zeros((n_vox, p), dtype=np.float32)
    full[:, task] = b_task
    if nuis.size:
        nuis_fit = pred - b_task @ x[:, task].T
        # The design reached us as float32, so a column that is an exact
        # combination of others is only redundant to ~1e-7 after rounding; the
        # default cutoff would treat it as real and amplify the rounding.
        full[:, nuis] = nuis_fit @ np.linalg.pinv(x[:, nuis], rtol=1e-6).T
    return full


def find_baseline_columns(
    design: np.ndarray | torch.Tensor,
    candidate_indices: Sequence[int] | np.ndarray | torch.Tensor,
) -> list[int]:
    """Return the candidate columns that are per-run baselines (polort degree 0).

    A degree-0 polynomial is constant over the run it spans and zero elsewhere
    (block-diagonal), so it is detected numerically as "constant wherever it is
    nonzero". Doing it by value rather than by label keeps it robust to the
    differing polort label conventions across design paths (``Run#kPol#0`` vs
    ``rNN_polyP`` vs ``polyNN``). Used by ffs_reml -save_per_run_polort to keep
    the per-run baselines in the clean timeseries instead of a single grand mean.
    """
    x = _ensure_numpy(design)
    out: list[int] = []
    for i in (
        candidate_indices.tolist()
        if isinstance(candidate_indices, torch.Tensor)
        else list(candidate_indices)
    ):
        col = x[:, i]
        nz = col[col != 0.0]
        if nz.size > 0 and np.allclose(nz, nz[0]):
            out.append(int(i))
    return out


def slice_glm_results(
    results: ResultsLike,
    indices: list[int] | np.ndarray | torch.Tensor,
) -> ResultsLike:
    """
    Create a new results object with only selected regressors.

    Works with both GLMResults (OLS) and ARMA11Results objects. Preserves
    spatial metadata and handles both torch tensors and numpy arrays.

    Parameters
    ----------
    results : GLMResults or ARMA11Results
        Original GLM results to slice
    indices : list of int, or array
        Regressor indices to keep (0-indexed)

    Returns
    -------
    sliced : GLMResults or ARMA11Results
        New results object with only selected regressors

    Examples
    --------
    >>> # Extract only stimulus regressors (columns 0-3)
    >>> stim_results = slice_glm_results(results, [0, 1, 2, 3])
    >>>
    >>> # Use with AFNI design info
    >>> design_info = ffs.read_afni_design_matrix('X.xmat.1D')
    >>> stim_indices = design_info['stim_bots']
    >>> stim_results = slice_glm_results(results, stim_indices)

    Notes
    -----
    - Scalar attributes (R², sigma², ARMA params) are copied unchanged
    - Regressor-specific attributes (betas, tstats) are sliced
    - Covariance matrices (var_betas, xtx_inv) are sliced in both dimensions
    - Time-series attributes (residuals, predicted) are copied unchanged
    - Uses .clone() for torch tensors and .copy() for numpy arrays to avoid aliasing
    """
    import torch

    # Convert indices to list for consistent indexing
    if isinstance(indices, torch.Tensor):
        indices = indices.cpu().numpy().tolist()
    elif isinstance(indices, np.ndarray):
        indices = indices.tolist()

    # Create new instance of same type
    sliced = type(results)()

    # Copy scalar attributes (common to both GLMResults and ARMA11Results)
    sliced.r2 = results.r2
    sliced.sigma2 = results.sigma2
    sliced.dof = results.dof
    sliced.tr = results.tr

    # Copy spatial metadata
    if hasattr(results, "voxel_mask"):
        sliced.voxel_mask = results.voxel_mask
    if hasattr(results, "full_shape"):
        sliced.full_shape = results.full_shape
    if hasattr(results, "affine"):
        sliced.affine = results.affine
    if hasattr(results, "original_shape"):
        sliced.original_shape = results.original_shape

    # Copy ARMA-specific attributes (only if present)
    if hasattr(results, "arma_params"):
        sliced.arma_params = results.arma_params
    if hasattr(results, "arma_lambda"):
        sliced.arma_lambda = results.arma_lambda
    if hasattr(results, "reml_likelihood"):
        sliced.reml_likelihood = results.reml_likelihood

    # Slice regressor-specific attributes
    # IMPORTANT: Use .clone() for tensors and .copy() for arrays to create independent copies
    if results.betas is not None:
        if torch.is_tensor(results.betas):
            sliced.betas = results.betas[:, indices].clone()
        else:
            sliced.betas = results.betas[:, indices].copy()

    if results.tstats is not None:
        if torch.is_tensor(results.tstats):
            sliced.tstats = results.tstats[:, indices].clone()
        else:
            sliced.tstats = results.tstats[:, indices].copy()

    if results.fstats is not None:
        # F-stat is for ALL regressors - keep original for now
        # (Recomputing F-stat for subset would require re-fitting)
        sliced.fstats = results.fstats

    # Slice covariance matrices (regressor-specific in both dimensions)
    if hasattr(results, "var_betas") and results.var_betas is not None:
        # ARMA results: var_betas is (n_voxels, n_regressors, n_regressors)
        if torch.is_tensor(results.var_betas):
            sliced.var_betas = results.var_betas[:, indices, :][:, :, indices].clone()
        else:
            sliced.var_betas = results.var_betas[:, indices, :][:, :, indices].copy()

    if hasattr(results, "xtx_inv") and results.xtx_inv is not None:
        # OLS results: xtx_inv is (n_regressors, n_regressors)
        if torch.is_tensor(results.xtx_inv):
            sliced.xtx_inv = results.xtx_inv[indices, :][:, indices].clone()
        else:
            sliced.xtx_inv = results.xtx_inv[indices, :][:, indices].copy()

    # Copy time-series attributes (not regressor-specific)
    if hasattr(results, "residuals"):
        sliced.residuals = results.residuals
    if hasattr(results, "predicted"):
        sliced.predicted = results.predicted
    if hasattr(results, "residuals_whitened"):
        sliced.residuals_whitened = results.residuals_whitened

    # Handle OLS results embedded in ARMA results
    if hasattr(results, "ols_results") and results.ols_results is not None:
        sliced.ols_results = slice_glm_results(results.ols_results, indices)

    return sliced


def _build_affine(affine: np.ndarray | None, voxel_size: Sequence[float]) -> np.ndarray:
    """Build affine from voxel size when explicit affine is unavailable.

    Parameters
    ----------
    affine : np.ndarray or None
        Existing affine matrix.
    voxel_size : sequence of float
        Voxel sizes along x/y/z axes.

    Returns
    -------
    np.ndarray
        Affine matrix for output image construction.
    """
    if affine is not None:
        return affine
    mat = np.eye(4, dtype=np.float32)
    mat[0, 0] = voxel_size[0]
    mat[1, 1] = voxel_size[1]
    mat[2, 2] = voxel_size[2]
    return mat


def _get_voxel_mask(results: ResultsLike) -> np.ndarray | None:
    """Extract voxel mask from results object as numpy bool array.

    Parameters
    ----------
    results : ResultsLike
        Results object potentially containing ``voxel_mask``.

    Returns
    -------
    np.ndarray or None
        Boolean mask array, or ``None`` when absent.
    """
    mask = getattr(results, "voxel_mask", None)
    if mask is None:
        return None
    if isinstance(mask, torch.Tensor):
        return mask.detach().cpu().numpy().astype(bool, copy=False)
    return np.asarray(mask, dtype=bool)


def _reshape_parameter_map(
    data: np.ndarray,
    volume_shape: Sequence[int],
    voxel_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Reshape flat parameter arrays back to 3D/4D image space.

    Parameters
    ----------
    data : np.ndarray
        Parameter array, either ``(n_vox,)`` or ``(n_vox, n_maps)``.
    volume_shape : sequence of int
        Spatial shape ``(nx, ny, nz)``.
    voxel_mask : np.ndarray or None, default=None
        Optional flat boolean mask used for sparse fitting.

    Returns
    -------
    np.ndarray
        Parameter map reshaped into full volume space.
    """
    if voxel_mask is None:
        if data.ndim == 2:
            return data.reshape(*volume_shape, data.shape[1])
        if data.ndim == 1:
            return data.reshape(*volume_shape)
        return data

    mask_flat = voxel_mask.reshape(-1)
    flat_size = int(np.prod(volume_shape))

    if data.ndim == 2:
        n_maps = data.shape[1]
        vol = np.zeros((flat_size, n_maps), dtype=data.dtype)
        vol[mask_flat] = data
        return vol.reshape(*volume_shape, n_maps)

    if data.ndim == 1:
        vol = np.zeros(flat_size, dtype=data.dtype)
        vol[mask_flat] = data
        return vol.reshape(*volume_shape)

    raise ValueError("Data must be 1D or 2D when using a voxel mask")


def _strip_imaging_extension(filepath: str) -> str:
    """
    Strip AFNI/NIfTI extension from filepath, preserving periods in base name.

    Examples
    --------
    >>> _strip_imaging_extension("stats.blur.2mm+tlrc.HEAD")
    'stats.blur.2mm'
    >>> _strip_imaging_extension("errts.sub-01.nii.gz")
    'errts.sub-01'
    >>> _strip_imaging_extension("errts.sub-01.nii.zst")
    'errts.sub-01'
    """
    # Longest first so ".nii.zst"/".nii.gz" win over ".nii". Mirrors
    # replace_afni_extension so zstd intermediates strip like gzip ones.
    EXTENSIONS = [
        "+orig.BRIK.gz",
        "+tlrc.BRIK.gz",
        "+orig.BRIK",
        "+tlrc.BRIK",
        "+orig.HEAD",
        "+tlrc.HEAD",
        ".nii.zst",
        ".nii.gz",
        ".nii",
        ".func.gii",
        ".shape.gii",
        ".gii",
    ]

    for ext in EXTENSIONS:
        if filepath.endswith(ext):
            return filepath[: -len(ext)]

    return filepath


def _normalize_output_path(output_path: str | Path) -> tuple[Path, str]:
    """
    Normalize output path and detect format from extension.

    IMPORTANT: Preserves periods in filenames (e.g., "stats.blur.2mm")
    Uses _strip_imaging_extension() instead of Path.with_suffix()

    Returns
    -------
    path : Path
        Normalized path object
    format : str
        File format: 'nifti', 'nifti_gz', or 'afni'
    """
    output_path = Path(output_path)
    path_str = str(output_path)

    # Detect format from extension
    if path_str.endswith((".HEAD", ".head")):
        base = _strip_imaging_extension(path_str)
        return Path(base), "afni"
    elif path_str.endswith((".BRIK.gz", ".brik.gz", ".BRIK", ".brik")):
        base = _strip_imaging_extension(path_str)
        return Path(base), "afni"
    elif path_str.endswith((".nii.zst", ".NII.ZST")):
        return output_path, "nifti_zst"
    elif path_str.endswith((".nii.gz", ".NII.GZ")):
        return output_path, "nifti_gz"
    elif path_str.endswith((".nii", ".NII")):
        return output_path, "nifti"
    elif path_str.lower().endswith(".gii"):
        return output_path, "gifti"
    else:
        # Default to NIfTI compressed - ADD extension, don't replace
        return Path(path_str + ".nii.gz"), "nifti_gz"


def _create_nifti_with_header(
    data: np.ndarray,
    affine: np.ndarray,
    results: ResultsLike | None = None,
    tr: float | None = None,
) -> nib.Nifti1Image:
    """
    Create NIfTI image preserving complete header from original data.

    Parameters
    ----------
    data : ndarray
        Image data (3D or 4D)
    affine : ndarray
        4x4 affine matrix
    results : GLMResults or ARMA11Results, optional
        If provided and has nifti_header attribute, uses complete header
    tr : float, optional
        TR to set in header if creating new header

    Returns
    -------
    img : Nifti1Image
        NIfTI image with complete header metadata preserved
    """
    nifti_header = getattr(results, "nifti_header", None) if results is not None else None

    if nifti_header is not None:
        # Copy the complete header from original data
        import copy

        new_header = copy.deepcopy(nifti_header)
        # Update shape AND dtype to match new data: a header copied from an
        # int16 source would otherwise quantize our float stats on write.
        new_header.set_data_shape(data.shape)
        new_header.set_data_dtype(data.dtype)
        # Surface data load as NIfTI-2 (V, 1, 1, T): NIfTI-1 dims stop at 32,767.
        # Wrapping that header in a Nifti1Image makes nibabel squeeze it back into
        # NIfTI-1 with its "large vector Freesurfer hack" and a sizeof_hdr complaint.
        cls = nib.Nifti2Image if isinstance(new_header, nib.Nifti2Header) else nib.Nifti1Image
        img = cls(data, affine, header=new_header)
    else:
        # Fallback: Create basic header
        img = nib.Nifti1Image(data, affine)
        img.header.set_xyzt_units(xyz="mm", t="sec")
        if tr is not None:
            img.header["pixdim"][4] = float(tr)

    return img


def write_glm_results_nifti(
    results: ResultsLike,
    output_dir: str | Path,
    prefix: str = "glm",
    condition_names: Sequence[str] | None = None,
    include_beta: bool = True,
    include_tstat: bool = True,
    include_fstat: bool = True,
    include_r2: bool = True,
    include_mean: bool = True,
    include_sigma: bool = False,
    write_residuals: bool = False,
    write_predictions: bool = False,
    volume_shape: Sequence[int] | None = None,
    affine: np.ndarray | None = None,
    voxel_size: Sequence[float] = (2.0, 2.0, 2.0),
    dtype: np.dtype | str = np.float32,
) -> dict:
    """
    Write GLM analysis outputs to NIfTI files with AFNI-style stacking of betas and t-stats.

    Parameters
    ----------
    results : GLMResults or ARMA11Results
        Output from `fit_glm` or `fit_glm_arma11`.
    output_dir : str or Path
        Destination directory; created if needed.
    prefix : str
        Base filename for generated files (default "glm").
    condition_names : sequence of str, optional
        Labels for regressors/conditions. If None, generic names are generated.
    include_beta / include_tstat / include_fstat / include_r2 / include_mean / include_sigma : bool
        Toggle which maps are written. F-statistics are appended after beta/t-stat stacks.
    write_residuals / write_predictions : bool
        If True, residual or predicted timeseries are written as 4D volumes. Requires these
        arrays to be present in `results`.
    volume_shape : tuple, optional
        Override the spatial shape when results were computed on flattened data.
    affine : np.ndarray, optional
        4x4 affine matrix for spatial orientation. Defaults to diagonal with specified voxel size.
    voxel_size : tuple of float
        Used only when `affine` is None.
    dtype : numpy dtype
        Output datatype (default float32).

    Returns
    -------
    outputs : dict
        Mapping of logical artifact names to written file paths.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    volume_shape = _resolve_shape(results, volume_shape)
    affine_mat = _build_affine(affine, voxel_size)
    dtype = np.dtype(dtype)
    tr = getattr(results, "tr", None)
    voxel_mask = _get_voxel_mask(results)

    betas_np = _ensure_numpy(results.betas)
    betas_vol = _reshape_parameter_map(betas_np, volume_shape, voxel_mask)
    n_regressors = betas_vol.shape[-1] if betas_vol.ndim == 4 else 1

    if condition_names is not None and len(condition_names) != n_regressors:
        raise ValueError(
            f"Provided condition_names has length {len(condition_names)} but results contain {n_regressors} regressors"
        )
    if condition_names is None:
        condition_names = [f"cond_{i + 1:02d}" for i in range(n_regressors)]

    stats_stack: list[np.ndarray] = []
    stats_labels: list[dict] = []

    if include_beta:
        for idx, name in enumerate(condition_names):
            stats_stack.append(np.asarray(betas_vol[..., idx], dtype=dtype))
            stats_labels.append({"condition": name, "metric": "beta"})

    if include_tstat and getattr(results, "tstats", None) is not None:
        tstats_np = _ensure_numpy(results.tstats)
        tstats_vol = _reshape_parameter_map(tstats_np, volume_shape, voxel_mask)
        for idx, name in enumerate(condition_names):
            stats_stack.append(np.asarray(tstats_vol[..., idx], dtype=dtype))
            stats_labels.append({"condition": name, "metric": "tstat"})
    elif include_tstat:
        raise ValueError(
            "T-statistics requested but not present in results. Re-run GLM with t-stats enabled."
        )

    outputs = {}

    if stats_stack:
        stats_data = np.stack(stats_stack, axis=-1)
        stats_img = _create_nifti_with_header(
            stats_data.astype(dtype, copy=False), affine_mat, results, tr
        )
        stats_path = output_dir / f"{prefix}_stats.nii.gz"
        save_nifti(
            np.asarray(stats_img.dataobj),
            output_path=stats_path,
            affine=stats_img.affine,
            tr=tr,
            header=stats_img.header,
        )
        outputs["stats"] = stats_path

        label_path = output_dir / f"{prefix}_stats.json"
        with label_path.open("w", encoding="utf-8") as f:
            json.dump({"volumes": stats_labels}, f, indent=2)
        outputs["stats_meta"] = label_path

    if include_fstat and getattr(results, "fstats", None) is not None:
        fstat_np = _ensure_numpy(results.fstats)
        fstat_vol = _reshape_parameter_map(fstat_np, volume_shape, voxel_mask)
        fstat_img = _create_nifti_with_header(
            fstat_vol.astype(dtype, copy=False), affine_mat, results, tr
        )
        fstat_path = output_dir / f"{prefix}_fstat.nii.gz"
        save_nifti(
            np.asarray(fstat_img.dataobj),
            output_path=fstat_path,
            affine=fstat_img.affine,
            tr=tr,
            header=fstat_img.header,
        )
        outputs["fstat"] = fstat_path

    if include_r2 and getattr(results, "r2", None) is not None:
        r2_np = _ensure_numpy(results.r2)
        r2_vol = _reshape_parameter_map(r2_np, volume_shape, voxel_mask)
        r2_img = _create_nifti_with_header(
            r2_vol.astype(dtype, copy=False), affine_mat, results, tr
        )
        r2_path = output_dir / f"{prefix}_r2.nii.gz"
        save_nifti(
            np.asarray(r2_img.dataobj),
            output_path=r2_path,
            affine=r2_img.affine,
            tr=tr,
            header=r2_img.header,
        )
        outputs["r2"] = r2_path

    _meanvol = getattr(results, "meanvol", None)
    if include_mean and _meanvol is not None:
        mean_np = _ensure_numpy(_meanvol)
        mean_vol = _reshape_parameter_map(mean_np, volume_shape, voxel_mask)
        mean_img = _create_nifti_with_header(
            mean_vol.astype(dtype, copy=False), affine_mat, results, tr
        )
        mean_path = output_dir / f"{prefix}_mean.nii.gz"
        save_nifti(
            np.asarray(mean_img.dataobj),
            output_path=mean_path,
            affine=mean_img.affine,
            tr=tr,
            header=mean_img.header,
        )
        outputs["mean"] = mean_path

    if include_sigma and getattr(results, "sigma2", None) is not None:
        sigma_np = np.sqrt(np.maximum(_ensure_numpy(results.sigma2), 0.0))
        sigma_vol = _reshape_parameter_map(sigma_np, volume_shape, voxel_mask)
        sigma_img = _create_nifti_with_header(
            sigma_vol.astype(dtype, copy=False), affine_mat, results, tr
        )
        sigma_path = output_dir / f"{prefix}_sigma.nii.gz"
        save_nifti(
            np.asarray(sigma_img.dataobj),
            output_path=sigma_path,
            affine=sigma_img.affine,
            tr=tr,
            header=sigma_img.header,
        )
        outputs["sigma"] = sigma_path

    if write_residuals:
        if getattr(results, "residuals", None) is None:
            raise ValueError(
                "Residuals were requested for export but are not stored in results. Set `want_residuals=True` when fitting."
            )
        resid_np = _ensure_numpy(results.residuals)
        resid_vol = _reshape_parameter_map(resid_np, volume_shape, voxel_mask)
        resid_img = _create_nifti_with_header(
            resid_vol.astype(dtype, copy=False), affine_mat, results, tr
        )
        resid_path = output_dir / f"{prefix}_residuals.nii.gz"
        save_nifti(
            np.asarray(resid_img.dataobj),
            output_path=resid_path,
            affine=resid_img.affine,
            tr=tr,
            header=resid_img.header,
        )
        outputs["residuals"] = resid_path

    if write_predictions:
        if getattr(results, "predicted", None) is None:
            raise ValueError(
                "Predicted timecourses requested but not stored. Set `want_predicted=True` when fitting."
            )
        pred_np = _ensure_numpy(results.predicted)
        pred_vol = _reshape_parameter_map(pred_np, volume_shape, voxel_mask)
        pred_img = _create_nifti_with_header(
            pred_vol.astype(dtype, copy=False), affine_mat, results, tr
        )
        pred_path = output_dir / f"{prefix}_predicted.nii.gz"
        save_nifti(
            np.asarray(pred_img.dataobj),
            output_path=pred_path,
            affine=pred_img.affine,
            tr=tr,
            header=pred_img.header,
        )
        outputs["predicted"] = pred_path

    return outputs


def write_afni_bucket(
    results: ResultsLike,
    output_path: str | Path,
    condition_names: Sequence[str] | None = None,
    contrast_names: Sequence[str] | None = None,
    contrast_results: dict | None = None,
    volume_shape: Sequence[int] | None = None,
    affine: np.ndarray | None = None,
    voxel_size: Sequence[float] = (2.0, 2.0, 2.0),
    dtype: np.dtype | str = np.float32,
    apply_afni_metadata: bool = True,
    compress_output: bool = True,
    output_format: str | None = None,
) -> Path:
    """
    write_afni_bucket(results, output_path, ...)

    .. deprecated:: 1.0
        Use `write_glm_bucket_as_nifti` instead.

    See `write_glm_bucket_as_nifti` for documentation.
    """
    import warnings

    warnings.warn(
        "`write_afni_bucket` is deprecated and renamed to `write_glm_bucket_as_nifti`. "
        "It writes NIfTI files (.nii.gz) which AFNI supports. "
        "Please update your code.",
        DeprecationWarning,
        stacklevel=2,
    )
    return write_glm_bucket_as_nifti(
        results,
        output_path,
        condition_names,
        contrast_names,
        contrast_results,
        volume_shape,
        affine,
        voxel_size,
        dtype,
        apply_afni_metadata,
        compress_output,
        output_format,
    )


def _inject_fdr_curves(
    nifti_path: Path,
    fdr_specs: Sequence[tuple[int, str, object]],
) -> None:
    """Compute and inject AFNI FDRCURVE attrs for each stat sub-brick.

    fdr_specs: iterable of (brick_idx, stat_code, dof_or_dof_pair).
    """
    try:
        from fastfuncstuff.io.afni import load_nifti
        from fastfuncstuff.stats.fdr import (
            add_fdrcurves_to_nifti,
            compute_fdr_curve,
        )
    except ImportError as e:
        print(f"  ⚠ Warning: FDR curves skipped (missing dep: {e})")
        return

    img = load_nifti(str(nifti_path))
    # Read data into memory (not memory-mapped) so that
    # add_fdrcurves_to_nifti can safely overwrite the file.
    data = img.get_fdata()
    if data.ndim != 4:
        print(f"  ⚠ Warning: FDR curves expect 4D bucket; got {data.shape}")
        return

    curves: dict[int, dict] = {}
    for brick_idx, stat_code, dof in fdr_specs:
        try:
            slab = data[..., brick_idx].astype(np.float32, copy=False)
            curve = compute_fdr_curve(slab, stat_code=stat_code, dof=dof)
            curves[int(brick_idx)] = curve
        except Exception as e:
            print(f"  ⚠ Warning: FDR curve for brick {brick_idx} ({stat_code}) failed: {e}")
    del img, data
    if curves:
        add_fdrcurves_to_nifti(nifti_path, curves)


def _bucket_subbricks(
    results: ResultsLike,
    condition_names: Sequence[str] | None,
    contrast_names: Sequence[str] | None,
    contrast_results: dict | None,
    volume_shape: Sequence[int],
    voxel_mask: np.ndarray | None,
    dtype: np.dtype,
) -> tuple[
    list[np.ndarray],
    list[str],
    list[str],
    list[str] | None,
    int,
    bool,
    dict[int, tuple[str, int | None]],
]:
    """The sub-bricks of a stats bucket, in AFNI order, with their labels.

    Returns ``(subbricks, labels, condition_names, contrast_names, n_regressors,
    has_tstats, stat_kinds)``; the names come back resolved (defaults filled in,
    contrast labels read off *results*) because the metadata pass needs the same
    lists. ``stat_kinds`` maps a brick index to ``("fitt", None)`` or ``("fift", q)``
    (q = numerator dof); it is recorded as each brick is appended, because counting
    positions afterwards drifted as soon as optional bricks (contrast R2) sat between
    the stats.

    With ``results.fout`` set, each stimulus gets an ``<stim>_Fstat`` brick after its
    last column (``results.stim_fstat_sets``: ``(label, last condition position, q)``,
    F in ``results.set_fstats[:, k]`` for stimulus k), and each single-row contrast an
    ``<name>_Fstat`` = t^2, as 3dREMLfit -fout does.
    Shared by the volume writer and the per-ROI table, so a bucket and its ROI
    twin can never disagree on what a column is called.
    """
    # Get betas and t-stats
    betas_np = _ensure_numpy(results.betas)
    betas_vol = _reshape_parameter_map(betas_np, volume_shape, voxel_mask)
    n_regressors = betas_vol.shape[-1] if betas_vol.ndim == 4 else 1

    # T-stats are optional - if not present, we only output betas
    has_tstats = getattr(results, "tstats", None) is not None
    tstats_vol = None
    if has_tstats:
        tstats_np = _ensure_numpy(results.tstats)
        tstats_vol = _reshape_parameter_map(tstats_np, volume_shape, voxel_mask)

    # Generate condition names if not provided
    if condition_names is None:
        condition_names = [f"cond{i + 1:02d}" for i in range(n_regressors)]
    elif len(condition_names) != n_regressors:
        raise ValueError(
            f"condition_names has length {len(condition_names)} but results have {n_regressors} regressors"
        )

    # Build sub-brick stack
    subbricks = []
    labels = []
    stat_kinds: dict[int, tuple[str, int | None]] = {}

    def _add(vol: np.ndarray, label: str, kind: tuple[str, int | None] | None = None) -> None:
        if kind is not None:
            stat_kinds[len(subbricks)] = kind
        subbricks.append(vol.astype(dtype, copy=False))
        labels.append(label)

    fout = bool(getattr(results, "fout", False))
    stim_f_after: dict[int, tuple[str, int, int]] = {}
    if fout and getattr(results, "set_fstats", None) is not None:
        for k, (stim, last_pos, q) in enumerate(getattr(results, "stim_fstat_sets", None) or []):
            stim_f_after[int(last_pos)] = (stim, k, int(q))
        set_f_np = _ensure_numpy(results.set_fstats)

    # 1. Overall F-statistic (first sub-brick, AFNI style) - optional
    if getattr(results, "fstats", None) is not None:
        fstat_np = _ensure_numpy(results.fstats)
        fstat_vol = _reshape_parameter_map(fstat_np, volume_shape, voxel_mask)
        _add(fstat_vol, "Full_Fstat", ("fift", n_regressors))

    # 2. Beta and T-stat for each condition
    _already_indexed = re.compile(r"#\d+$")
    for idx, name in enumerate(condition_names):
        # Beta coefficient
        # If the name already ends in #N (IM designs: "faces#0", "faces#1", ...)
        # don't double-append "#0"; just suffix with "_Coef" / "_Tstat".
        if _already_indexed.search(name):
            coef_label = f"{name}_Coef"
            tstat_label = f"{name}_Tstat"
        else:
            coef_label = f"{name}#0_Coef"
            tstat_label = f"{name}#0_Tstat"
        _add(betas_vol[..., idx], coef_label)

        # T-statistic (if available)
        if has_tstats and tstats_vol is not None:
            _add(tstats_vol[..., idx], tstat_label, ("fitt", None))

        if idx in stim_f_after:
            stim, k, q = stim_f_after[idx]
            f_vol = _reshape_parameter_map(set_f_np[:, k], volume_shape, voxel_mask)
            _add(f_vol, f"{stim}_Fstat", ("fift", q))

    # 3. Beta and T-stat for each contrast
    # Check if contrasts are in results object first (from in-loop GLT computation)
    if (
        contrast_results is None
        and hasattr(results, "contrast_betas")
        and results.contrast_betas is not None
    ):
        # Build contrast_results dict from results attributes
        contrast_results = {
            "contrast_betas": results.contrast_betas,
            "contrast_tstats": results.contrast_tstats,
        }
        # Use contrast_labels from results if available and contrast_names not provided
        if contrast_names is None and hasattr(results, "contrast_labels"):
            contrast_names = results.contrast_labels

    if contrast_results is not None:
        contrast_betas = _ensure_numpy(contrast_results["contrast_betas"])
        contrast_tstats = _ensure_numpy(contrast_results["contrast_tstats"])
        contrast_r2_partial = contrast_results.get("contrast_r2_partial", None)
        if contrast_r2_partial is not None:
            contrast_r2_partial = _ensure_numpy(contrast_r2_partial)
        contrast_r2_semipartial = contrast_results.get("contrast_r2_semipartial", None)
        if contrast_r2_semipartial is not None:
            contrast_r2_semipartial = _ensure_numpy(contrast_r2_semipartial)

        # Handle single contrast case
        if contrast_betas.ndim == 1:
            contrast_betas = contrast_betas[:, np.newaxis]
            contrast_tstats = contrast_tstats[:, np.newaxis]
            if contrast_r2_partial is not None and contrast_r2_partial.ndim == 1:
                contrast_r2_partial = contrast_r2_partial[:, np.newaxis]
            if contrast_r2_semipartial is not None and contrast_r2_semipartial.ndim == 1:
                contrast_r2_semipartial = contrast_r2_semipartial[:, np.newaxis]

        n_contrasts = contrast_betas.shape[1]

        # Generate contrast names if not provided
        if contrast_names is None:
            contrast_names = [f"contrast{i + 1:02d}" for i in range(n_contrasts)]
        elif len(contrast_names) != n_contrasts:
            raise ValueError(
                f"contrast_names has length {len(contrast_names)} but have {n_contrasts} contrasts"
            )

        for idx, name in enumerate(contrast_names):
            # Reshape contrast results
            cb_vol = _reshape_parameter_map(contrast_betas[:, idx], volume_shape, voxel_mask)
            ct_vol = _reshape_parameter_map(contrast_tstats[:, idx], volume_shape, voxel_mask)

            _add(cb_vol, f"{name}#0_Coef")
            _add(ct_vol, f"{name}#0_Tstat", ("fitt", None))
            if fout:
                # single-row GLT: its F is t^2 on (1, dof)
                _add(np.square(ct_vol), f"{name}_Fstat", ("fift", 1))

            # Partial R² (if available)
            if contrast_r2_partial is not None:
                cr2_vol = _reshape_parameter_map(
                    contrast_r2_partial[:, idx], volume_shape, voxel_mask
                )
                _add(cr2_vol, f"{name}#0_R2")

            # Semi-partial R² (if available)
            if contrast_r2_semipartial is not None:
                cr2semi_vol = _reshape_parameter_map(
                    contrast_r2_semipartial[:, idx], volume_shape, voxel_mask
                )
                _add(cr2semi_vol, f"{name}#0_R2semi")

    return (
        subbricks,
        labels,
        list(condition_names),
        list(contrast_names) if contrast_names is not None else None,
        int(n_regressors),
        has_tstats,
        stat_kinds,
    )


def write_glm_bucket_as_nifti(
    results: ResultsLike,
    output_path: str | Path,
    condition_names: Sequence[str] | None = None,
    contrast_names: Sequence[str] | None = None,
    contrast_results: dict | None = None,
    volume_shape: Sequence[int] | None = None,
    affine: np.ndarray | None = None,
    voxel_size: Sequence[float] = (2.0, 2.0, 2.0),
    dtype: np.dtype | str = np.float32,
    apply_afni_metadata: bool = True,
    compress_output: bool = True,
    output_format: str | None = None,
    add_fdr: bool = False,
) -> Path:
    """
    Write GLM results as a 4D output file (NIfTI) with AFNI-style sub-bricks.

    Creates a single 4D NIfTI file with sub-bricks in AFNI order:
    1. Overall F-statistic
    2. For each condition: Beta coefficient, then T-statistic
    3. For each contrast: Beta coefficient, then T-statistic

    This matches AFNI's 3dDeconvolve output format. The output is always NIfTI
    (.nii or .nii.gz), as AFNI reads NIfTI files natively and this preserves
    metadata better than writing .BRIK files from Python.

    Parameters
    ----------
    results : GLMResults or ARMA11Results
        GLM fitting results
    output_path : str or Path
        Output file path. If an AFNI extension (.HEAD, .BRIK) is provided,
        it will be replaced with .nii.gz and a warning will be issued.
    condition_names : sequence of str, optional
        Names for each condition/regressor
    contrast_names : sequence of str, optional
        Names for each contrast
    contrast_results : dict, optional
        Output from compute_contrasts() containing:
        - 'contrast_betas': (n_voxels, n_contrasts)
        - 'contrast_tstats': (n_voxels, n_contrasts)
    volume_shape : tuple, optional
        Spatial dimensions (nx, ny, nz)
    affine : np.ndarray, optional
        4x4 affine transformation matrix
    voxel_size : tuple of float
        Voxel dimensions in mm
    dtype : numpy dtype
        Output data type
    apply_afni_metadata : bool, default=True
        If True, automatically run 3drefit to apply AFNI metadata:
        - Sub-brick labels (-relabel_all_str)
        - Statistical parameters (-substatpar) for F-stats and t-stats
        Requires AFNI to be installed. Gracefully skips if not available.
    compress_output : bool, default=True
        If True, compress final output (.nii.gz).
    output_format : str, optional
        Ignored (always NIfTI). Retained for compatibility.

    Returns
    -------
    output_path : Path
        Path to written file (usually .nii.gz)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    volume_shape = _resolve_shape(results, volume_shape)
    # Try to get affine from results if not provided
    if affine is None and hasattr(results, "affine") and results.affine is not None:
        affine = results.affine
    affine_mat = _build_affine(affine, voxel_size)
    dtype = np.dtype(dtype)
    tr = getattr(results, "tr", None)
    voxel_mask = _get_voxel_mask(results)

    subbricks, labels, condition_names, contrast_names, n_regressors, has_tstats, stat_kinds = (
        _bucket_subbricks(
            results,
            condition_names,
            contrast_names,
            contrast_results,
            volume_shape,
            voxel_mask,
            dtype,
        )
    )

    # Stack all sub-bricks
    bucket_data = np.stack(subbricks, axis=-1)

    # Create NIfTI image with complete header preservation
    bucket_img = _create_nifti_with_header(bucket_data, affine_mat, results, tr)

    # GLM output is a stats bucket, not an EPI timeseries — update AFNI type
    # so AFNI sees fbuc/3DIM_HEAD_FUNC rather than the inherited epan/3DIM_HEAD_ANAT
    from fastfuncstuff.io.afni import set_afni_func_type

    set_afni_func_type(bucket_img.header, func_code=11)

    # Normalize output path and detect format
    base_path, detected_format = _normalize_output_path(output_path)
    if output_format is not None:
        detected_format = output_format

    # IMPORTANT: Bucket files must be saved as NIfTI format
    # We create a Nifti1Image, and nibabel cannot convert NIfTI headers to AFNI headers
    # 3drefit works fine with NIfTI files, so always use NIfTI for buckets
    if detected_format == "afni":
        detected_format = "nifti_gz"  # Default to compressed NIfTI

        # Warn user
        import warnings

        warnings.warn(
            f"Requested AFNI format output '{output_path}' but direct writing of .HEAD/.BRIK is not supported. "
            f"Writing as compressed NIfTI (.nii.gz) instead, which AFNI reads natively.",
            UserWarning,
            stacklevel=2,
        )

        # Strip AFNI extension and add .nii.gz
        base_name = _strip_imaging_extension(str(base_path))
        base_path = Path(base_name + ".nii.gz")

    # Uncompressed sibling path (used for the FDR path and as the no-compress
    # target). Strip all extensions, then add .nii.
    if str(base_path).endswith(".nii.gz"):
        temp_path = base_path.parent / (base_path.name[:-7] + ".nii")
    elif str(base_path).endswith(".nii"):
        temp_path = base_path
    else:
        temp_path = base_path.with_suffix(".nii")

    # Write labels as JSON sidecar
    # Strip all suffixes (.nii, .nii.gz, .BRIK, etc.) then add .json
    json_base = base_path.parent / base_path.name.split(".")[0]
    label_path = json_base.with_suffix(".json")
    with label_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "Description": "AFNI-style bucket file from FastFuncSim GLM",
                "SubBricks": labels,
                "Order": "F-stat, then (Beta, T-stat) pairs for each condition, then (Beta, T-stat) pairs for each contrast",
                "Format": detected_format,
            },
            f,
            indent=2,
        )

    # Build AFNI sub-brick metadata in-script (no 3drefit): labels via
    # BRICK_LABS, stat tagging via BRICK_STATAUX/STATSYM. save_nifti writes both
    # into the AFNI extension in the same pass that compresses the output.
    from fastfuncstuff.io.afni import stat_type_to_stataux

    brick_labels_arg = labels if apply_afni_metadata else None
    brick_stataux: dict[int, tuple[int, tuple[float, ...]]] = {}
    # Track (brick_idx, stat_code, dof_or_dofs) for FDR curves.
    fdr_specs: list[tuple[int, str, object]] = []

    dof = getattr(results, "dof", None)
    if apply_afni_metadata and dof is None:
        print("  ⚠ Warning: No DoF found in results, skipping stat parameters")
    if apply_afni_metadata and dof is not None:
        for brick_idx, (code, q) in stat_kinds.items():
            if code == "fift":
                brick_stataux[brick_idx] = stat_type_to_stataux("fift", (q, dof))
                fdr_specs.append((brick_idx, "fift", (float(q), float(dof))))
            else:
                brick_stataux[brick_idx] = stat_type_to_stataux("fitt", (dof,))
                fdr_specs.append((brick_idx, "fitt", float(dof)))

    bucket_data = np.asarray(bucket_img.dataobj)
    stataux_arg = brick_stataux or None
    # FDR curves live in the AFNI NIfTI extension; a GIfTI bucket has none (yet).
    need_fdr = add_fdr and bool(fdr_specs) and detected_format != "gifti"

    # Final target honours the extension the caller asked for (via -prefix):
    # .nii, .nii.gz, or .nii.zst. We never force gzip — save_nifti picks the
    # compressor from the extension (pigz for .gz, zstd for .zst). compress_output
    # only downgrades to uncompressed .nii when the caller explicitly opts out.
    base_name = _strip_imaging_extension(str(base_path))
    ext_by_format = {"nifti": ".nii", "nifti_gz": ".nii.gz", "nifti_zst": ".nii.zst"}
    final_ext = ext_by_format.get(detected_format, ".nii.gz") if compress_output else ".nii"
    if detected_format == "gifti":
        final_ext = str(base_path)[len(base_name) :]  # .func.gii / .shape.gii / .gii
    final_path = Path(base_name + final_ext)

    if need_fdr and final_ext != ".nii":
        # FDR curves must be computed on the written stat sub-bricks and injected
        # before compression. Write uncompressed, inject, then compress via the
        # multicore compressor matching the requested extension.
        save_nifti(
            bucket_data,
            output_path=temp_path,
            affine=bucket_img.affine,
            header=bucket_img.header,
            brick_labels=brick_labels_arg,
            brick_stataux=stataux_arg,
        )
        _inject_fdr_curves(temp_path, fdr_specs)
        from fastfuncstuff.io.afni import compress_nifti

        final_path = compress_nifti(temp_path, final_path, remove_original=True)
    else:
        # Single write straight to the final target; save_nifti compresses in
        # the same pass (pigz/zstd per extension). FDR injection, if any,
        # rewrites the file in place afterward.
        save_nifti(
            bucket_data,
            output_path=final_path,
            affine=bucket_img.affine,
            header=bucket_img.header,
            brick_labels=brick_labels_arg,
            brick_stataux=stataux_arg,
        )
        if need_fdr:
            _inject_fdr_curves(final_path, fdr_specs)

    return final_path


def write_ols_arma_comparison(
    arma_results: ARMA11Results,
    output_prefix: str | Path,
    **kwargs,
) -> dict:
    """
    Write side-by-side comparison of OLS and ARMA(1,1) results.

    This is a convenience wrapper that calls write_afni_bucket() twice with
    modified filenames (_OLS and _ARMA suffixes) and generates a JSON summary.

    Creates three files:
    - {output_prefix}_OLS.nii.gz (or .BRIK.gz) - OLS baseline results
    - {output_prefix}_ARMA.nii.gz (or .BRIK.gz) - ARMA corrected results
    - {output_prefix}_comparison_summary.json - Quantitative comparison

    Parameters
    ----------
    arma_results : ARMA11Results
        ARMA(1,1) fitting results with ols_results populated (want_ols=True)
    output_prefix : str or Path
        Output file prefix (e.g., 'results/analysis')
    **kwargs
        All other arguments passed to write_afni_bucket() for both files:
        condition_names, contrast_names, contrast_results, volume_shape,
        affine, voxel_size, dtype, apply_afni_metadata, compress_output,
        output_format, etc.

    Returns
    -------
    dict
        {'ols': Path, 'arma': Path, 'comparison_summary': Path}

    Raises
    ------
    ValueError
        If arma_results.ols_results is None (must use want_ols=True)

    Examples
    --------
    >>> # Fit with OLS comparison
    >>> results = ffs.fit_glm_arma11(data, design, tr=2.0, want_ols=True)
    >>>
    >>> # Write both outputs
    >>> outputs = ffs.write_ols_arma_comparison(
    ...     results,
    ...     'outputs/analysis',
    ...     condition_names=['Task', 'Rest'],
    ... )

    Notes
    -----
    This is equivalent to manually calling:
    >>> ols_file = ffs.write_afni_bucket(results.ols_results, 'analysis_OLS.nii.gz', ...)
    >>> arma_file = ffs.write_afni_bucket(results, 'analysis_ARMA.nii.gz', ...)

    The wrapper is just for convenience and adds the JSON comparison summary.
    """
    # Validate
    if arma_results.ols_results is None:
        raise ValueError(
            "ARMA results missing ols_results. Use want_ols=True when calling fit_glm_arma11()."
        )

    ols_results = arma_results.ols_results
    assert ols_results is not None
    output_prefix = Path(output_prefix)

    # Extract contrast_results for OLS and ARMA if provided
    # User might pass contrast_results_ols and contrast_results_arma
    contrast_results_ols = kwargs.pop("contrast_results_ols", kwargs.get("contrast_results"))
    contrast_results_arma = kwargs.pop("contrast_results_arma", kwargs.get("contrast_results"))

    # Remove the generic one if it exists
    kwargs.pop("contrast_results", None)

    # Determine output format and construct paths
    output_format = kwargs.get("output_format")
    if output_format == "afni" or (output_format is None and "+tlrc" in str(output_prefix)):
        # AFNI format
        ols_path = str(output_prefix.parent / f"{output_prefix.stem}_OLS+tlrc")
        arma_path = str(output_prefix.parent / f"{output_prefix.stem}_ARMA+tlrc")
    else:
        # NIfTI format (default)
        ols_path = str(output_prefix.parent / f"{output_prefix.stem}_OLS.nii.gz")
        arma_path = str(output_prefix.parent / f"{output_prefix.stem}_ARMA.nii.gz")

    # Write OLS bucket
    print(f"\n{'=' * 70}")
    print(f"Writing OLS results to: {Path(ols_path).name}")
    print(f"{'=' * 70}")
    ols_file = write_afni_bucket(
        ols_results,
        ols_path,
        contrast_results=contrast_results_ols,
        **kwargs,
    )

    # Write ARMA bucket
    print(f"\n{'=' * 70}")
    print(f"Writing ARMA results to: {Path(arma_path).name}")
    print(f"{'=' * 70}")
    arma_file = write_afni_bucket(
        arma_results,
        arma_path,
        contrast_results=contrast_results_arma,
        **kwargs,
    )

    # Both results are from completed fits (fit_glm_arma11 with want_ols=True),
    # so the core per-voxel fields are always populated.
    assert ols_results.r2 is not None and ols_results.tstats is not None
    assert ols_results.betas is not None
    assert arma_results.r2 is not None and arma_results.tstats is not None
    assert arma_results.betas is not None and arma_results.arma_params is not None

    # Create comparison summary
    summary = {
        "ols": {
            "mean_r2": float(ols_results.r2.mean()),
            "mean_abs_tstat": float(ols_results.tstats.abs().mean()),
            "max_abs_tstat": float(ols_results.tstats.abs().max()),
        },
        "arma": {
            "mean_r2": float(arma_results.r2.mean()),
            "mean_abs_tstat": float(arma_results.tstats.abs().mean()),
            "max_abs_tstat": float(arma_results.tstats.abs().max()),
            "mean_a": float(arma_results.arma_params[:, 0].mean()),
            "mean_b": float(arma_results.arma_params[:, 1].mean()),
            "std_a": float(arma_results.arma_params[:, 0].std()),
            "std_b": float(arma_results.arma_params[:, 1].std()),
        },
        "comparison": {
            "r2_improvement": float(arma_results.r2.mean() - ols_results.r2.mean()),
            "tstat_ratio": float(
                arma_results.tstats.abs().mean() / (ols_results.tstats.abs().mean() + 1e-10)
            ),
            "beta_correlation": float(
                np.corrcoef(
                    arma_results.betas.flatten().cpu().numpy(),
                    ols_results.betas.flatten().cpu().numpy(),
                )[0, 1]
            ),
        },
        "interpretation": {},
    }

    # Add interpretation
    tstat_ratio = summary["comparison"]["tstat_ratio"]
    r2_improvement = summary["comparison"]["r2_improvement"]

    if r2_improvement > 0.001:
        summary["interpretation"]["fit_quality"] = (
            f"ARMA has better fit (R² improvement: +{100 * r2_improvement:.2f}%)"
        )
    else:
        summary["interpretation"]["fit_quality"] = "ARMA and OLS similar (low autocorrelation)"

    if tstat_ratio < 0.95:
        summary["interpretation"]["tstat_correction"] = (
            f"ARMA corrects inflated t-stats (reduction: {100 * (1 - tstat_ratio):.1f}%)"
        )
    elif tstat_ratio > 1.05:
        summary["interpretation"]["tstat_correction"] = (
            "ARMA increases t-stats (suggests negative autocorrelation)"
        )
    else:
        summary["interpretation"]["tstat_correction"] = (
            "ARMA and OLS similar (minimal autocorrelation)"
        )

    # Write summary JSON
    summary_path = output_prefix.parent / f"{output_prefix.stem}_comparison_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Print summary
    print(f"\n{'=' * 70}")
    print("OLS vs ARMA Comparison Summary")
    print(f"{'=' * 70}")
    print("\nOLS:")
    print(f"  Mean R²: {summary['ols']['mean_r2']:.4f}")
    print(f"  Mean |t|: {summary['ols']['mean_abs_tstat']:.3f}")

    print("\nARMA:")
    print(f"  Mean R²: {summary['arma']['mean_r2']:.4f}")
    print(f"  Mean |t|: {summary['arma']['mean_abs_tstat']:.3f}")
    print(f"  Mean (a,b): ({summary['arma']['mean_a']:.3f}, {summary['arma']['mean_b']:.3f})")

    print("\nComparison:")
    print(f"  R² improvement: {summary['comparison']['r2_improvement']:.4f}")
    print(f"  t-stat ratio: {tstat_ratio:.3f}")
    print(f"  β correlation: {summary['comparison']['beta_correlation']:.4f}")

    print("\nInterpretation:")
    print(f"  • {summary['interpretation']['fit_quality']}")
    print(f"  • {summary['interpretation']['tstat_correction']}")

    print("\n✓ Comparison files written:")
    print(f"  OLS:     {ols_file}")
    print(f"  ARMA:    {arma_file}")
    print(f"  Summary: {summary_path}")
    print(f"{'=' * 70}\n")

    return {
        "ols": ols_file,
        "arma": arma_file,
        "comparison_summary": summary_path,
    }


def write_partial_r2_with_labels(
    r2_partial_data: torch.Tensor | np.ndarray,
    output_path: str | Path,
    condition_labels: Sequence[str],
    volume_shape: Sequence[int],
    voxel_mask: torch.Tensor | np.ndarray | None = None,
    affine: np.ndarray | None = None,
    n_timepoints: int | None = None,
    n_regressors: int | None = None,
    apply_afni_metadata: bool = True,
    mode: str = "full",  # "full" or "task" - affects label suffix
    header: object | None = None,
) -> Path:
    """
    Write partial R² per condition with proper AFNI labels and stat parameters.

    Partial R² represents the variance uniquely explained by each regressor.
    In AFNI terms, this is a correlation coefficient (fico type).

    Parameters
    ----------
    r2_partial_data : tensor or array, shape (n_voxels, n_conditions)
        Partial R² values for each condition
    output_path : str or Path
        Output file path (will be .nii.gz)
    condition_labels : sequence of str
        Labels for each condition
    volume_shape : tuple of int
        Spatial dimensions (nx, ny, nz)
    voxel_mask : tensor or array, optional
        Boolean mask for sparse data
    affine : np.ndarray, optional
        4x4 affine transformation matrix
    n_timepoints : int, optional
        Number of timepoints (for AFNI stat params)
    n_regressors : int, optional
        Total number of regressors (for AFNI stat params)
    apply_afni_metadata : bool, default=True
        Apply AFNI labels and stat parameters using 3drefit
    header : nibabel header, optional
        The input's header; a ``.gii`` output takes its mesh fingerprint from it.

    Returns
    -------
    Path
        Path to written file
    """
    from fastfuncstuff.io.afni import stat_type_to_stataux

    # Convert to numpy
    r2_partial_np = _ensure_numpy(r2_partial_data)
    n_conditions = r2_partial_np.shape[1]

    if len(condition_labels) != n_conditions:
        raise ValueError(f"Expected {n_conditions} labels, got {len(condition_labels)}")

    # Reshape to 4D volume
    if voxel_mask is not None:
        # Not _ensure_numpy: that casts to float32, and a float mask cannot index.
        if isinstance(voxel_mask, torch.Tensor):
            voxel_mask = voxel_mask.detach().cpu().numpy()
        voxel_mask_flat = np.asarray(voxel_mask, dtype=bool).reshape(-1)
        r2_partial_vol = np.zeros((*volume_shape, n_conditions), dtype=np.float32)
        for cond_idx in range(n_conditions):
            vol_flat = np.zeros(int(np.prod(volume_shape)), dtype=np.float32)
            vol_flat[voxel_mask_flat] = r2_partial_np[:, cond_idx]
            r2_partial_vol[..., cond_idx] = vol_flat.reshape(volume_shape)
    else:
        r2_partial_vol = r2_partial_np.reshape(*volume_shape, n_conditions)

    if affine is None:
        affine = np.eye(4)

    # AFNI labels + stat tagging written in-script by save_nifti (no 3drefit).
    # Partial R² is a correlation coefficient: fico(samples, fit=1, ort=n_reg-1).
    brick_labels_arg = None
    brick_stataux = None
    if apply_afni_metadata:
        suffix = "_partialR2_task" if mode == "task" else "_partialR2"
        brick_labels_arg = [f"{label}{suffix}" for label in condition_labels]
        if n_timepoints and n_regressors:
            brick_stataux = {
                idx: stat_type_to_stataux("fico", (n_timepoints, 1, n_regressors - 1))
                for idx in range(n_conditions)
            }

    # Honour the caller's extension (.nii/.nii.gz/.nii.zst); save_nifti picks the
    # compressor to match. No forced gzip, no uncompressed round-trip.
    output_path = Path(output_path)
    save_nifti(
        r2_partial_vol.astype(np.float32),
        output_path=output_path,
        affine=affine,
        header=header,
        brick_labels=brick_labels_arg,
        brick_stataux=brick_stataux,
    )
    return output_path


def condition_average_betas(betas: torch.Tensor, trial_condition_ids: torch.Tensor) -> torch.Tensor:
    """``(n_voxels, n_conditions)`` mean single-trial beta per condition (0 where none)."""
    trial_condition_ids = trial_condition_ids.to(betas.device)  # betas may be host-resident
    n_conditions = int(trial_condition_ids.max().item()) + 1
    out = torch.zeros(betas.shape[0], n_conditions, dtype=torch.float32, device=betas.device)
    for c in range(n_conditions):
        mask = trial_condition_ids == c
        if mask.sum() > 0:
            out[:, c] = betas[:, mask].mean(dim=1)
    return out


def save_single_trial_results(
    betas: torch.Tensor,
    xval_r2: torch.Tensor,
    trial_labels: list[str],
    trial_condition_ids: torch.Tensor,
    trial_run_ids: torch.Tensor,
    condition_labels: list[str],
    output_prefix: str,
    volume_shape: tuple[int, int, int],
    affine: np.ndarray,
    voxel_mask: torch.Tensor | None = None,
    nifti_header: object | None = None,
    xval_metric_name: str = "r2",
    nii_ext: str = ".nii.gz",
) -> dict[str, str]:
    """
    Save single-trial output files for GLMsingle-style analysis.

    Creates four output files:
      {prefix}_single_trial_betas.nii.gz          4D (x,y,z, n_trials)
            {prefix}_single_trial_xval_<metric>.nii.gz  3D beta-space CV metric
      {prefix}_single_trial_condition_betas.nii.gz 4D (x,y,z, n_conditions)
      {prefix}_single_trial_labels.json            trial metadata sidecar

    Parameters
    ----------
    betas : torch.Tensor, shape (n_voxels, n_trials)
        Single-trial beta estimates from full-data fit
    xval_r2 : torch.Tensor, shape (n_voxels,)
        Beta-space cross-validated R² values
    trial_labels : list of str
        Label for each trial (e.g., "face_001", "house_023")
    trial_condition_ids : torch.Tensor, shape (n_trials,)
        Condition index (0-indexed) for each trial
    trial_run_ids : torch.Tensor, shape (n_trials,)
        Run index (0-indexed) for each trial
    condition_labels : list of str
        Labels for each condition
    output_prefix : str
        Output file prefix (e.g., "subject01")
    volume_shape : tuple of int
        3D volume shape (x, y, z)
    affine : np.ndarray, shape (4, 4)
        Affine transformation matrix for NIfTI header
    voxel_mask : torch.Tensor, optional
        Boolean mask indicating which voxels were analyzed.
        If provided, results are expanded to full volume.

    Returns
    -------
    output_files : dict
        Dictionary mapping output type to file path:
        - "single_trial_betas": path to single-trial betas
        - "single_trial_xval": path to CV metric map
        - "single_trial_condition_betas": path to condition-average betas
        - "single_trial_labels": path to metadata JSON
    """
    output_files = {}
    n_voxels, n_trials = betas.shape
    n_conditions = int(trial_condition_ids.max().item()) + 1

    # Helper: reshape flat voxels to 3D volume
    def to_volume_3d(data_1d: torch.Tensor) -> np.ndarray:
        """Reshape 1D data to 3D volume, applying mask if present."""
        data_np = data_1d.cpu().numpy().astype(np.float32)
        if voxel_mask is not None:
            full = np.zeros(np.prod(volume_shape), dtype=np.float32)
            mask_np = voxel_mask.cpu().numpy()
            full[mask_np] = data_np
        else:
            full = data_np
        return full.reshape(volume_shape)

    def to_volume_4d(data_2d: torch.Tensor) -> np.ndarray:
        """Reshape 2D data to 4D volume, applying mask if present."""
        data_np = data_2d.cpu().numpy().astype(np.float32)
        n_vols = data_np.shape[1]
        if voxel_mask is not None:
            full = np.zeros((np.prod(volume_shape), n_vols), dtype=np.float32)
            mask_np = voxel_mask.cpu().numpy()
            full[mask_np, :] = data_np
        else:
            full = data_np
        return full.reshape((*volume_shape, n_vols))

    # 1. Single-trial betas (4D)
    betas_path = f"{output_prefix}_single_trial_betas{nii_ext}"
    save_nifti(to_volume_4d(betas), output_path=betas_path, affine=affine, header=nifti_header)
    output_files["single_trial_betas"] = betas_path
    print(f"  Saved: {betas_path} ({n_trials} trials)")

    # 2. Beta-space CV metric (3D)
    metric_token = (xval_metric_name or "r2").strip().lower().replace(" ", "_")
    if not metric_token:
        metric_token = "r2"
    xval_path = f"{output_prefix}_single_trial_xval_{metric_token}{nii_ext}"
    save_nifti(to_volume_3d(xval_r2), output_path=xval_path, affine=affine, header=nifti_header)
    output_files["single_trial_xval"] = xval_path
    # Backward-compatible alias for older consumers expecting the old key.
    output_files["single_trial_xval_r2"] = xval_path
    print(f"  Saved: {xval_path}")

    # 3. Condition-average betas (4D)
    condition_betas = condition_average_betas(betas, trial_condition_ids)

    cond_path = f"{output_prefix}_single_trial_condition_betas{nii_ext}"
    save_nifti(
        to_volume_4d(condition_betas), output_path=cond_path, affine=affine, header=nifti_header
    )
    output_files["single_trial_condition_betas"] = cond_path
    print(f"  Saved: {cond_path} ({n_conditions} conditions)")

    # 4. Trial metadata JSON sidecar
    labels_path = f"{output_prefix}_single_trial_labels.json"
    metadata = {
        "trial_labels": trial_labels,
        "trial_condition_ids": trial_condition_ids.cpu().tolist(),
        "trial_run_ids": trial_run_ids.cpu().tolist(),
        "condition_labels": condition_labels,
        "n_trials": n_trials,
        "n_conditions": n_conditions,
    }
    with open(labels_path, "w") as f:
        json.dump(metadata, f, indent=2)
    output_files["single_trial_labels"] = labels_path
    print(f"  Saved: {labels_path}")

    # 5. Plain text trial order (one line per trial: index condition run)
    order_path = f"{output_prefix}_single_trial_order.txt"
    run_ids = trial_run_ids.cpu().tolist()
    with open(order_path, "w") as f:
        f.write("# trial_index  condition  run\n")
        for i, label in enumerate(trial_labels):
            f.write(f"{i:4d}  {label:20s}  run{run_ids[i] + 1}\n")
    output_files["single_trial_order"] = order_path
    print(f"  Saved: {order_path}")

    return output_files
