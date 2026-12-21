"""
Ultra-fast GPU-accelerated GLM solver
Core engine for fastfuncstuff - handles all GLM fitting regardless of design matrix type

Supports multiple GLM variants:
- OLS (Ordinary Least Squares): Fast, assumes independence
- ARMA(1,1): Accounts for temporal autocorrelation (see arma_glm.py)
- Ridge: Regularization for correlated regressors (future)
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.design.builder import legendre_polynomials
from fastfuncstuff.design.matrices import build_task_design
from fastfuncstuff.memory import (
    bytes_per_voxel_glm,
    estimate_chunk_size,
    make_vram_debugger,
    map_voxels,
)
from fastfuncstuff.utils import (
    cpu_if_mps,
    get_device,
    linalg_device,
    linalg_lstsq,
    to_factor_f64,
    to_tensor,
)

from .xval import cod_from_ss_residual

# MPS's only hard gap is float64 (the Metal backend has no float64 support at
# all); the f64 linalg routines used below run on CPU on MPS via this helper.
_linalg_device = linalg_device


class GLMResults:
    """Container for GLM results"""

    def __init__(self):
        """Initialize an empty GLM results container.

        Parameters
        ----------
        None

        Returns
        -------
        None
            Initializes all result attributes to ``None``.
        """
        self.betas: torch.Tensor | None = (
            None  # (n_voxels, n_regressors) or (n_x, n_y, n_z, n_regressors)
        )
        self.r2: torch.Tensor | None = None  # (n_voxels,) or (n_x, n_y, n_z) - total model R²
        self.r2_partial: torch.Tensor | None = (
            None  # (n_voxels, n_task_regressors) - partial R² per TASK regressor
        )
        self.r2_partial_nuisance: torch.Tensor | None = (
            None  # (n_voxels, n_nuisance_regressors) - partial R² per NUISANCE regressor
        )
        self.r2_semipartial: torch.Tensor | None = (
            None  # (n_voxels, n_task_regressors) - semi-partial R² per TASK regressor
        )
        self.r2_semipartial_nuisance: torch.Tensor | None = (
            None  # (n_voxels, n_nuisance_regressors) - semi-partial R² per NUISANCE regressor
        )
        self.r2_run: torch.Tensor | None = None  # (n_voxels, n_runs) if provided
        self.residuals: torch.Tensor | None = None  # (n_voxels, n_timepoints) - optional
        self.predicted: torch.Tensor | None = None  # (n_voxels, n_timepoints) - optional
        self.meanvol: torch.Tensor | None = None  # Mean signal across time
        self.tstats: torch.Tensor | None = None  # (n_voxels, n_regressors)
        self.stderr: torch.Tensor | None = None  # (n_voxels, n_regressors)
        self.sigma2: torch.Tensor | None = None  # (n_voxels,)
        self.fstats: torch.Tensor | None = None  # (n_voxels,)
        self.set_fstats: torch.Tensor | None = None  # (n_voxels, n_sets) - fit_glm column_sets
        self.dof: int | None = None  # Degrees of freedom used for contrasts
        self.xtx_inv: torch.Tensor | None = (
            None  # (n_regressors, n_regressors) - needed for contrasts
        )
        self.original_shape: tuple[int, ...] | None = None  # Original spatial dimensions
        self.tr: float | None = None  # Repetition time (seconds)
        self.voxel_mask: torch.Tensor | None = None  # Optional boolean mask for sparse analyses
        self.full_shape: tuple[int, ...] | None = None  # Original spatial shape before masking
        self.affine: np.ndarray | None = None  # Spatial affine if available
        self.nifti_header: Any | None = (
            None  # NIfTI header for output reconstruction (from analysis module)
        )
        self.hrf_idx: torch.Tensor | int | None = (
            None  # Selected HRF index (from hrf_selection module)
        )
        self.r2_per_hrf: torch.Tensor | None = (
            None  # R² for each HRF in the library (from hrf_selection)
        )
        self.trial_labels: list | None = None  # Trial condition labels (from hrf_selection module)

        # GLT contrast results (computed in-loop, not post-hoc)
        self.contrast_labels: list[str] | None = None  # List of contrast names
        self.contrast_betas: torch.Tensor | None = None  # (n_voxels, n_contrasts) - c'β estimates
        self.contrast_tstats: torch.Tensor | None = None  # (n_voxels, n_contrasts) - t-statistics
        self.contrast_fstats: torch.Tensor | None = (
            None  # (n_voxels, n_contrasts) - F-statistics (for multi-row GLTs)
        )

    def to_spatial(self):
        """Reshape results back to spatial dimensions if available"""
        if self.original_shape is None:
            warnings.warn("Original shape not stored, cannot reshape", stacklevel=2)
            return self

        if len(self.original_shape) == 3:
            nx, ny, nz = self.original_shape
            assert self.betas is not None and self.r2 is not None, (
                "betas/r2 are always populated by a completed GLM fit"
            )
            self.betas = self.betas.reshape(nx, ny, nz, -1)
            self.r2 = self.r2.reshape(nx, ny, nz)
            if self.r2_run is not None:
                self.r2_run = self.r2_run.reshape(nx, ny, nz, -1)
            if self.residuals is not None:
                self.residuals = self.residuals.reshape(nx, ny, nz, -1)
            if self.predicted is not None:
                self.predicted = self.predicted.reshape(nx, ny, nz, -1)
            if self.meanvol is not None:
                self.meanvol = self.meanvol.reshape(nx, ny, nz)
            if self.tstats is not None:
                self.tstats = self.tstats.reshape(nx, ny, nz, -1)
            if self.stderr is not None:
                self.stderr = self.stderr.reshape(nx, ny, nz, -1)
            if self.sigma2 is not None:
                self.sigma2 = self.sigma2.reshape(nx, ny, nz)
            if self.fstats is not None:
                self.fstats = self.fstats.reshape(nx, ny, nz)

        return self


def construct_polynomial_matrix(
    n_timepoints: int,
    max_degree: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Construct Legendre polynomial nuisance regressor matrix (for detrending)

    Uses orthogonal Legendre polynomials instead of monomials for better
    numerical stability and interpretability. Each run gets its own polynomial
    basis (via block_diag in calling code).

    Parameters
    ----------
    n_timepoints : int
        Number of time points
    max_degree : int
        Maximum polynomial degree (0=constant, 1=linear, etc.)
    device : torch.device
        Device to create tensor on
    dtype : torch.dtype, default=torch.float32
        Data type for the polynomial matrix

    Returns
    -------
    poly_matrix : torch.Tensor
        (n_timepoints, max_degree+1) Legendre polynomial matrix
        Each column is a Legendre polynomial P_k(t) for k=0 to max_degree
    """
    if max_degree < 0:
        return torch.empty(n_timepoints, 0, device=device, dtype=dtype)

    # Use existing Legendre polynomial implementation from design_builder
    # (uses scipy.special.eval_legendre, well-tested, AFNI-compatible)
    poly_np = legendre_polynomials(n_timepoints, max_degree, normalize=False)

    # Convert to torch tensor with specified device and dtype
    poly_matrix = torch.as_tensor(poly_np, device=device, dtype=dtype)

    return poly_matrix


def orthogonalize_design(X: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
    """
    Orthogonalize design matrix X with respect to nuisance regressors Z
    Returns X_orth such that X_orth is orthogonal to Z

    Parameters
    ----------
    X : torch.Tensor
        (n_timepoints, n_regressors) design matrix
    Z : torch.Tensor
        (n_timepoints, n_nuisance) nuisance regressors

    Returns
    -------
    X_orth : torch.Tensor
        Orthogonalized design matrix
    """
    Q = nuisance_basis(Z)
    if Q is None:
        return X
    return X - Q @ plinalg.stable_mm(Q.T, X)


def drop_zero_columns(m: torch.Tensor) -> torch.Tensor:
    """``m`` without its all-zero columns.

    A concatenated multi-run nuisance matrix keeps a regressor that applies to only
    some runs (its other rows are zero), but a column that is zero in *every* row
    -- padding to the widest run, or a run-specific regressor after a split --
    models nothing and only makes X'X singular.
    """
    return m[:, m.abs().sum(dim=0) > 1e-10]


def nuisance_basis(Z: torch.Tensor) -> torch.Tensor | None:
    """Orthonormal basis of ``Z``'s columns by QR, or None when ``Z`` spans nothing.

    All-zero columns are dropped first: QR returns them as arbitrary unit vectors,
    so a run zero-padded to the widest run's nuisance width would have a random
    direction projected out of its task regressors (wrong betas, not just a lost
    dof), as ``glm/xval.py:compute_qr_projectors`` already guards against.
    """
    Z = drop_zero_columns(Z)
    if Z.shape[1] == 0:
        return None
    Q, _ = plinalg.qr(Z.to(cpu_if_mps(Z.device, "qr")))
    return Q.to(Z.device)


@torch.inference_mode()
def design_cholesky(design: torch.Tensor) -> torch.Tensor | None:
    """Lower Cholesky factor of ``X'X``, or None when it is not positive definite.

    The companion to :func:`fit_glm_chunk`'s ``cholesky_L`` argument. The factor
    depends only on the design, so a loop that re-solves per voxel chunk re-does
    the same factorization on every pass -- and worse, ``torch.linalg.lstsq``
    re-factors the design AND applies Q' through LAPACK's ormqr, which is far
    slower than the equivalent gemm. On a (1560, 600) single-trial design with
    167,400 voxels the two forms measured 1.52s against 0.27s (5.6x), agreeing
    to 7.4e-06 relative.

    Returns None for a design whose normal matrix is not positive definite, so
    the caller can fall back to ``lstsq``, which handles rank deficiency.
    """
    ld = _linalg_device(design.device)
    X = to_factor_f64(design)
    try:
        L = plinalg.cholesky(plinalg.stable_mm(X.T, X))
    except torch.linalg.LinAlgError:
        return None
    # An exactly singular X'X does not reliably raise: rounding can leave a tiny
    # positive last pivot (9.9e-08 against 11.4 on a duplicated column under a
    # generic-path MKL, where AVX512 MKL raised). The squared pivot ratio tracks
    # 1/cond(X'X), which exact collinearity puts at float64 eps. The factor is
    # float64 because a float32 one leaves an ill-conditioned but full-rank
    # design at the same pivot ratio as a singular one.
    d = L.diagonal()
    tol = max(design.shape) * torch.finfo(torch.float64).eps
    if not bool(torch.isfinite(d).all()) or float((d.min() / d.max()) ** 2) < tol:
        return None
    return L.to(device=ld, dtype=design.dtype)


@torch.inference_mode()
def design_pinv(design: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Rank-truncated ``(X⁺, (X'X)⁺, rank)`` for a rank-deficient design.

    The companion to :func:`fit_glm_chunk`'s ``pinv_design`` argument, for when
    :func:`design_cholesky` fails. CUDA's ``lstsq`` has only the ``gels`` driver,
    an unpivoted QR that assumes full rank: on a design with exactly collinear
    columns (FIR/TENT lags of two conditions locked at a fixed onset gap) it
    amplifies float32 rounding in the null space by ~1e6, and back-substitution
    carries the blow-up into every earlier column's betas.

    The SVD runs once in float64 on :func:`factor_device` (the CPU on consumer
    cards, where it is fast); the projector is cast back so each voxel chunk
    only pays a float32 matmul. The truncation tolerance uses the *design's*
    dtype -- a float32 design only carries float32 precision, so its "exact"
    duplicates differ at ~1e-7 and a float64 tolerance would keep them.
    """
    X = to_factor_f64(design)
    U, S, Vh = plinalg.svd(X, full_matrices=False)
    tol = max(X.shape) * torch.finfo(design.dtype).eps * S[0]
    rank = int((S > tol).sum().item())
    V = Vh[:rank].T
    s = S[:rank]
    pinv_x = (V / s) @ U[:, :rank].T
    xtx_pinv = (V / s**2) @ V.T
    out = {"device": design.device, "dtype": design.dtype}
    return pinv_x.to(**out), xtx_pinv.to(**out), rank


def ols_betas(
    design: torch.Tensor, data: torch.Tensor, cholesky_L: torch.Tensor | None = None
) -> torch.Tensor:
    """OLS betas ``(n_voxels, n_regressors)`` for ``data`` ``(n_voxels, n_timepoints)``.

    Just the solve -- no R², residuals or predictions -- for callers that want
    the betas and compute their own metric. Pass ``cholesky_L`` from
    :func:`design_cholesky`, hoisted out of the chunk loop; without it this falls
    back to ``lstsq``.
    """
    ld = _linalg_device(data.device)
    if cholesky_L is not None:
        xty = plinalg.xt_y(design.to(ld), data.to(ld))  # (n_regressors, n_voxels)
        return plinalg.cholesky_solve(xty, cholesky_L.to(ld)).to(data.device).T
    return linalg_lstsq(design.to(ld), data.T.to(ld)).solution.T.to(data.device)


def ols_explained_ss(
    design: torch.Tensor, data: torch.Tensor, cholesky_L: torch.Tensor
) -> torch.Tensor:
    """``b'X'y`` per voxel (the sum of squares an OLS fit of ``data`` (V, T) on ``design``
    explains), without forming the prediction: the residual sum of squares is ``y'y``
    minus this, and ``y'y`` does not change with the design, so a caller fitting many
    designs to the same data computes it once.

    ``X'y`` is formed without TF32: unlike a residual, ``y'y - b'X'y`` is first-order in
    the error of ``X'y``, and TF32's ~1e-3 moved the best HRF in 1.3% of voxels on CUDA
    (12-07). Summed in float32: 1e-7 per term is plenty, and float64 is slow on GPUs."""
    from fastfuncstuff.utils import full_fp32_matmul

    ld = _linalg_device(data.device)
    with full_fp32_matmul():
        xty = plinalg.xt_y(design.to(ld), data.to(ld))  # (n_regressors, n_voxels)
    b = plinalg.cholesky_solve(xty, cholesky_L.to(ld))
    return (b * xty).sum(0).to(data.device)


def fit_glm_chunk(
    data: torch.Tensor,
    design: torch.Tensor,
    want_residuals: bool = False,
    want_predicted: bool = False,
    cholesky_L: torch.Tensor | None = None,
    pinv_design: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """
    Fit GLM for a chunk of voxels using efficient batched operations

    Parameters
    ----------
    data : torch.Tensor
        (n_voxels, n_timepoints) data matrix
    design : torch.Tensor
        (n_timepoints, n_regressors) design matrix
    want_residuals : bool
        Whether to return residuals
    want_predicted : bool
        Whether to return predicted values
    cholesky_L : torch.Tensor, optional
        Pre-computed lower Cholesky factor of X'X (n_regressors, n_regressors).
        When provided, uses ``cholesky_solve`` which is ~30× faster than
        ``lstsq`` on CUDA because the expensive factorization is done once
        outside the voxel loop.  If None, falls back to ``lstsq``.
    pinv_design : torch.Tensor, optional
        (n_regressors, n_timepoints) rank-truncated pseudo-inverse from
        :func:`design_pinv`, for a rank-deficient design.  Gives the
        minimum-norm betas; ``lstsq`` on CUDA does not.

    Returns
    -------
    betas : torch.Tensor
        (n_voxels, n_regressors) beta coefficients
    r2 : torch.Tensor
        (n_voxels,) R² values
    ss_residual : torch.Tensor
        (n_voxels,) sum of squared residuals
    residuals : torch.Tensor or None
        (n_voxels, n_timepoints) residuals if requested
    predicted : torch.Tensor or None
        (n_voxels, n_timepoints) predicted values if requested
    """
    n_voxels, n_timepoints = data.shape
    device = data.device
    # MPS lacks LAPACK-backed routines; compute those on CPU, move result back.
    ld = _linalg_device(device)

    # Solve beta = (X'X)^{-1} X'Y
    if cholesky_L is not None:
        # Fast path: X'X = L L' already factored — one matmul + triangular solve.
        # Compute xty on ld directly to avoid an extra MPS→CPU transfer when ld=cpu.
        xty = plinalg.xt_y(design.to(ld), data.to(ld))  # (n_regressors, n_voxels)
        betas = plinalg.cholesky_solve(xty, cholesky_L.to(ld)).to(device).T
    elif pinv_design is not None:
        betas = data @ pinv_design.T
    else:
        try:
            betas = linalg_lstsq(design.to(ld), data.T.to(ld)).solution.T.to(device)
        except RuntimeError:
            Q, R = plinalg.qr(design.to(ld))
            betas = plinalg.solve_triangular(R, plinalg.xt_y(Q, data.to(ld)), upper=True).T.to(
                device
            )

    # Compute predictions and residuals
    # NOTE: design @ betas.T gives (n_timepoints, n_regressors) @ (n_regressors, n_voxels) = (n_timepoints, n_voxels)
    # This can be huge! For 332k voxels × 2880 timepoints × 4 bytes = 3.5 GB!
    # Only compute if needed, otherwise compute residuals directly

    if want_predicted or want_residuals:
        # Need full predictions
        predicted_vals = betas @ design.T  # (n_voxels, n_timepoints)
        residuals_vals = data - predicted_vals
    else:
        # Just compute residuals for R² (more memory efficient)
        predicted_vals = None
        residuals_vals = data - betas @ design.T  # (n_voxels, n_timepoints)

    # Compute residual sum of squares for output
    ss_residual = (residuals_vals**2).sum(dim=1)

    # Compute R² (allows negative values for poor fits). Fed from ss_residual
    # rather than compute_r2_metric(data, data - residuals_vals): that form
    # allocated a second (n_voxels, n_timepoints) tensor to rebuild the
    # predictions, only for the kernel to subtract them off again and redo the
    # SS_res reduction we already have.
    r2 = cod_from_ss_residual(data, ss_residual)

    return (
        betas,
        r2,
        ss_residual,
        residuals_vals if want_residuals else None,
        predicted_vals if want_predicted else None,
    )


def inspect_design(
    design: torch.Tensor,
    column_labels: list[str] | None = None,
    *,
    near_zero_eps: float = 1e-10,
    null_eps_factor: float = 1e-8,
    top_k_smallest: int = 5,
    file=None,
) -> dict:
    """Print and return a rank / conditioning report for a design matrix.

    Used by ``-debug-design`` flags and the singular-X'X warning path
    to make it obvious which column(s) are causing degeneracy.  Pure
    diagnostic — never mutates the design.

    Specifically computes (in float64 for stability):

    - Per-column L2 norm.  Any norm < ``near_zero_eps`` is flagged
      as "all-zero column" (or essentially so).  This is the single
      most common cause of "leading minor not positive-definite": the
      FIRST diagonal of X'X is ||X[:, 0]||², so if column 0 is empty
      Cholesky fails immediately.
    - Per-column variance (centered around the per-column mean).  A
      non-zero column that is a near-constant value still kills the
      block-diagonal polynomial design if it duplicates a polynomial
      column's constant.
    - Rank of X'X (numerical, via SVD with a relative tolerance).
    - Condition number = largest / smallest singular value of X.
    - Top-K smallest singular values, with their right-singular
      vectors (= null-space directions for the rank-deficient ones).
      The non-zero entries in the right-singular vector for a small
      σ_i identify the *linear combination of columns* that is
      degenerate — directly answers "why is my design singular?".

    Returns a dict with the numeric results, in case the caller wants
    to programmatically check rank deficiency.
    """
    import sys

    if file is None:
        file = sys.stdout
    # .cpu() before float64: MPS cannot hold float64, so move off-device first.
    X = design.detach().cpu().to(torch.float64)
    n_t, p = X.shape
    if column_labels is None:
        column_labels = [f"col{i}" for i in range(p)]
    if len(column_labels) != p:
        column_labels = column_labels + [f"col{i}" for i in range(len(column_labels), p)]

    col_norms = torch.linalg.vector_norm(X, dim=0)
    col_means = X.mean(dim=0)
    col_vars = ((X - col_means) ** 2).sum(dim=0)
    near_zero = (col_norms < near_zero_eps).nonzero(as_tuple=True)[0].tolist()
    near_constant = [
        i
        for i in range(p)
        if i not in near_zero
        and float(col_vars[i]) < near_zero_eps * float(col_norms[i] ** 2 + 1e-30)
    ]

    # SVD of X is cheaper than eigendecomp of X.T @ X and gives us
    # both singular values and right-singular vectors in one call.
    try:
        U, S, Vh = plinalg.svd(X, full_matrices=False)
    except Exception as e:  # noqa: BLE001
        print(f"  inspect_design: SVD failed: {e}", file=file)
        return {"rank": None, "error": str(e)}

    s = S.cpu().numpy()
    smax = float(s[0]) if s.size else 0.0
    smin = float(s[-1]) if s.size else 0.0
    tol = max(n_t, p) * float(torch.finfo(X.dtype).eps) * smax
    rank = int((S > tol).sum().item())
    cond = (smax / smin) if smin > 0 else float("inf")

    print(f"  inspect_design: shape ({n_t}, {p})", file=file)
    print(f"    rank          : {rank} / {p}  (numerical tol {tol:.3g})", file=file)
    print(f"    cond(X)       : {cond:.3g}", file=file)
    print(f"    largest σ     : {smax:.3g}", file=file)
    print(f"    smallest σ    : {smin:.3g}", file=file)
    if near_zero:
        print(
            f"    ALL-ZERO cols : {len(near_zero)} columns at indices "
            f"{near_zero[:20]}{' …' if len(near_zero) > 20 else ''}",
            file=file,
        )
        for i in near_zero[:5]:
            print(
                f"      [{i:3d}] '{column_labels[i]}' — norm {float(col_norms[i]):.3g}", file=file
            )
    if near_constant:
        print(
            f"    constant cols : {len(near_constant)} columns at indices "
            f"{near_constant[:10]}{' …' if len(near_constant) > 10 else ''}",
            file=file,
        )
    print(f"    smallest {min(top_k_smallest, p)} σ:", file=file)
    null_eps = null_eps_factor * smax
    for k in range(min(top_k_smallest, p)):
        idx = p - 1 - k
        sigma = float(s[idx])
        v = Vh[idx].cpu().numpy()
        is_null = sigma < null_eps
        prefix = "    NULL  " if is_null else "          "
        print(f"{prefix}σ[{idx}] = {sigma:.3g}", file=file)
        if is_null:
            # Print the largest |v[j]| entries — these are the columns
            # in the degenerate linear combination.
            order = np.argsort(-np.abs(v))[:6]
            terms = ", ".join(
                f"{v[j]:+.3f}·'{column_labels[j]}'" for j in order if abs(v[j]) > 0.05
            )
            print(f"             ↳ degenerate combo: {terms}", file=file)
    return {
        "n_timepoints": n_t,
        "n_regressors": p,
        "rank": rank,
        "cond": cond,
        "smin": smin,
        "smax": smax,
        "near_zero_columns": near_zero,
        "near_constant_columns": near_constant,
        "singular_values": s.tolist(),
    }


def fit_glm(
    data: torch.Tensor | list,
    design: torch.Tensor | list,
    tr: float,
    max_poly_degree: int | list | None = None,
    extra_regressors: torch.Tensor | list | None = None,
    want_residuals: bool = False,
    want_predicted: bool = False,
    want_r2_run: bool = True,
    want_r2_partial: bool = False,
    r2_partial_mode: str = "full",  # "full" or "task" - how to compute partial R²
    want_r2_semipartial: bool = False,
    r2_semipartial_mode: str = "full",  # "full" or "task" - how to compute semi-partial R²
    device: torch.device | None = None,
    chunk_size: int | None = None,
    verbose: bool = True,
    preload_data_to_device: bool = True,
    use_double: bool = False,
    glt_labels: list | None = None,
    glt_matrices: list | None = None,
    task_indices: list | None = None,
    debug_memory: bool = False,
    debug_design: bool = False,
    column_sets: list[list[int]] | None = None,
) -> GLMResults:
    """
    Fast GPU-accelerated GLM fitting

    This is the core engine that handles all GLM variants:
    - Assumed HRF: design is onsets convolved with HRF
    - FIR: design is shifted impulses for each lag
    - HRF library: call this multiple times with different HRFs, pick best R²

    Parameters
    ----------
    data : torch.Tensor or list of torch.Tensor
        fMRI data. Can be:
        - Single run: (n_voxels, n_timepoints) or (n_x, n_y, n_z, n_timepoints)
        - Multiple runs: list of tensors, each (n_voxels, n_timepoints)
    design : torch.Tensor or list of torch.Tensor
        Design matrix. Can be:
        - Single run: (n_timepoints, n_regressors)
        - Multiple runs: list of matrices, each (n_timepoints, n_regressors)
    tr : float
        Repetition time in seconds
    max_poly_degree : int or list of int, optional
        Maximum polynomial degree for detrending each run
        If None, each run gets its own 1 + floor(run_seconds / 150)
        (``design.polort.auto_polort_per_run``, the rule every tool uses)
    extra_regressors : torch.Tensor or list of torch.Tensor, optional
        Additional nuisance regressors (motion, GLMdenoise PCs, etc.)
        Shape: (n_timepoints, n_extra) or list per run
    want_residuals : bool
        Return residuals (uses more memory)
    want_predicted : bool
        Return predicted timecourses
    want_r2_run : bool
        Compute R² separately for each run
    device : torch.device, optional
        Computing device. If None, auto-detect.
    chunk_size : int, optional
        Number of voxels to process at once. If None, auto-compute.
    verbose : bool
        Print progress
    preload_data_to_device : bool
        If True (default), loads all voxel data onto the compute device up front (legacy behavior).
        If False, keeps data on CPU and streams chunks to the device to reduce memory usage.
    use_double : bool, default=False
        If True, use float64 precision (matches AFNI exactly, ~2x memory, ~1.5x slower).
        If False, use float32 precision (faster, tiny differences from AFNI).
    column_sets : list of list of int, optional
        Full-design column sets to test jointly: fills ``results.set_fstats``
        (n_voxels, n_sets) with each set's Wald F on (len(set), dof).

    Returns
    -------
    results : GLMResults
        Object containing betas, R², etc.
    """
    # Setup device
    if device is None:
        device = get_device()

    # Setup precision. MPS has no float64, so honour an explicit full-precision
    # request by running on CPU rather than silently downgrading to float32.
    if use_double and _linalg_device(device) != device:
        warnings.warn(
            "use_double requested but MPS has no float64; running on CPU to honour "
            "the full-precision request. Pass -device cpu to silence this, or drop "
            "use_double to run float32 on MPS.",
            stacklevel=2,
        )
        device = _linalg_device(device)
    dtype = torch.float64 if use_double else torch.float32

    # Handle single vs multiple runs
    is_single_run = not isinstance(data, list)
    if is_single_run:
        data = [data]
        design = [design]
        if extra_regressors is not None:
            extra_regressors = [extra_regressors]

    n_runs = len(data)

    # Convert to tensors and reshape to 2D (optionally keep on CPU for streaming)
    original_shape = None
    data_2d: list[torch.Tensor] = []
    storage_device = device if preload_data_to_device else torch.device("cpu")
    for _i, d in enumerate(data):
        d_tensor = to_tensor(d, device=storage_device)
        d_tensor = d_tensor.to(dtype)
        if not preload_data_to_device and d_tensor.device.type != "cpu":
            d_tensor = d_tensor.cpu()

        if d_tensor.ndim == 4:  # (n_x, n_y, n_z, n_timepoints)
            if original_shape is None:
                original_shape = d_tensor.shape[:3]
            d_tensor = d_tensor.reshape(-1, d_tensor.shape[-1])  # (n_voxels, n_timepoints)
        elif d_tensor.ndim == 2:
            pass  # Already (n_voxels, n_timepoints)
        else:
            raise ValueError(
                f"Data must be 2D (n_voxels, n_timepoints) or 4D (nx, ny, nz, nt), got {d_tensor.ndim}D"
            )
        data_2d.append(d_tensor)

    n_voxels = data_2d[0].shape[0]

    # Convert design matrices to correct dtype
    design_2d = [to_tensor(d, device=device).to(dtype) for d in design]

    # Handle polynomial detrending
    if max_poly_degree is None:
        from fastfuncstuff.design.polort import auto_polort_per_run

        max_poly_degree = auto_polort_per_run([d.shape[1] for d in data_2d], tr)
    elif isinstance(max_poly_degree, int):
        max_poly_degree = [max_poly_degree] * n_runs

    # Build full design matrices with polynomials and extra regressors
    full_designs = []
    # All-zero nuisance columns: a run padded to the widest run's nuisance width,
    # or a regressor whose rows all fall in another run of a split. They stay in
    # place so every column index (task_indices, GLTs, column_sets) keeps its
    # meaning, but they are fitted as absent: beta 0, not counted in the dof.
    # Task columns are left alone -- 3dDeconvolve -allzero_OK counts those.
    zero_nuisance_cols: list[int] = []
    for run_idx in range(n_runs):
        n_tp = design_2d[run_idx].shape[0]

        # Start with the task design
        full_design = design_2d[run_idx]

        # Add polynomial regressors
        poly = construct_polynomial_matrix(n_tp, max_poly_degree[run_idx], device, dtype)

        # Add extra regressors if provided
        if extra_regressors is not None and extra_regressors[run_idx] is not None:
            extra = to_tensor(extra_regressors[run_idx], device=device).to(dtype)
            nuisance = torch.cat([poly, extra], dim=1)
        else:
            nuisance = poly

        # Orthogonalize task design with respect to nuisance
        if nuisance.shape[1] > 0:
            full_design = orthogonalize_design(full_design, nuisance)

        offset = sum(d.shape[1] for d in full_designs) + full_design.shape[1]
        zero = torch.nonzero(nuisance.abs().sum(dim=0) <= 1e-10).flatten()
        zero_nuisance_cols.extend((zero + offset).tolist())

        # Concatenate task + nuisance for final design matrix
        full_design = torch.cat([full_design, nuisance], dim=1)
        full_designs.append(full_design)

    n_task_regressors = design_2d[0].shape[1]

    # Concatenate all runs
    data_concat = torch.cat(data_2d, dim=1)  # (n_voxels, total_timepoints)
    design_concat = torch.block_diag(*full_designs)  # Block diagonal for runs

    total_timepoints = data_concat.shape[1]

    # Determine chunk size
    if chunk_size is None:
        # Pass max_chunk_size=n_voxels so the memory formula drives chunk size directly,
        # uncapped by the conservative MemoryConfig.max_chunk_size_gpu default.
        # bytes_per_voxel_glm already accounts for data + betas + residuals + intermediates
        # (5 × n_timepoints + n_regressors), so no extra reduction is needed for CPU streaming.
        chunk_size = estimate_chunk_size(
            n_voxels=n_voxels,
            n_timepoints=total_timepoints,
            n_regressors=design_concat.shape[1],
            device=device,
            operation="glm",
            max_chunk_size=n_voxels,
            use_double=use_double,
        )

    if verbose:
        print(f"Fitting GLM: {n_voxels} voxels, {n_runs} runs, {n_task_regressors} task regressors")
        print(f"Processing in chunks of {chunk_size} voxels")

    # Also track per-run data for R² calculation
    run_boundaries = [0]
    for d in data_2d:
        run_boundaries.append(run_boundaries[-1] + d.shape[1])

    # Fit in chunks
    all_betas = []
    all_r2 = []
    all_r2_partial = [] if want_r2_partial else None
    all_r2_partial_nuisance = [] if want_r2_partial else None  # Store nuisance partial R² too
    all_r2_semipartial = [] if want_r2_semipartial else None
    all_r2_semipartial_nuisance = (
        [] if want_r2_semipartial else None
    )  # Store nuisance semi-partial R² too
    all_r2_run = [] if want_r2_run else None
    all_residuals = [] if want_residuals else None
    all_predicted = [] if want_predicted else None

    n_chunks = (n_voxels + chunk_size - 1) // chunk_size

    # Pre-compute matrices for statistics
    xtx = plinalg.stable_mm(design_concat.T, design_concat)
    if zero_nuisance_cols:
        # The column's row and column of X'X are exactly zero and so is its X'y:
        # a unit diagonal makes X'X positive definite, leaves every other beta
        # untouched and solves the column's own beta to exactly 0.
        zi = torch.tensor(zero_nuisance_cols, device=xtx.device)
        xtx[zi, zi] = 1.0
    # MPS lacks LAPACK; factor on CPU for these small square matrices.
    ld = _linalg_device(design_concat.device)
    xtx_ld = xtx.to(ld)
    # ``L`` is the lower Cholesky factor of X'X, used by fit_glm_chunk
    # to solve per-chunk normal equations in O(p²) instead of O(p³).
    # If Cholesky fails (non-PD or singular), we set L=None and the
    # chunk solver falls back to lstsq, which is robust to rank
    # deficiency.
    if debug_design:
        # Up-front inspection: rank, conditioning, null-space directions.
        # Helps diagnose "should-not-be-singular" failures before they
        # crash.  Cheap (one SVD on a p × p matrix where p is ~tens).
        if verbose:
            print("\n[debug-design] inspecting concatenated design before GLM fit:")
        inspect_design(design_concat, near_zero_eps=1e-10)

    L = None
    pinv_design = None
    try:
        L = plinalg.cholesky(xtx_ld)
        xtx_inv = plinalg.cholesky_inverse(L).to(design_concat.device)
    except torch.linalg.LinAlgError:
        # Cholesky requires positive-definite; fall through to inv.
        L = None
        try:
            xtx_inv = plinalg.inv(xtx_ld).to(design_concat.device)
        except torch.linalg.LinAlgError as exc:
            # Genuinely singular — at least one design column is a
            # linear combination of the others.  Common causes:
            #   • event timing that perfectly aliases with one of the
            #     block-diagonal polynomial regressors;
            #   • a stim_times file that produced an all-zero FIR lag
            #     column for some lag (events crowded too close to the
            #     end of every run);
            #   • duplicated nuisance columns added externally on top
            #     of fit_glm's automatic polynomials.
            # Falling back to the Moore-Penrose pseudo-inverse lets the
            # fit complete (with a least-norm solution) rather than
            # crashing; we surface the rank deficit so the analyst
            # knows the design is degenerate.
            pinv_design, xtx_inv, rank = design_pinv(design_concat)
            n_reg = xtx_ld.shape[0]
            # Always print the design inspection on a singular path —
            # the user needs to see WHICH columns are degenerate, not
            # just that something is.  Costs an extra SVD but only
            # fires once per fit and only when something went wrong.
            print(
                "\n[fit_glm] X'X is singular — running design inspection "
                "to identify the degenerate column(s):"
            )
            inspect_design(design_concat)
            warnings.warn(
                f"fit_glm: X'X is singular (rank {rank} / {n_reg}); "
                f"falling back to pseudo-inverse so the fit can complete. "
                f"The design has {n_reg - rank} redundant column(s); check "
                "for: (a) all-zero FIR/TENT lag columns from events "
                "crowded against run boundaries; (b) polynomial nuisance "
                "regressors that were appended externally AND duplicated "
                "by max_poly_degree; (c) collinear external regressors "
                "from -ortvec.  Standard errors and t-stats may be "
                "misleading.  Original error: " + str(exc),
                RuntimeWarning,
                stacklevel=2,
            )

    # Determine which columns are "task" vs "nuisance"
    # If task_indices provided (from AFNI StimBots/StimTops), use those
    # Otherwise use the old logic (first n_task_regressors columns)
    if task_indices is not None:
        # User explicitly specified which columns are task regressors
        task_beta_indices = task_indices
        if verbose:
            print(
                f"Using {len(task_indices)} explicitly specified task regressors (from StimBots/StimTops)"
            )
    else:
        # Default: assume first n_task_regressors are task, rest are nuisance
        task_beta_indices = []
        reg_offset = 0
        for run_idx in range(n_runs):
            run_n_regressors = full_designs[run_idx].shape[1]
            task_beta_indices.extend(range(reg_offset, reg_offset + n_task_regressors))
            reg_offset += run_n_regressors

    if len(task_beta_indices) == 0:
        raise ValueError("No task regressors detected; cannot compute GLM statistics")

    task_idx_tensor = torch.tensor(task_beta_indices, device=device, dtype=torch.long)
    xtx_inv_task = xtx_inv.index_select(0, task_idx_tensor).index_select(1, task_idx_tensor)
    xtx_inv_task_diag = torch.diagonal(xtx_inv_task, dim1=0, dim2=1)

    # For partial R² and semi-partial R² computation: need diagonal of FULL (X'X)^-1 (all regressors)
    # Also needed for F-stat when n_regressors == 1
    xtx_inv_full_diag = torch.diagonal(xtx_inv, dim1=0, dim2=1)

    dof = design_concat.shape[0] - design_concat.shape[1] + len(zero_nuisance_cols)
    if dof <= 0:
        warnings.warn(
            "Non-positive degrees of freedom detected in GLM fit; statistics may be invalid",
            stacklevel=2,
        )
        dof = max(1, dof)

    # Precompute inverse for F-stat (no ridge - match AFNI behavior)
    # For Full_Fstat: need (X'X) for ALL regressors
    # For task F-stats: need (X'X) for task regressors only
    # MPS lacks cholesky/inv — use ld (cpu on mps, device otherwise)
    # When X'X was singular above we already substituted the
    # pseudo-inverse for xtx_inv; here we invert *back* to recover the
    # original X'X.  Both Cholesky and plain inv can fail in that
    # branch, so fall through to pinv as well (in float64 for numerical
    # stability) and skip noisy intermediate warnings.
    def _safe_invert(M, ld_dev, target_dev):
        try:
            L_ = plinalg.cholesky(M.to(ld_dev))
            return plinalg.cholesky_inverse(L_).to(target_dev)
        except torch.linalg.LinAlgError:
            try:
                return plinalg.inv(M.to(ld_dev)).to(target_dev)
            except torch.linalg.LinAlgError:
                return plinalg.pinv(M.to(ld_dev).to(torch.float64)).to(M.dtype).to(target_dev)

    _xtx_inv_full_inv = _safe_invert(xtx_inv, ld, device)
    xtx_inv_task_inv = _safe_invert(xtx_inv_task, ld, device)
    n_task_params = xtx_inv_task.shape[0]

    # Setup GLT contrasts (if present) - compute in-loop like ARMA
    glt_contrasts_tensor = None
    n_contrasts = 0
    all_contrast_betas: list[torch.Tensor] = []
    all_contrast_tstats: list[torch.Tensor] = []

    if glt_labels and glt_matrices:
        n_contrasts = len(glt_labels)
        if verbose:
            old_mem_gb = (n_voxels * n_task_params * n_task_params * 8) / (1024**3) / 2
            new_mem_mb = (n_voxels * n_contrasts * 8) / (1024**2)
            print(f"📊 {n_contrasts} GLT contrasts will be computed in-loop (OLS)")
            print(
                f"   Memory: {new_mem_mb:.1f} MB (vs {old_mem_gb:.1f} GB if storing full covariance)"
            )

        # Convert GLT matrices to tensors on device
        glt_contrasts_list = []
        for glt_mat in glt_matrices:
            glt_tensor = torch.as_tensor(glt_mat, dtype=dtype, device=device)
            # Check if this is a single-row contrast (t-test) or multi-row (F-test)
            if glt_tensor.ndim == 1:
                # Already 1D - single-row contrast (t-test)
                glt_contrasts_list.append(glt_tensor)
            elif glt_tensor.ndim == 2 and glt_tensor.shape[0] == 1:
                # Shape (1, n_regressors) - squeeze to 1D for single-row contrast
                glt_contrasts_list.append(glt_tensor.squeeze(0))
            else:
                # Multi-row contrast (F-test) - not yet supported
                raise NotImplementedError(
                    f"Multi-row GLT contrasts (F-tests) not yet supported in OLS. "
                    f"Got shape {glt_tensor.shape}, expected (n_regressors,) or (1, n_regressors)"
                )
        glt_contrasts_tensor = torch.stack(glt_contrasts_list)  # (n_contrasts, n_regressors_full)

        # NOTE: GLT contrasts use the FULL design (all columns)
        # We fit the full design, so contrasts can involve any regressor (task or nuisance)
        # No filtering needed here!

    all_sigma2: list[torch.Tensor] = []
    all_tstats: list[torch.Tensor] = []
    all_stderr: list[torch.Tensor] = []
    all_fstats: list[torch.Tensor] = []
    # Wald F per column set (ffs_reml -fout: one set per stimulus), same contract
    # as fit_glm_arma11(column_sets=...). X'X is shared, so its blocks are built once.
    set_mats = None
    all_set_fstats: list[torch.Tensor] = []
    if column_sets:
        from .arma import _column_set_matrices

        set_mats = _column_set_matrices(xtx_inv.to(dtype), design_concat.to(dtype), column_sets)

    # Progress bar for chunks
    chunk_iterator = range(n_chunks)
    if verbose:
        chunk_iterator = tqdm(chunk_iterator, desc="Processing voxel chunks", unit="chunk")

    _ols_dbg = make_vram_debugger(
        device,
        chunk_size
        * bytes_per_voxel_glm(total_timepoints, design_concat.shape[1])
        * (dtype.itemsize // 4),
        operation="ols_fit",
        chunk_size=chunk_size,
        enabled=debug_memory,
    )
    _ols_dbg.__enter__()
    for chunk_idx in chunk_iterator:
        start_idx = chunk_idx * chunk_size
        end_idx = min(start_idx + chunk_size, n_voxels)

        chunk_data_cpu = data_concat[start_idx:end_idx]
        chunk_data = chunk_data_cpu if preload_data_to_device else chunk_data_cpu.to(device)

        # Fit this chunk using pre-factored Cholesky (avoids re-factorizing design per chunk)
        betas_dev, r2_dev, ss_residual_dev, residuals_dev, predicted_dev = map_voxels(
            lambda part, chunk=chunk_data: fit_glm_chunk(
                chunk[part],
                design_concat,
                want_residuals,
                want_predicted,
                cholesky_L=L,
                pinv_design=pinv_design,
            ),
            chunk_data.shape[0],
            device,
        )
        assert betas_dev is not None and r2_dev is not None and ss_residual_dev is not None

        # Extract only task regressors (ignore nuisance)
        betas_task_dev = betas_dev[:, task_beta_indices]

        sigma2_dev = torch.clamp(ss_residual_dev / dof, min=0.0)

        # Standard errors and t-stats FOR TASK REGRESSORS (for main output)
        stderr_dev = torch.sqrt(
            torch.clamp(sigma2_dev.unsqueeze(1), min=0.0) * xtx_inv_task_diag.unsqueeze(0)
        )
        tstats_dev = betas_task_dev / (stderr_dev + 1e-10)

        # Partial R² per regressor: r²_partial_i = t²_i / (t²_i + df)
        # Compute for ALL regressors if requested, then split
        if want_r2_partial:
            # Compute t-stats for ALL betas (task + nuisance)
            stderr_full_dev = torch.sqrt(
                torch.clamp(sigma2_dev.unsqueeze(1), min=0.0) * xtx_inv_full_diag.unsqueeze(0)
            )
            tstats_full_dev = betas_dev / (stderr_full_dev + 1e-10)
            t_squared_full_dev = tstats_full_dev**2
            r2_partial_full_dev = t_squared_full_dev / (t_squared_full_dev + dof)

            # Split into task vs nuisance
            r2_partial_task_dev = r2_partial_full_dev[:, task_beta_indices]

            # Get nuisance indices (all columns NOT in task_beta_indices)
            all_indices = set(range(betas_dev.shape[1]))
            nuisance_indices = sorted(list(all_indices - set(task_beta_indices)))

            # Always extract nuisance partial R² (for -bout output)
            r2_partial_nuisance_dev = (
                r2_partial_full_dev[:, nuisance_indices] if len(nuisance_indices) > 0 else None
            )

            if r2_partial_mode == "task" and len(nuisance_indices) > 0:
                # nuisance_indices non-empty here => set to non-None above
                assert r2_partial_nuisance_dev is not None
                # Rescale task partial R² by variance remaining after nuisance
                # Sum nuisance partial R² (total variance explained by nuisance)
                r2_nuisance_total = r2_partial_nuisance_dev.sum(dim=1, keepdim=True)
                # Rescale: r²_task_adjusted = r²_task / (1 - R²_nuisance)
                # Clamp to avoid division by zero if nuisance explains ~100%
                denominator = torch.clamp(1.0 - r2_nuisance_total, min=0.01)
                r2_partial_dev = r2_partial_task_dev / denominator
            else:
                # Full mode: use raw partial R² values
                r2_partial_dev = r2_partial_task_dev

        # Semi-partial R² per regressor: r²_semi_i = partial_r²_i * (1 - R²_full)
        # This gives the unique variance contribution (sums to total R²)
        if want_r2_semipartial:
            # Need to compute semi-partial R² for ALL regressors first, then split
            # If we didn't compute partial R² above, we need to do it now
            if not want_r2_partial:
                # Compute partial R² for all regressors (needed for semi-partial)
                stderr_full_dev = torch.sqrt(
                    torch.clamp(sigma2_dev.unsqueeze(1), min=0.0) * xtx_inv_full_diag.unsqueeze(0)
                )
                tstats_full_dev = betas_dev / (stderr_full_dev + 1e-10)
                t_squared_full_dev = tstats_full_dev**2
                r2_partial_full_dev = t_squared_full_dev / (t_squared_full_dev + dof)

                # Split into task vs nuisance
                r2_partial_task_dev = r2_partial_full_dev[:, task_beta_indices]

                # Get nuisance indices
                all_indices = set(range(betas_dev.shape[1]))
                nuisance_indices = sorted(list(all_indices - set(task_beta_indices)))
                r2_partial_nuisance_dev = (
                    r2_partial_full_dev[:, nuisance_indices] if len(nuisance_indices) > 0 else None
                )

            # Compute semi-partial R² from partial R²
            # Formula: r²_semi = partial_r² * (1 - R²_full)
            variance_remaining = torch.clamp(1.0 - r2_dev.unsqueeze(1), min=0.0)

            # Task semi-partial R²
            r2_semipartial_task_dev = r2_partial_task_dev * variance_remaining

            # Nuisance semi-partial R²
            r2_semipartial_nuisance_dev = (
                r2_partial_nuisance_dev * variance_remaining
                if r2_partial_nuisance_dev is not None
                else None
            )

            # Apply rescaling mode for task regressors
            if r2_semipartial_mode == "task" and r2_semipartial_nuisance_dev is not None:
                # Rescale by variance remaining after nuisance
                # First sum nuisance semi-partial R²
                r2_semi_nuisance_total = r2_semipartial_nuisance_dev.sum(dim=1, keepdim=True)
                denominator = torch.clamp(1.0 - r2_semi_nuisance_total, min=0.01)
                r2_semipartial_dev = r2_semipartial_task_dev / denominator
            else:
                # Full mode: use raw semi-partial R² values
                r2_semipartial_dev = r2_semipartial_task_dev

        # F-statistics: Test ALL task regressors
        # NOTE: Confirmed from AFNI source (3dREMLfit.c:2900-2906) that "Full_Fstat"
        # tests ONLY stimuli (task regressors), NOT baseline/nuisance regressors.
        # The "Full" GLT uses create_subset_matrix over stim_bot[jj]:stim_top[jj].
        if n_task_params == 1:
            fstats_dev = tstats_dev[:, 0] ** 2
        else:
            quad_dev = torch.einsum("bi,ij,bj->b", betas_task_dev, xtx_inv_task_inv, betas_task_dev)
            fstats_dev = quad_dev / (n_task_params * sigma2_dev + 1e-10)

        # GLT CONTRASTS (OLS): Compute in-loop using FULL betas
        # For each contrast c: compute c'β and Var(c'β) = c' (σ² (X'X)^-1) c
        if glt_contrasts_tensor is not None:
            # Compute c'β for all contrasts at once
            # glt_contrasts_tensor: (n_contrasts, n_regressors_full)
            # betas_dev: (chunk_size, n_regressors_full) - FULL betas including nuisance
            # Result: (chunk_size, n_contrasts)
            contrast_betas_dev = torch.mm(betas_dev, glt_contrasts_tensor.T)

            # Compute Var(c'β) = c' Var(β) c for each contrast
            # Var(β) = σ² (X'X)^-1, we have xtx_inv: (n_reg_full, n_reg_full)
            # For each voxel: Var(β_voxel) = sigma2[voxel] * xtx_inv

            # VECTORIZED: Compute all c' (X'X)^-1 c at once (faster than loop)
            # glt_contrasts_tensor: (n_contrasts, n_regressors)
            # xtx_inv: (n_regressors, n_regressors)
            # Result: (n_contrasts,) - same for all voxels
            contrast_xtx_inv_c = torch.einsum(
                "cr,rs,cs->c",
                glt_contrasts_tensor,  # (n_contrasts, n_regressors)
                xtx_inv,  # (n_regressors, n_regressors)
                glt_contrasts_tensor,  # (n_contrasts, n_regressors)
            )

            # Broadcast to all voxels: Var(c'β) = σ² * c' (X'X)^-1 c
            # sigma2_dev: (chunk_size,), contrast_xtx_inv_c: (n_contrasts,)
            # Result: (chunk_size, n_contrasts)
            contrast_vars_dev = sigma2_dev.unsqueeze(1) * contrast_xtx_inv_c.unsqueeze(0)

            # Compute t-statistics for contrasts
            contrast_se_dev = torch.sqrt(torch.clamp(contrast_vars_dev, min=0.0))
            contrast_tstats_dev = contrast_betas_dev / (contrast_se_dev + 1e-10)

            # Store (will be moved to CPU below)
            contrast_betas_chunk = contrast_betas_dev
            contrast_tstats_chunk = contrast_tstats_dev

        # Move outputs back to CPU for aggregation
        if preload_data_to_device:
            betas_cpu = betas_task_dev
            r2_cpu = r2_dev
            sigma2_cpu = sigma2_dev
            stderr_cpu = stderr_dev
            tstats_cpu = tstats_dev
            fstats_cpu = fstats_dev
            r2_partial_cpu = r2_partial_dev if want_r2_partial else None
            r2_partial_nuisance_cpu = (
                r2_partial_nuisance_dev
                if (want_r2_partial and r2_partial_nuisance_dev is not None)
                else None
            )
            r2_semipartial_cpu = r2_semipartial_dev if want_r2_semipartial else None
            r2_semipartial_nuisance_cpu = (
                r2_semipartial_nuisance_dev
                if (want_r2_semipartial and r2_semipartial_nuisance_dev is not None)
                else None
            )
            residuals_cpu = residuals_dev if residuals_dev is not None else None
            predicted_cpu = predicted_dev if predicted_dev is not None else None
        else:
            betas_cpu = betas_task_dev.cpu()
            r2_cpu = r2_dev.cpu()
            sigma2_cpu = sigma2_dev.cpu()
            stderr_cpu = stderr_dev.cpu()
            tstats_cpu = tstats_dev.cpu()
            fstats_cpu = fstats_dev.cpu()
            r2_partial_cpu = r2_partial_dev.cpu() if want_r2_partial else None
            r2_partial_nuisance_cpu = (
                r2_partial_nuisance_dev.cpu()
                if (want_r2_partial and r2_partial_nuisance_dev is not None)
                else None
            )
            r2_semipartial_cpu = r2_semipartial_dev.cpu() if want_r2_semipartial else None
            r2_semipartial_nuisance_cpu = (
                r2_semipartial_nuisance_dev.cpu()
                if (want_r2_semipartial and r2_semipartial_nuisance_dev is not None)
                else None
            )
            residuals_cpu = residuals_dev.cpu() if residuals_dev is not None else None
            predicted_cpu = predicted_dev.cpu() if predicted_dev is not None else None

        all_betas.append(betas_cpu)
        all_r2.append(r2_cpu)

        if want_r2_partial and r2_partial_cpu is not None:
            assert all_r2_partial is not None  # allocated whenever want_r2_partial
            all_r2_partial.append(r2_partial_cpu)
        if want_r2_partial and r2_partial_nuisance_cpu is not None:
            assert all_r2_partial_nuisance is not None
            all_r2_partial_nuisance.append(r2_partial_nuisance_cpu)

        if want_r2_semipartial and r2_semipartial_cpu is not None:
            assert all_r2_semipartial is not None  # allocated whenever want_r2_semipartial
            all_r2_semipartial.append(r2_semipartial_cpu)
        if want_r2_semipartial and r2_semipartial_nuisance_cpu is not None:
            assert all_r2_semipartial_nuisance is not None
            all_r2_semipartial_nuisance.append(r2_semipartial_nuisance_cpu)

        if want_residuals and residuals_cpu is not None:
            assert all_residuals is not None  # allocated whenever want_residuals
            all_residuals.append(residuals_cpu)
        if want_predicted and predicted_cpu is not None:
            assert all_predicted is not None  # allocated whenever want_predicted
            all_predicted.append(predicted_cpu)

        all_sigma2.append(sigma2_cpu)
        all_tstats.append(tstats_cpu)
        all_stderr.append(stderr_cpu)
        all_fstats.append(fstats_cpu)
        if set_mats is not None:
            from .arma import _column_set_stats

            set_f = _column_set_stats(betas_dev, sigma2_dev, set_mats)[0]
            all_set_fstats.append(set_f if preload_data_to_device else set_f.cpu())

        # Store contrast results
        if glt_contrasts_tensor is not None:
            if preload_data_to_device:
                all_contrast_betas.append(contrast_betas_chunk)
                all_contrast_tstats.append(contrast_tstats_chunk)
            else:
                all_contrast_betas.append(contrast_betas_chunk.cpu())
                all_contrast_tstats.append(contrast_tstats_chunk.cpu())

        # Compute per-run R² if requested
        if want_r2_run:
            r2_run = []
            for run_idx in range(n_runs):
                run_start = run_boundaries[run_idx]
                run_end = run_boundaries[run_idx + 1]
                run_data_cpu = chunk_data_cpu[:, run_start:run_end]
                if predicted_cpu is not None:
                    run_pred_cpu = predicted_cpu[:, run_start:run_end]
                else:
                    run_design = full_designs[run_idx]

                    # Extract the appropriate design columns and betas
                    if task_indices is not None:
                        # When task_indices is provided, extract those specific columns
                        # task_indices are global indices, so use them directly for single run
                        # or compute per-run indices for multi-run
                        if n_runs == 1:
                            # Single run: use task_indices directly
                            run_design_task = run_design[:, task_beta_indices]
                            run_betas_dev = betas_task_dev  # All task betas
                        else:
                            # Multi-run: need to figure out which task_indices belong to this run
                            # This is complex - for now, use all betas (will need refinement)
                            run_design_task = run_design[:, :n_task_regressors]
                            run_betas_dev = betas_task_dev[
                                :,
                                run_idx * n_task_regressors : (run_idx + 1) * n_task_regressors,
                            ]
                    else:
                        # Original behavior: first n_task_regressors columns
                        run_design_task = run_design[:, :n_task_regressors]
                        run_betas_dev = betas_task_dev[
                            :,
                            run_idx * n_task_regressors : (run_idx + 1) * n_task_regressors,
                        ]

                    run_pred_dev = (run_design_task @ run_betas_dev.T).T
                    run_pred_cpu = run_pred_dev if preload_data_to_device else run_pred_dev.cpu()

                run_mean = run_data_cpu.mean(dim=1, keepdim=True)
                run_ss_total = ((run_data_cpu - run_mean) ** 2).sum(dim=1)
                run_residuals_cpu = run_data_cpu - run_pred_cpu
                run_ss_residual = (run_residuals_cpu**2).sum(dim=1)
                run_r2_cpu = 1 - run_ss_residual / (run_ss_total + 1e-10)
                run_r2_cpu = torch.clamp(run_r2_cpu, 0, 1)
                r2_run.append(run_r2_cpu)

            assert all_r2_run is not None  # allocated whenever want_r2_run
            all_r2_run.append(torch.stack(r2_run, dim=1))  # (chunk_voxels, n_runs)

        # Release GPU tensors for this chunk and clear cache periodically
        del (
            chunk_data,
            betas_dev,
            betas_task_dev,
            r2_dev,
            ss_residual_dev,
            residuals_dev,
            predicted_dev,
            sigma2_dev,
            stderr_dev,
            tstats_dev,
            fstats_dev,
        )

        # Clear GPU cache every 10 chunks to prevent fragmentation
        if not preload_data_to_device and device.type == "cuda" and chunk_idx % 10 == 0:
            torch.cuda.empty_cache()
    _ols_dbg.__exit__(None, None, None)

    # Concatenate results
    results = GLMResults()
    concat_device = device if preload_data_to_device else torch.device("cpu")
    results.betas = torch.cat(all_betas, dim=0).to(concat_device)
    results.r2 = torch.cat(all_r2, dim=0).to(concat_device)
    meanvol = data_concat.mean(dim=1)
    results.meanvol = meanvol.to(concat_device)
    results.original_shape = original_shape
    results.tstats = torch.cat(all_tstats, dim=0).to(concat_device)
    results.stderr = torch.cat(all_stderr, dim=0).to(concat_device)
    results.sigma2 = torch.cat(all_sigma2, dim=0).to(concat_device)
    results.fstats = torch.cat(all_fstats, dim=0).to(concat_device)
    if all_set_fstats:
        results.set_fstats = torch.cat(all_set_fstats, dim=0).to(concat_device)
    results.dof = dof
    results.tr = tr
    # Store (X'X)^-1 for contrast computation (task regressors only, matching betas)
    results.xtx_inv = xtx_inv_task.to(concat_device)

    if want_r2_run:
        results.r2_run = torch.cat(all_r2_run, dim=0).to(concat_device)
    if want_r2_partial:
        results.r2_partial = torch.cat(all_r2_partial, dim=0).to(concat_device)
        # Also store nuisance partial R² if we have any
        if all_r2_partial_nuisance and len(all_r2_partial_nuisance) > 0:
            results.r2_partial_nuisance = torch.cat(all_r2_partial_nuisance, dim=0).to(
                concat_device
            )
    if want_r2_semipartial:
        results.r2_semipartial = torch.cat(all_r2_semipartial, dim=0).to(concat_device)
        # Also store nuisance semi-partial R² if we have any
        if all_r2_semipartial_nuisance and len(all_r2_semipartial_nuisance) > 0:
            results.r2_semipartial_nuisance = torch.cat(all_r2_semipartial_nuisance, dim=0).to(
                concat_device
            )
    if want_residuals:
        results.residuals = torch.cat(all_residuals, dim=0).to(concat_device)
    if want_predicted:
        results.predicted = torch.cat(all_predicted, dim=0).to(concat_device)

    # Concatenate GLT contrast results
    if glt_contrasts_tensor is not None:
        results.contrast_labels = glt_labels
        results.contrast_betas = torch.cat(all_contrast_betas, dim=0).to(concat_device)
        results.contrast_tstats = torch.cat(all_contrast_tstats, dim=0).to(concat_device)

    if verbose:
        print(f"GLM complete. Mean R² = {results.r2.mean().item():.3f}")
        if glt_contrasts_tensor is not None:
            print(f"  Computed {n_contrasts} GLT contrasts")

    return results


def percent_bold_change(betas: torch.Tensor, meanvol: torch.Tensor) -> torch.Tensor:
    """
    Convert beta coefficients to percent BOLD change

    Parameters
    ----------
    betas : torch.Tensor
        Beta coefficients (n_voxels, n_regressors)
    meanvol : torch.Tensor
        Mean signal per voxel (n_voxels,)

    Returns
    -------
    betas_pct : torch.Tensor
        Betas in percent BOLD change
    """
    return (betas / meanvol.unsqueeze(1).abs()) * 100


def fit_glm_hrf_library(
    data: torch.Tensor | list,
    design: torch.Tensor,
    hrf_library: torch.Tensor,
    tr: float,
    microtime_dt: float = 0.1,
    microtime_onset: int = 0,
    n_timepoints: int | None = None,
    event_onsets: list[list[np.ndarray]] | None = None,
    stim_durations: list[float] | None = None,
    run_starts: list[int] | None = None,
    **kwargs,
) -> tuple[GLMResults, torch.Tensor, torch.Tensor]:
    """
    Fit GLM with HRF library and select best HRF per voxel

    Parameters
    ----------
    data : torch.Tensor or list
        fMRI data
    design : torch.Tensor
        Design matrix (NOT yet convolved with HRF) at microtime_dt resolution.
        Shape: (n_microtime_points, n_conditions) where
        n_microtime_points = n_timepoints * (tr / microtime_dt).
        Unlike ``data``, this must be a single tensor — per-run design lists
        aren't supported here (design is convolved directly, not routed
        through fit_glm's multi-run concatenation path).
    hrf_library : torch.Tensor
        (n_hrfs, n_hrf_timepoints) library of HRF candidates at microtime_dt resolution
    tr : float
        Repetition time in seconds
    microtime_dt : float, default=0.1
        Microtime resolution in seconds. Both design and hrf_library should be
        at this resolution.
    microtime_onset : int, default=0
        Which microtime bin within each TR to sample (0-indexed).
    n_timepoints : int, optional
        Number of TR timepoints. If None, inferred from design shape.
    **kwargs : dict
        Additional arguments passed to fit_glm

    Returns
    -------
    results : GLMResults
        Results using best HRF per voxel
    hrf_index : torch.Tensor
        (n_voxels,) index of best HRF for each voxel
    r2_all_hrfs : torch.Tensor
        (n_voxels, n_hrfs) R² for each HRF
    """
    device = kwargs.get("device", get_device())
    hrf_library = to_tensor(hrf_library, device=device)
    n_hrfs = hrf_library.shape[0]

    verbose = kwargs.get("verbose", True)
    if verbose:
        print(f"Fitting HRF library: {n_hrfs} candidates")

    # Calculate bins per TR
    bins_per_tr = int(round(tr / microtime_dt))

    # Determine n_timepoints for output
    if n_timepoints is None:
        # Infer from design shape
        n_timepoints = design.shape[0] // bins_per_tr
    if verbose:
        print(f"  Using microtime: dt={microtime_dt}s ({bins_per_tr} bins/TR)")

    # Fit GLM for each HRF, keeping only the running best per voxel. Holding
    # every candidate's full GLMResults (residuals and all) until the end cost
    # n_hrfs times the memory of one fit for no gain.
    all_r2 = []
    best_results = GLMResults()
    best_betas: torch.Tensor | None = None
    best_r2: torch.Tensor | None = None

    for hrf_idx in range(n_hrfs):
        if verbose:
            print(f"  HRF {hrf_idx + 1}/{n_hrfs}")

        # Convolve design with this HRF
        hrf = hrf_library[hrf_idx]

        convolved_design = build_task_design(
            hrf,
            n_timepoints,
            run_starts or [0],
            tr=tr,
            microtime_dt=microtime_dt,
            microtime_onset=microtime_onset,
            event_onsets=event_onsets,
            durations=stim_durations,
            onsets_microtime=design,
            device=device,
        )

        # Fit GLM for each HRF
        fit_kwargs = kwargs.copy()
        fit_kwargs["verbose"] = False  # Suppress inner GLM progress

        results = fit_glm(data, convolved_design, tr, **fit_kwargs)
        assert results.betas is not None and results.r2 is not None
        all_r2.append(results.r2)

        # Compared in the fit's own dtype, so the winner is exactly argmax's.
        r2, betas = results.r2, results.betas
        if best_betas is None or best_r2 is None:
            best_results.original_shape = results.original_shape
            best_results.meanvol = results.meanvol
            best_betas, best_r2 = betas, r2
        else:
            # Same winner as argmax over the stacked R²: the first maximum wins
            # a tie, and a NaN, which argmax treats as the maximum, wins once
            # and is never displaced.
            better = ~torch.isnan(best_r2) & (torch.isnan(r2) | (r2 > best_r2))
            best_betas = torch.where(better.unsqueeze(1), betas, best_betas)
            best_r2 = torch.where(better, r2, best_r2)
        del results, r2, betas

    # Stack R² values
    r2_all_hrfs = torch.stack(all_r2, dim=1)  # (n_voxels, n_hrfs)

    # Select best HRF per voxel
    hrf_index = torch.argmax(r2_all_hrfs, dim=1)  # (n_voxels,)

    assert best_betas is not None and best_r2 is not None
    best_results.betas = best_betas.to(device=device, dtype=torch.get_default_dtype())
    best_results.r2 = best_r2.to(device=device, dtype=torch.get_default_dtype())

    if verbose:
        print(f"Best HRF selection: mean R² = {best_results.r2.mean().item():.3f}")
        print(f"HRF usage: {torch.bincount(hrf_index, minlength=n_hrfs)}")

    return best_results, hrf_index, r2_all_hrfs
