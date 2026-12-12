"""
GPU-accelerated ICA for fMRI data with stability analysis

Implements FastICA with GPU acceleration and automatic component selection
based on stability across multiple random initializations.

Key Features
------------
- GPU-accelerated FastICA using PyTorch
- PCA dimensionality reduction (required preprocessing for ICA)
- Stability-based component selection via repeated runs
- Both spatial and temporal ICA modes
- Memory-efficient processing for large fMRI datasets
"""

from __future__ import annotations

import os
from typing import cast

import numpy as np
import torch
from tqdm.auto import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.utils import cpu_if_mps, get_device, to_factor_f64, to_tensor


class _RowCenteredPCAState:
    """Lightweight PCA state from MELODIC-style row-centered PCA.

    Stores enough information for FastICA.transform() and inverse_transform()
    without depending on the column-centering PCA class.
    """

    def __init__(
        self,
        components: torch.Tensor,
        eigenvectors: torch.Tensor,
        eigenvalues: torch.Tensor,
        row_mean: torch.Tensor,
        device: torch.device,
    ):
        self.components_ = components  # (k, V) — whitened spatial components
        self.n_components_ = components.shape[0]
        self.explained_variance_ = eigenvalues  # (k,) — PCA eigenvalues
        self._eigenvectors = eigenvectors  # (T, k)
        self._eigenvalues = eigenvalues  # (k,)
        self._row_mean = row_mean  # (T, 1) — not used for transform, stored for reference
        self.device = device

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        """Project new data: X @ components^T -> (T, k)."""
        X = to_tensor(X, device=self.device)
        return X @ self.components_.T

    def to_dict(self) -> dict:
        """Export PCA state to a dictionary (for FastICA.to_dict())."""
        return {
            "components": self.components_.cpu().numpy(),
            "n_components": self.n_components_,
            "explained_variance": self.explained_variance_.cpu().numpy(),
            "eigenvectors": self._eigenvectors.cpu().numpy(),
            "eigenvalues": self._eigenvalues.cpu().numpy(),
            "row_mean": self._row_mean.cpu().numpy(),
        }


class FastICA:
    """
    GPU-accelerated FastICA for fMRI data

    Implements the FastICA algorithm using PyTorch for GPU acceleration.
    Includes PCA dimensionality reduction as a required preprocessing step.

    Parameters
    ----------
    n_components : int, optional
        Number of ICA components to extract. If None, uses number of
        PCA components from dimensionality reduction.
    pca_components : int, float, or str, optional
        Number of PCA components for dimensionality reduction:
        - float (0.0-1.0): Keep components explaining this fraction of variance
        - int: Keep exactly this many components
        - str: Advanced selection method ('mle', 'knee')
        - None: Use n_components (default: 0.85 = 85% variance)
    max_iter : int, default=200
        Maximum iterations for FastICA convergence
    tol : float, default=1e-4
        Tolerance for convergence
    fun : str, default='pow3'
        Nonlinearity function: 'pow3' (MELODIC's update rule, default),
        'cube' (standard FastICA cube), 'logcosh', or 'exp'
    random_state : int, optional
        Random seed for reproducibility
    whiten : bool, default=True
        Whether to whiten data after PCA (recommended for ICA)
    device : torch.device, optional
        Device to use for computation

    Attributes
    ----------
    components_ : torch.Tensor, shape (n_components, n_features)
        ICA spatial maps (for spatial ICA) or temporal patterns
    mixing_ : torch.Tensor, shape (n_samples, n_components)
        ICA mixing matrix (timeseries for spatial ICA)
    pca_ : _RowCenteredPCAState
        Fitted PCA state (MELODIC-style row-centered)
    mean_ : torch.Tensor
        Mean used for centering
    n_iter_ : int
        Number of iterations run

    Examples
    --------
    # Spatial ICA: extract 25 independent spatial components
    >>> ica = FastICA(n_components=25, pca_components=0.85)
    >>> timeseries = ica.fit_transform(fmri_data)  # (n_timepoints, n_voxels)
    >>> spatial_maps = ica.components_  # (25, n_voxels)
    >>> timeseries = ica.mixing_  # (n_timepoints, 25)

    # Temporal ICA: transpose input
    >>> ica = FastICA(n_components=20)
    >>> components = ica.fit_transform(fmri_data.T)  # (n_voxels, n_timepoints)
    """

    def __init__(
        self,
        n_components: int | None = None,
        pca_components: int | float | str | None = 0.85,
        max_iter: int = 500,
        tol: float = 5e-5,
        fun: str = "pow3",
        random_state: int | None = None,
        whiten: bool = True,
        device: torch.device | None = None,
        verbose: bool = True,
    ):
        self.n_components = n_components
        self.pca_components = pca_components
        self.max_iter = max_iter
        self.tol = tol
        self.fun = fun
        self.random_state = random_state
        self.whiten = whiten
        # The iteration bar reads `getattr(self, "verbose", True)`, so it was always on
        # for a caller that had no way to say otherwise. A sub-second fit inside a larger
        # report does not want a progress bar landing in the middle of the report.
        self.verbose = verbose
        self.device = device if device is not None else get_device()

        # Fitted attributes
        self.components_ = None
        self.mixing_ = None
        self.pca_ = None
        self.mean_ = None
        self.n_iter_ = None

    @torch.inference_mode()
    def fit(self, X: np.ndarray | torch.Tensor) -> FastICA:
        """
        Fit ICA on data

        Uses MELODIC-style row-centered PCA for whitening: covariance is
        computed from row-centered (spatial-mean-subtracted) data, but
        whitening is applied to the original (non-centered) data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data (n_timepoints, n_voxels)

        Returns
        -------
        self : FastICA
            Fitted ICA object
        """
        # Convert to tensor
        X = to_tensor(X, device=self.device)

        n_samples, n_features = X.shape  # T, V

        # Step 1: PCA with two centrings, in this order.
        # First the temporal mean per voxel (column centre): without it the mean image
        # is one enormous rank-1 component. Then the spatial mean per timepoint (row
        # centre) when forming the covariance: the global signal at each timepoint is a
        # second rank-1 pattern shared by all voxels. Whitening is applied to the
        # temporally-demeaned data.
        self.mean_ = X.mean(dim=0, keepdim=True)  # (1, V) temporal mean per voxel
        X = X - self.mean_  # temporal demean (column-centre)

        row_mean = plinalg.stable_mean(X, dim=1, keepdim=True)  # (T, 1) spatial mean per timepoint
        # Memory-efficient: (X-m)(X-m)^T = X@X^T - V*m*m^T
        cov_t = (plinalg.stable_mm(X, X.T) - n_features * (row_mean @ row_mean.T)) / float(
            n_features
        )

        # Eigendecomposition in float64 for numerical stability.
        # The (T,T) covariance is tiny; float32 rounding of near-degenerate
        # eigenvalues causes large eigenvector rotations that corrupt the
        # whitening basis and produce speckly ICA components.
        # float64 eigh on the CPU: the (T,T) covariance is small and float64
        # runs at 1/64 rate on a consumer card.  Results return to the device.
        _dev = cov_t.device
        eigenvalues, eigenvectors = plinalg.eigh(to_factor_f64(cov_t))
        del cov_t
        eigenvalues = eigenvalues.float().flip(0).to(_dev)
        eigenvectors = eigenvectors.float().flip(1).to(_dev)
        eigenvalues = torch.clamp(eigenvalues, min=0)

        # Determine number of PCA components to keep
        n_max = min(n_samples, n_features)
        pca_comp = self.pca_components
        if pca_comp is None:
            pca_n_components = n_max
        elif isinstance(pca_comp, float) and 0.0 < pca_comp < 1.0:
            # Variance fraction
            total_var = eigenvalues.sum()
            cumvar = torch.cumsum(eigenvalues, dim=0) / total_var
            pca_n_components = int(torch.searchsorted(cumvar, pca_comp).item()) + 1
            pca_n_components = min(pca_n_components, n_max)
        elif isinstance(pca_comp, int):
            pca_n_components = min(pca_comp, n_max)
        else:
            pca_n_components = n_max

        # Keep top k eigenvalues/vectors
        evals_k = eigenvalues[:pca_n_components]  # (k,)
        evecs_k = eigenvectors[:, :pca_n_components]  # (T, k)

        # Store for later use (transform, etc.)
        self._pca_n_components = pca_n_components
        self._pca_eigenvalues = evals_k
        self._pca_eigenvectors = evecs_k
        self._row_mean = row_mean

        # Whitening matrix: diag(1/sqrt(lambda)) @ U^T  -> (k, T)
        # Applied to original (not row-centred) data
        white = torch.diag(1.0 / torch.sqrt(evals_k + 1e-12)) @ evecs_k.T  # (k, T)
        # Dewhitening: U @ diag(sqrt(lambda))  -> (T, k)
        dewhite = evecs_k @ torch.diag(torch.sqrt(evals_k))  # (T, k)

        # Whitened spatial components: white @ X -> (k, V)
        # Applied to ORIGINAL data (not row-centred), matching MELODIC
        pca_components_all = white @ X  # (k, V)

        # Projected timecourses: X @ components^T, but also available as
        # dewhite directly (since white @ X gives components, and
        # X_pca = X @ (white @ X)^T... but simpler: X_pca = dewhite scaled)
        # Actually: X_pca_i = U_i * sqrt(lambda_i) for whitened PCA
        # The mixing matrix needs projected timeseries, compute directly:

        # Determine number of ICA components
        n_comp_req = self.n_components
        if n_comp_req is None:
            n_components = pca_n_components
        else:
            n_components = min(int(cast(int, n_comp_req)), pca_n_components)

        # Step 2: Run FastICA on TOP PCA spatial components (spatial ICA)
        pca_components = pca_components_all[:n_components]  # (n_ica, V)

        # The whitened components already have Cov ≈ I by construction:
        # Cov = (white @ X)(white @ X)^T / V
        #     = white @ (X @ X^T / V) @ white^T
        # Since white = Λ^(-1/2) U^T and the row-centred covariance ≈ U Λ U^T,
        # this is approximately I. No additional sqrt(V) scaling needed.
        W, n_iter = self._fastica(pca_components, n_components)
        self.n_iter_ = n_iter

        # Step 3: Extract ICA spatial maps
        # W @ pca_components = (n_ica, n_ica) @ (n_ica, V) = (n_ica, V)
        self.components_ = W @ pca_components

        # Step 4: Compute mixing matrix (ICA timecourses)
        # MELODIC: timecourses = dewhite @ pinv(W). Symmetric FastICA keeps W
        # orthogonal at every update, so pinv(W) == W.T; using the identity avoids
        # a small SVD (and its MPS->CPU fallback) without changing the result.
        # Using dewhite (not X_pca) avoids sqrt(V) scale accumulation
        # from the dot product over V voxels in X_pca = X @ pca_comp.T.
        # Slice to n_components when ICA uses fewer than all PCA components.
        self.mixing_ = dewhite[:, :n_components] @ W.T

        # Store PCA-like state for compatibility with transform()
        self.pca_ = _RowCenteredPCAState(
            components=pca_components_all,
            eigenvectors=evecs_k,
            eigenvalues=evals_k,
            row_mean=row_mean,
            device=self.device,
        )

        return self

    def transform(self, X: np.ndarray | torch.Tensor) -> torch.Tensor:
        """
        Transform data to ICA component space (get timeseries)

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Data to transform

        Returns
        -------
        S : torch.Tensor, shape (n_samples, n_components)
            ICA component timeseries
        """
        if self.components_ is None or self.pca_ is None:
            raise RuntimeError("ICA must be fitted before transform()")

        # Convert to tensor
        X = to_tensor(X, device=self.device)

        # PCA transform
        X_pca = self.pca_.transform(X)

        # ICA mixing (get timeseries)
        # Reconstruct unmixing matrix from components
        W = self.components_ @ plinalg.pinv(self.pca_.components_)
        S = X_pca @ W.T

        return S

    def fit_transform(self, X: np.ndarray | torch.Tensor) -> torch.Tensor:
        """
        Fit ICA and return component timeseries

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data

        Returns
        -------
        S : torch.Tensor, shape (n_samples, n_components)
            ICA component timeseries
        """
        self.fit(X)
        assert self.mixing_ is not None  # fit() always populates it
        return self.mixing_

    def inverse_transform(self, S: np.ndarray | torch.Tensor) -> torch.Tensor:
        """
        Reconstruct data from ICA components

        Parameters
        ----------
        S : array-like, shape (n_samples, n_components)
            ICA component timeseries

        Returns
        -------
        X_reconstructed : torch.Tensor, shape (n_samples, n_features)
            Reconstructed data
        """
        if self.components_ is None:
            raise RuntimeError("ICA must be fitted before inverse_transform()")

        # Convert to tensor
        S = to_tensor(S, device=self.device)

        # Reconstruct: X = S @ components
        X_reconstructed = S @ self.components_

        return X_reconstructed

    def _fastica(
        self,
        X: torch.Tensor,
        n_components: int,
        w_init: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """
        Core FastICA algorithm (Symmectric / Parallel implementation)

        Parameters
        ----------
        X : torch.Tensor, shape (n_features, n_samples)
            Whitened data (transposed)
        n_components : int
            Number of components to extract
        w_init : torch.Tensor, optional
            Initial unmixing matrix (n_components, n_features)

        Returns
        -------
        W : torch.Tensor, shape (n_components, n_features)
            Unmixing matrix
        n_iter : int
            Number of iterations
        """
        n_features, n_samples = X.shape

        # Set random seed if provided
        if self.random_state is not None:
            torch.manual_seed(self.random_state)

        # X stays in its incoming dtype (float32).  The dominant (k, V) tensor
        # would cost 2× VRAM in float64 with no benefit — the matmuls W@X and
        # g_wx@X.T are reductions over millions of samples (no cancellation).
        # Only the tiny k×k symmetric-decorrelation SVD needs float64, so we
        # promote just that step inside _symmetric_decorrelation.
        orig_dtype = X.dtype

        # Initialize unmixing matrix
        if w_init is not None:
            W = w_init.to(device=self.device, dtype=orig_dtype)
        else:
            W = torch.randn(n_components, n_features, device=self.device, dtype=orig_dtype)

        # Initial symmetric decorrelation
        W = self._symmetric_decorrelation(W)

        # Get combined nonlinearity function (returns g and g_prime_mean in-place)
        g_and_gprime = self._get_nonlinearity_combined(self.fun)

        # Optimization: pre-compute float n_samples for division
        scale = 1.0 / n_samples

        # Disable TF32 for float32: Blackwell/Ampere use TF32 by default (10-bit mantissa).
        # With tol=1e-4 and TF32 noise ~3e-4, convergence stalls or takes far more iterations.
        # Full 23-bit float32 mantissa is needed.  No-op if not on CUDA or dtype is float64.
        _saved_tf32_ica: bool | None = None
        if X.device.type == "cuda" and orig_dtype == torch.float32:
            _saved_tf32_ica = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False

        # FastICA iterations
        # On CPU for large (K, V) matrices, tile the voxel axis so wx_tile stays in L2
        # cache instead of allocating and streaming a multi-hundred-MB wx matrix per iter.
        use_voxel_tiling = (
            X.device.type == "cpu"
            and self.fun in ("pow3", "logcosh", "cube")
            and (n_components * n_samples) > 1_000_000
        )
        v_tile = 16384
        pbar = tqdm(
            range(self.max_iter),
            desc="FastICA",
            leave=True,
            disable=not getattr(self, "verbose", True),
        )
        for n_iter in pbar:  # noqa: B007
            W_old = W.clone()

            if use_voxel_tiling:
                term1 = torch.zeros_like(W)
                g_prime_acc = torch.zeros(n_components, 1, device=X.device, dtype=X.dtype)
                for v0 in range(0, n_samples, v_tile):
                    v1 = min(v0 + v_tile, n_samples)
                    x_tile = X[:, v0:v1]
                    wx_tile = W @ x_tile
                    if self.fun == "pow3":
                        g_prime_acc += plinalg.stable_sum(wx_tile, dim=1, keepdim=True)
                        wx_tile.square_()
                    elif self.fun == "logcosh":
                        wx_tile.tanh_()
                        g_prime_acc += plinalg.stable_sum(wx_tile.square(), dim=1, keepdim=True)
                    else:  # cube
                        sq = wx_tile.square()
                        g_prime_acc += plinalg.stable_sum(sq, dim=1, keepdim=True)
                        wx_tile.mul_(sq)
                        del sq
                    term1.addmm_(wx_tile, x_tile.T)
                    del wx_tile
                if self.fun == "pow3":
                    g_prime_mean = g_prime_acc * scale
                    term1.mul_(3.0 * scale)
                elif self.fun == "logcosh":
                    g_prime_mean = 1.0 - g_prime_acc * scale
                    term1.mul_(scale)
                else:  # cube
                    g_prime_mean = (3.0 * scale) * g_prime_acc
                    term1.mul_(scale)
            else:
                # 1. Linear projection — (k,k) @ (k,V), fine in float32
                wx = W @ X

                # 2. Apply nonlinearity in-place, get g_wx and g_prime_mean
                # g_wx is wx modified in-place; g_prime_mean is (n_comp, 1)
                g_wx, g_prime_mean = g_and_gprime(wx)

                # 3. Update rule (Symmetric)
                # (g_wx @ X.T) / N -> (n_comp, n_samp) @ (n_samp, n_feat) -> (n_comp, n_feat)
                term1_scale = 3.0 * scale if self.fun == "pow3" else scale
                term1 = plinalg.stable_mm(g_wx, X.T) * term1_scale
                del g_wx  # free (n_comp, n_samp) before allocating term2

            # Term 2: E[g'(w^T x)] w -> g_prime_mean * W
            W = term1 - g_prime_mean * W

            # 4. Symmetric Decorrelation
            W = self._symmetric_decorrelation(W)

            # 5. Check convergence — matches MELODIC criterion:
            #    minAbsSin = 1 - diag(abs(W' * W_old)).Minimum()
            #    Our row convention ↔ MELODIC column convention, so
            #    W @ W_old.T here ≡ W_mel.T @ W_mel_old there.
            lim = torch.abs(torch.diag(W @ W_old.T))
            delta = (1.0 - lim).max()
            pbar.set_postfix(delta=f"{delta.item():.2e}")

            if delta < self.tol:
                pbar.close()
                break

        # Restore TF32 setting
        if _saved_tf32_ica is not None:
            torch.backends.cuda.matmul.allow_tf32 = _saved_tf32_ica

        # Expose final convergence delta for diagnostics (parity vs MELODIC).
        self._final_delta = float(delta.item())

        # Return W in the original data dtype
        return W.to(orig_dtype), n_iter + 1

    @staticmethod
    def _symmetric_decorrelation(W: torch.Tensor) -> torch.Tensor:
        """
        Symmetric decorrelation (whitening) of weight matrix

        W_new = (W @ W.T)^(-1/2) @ W

        Parameters
        ----------
        W : torch.Tensor, shape (n_components, n_features)
            Weight matrix

        Returns
        -------
        W_decorr : torch.Tensor, shape (n_components, n_features)
            Decorrelated weight matrix
        """
        # Promote to float64 for the k×k SVD only: with k~60 the eigenvalue
        # spread can cause float32 rounding to stall convergence.
        #
        # The SVD runs on the CPU.  It is called once per FastICA iteration --
        # ~110 times per fit -- and a float64 k×k SVD costs ~18 ms on a consumer
        # CUDA card against well under a millisecond here, so the round trip of
        # a matrix this small pays for itself many times over.
        orig_dtype = W.dtype
        W64 = to_factor_f64(W)
        # Symmetric eigh on W @ W.T avoids full SVD when well-conditioned (faster on
        # CPU and GPU); fall back to SVD if near-singular so precision never degrades.
        C = W64 @ W64.T
        evals, evecs = plinalg.eigh(C)
        if evals.numel() > 0 and float(evals[0]) > 1e-12 * max(float(evals[-1]), 1e-30):
            inv_sqrt = evals.rsqrt()
            out = (evecs * inv_sqrt) @ (evecs.T @ W64)
            return out.to(device=W.device, dtype=orig_dtype)
        U, S, Vt = plinalg.svd(W64, full_matrices=False)
        return (U @ Vt).to(device=W.device, dtype=orig_dtype)

    @staticmethod
    def _get_nonlinearity(fun: str):
        """
        Get nonlinearity function and its derivative

        Parameters
        ----------
        fun : str
            Function name: 'logcosh', 'exp', or 'cube'

        Returns
        -------
        g : callable
            Nonlinearity function
        g_prime : callable
            Derivative of nonlinearity
        """
        if fun == "logcosh":
            alpha = 1.0

            def g_logcosh(x):
                return torch.tanh(alpha * x)

            def g_prime_logcosh(x):
                return alpha * (1 - torch.tanh(alpha * x) ** 2)

            return g_logcosh, g_prime_logcosh

        elif fun == "exp":

            def g_exp(x):
                exp_x = torch.exp(-(x**2) / 2)
                return x * exp_x

            def g_prime_exp(x):
                exp_x = torch.exp(-(x**2) / 2)
                return (1 - x**2) * exp_x

            return g_exp, g_prime_exp

        elif fun == "cube":

            def g_cube(x):
                return x**3

            def g_prime_cube(x):
                return 3 * x**2

            return g_cube, g_prime_cube

        elif fun == "pow3":
            # MELODIC default: skewness-based contrast with custom factors
            # Update: W = 3*E[X*u^2] - E[u]*W
            def g_pow3(x):
                return 3.0 * x**2

            def g_prime_pow3(x):
                return x  # E[u], not 2u — MELODIC's custom factor

            return g_pow3, g_prime_pow3

        else:
            raise ValueError(
                f"Unknown nonlinearity: '{fun}'. Use 'logcosh', 'exp', 'cube', or 'pow3'"
            )

    @staticmethod
    def _get_nonlinearity_combined(fun: str):
        """Return a function that computes g(x) in-place and g_prime_mean.

        Memory-efficient: computes g and mean(g') together, reusing
        intermediates and avoiding full-size temporary allocations.

        Returns
        -------
        g_and_gprime : callable
            Takes x (n_comp, n_samp), modifies x in-place to g(x),
            returns (g_x, g_prime_mean) where g_prime_mean is (n_comp, 1).
        """
        if fun == "logcosh":

            def g_logcosh_combined(x):
                # In-place tanh (alpha=1.0)
                x.tanh_()
                # g_prime = 1 - tanh^2; compute mean without full materialization
                # Use chunked reduction to avoid (n_comp, n_samp) temporary
                n_samp = x.shape[1]
                chunk = min(n_samp, 200_000)
                sq_sum = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
                for j in range(0, n_samp, chunk):
                    sq_sum += plinalg.stable_sum(x[:, j : j + chunk].pow(2), dim=1, keepdim=True)
                g_prime_mean = 1.0 - sq_sum / n_samp
                return x, g_prime_mean

            return g_logcosh_combined

        elif fun == "exp":

            def g_exp_combined(x):
                # exp(-x^2/2) in-place
                x.pow_(2).mul_(-0.5).exp_()  # x is now exp(-x_orig^2/2)
                # Need x_orig * exp_x for g, but we lost x_orig...
                # We need a different approach: compute from scratch with one temp
                # Actually, we can't recover x_orig after in-place pow_.
                # Use a buffer for exp_x instead.
                raise NotImplementedError(
                    "exp nonlinearity not yet optimized for memory. Use logcosh."
                )

            return g_exp_combined

        elif fun == "cube":

            def g_cube_combined(x):
                # g = x^3, g_prime = 3x^2
                # Compute g_prime_mean = 3 * mean(x^2) first (before modifying x)
                n_samp = x.shape[1]
                chunk = min(n_samp, 200_000)
                sq_sum = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
                for j in range(0, n_samp, chunk):
                    sq_sum += plinalg.stable_sum(x[:, j : j + chunk].pow(2), dim=1, keepdim=True)
                g_prime_mean = 3.0 * sq_sum / n_samp
                x.pow_(3)
                return x, g_prime_mean

            return g_cube_combined

        elif fun == "pow3":

            def g_pow3_combined(x):
                # MELODIC's pow3 (default nonlinearity), NOT standard g/g'.
                # MELODIC update: W = 3*E[X*u^2] - E[u]*W
                # To achieve this through our generic loop (term1 - g_prime_mean * W):
                #   term1 = (g(wx) @ X^T) / N, so g(u) = 3*u^2 → term1 = 3*E[X*u^2]
                #   g_prime_mean = E[u] (not 2*E[u])
                n_samp = x.shape[1]
                chunk = min(n_samp, 200_000)
                x_sum = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
                for j in range(0, n_samp, chunk):
                    x_sum += plinalg.stable_sum(x[:, j : j + chunk], dim=1, keepdim=True)
                g_prime_mean = x_sum / n_samp  # E[u], not 2*E[u]
                x.square_()  # factor 3.0 folded into term1_scale to skip a full pass
                return x, g_prime_mean

            return g_pow3_combined

        else:
            raise ValueError(
                f"Unknown nonlinearity: '{fun}'. Use 'logcosh', 'exp', 'cube', or 'pow3'"
            )

    @torch.inference_mode()
    def compute_variance_explained(
        self,
        X: np.ndarray | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute variance explained by each ICA component

        ICA components are not ordered by variance, but it's useful to know
        how much variance each component explains for interpretation.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Original data (same as used for fit)

        Returns
        -------
        variance_explained : torch.Tensor, shape (n_components,)
            Variance explained by each component
        variance_ratio : torch.Tensor, shape (n_components,)
            Fraction of total variance explained by each component
        """
        if self.components_ is None:
            raise RuntimeError("ICA must be fitted first")

        # Convert to tensor
        X = to_tensor(X, device=self.device)

        # Mean-center data
        X_centered = X - X.mean(dim=0)

        # Total variance
        total_var = (X_centered**2).sum()

        # Vectorized: mixing_ (T, K) @ components_ (K, V) reconstructs per-component
        # Variance per component = sum of squared reconstruction per component
        # = sum_t sum_v (mixing_[t, k] * components_[k, v])^2
        # = sum_v (mixing_[:, k]^2.sum()) * (components_[k, v]^2)
        # = (mixing_^2).sum(0) * (components_^2).sum(1)
        mix_sq_sum = plinalg.stable_sum(self.mixing_**2, dim=0)  # (K,)
        comp_sq_sum = plinalg.stable_sum(self.components_**2, dim=1)  # (K,)
        variance_explained = mix_sq_sum * comp_sq_sum

        # Compute ratios
        variance_ratio = variance_explained / total_var

        return variance_explained, variance_ratio

    def to_dict(self) -> dict:
        """Export ICA parameters to dictionary"""
        if self.components_ is None or self.mixing_ is None or self.pca_ is None:
            raise RuntimeError("ICA must be fitted first")

        return {
            "components": self.components_.cpu().numpy(),
            "mixing": self.mixing_.cpu().numpy(),
            "pca": self.pca_.to_dict(),
            "n_components": self.n_components,
            "n_iter": self.n_iter_,
        }


class InfoMaxICA:
    """GPU-accelerated Extended InfoMax ICA for fMRI data.

    Implements the natural gradient InfoMax algorithm (Bell & Sejnowski, 1995)
    with the extended version (Lee, Girolami & Sejnowski, 1999) that handles
    both sub- and super-Gaussian sources via adaptive switching.

    Uses the same MELODIC-style row-centered PCA whitening as FastICA, so
    components_, mixing_, and pca_ are directly interchangeable.

    Follows the GIFT/EEGLAB reference implementation (runica.m) with
    mini-batch natural gradient, angle-based annealing, and blowup recovery.

    Parameters
    ----------
    n_components : int, optional
        Number of ICA components. If None, uses PCA component count.
    pca_components : int, float, or str, optional
        PCA dimensionality reduction (same as FastICA).
    max_iter : int, default=512
        Maximum weight update steps (GIFT default).
    learning_rate : float, optional
        Initial step size. Default: ``0.015 / log(n_components)`` (GIFT/EEGLAB).
    anneal_deg : float, default=60.0
        Anneal when angle between consecutive weight-change vectors exceeds
        this many degrees (GIFT default).
    anneal_step : float, optional
        Learning rate multiplier on anneal. Default: 0.90 (standard) or
        0.98 (extended). Pass explicitly to override.
    tol : float, default=1e-6
        Convergence: stop when squared Frobenius norm of weight change < tol.
    extended : bool, default=True
        Use extended InfoMax (adaptive sub/super-Gaussian switching).
    ext_kurtosis_momentum : float, default=0.5
        EMA smoothing on kurtosis estimates for sign switching.
    ext_signs_bias : float, default=0.02
        Bias toward super-Gaussian in sign determination.
    random_state : int, optional
        Random seed for reproducibility.
    whiten : bool, default=True
        Whether to whiten data after PCA.
    device : torch.device, optional
        Computation device.

    Attributes
    ----------
    components_ : torch.Tensor, shape (n_components, n_features)
        ICA spatial maps.
    mixing_ : torch.Tensor, shape (n_samples, n_components)
        ICA mixing matrix (timeseries).
    pca_ : _RowCenteredPCAState
        Fitted PCA state.
    n_iter_ : int
        Number of iterations run.
    """

    def __init__(
        self,
        n_components: int | None = None,
        pca_components: int | float | str | None = 0.85,
        max_iter: int = 512,
        learning_rate: float | None = None,
        anneal_deg: float = 60.0,
        anneal_step: float | None = None,
        tol: float = 1e-6,
        extended: bool = True,
        ext_kurtosis_momentum: float = 0.5,
        ext_signs_bias: float = 0.02,
        random_state: int | None = None,
        whiten: bool = True,
        device: torch.device | None = None,
        verbose: bool = True,
        # Accept but ignore FastICA-specific kwargs for CLI compatibility
        fun: str | None = None,
        anneal_every: int | None = None,  # deprecated, ignored
    ):
        self.n_components = n_components
        self.pca_components = pca_components
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.anneal_deg = anneal_deg
        # GIFT defaults: 0.90 for standard, 0.98 for extended
        self.anneal_step = anneal_step if anneal_step is not None else (0.98 if extended else 0.90)
        self.tol = tol
        self.extended = extended
        self.ext_kurtosis_momentum = ext_kurtosis_momentum
        self.ext_signs_bias = ext_signs_bias
        self.random_state = random_state
        self.whiten = whiten
        self.device = device if device is not None else get_device()
        self.verbose = verbose

        # Fitted attributes
        self.components_: torch.Tensor | None = None
        self.mixing_: torch.Tensor | None = None
        self.pca_: _RowCenteredPCAState | None = None
        self.mean_: torch.Tensor | None = None
        self.n_iter_: int | None = None
        self.diagnostics_: dict | None = None

    @torch.inference_mode()
    def fit(self, X: np.ndarray | torch.Tensor) -> InfoMaxICA:
        """Fit InfoMax ICA on data.

        Uses the same MELODIC-style row-centered PCA whitening as FastICA.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Training data (n_timepoints, n_voxels).

        Returns
        -------
        self
        """
        X = to_tensor(X, device=self.device)
        n_samples, n_features = X.shape  # T, V

        # --- PCA whitening (identical to FastICA) ---
        self.mean_ = X.mean(dim=0, keepdim=True)
        X = X - self.mean_

        row_mean = plinalg.stable_mean(X, dim=1, keepdim=True)
        cov_t = (plinalg.stable_mm(X, X.T) - n_features * (row_mean @ row_mean.T)) / float(
            n_features
        )

        # float64 eigh on the CPU: the (T,T) covariance is small and float64
        # runs at 1/64 rate on a consumer card.  Results return to the device.
        _dev = cov_t.device
        eigenvalues, eigenvectors = plinalg.eigh(to_factor_f64(cov_t))
        del cov_t
        eigenvalues = eigenvalues.float().flip(0).to(_dev)
        eigenvectors = eigenvectors.float().flip(1).to(_dev)
        eigenvalues = torch.clamp(eigenvalues, min=0)

        n_max = min(n_samples, n_features)
        pca_comp = self.pca_components
        if pca_comp is None:
            pca_n_components = n_max
        elif isinstance(pca_comp, float) and 0.0 < pca_comp < 1.0:
            total_var = eigenvalues.sum()
            cumvar = torch.cumsum(eigenvalues, dim=0) / total_var
            pca_n_components = int(torch.searchsorted(cumvar, pca_comp).item()) + 1
            pca_n_components = min(pca_n_components, n_max)
        elif isinstance(pca_comp, int):
            pca_n_components = min(pca_comp, n_max)
        else:
            pca_n_components = n_max

        evals_k = eigenvalues[:pca_n_components]
        evecs_k = eigenvectors[:, :pca_n_components]

        white = torch.diag(1.0 / torch.sqrt(evals_k + 1e-12)) @ evecs_k.T
        dewhite = evecs_k @ torch.diag(torch.sqrt(evals_k))
        pca_components_all = white @ X  # (k, V)

        n_comp_req = self.n_components
        if n_comp_req is None:
            n_components = pca_n_components
        else:
            n_components = min(int(cast(int, n_comp_req)), pca_n_components)

        pca_components = pca_components_all[:n_components]  # (n_ica, V)

        # --- InfoMax optimization ---
        # One host sync per 98-voxel mini-batch (blow-up and sign checks): launch-bound
        # on any GPU, and on Metal slower than the CPU by 5x.
        loop_dev = cpu_if_mps(pca_components.device, "infomax")
        W, n_iter, diag = self._infomax(pca_components.to(loop_dev), n_components)
        W = W.to(pca_components.device)
        self.n_iter_ = n_iter
        self.diagnostics_ = diag

        # Extract spatial maps and mixing matrix (same as FastICA)
        self.components_ = W @ pca_components
        self.mixing_ = dewhite[:, :n_components] @ plinalg.pinv(W)

        self.pca_ = _RowCenteredPCAState(
            components=pca_components_all,
            eigenvectors=evecs_k,
            eigenvalues=evals_k,
            row_mean=row_mean,
            device=self.device,
        )

        return self

    def _infomax(
        self,
        X: torch.Tensor,
        n_components: int,
    ) -> tuple[torch.Tensor, int, dict]:
        """Natural gradient InfoMax optimization (GIFT/EEGLAB-style).

        Uses mini-batch stochastic natural gradient with angle-based
        annealing and blowup recovery, matching the GIFT runica.m
        reference implementation.

        After PCA, X is (n_comp, n_vox). The mini-batch outer products
        are (n_comp, n_comp) — tiny and GPU-friendly.

        Parameters
        ----------
        X : (n_components, n_voxels)
            Whitened PCA spatial components.
        n_components : int
            Number of ICA components.

        Returns
        -------
        W : (n_components, n_components) unmixing matrix.
        n_iter : int
        diagnostics : dict
        """
        import math

        n_comp, n_vox = X.shape

        if self.random_state is not None:
            torch.manual_seed(self.random_state)

        # X stays in its incoming dtype (float32).  All InfoMax operations
        # (W@x_block, tanh, outer products, kurtosis, Frobenius norm) are
        # bounded and well-conditioned in float32.
        orig_dtype = X.dtype

        # --- Constants from GIFT/EEGLAB runica.m ---
        MIN_LRATE = 1e-6
        MAX_LRATE = 0.1
        MAX_WEIGHT = 1e8
        RESTART_FAC = 0.9

        # Mini-batch: block = sqrt(n_vox / 3)  (GIFT default)
        block = max(1, int(math.floor(math.sqrt(n_vox / 3.0))))

        # Learning rate: 0.015 / log(n_comp)  (GIFT default)
        if self.learning_rate is not None:
            lr = float(self.learning_rate)
        else:
            lr = 0.015 / math.log(max(n_comp, 2))
        lr = max(MIN_LRATE, min(lr, MAX_LRATE))

        W = torch.eye(n_comp, device=X.device, dtype=orig_dtype)
        I_block = block * torch.eye(n_comp, device=X.device, dtype=orig_dtype)
        initial_W = W.clone()

        # Extended InfoMax state
        signs = torch.ones(n_comp, 1, device=X.device, dtype=orig_dtype)
        old_kk = torch.zeros(n_comp, device=X.device, dtype=orig_dtype)
        signcount_interval = 1  # check every N blocks initially
        signcount_since_change = 0
        SIGNCOUNT_THRESHOLD = 25
        SIGNCOUNT_STEP = 2

        # Convergence tracking
        old_delta = None
        old_change = None
        annealdeg_rad = self.anneal_deg * math.pi / 180.0

        # Disable TF32 for float32 (same reason as FastICA: 10-bit mantissa
        # is insufficient for reliable convergence).
        _saved_tf32_infomax: bool | None = None
        if X.device.type == "cuda" and orig_dtype == torch.float32:
            _saved_tf32_infomax = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False

        n_iter = 0
        pbar = tqdm(
            range(self.max_iter),
            desc="InfoMax ICA",
            leave=True,
            disable=not self.verbose,
        )
        for step in pbar:
            n_iter = step

            # Permute data columns each epoch (GIFT-style stochastic gradient)
            perm = torch.randperm(n_vox, device=X.device)
            X_perm = X[:, perm]

            # Number of complete blocks this epoch
            n_blocks = n_vox // block

            for bi in range(n_blocks):
                t0 = bi * block
                t1 = t0 + block
                x_block = X_perm[:, t0:t1]  # (n_comp, block)

                u = W @ x_block  # (n_comp, block)

                if self.extended:
                    y = torch.tanh(u)
                    dW = (I_block - (signs * y) @ u.T - u @ u.T) @ W
                else:
                    y = torch.sigmoid(u)
                    dW = (I_block + (1.0 - 2.0 * y) @ u.T) @ W

                W = W + lr * dW

                # Blowup detection
                if W.abs().max().item() > MAX_WEIGHT:
                    lr *= RESTART_FAC
                    W = initial_W.clone()
                    old_delta = None
                    old_change = None
                    if lr < MIN_LRATE:
                        break
                    continue

                # Extended: update signs periodically
                if self.extended and (bi + 1) % signcount_interval == 0:
                    u_k = W @ x_block
                    m2 = u_k.pow(2).mean(dim=1)
                    m4 = u_k.pow(4).mean(dim=1)
                    kk = (m4 / m2.pow(2)) - 3.0

                    # EMA smoothing on kurtosis
                    mom = self.ext_kurtosis_momentum
                    kk = mom * old_kk + (1.0 - mom) * kk
                    old_kk = kk.clone()

                    new_signs = torch.sign(kk + self.ext_signs_bias).unsqueeze(1)
                    new_signs[new_signs == 0] = 1.0

                    if (new_signs == signs).all():
                        signcount_since_change += 1
                        if signcount_since_change >= SIGNCOUNT_THRESHOLD:
                            signcount_interval *= SIGNCOUNT_STEP
                            signcount_since_change = 0
                    else:
                        signcount_since_change = 0
                    signs = new_signs

            # End-of-epoch convergence check (squared Frobenius norm of dW)
            delta = (lr * dW).reshape(-1)
            change = (delta @ delta).item()

            # Annealing: angle between consecutive weight-change vectors
            if old_delta is not None and old_change is not None and old_change > 0 and change > 0:
                cos_angle = (delta @ old_delta) / math.sqrt(change * old_change)
                cos_angle = cos_angle.clamp(-1.0, 1.0)
                angle = torch.acos(cos_angle).item()
                if angle > annealdeg_rad:
                    lr *= self.anneal_step
                    if lr < MIN_LRATE:
                        break

            old_delta = delta.clone()
            old_change = change

            pbar.set_postfix(change=f"{change:.2e}", lr=f"{lr:.2e}")
            if step > 1 and change < self.tol:
                pbar.close()
                break

        # Signs summary for diagnostics
        n_sub = int((signs < 0).sum().item())
        n_super = int((signs > 0).sum().item())

        diagnostics = {
            "learning_rate_initial": 0.015 / math.log(max(n_comp, 2))
            if self.learning_rate is None
            else self.learning_rate,
            "learning_rate_final": lr,
            "block_size": block,
            "n_blocks_per_epoch": n_vox // block,
            "final_change": change,
            "converged": step > 1 and change < self.tol,
            "n_sub_gaussian": n_sub,
            "n_super_gaussian": n_super,
            "extended": self.extended,
        }

        # Restore TF32 setting
        if _saved_tf32_infomax is not None:
            torch.backends.cuda.matmul.allow_tf32 = _saved_tf32_infomax

        return W.to(orig_dtype), n_iter + 1, diagnostics

    def transform(self, X: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Transform data to ICA component space."""
        if self.components_ is None or self.pca_ is None:
            raise RuntimeError("ICA must be fitted before transform()")
        X = to_tensor(X, device=self.device)
        X_pca = self.pca_.transform(X)
        W = self.components_ @ plinalg.pinv(self.pca_.components_)
        return X_pca @ W.T

    def fit_transform(self, X: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Fit and return mixing matrix."""
        self.fit(X)
        assert self.mixing_ is not None  # fit() always populates it
        return self.mixing_


def create_ica(
    method: str = "fastica",
    **kwargs,
) -> FastICA | InfoMaxICA:
    """Factory to create an ICA estimator by method name.

    Parameters
    ----------
    method : str
        "fastica" or "infomax".
    **kwargs
        Passed to the constructor (n_components, pca_components, etc.).

    Returns
    -------
    FastICA or InfoMaxICA
    """
    if method == "fastica":
        return FastICA(**kwargs)
    elif method == "infomax":
        return InfoMaxICA(**kwargs)
    else:
        raise ValueError(f"Unknown ICA method: {method!r}. Use 'fastica' or 'infomax'.")


def ica_stability_analysis(
    X: np.ndarray | torch.Tensor,
    n_components: int,
    pca_components: int | float | str | None = 0.85,
    n_runs: int = 100,
    n_jobs: int = 1,
    device: torch.device | None = None,
    verbose: bool = True,
) -> dict:
    """
    Analyze ICA stability across multiple random initializations

    Runs ICA many times with different random seeds and measures the
    stability/reproducibility of extracted components. More stable
    components indicate more reliable decomposition.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        fMRI data
    n_components : int
        Number of ICA components to extract
    pca_components : int, float, or str, optional
        PCA dimensionality reduction (default: 0.85)
    n_runs : int, default=100
        Number of ICA runs with different random seeds
    n_jobs : int, default=1
        Number of parallel jobs (currently unused, runs sequentially)
    device : torch.device, optional
        Computation device
    verbose : bool, default=True
        Show progress bar

    Returns
    -------
    results : dict
        Dictionary with:
        - 'components_list': list of component matrices from each run
        - 'stability_scores': stability score for each component
        - 'mean_components': average spatial maps across runs
        - 'std_components': standard deviation across runs

    Examples
    --------
    >>> # Test stability for 25 components
    >>> results = ica_stability_analysis(fmri_data, n_components=25, n_runs=100)
    >>> print(f"Mean stability: {results['stability_scores'].mean():.3f}")
    >>>
    >>> # Find most stable components
    >>> stable_idx = results['stability_scores'] > 0.8
    >>> print(f"Highly stable components: {stable_idx.sum()}")
    """
    device = device if device is not None else get_device()

    # Convert to tensor
    X = to_tensor(X, device=device)

    # Run ICA multiple times
    components_list = []

    iterator = range(n_runs)
    if verbose:
        iterator = tqdm(iterator, desc="Running ICA stability analysis")

    for i in iterator:
        ica = FastICA(
            n_components=n_components,
            pca_components=pca_components,
            random_state=i,
            device=device,
        )
        ica.fit(X)
        assert ica.components_ is not None  # fit() always populates it
        components_list.append(ica.components_.cpu().numpy())

    # Convert to array
    components_array = np.array(components_list)  # (n_runs, n_components, n_features)

    # Compute stability: correlation between runs
    # For each component, find best match across runs and compute correlation
    stability_scores = _compute_component_stability(components_array)

    return {
        "components_list": components_list,
        "stability_scores": stability_scores,
        "n_runs": n_runs,
    }


def _compute_component_stability(components_array: np.ndarray) -> np.ndarray:
    """
    Compute stability scores for ICA components

    Measures how consistently each component appears across runs by
    computing pairwise correlations and finding best matches.

    Parameters
    ----------
    components_array : np.ndarray, shape (n_runs, n_components, n_features)
        Components from multiple ICA runs

    Returns
    -------
    stability_scores : np.ndarray, shape (n_components,)
        Stability score for each component (0-1, higher is more stable)
    """
    n_runs, n_components, n_features = components_array.shape

    # Use first run as reference
    reference = components_array[0]  # (n_components, n_features)

    stability_scores = np.zeros(n_components)

    for comp_idx in range(n_components):
        ref_comp = reference[comp_idx]

        # Compute correlation with all components in all other runs
        correlations = []

        for run_idx in range(1, n_runs):
            run_comps = components_array[run_idx]  # (n_components, n_features)

            # Compute correlation with each component
            corr_matrix = np.corrcoef(ref_comp.reshape(1, -1), run_comps)[0, 1:]

            # Take best match (accounting for sign flip)
            best_corr = np.max(np.abs(corr_matrix))
            correlations.append(best_corr)

        # Stability = mean of best correlations across runs
        stability_scores[comp_idx] = np.mean(correlations)

    return stability_scores


def select_n_components_by_stability(
    X: np.ndarray | torch.Tensor,
    n_components_range: range | list[int],
    pca_components: int | float | str | None = 0.85,
    n_runs: int = 50,
    min_stability: float = 0.7,
    device: torch.device | None = None,
    verbose: bool = True,
) -> dict:
    """
    Automatically select number of ICA components based on stability

    Runs ICA stability analysis for different numbers of components and
    selects the number that produces the most stable decomposition.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        fMRI data
    n_components_range : range or list of int
        Range of component numbers to test (e.g., range(10, 50, 5))
    pca_components : int, float, or str, optional
        PCA dimensionality reduction (default: 0.85)
    n_runs : int, default=50
        Number of ICA runs per component number
    min_stability : float, default=0.7
        Minimum acceptable stability score
    device : torch.device, optional
        Computation device
    verbose : bool, default=True
        Show progress

    Returns
    -------
    results : dict
        Dictionary with:
        - 'optimal_n_components': recommended number of components
        - 'stability_by_n_components': dict mapping n_components to mean stability
        - 'all_results': dict of full stability analysis for each n_components

    Examples
    --------
    >>> # Test range of components
    >>> results = select_n_components_by_stability(
    ...     fmri_data,
    ...     n_components_range=range(15, 35, 5),
    ...     n_runs=50
    ... )
    >>> print(f"Optimal: {results['optimal_n_components']} components")
    >>> print(f"Stability: {results['stability_by_n_components']}")
    """
    device = device if device is not None else get_device()

    stability_by_n_components = {}
    all_results = {}

    if verbose:
        print(f"Testing {len(list(n_components_range))} different component numbers...")

    for n_comp in n_components_range:
        if verbose:
            print(f"\nTesting n_components={n_comp}...")

        results = ica_stability_analysis(
            X,
            n_components=n_comp,
            pca_components=pca_components,
            n_runs=n_runs,
            device=device,
            verbose=verbose,
        )

        mean_stability = results["stability_scores"].mean()
        stability_by_n_components[n_comp] = mean_stability
        all_results[n_comp] = results

        if verbose:
            print(f"  Mean stability: {mean_stability:.3f}")
            n_stable = (results["stability_scores"] > min_stability).sum()
            print(f"  Components with stability > {min_stability}: {n_stable}/{n_comp}")

    # Select optimal n_components (highest mean stability)
    optimal_n_components = max(
        stability_by_n_components, key=lambda k: stability_by_n_components[k]
    )

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Optimal n_components: {optimal_n_components}")
        print(f"Stability: {stability_by_n_components[optimal_n_components]:.3f}")

    return {
        "optimal_n_components": optimal_n_components,
        "stability_by_n_components": stability_by_n_components,
        "all_results": all_results,
    }


# ---------------------------------------------------------------------------
# Batched multi-restart FastICA
# ---------------------------------------------------------------------------
def _nonlinearity_batch(x: torch.Tensor, fun: str) -> tuple[torch.Tensor, torch.Tensor]:
    """``g(x)`` in place and ``E[g'(x)]`` over the sample axis, for ``(..., k, V)`` input.

    The scalar-path helper chunks along dim 1, which is the component axis once a restart
    axis is prepended; this one reduces over the last axis whatever the rank. The
    ``E[g']`` reduction is chunked so the full-size square is never materialised.
    """
    n_samp = x.shape[-1]
    chunk = min(n_samp, 200_000)

    def _mean_over_samples(fn) -> torch.Tensor:
        acc = torch.zeros(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)
        for j in range(0, n_samp, chunk):
            acc += plinalg.stable_sum(fn(x[..., j : j + chunk]), dim=-1, keepdim=True)
        return acc / n_samp

    if fun == "logcosh":
        x.tanh_()  # x is now g(x)
        g_prime_mean = 1.0 - _mean_over_samples(lambda c: c.pow(2))
        return x, g_prime_mean
    if fun == "cube":
        g_prime_mean = 3.0 * _mean_over_samples(lambda c: c.pow(2))
        return x.pow_(3), g_prime_mean
    if fun == "pow3":
        # The kurtosis contrast, in the same folded form the scalar path uses: the generic
        # update is term1 - g_prime_mean * W, so g(u) = 3u^2 and g_prime_mean = E[u]
        # together produce the cubic update 3E[X u^2] - E[u] W.
        g_prime_mean = _mean_over_samples(lambda c: c)
        return x.pow_(2).mul_(3.0), g_prime_mean
    if fun == "exp":
        ex = torch.exp(-0.5 * x * x)
        g_prime_mean = plinalg.stable_mean((1.0 - x * x) * ex, dim=-1, keepdim=True)
        return x.mul_(ex), g_prime_mean
    raise ValueError(f"unknown nonlinearity {fun!r}; use logcosh, pow3, cube or exp")


def _symmetric_decorrelation_batch(W: torch.Tensor) -> torch.Tensor:
    """Symmetric decorrelation of a stack of unmixing matrices, ``(R, k, F)``.

    ``W <- (W Wt)^(-1/2) W`` per restart, via SVD. Batched on the CPU in float64 for the
    same reason the single-restart path promotes: with k~60 the eigenvalue spread makes a
    float32 factorisation stall convergence, and a stack of k x k SVDs is small enough
    that the round trip costs less than the float64 CUDA factorisation would.
    """
    orig_dtype, orig_device = W.dtype, W.device
    U, _, Vt = plinalg.svd(W.detach().to(device="cpu").to(torch.float64), full_matrices=False)
    return (U @ Vt).to(device=orig_device, dtype=orig_dtype)


_fused_unavailable = False


def _fused_logcosh_terms(X_white: torch.Tensor, n_components: int, fun: str):
    """The fused Triton data pass for this fit, or None for the portable one.

    Only the default contrast at up to 64 components on CUDA float32: that is where
    one read of ``X`` beats the ~four reads of the ``(R, k, V)`` projection (2-2.7x
    per iteration at V >= 300k); wider fits measured faster on cuBLAS.
    """
    global _fused_unavailable
    if (
        _fused_unavailable
        or fun != "logcosh"
        or X_white.device.type != "cuda"
        or X_white.dtype != torch.float32
        or os.environ.get("FFS_NO_FUSED_FASTICA")
    ):
        return None
    try:
        from fastfuncstuff.decomposition import ica_triton
    except Exception as exc:  # pragma: no cover - Triton is optional
        _fused_unavailable = True
        print(f"** fused FastICA kernel unavailable ({exc}); using the portable update")
        return None
    if not ica_triton.fits(n_components, X_white.shape[0]):
        return None
    return ica_triton.logcosh_terms


@torch.inference_mode()
def fastica_batch(
    X_white: torch.Tensor,
    n_restarts: int,
    n_components: int,
    *,
    fun: str = "logcosh",
    max_iter: int = 200,
    tol: float = 1e-4,
    base_seed: int = 0,
    verbose: bool = False,
    w_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run ``n_restarts`` symmetric FastICA fits simultaneously on shared whitened data.

    The symmetric update is elementwise in the restart index -- every restart sees the
    same ``X_white`` and differs only in its random initialisation -- so carrying a
    leading restart axis changes nothing algorithmically and turns R serial fits into one
    batched fit. A single fit at k=50, V=200k is a few milliseconds of arithmetic and is
    entirely launch-bound, so the batched version costs little more than one restart.

    Restarts stop independently: a converged restart is frozen rather than dropped, so the
    result is identical to having run it alone, and iteration continues for the others.

    Parameters
    ----------
    X_white : (n_features, n_samples) whitened data, shared across restarts.
    n_restarts, n_components : int
    fun, max_iter, tol : as :class:`FastICA`.
    base_seed : int
        Restart ``i`` is initialised from ``base_seed + i``, matching the seeds the
        sequential path would have used.
    w_init : (R, k, k) tensor, optional
        Explicit starting matrices instead of the seeded draws -- e.g. numpy
        ``RandomState(seed).normal`` to reproduce scikit-learn's FastICA run.

    Returns
    -------
    W : (R, k, n_features) unmixing matrices
    n_iter : (R,) int tensor, iterations each restart took
    converged : (R,) bool tensor
    """
    n_features, n_samples = X_white.shape
    device, dtype = X_white.device, X_white.dtype

    if w_init is not None:
        if tuple(w_init.shape) != (n_restarts, n_components, n_features):
            raise ValueError(
                f"w_init must be {(n_restarts, n_components, n_features)}, got "
                f"{tuple(w_init.shape)}"
            )
        w_init = w_init.to(device=device, dtype=dtype)
    else:
        # Same per-restart seeding as the sequential path, so results are comparable.
        w_init = torch.empty(n_restarts, n_components, n_features, device=device, dtype=dtype)
        for i in range(n_restarts):
            g = torch.Generator(device="cpu").manual_seed(int(base_seed) + i)
            w_init[i] = torch.randn(n_components, n_features, generator=g, dtype=torch.float32).to(
                device=device, dtype=dtype
            )

    W = _symmetric_decorrelation_batch(w_init)
    del w_init

    scale = 1.0 / n_samples

    # TF32's 10-bit mantissa puts noise at ~3e-4, above the 1e-4 tolerance; convergence
    # stalls without full float32. Same guard as the single-restart path.
    saved_tf32: bool | None = None
    if device.type == "cuda" and dtype == torch.float32:
        saved_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    active = torch.ones(n_restarts, dtype=torch.bool, device=device)
    n_iter = torch.zeros(n_restarts, dtype=torch.long, device=device)
    fused = _fused_logcosh_terms(X_white, n_components, fun)

    pbar = tqdm(range(max_iter), desc=f"FastICA x{n_restarts}", leave=True, disable=not verbose)
    # Converged restarts leave the batch, so each result equals what it would have been
    # had that restart run alone and the work shrinks as they finish.
    live = torch.arange(n_restarts, device=device)
    try:
        for it in pbar:
            W_old = W[live] if live.numel() < n_restarts else W
            if fused is not None:
                term, g_prime_mean = fused(X_white, W_old)
                W_new = term - g_prime_mean * W_old
            else:
                wx = W_old @ X_white  # (R_live, k, V)
                g_wx, g_prime_mean = _nonlinearity_batch(wx, fun)
                W_new = (g_wx @ X_white.T) * scale - g_prime_mean * W_old
                del g_wx
            W_new = _symmetric_decorrelation_batch(W_new)

            # Per-restart convergence, same criterion as the single-restart path:
            # 1 - min |diag(W W_old^T)|.
            lim = torch.abs(torch.diagonal(W_new @ W_old.transpose(-2, -1), dim1=-2, dim2=-1))
            delta = (1.0 - lim).amax(dim=-1)  # (R_live,)

            W = W.index_copy(0, live, W_new) if live.numel() < n_restarts else W_new
            n_iter[live] = it + 1
            still = delta >= tol
            active[live] = still
            if verbose:
                pbar.set_postfix(active=int(still.sum()), delta=f"{delta.max().item():.2e}")
            if not bool(still.any()):
                break
            live = live[still]
    finally:
        pbar.close()
        if saved_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = saved_tf32

    return W, n_iter, ~active


@torch.inference_mode()
def fastica_multi_restart(
    X_white: torch.Tensor,
    n_restarts: int,
    n_components: int,
    *,
    fun: str = "logcosh",
    max_iter: int = 200,
    tol: float = 1e-4,
    base_seed: int = 0,
    restart_chunk: int | None = None,
    verbose: bool = False,
    w_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`fastica_batch` with the restart axis chunked to fit in memory.

    ``w_init`` ``(n_restarts, k, k)``, if given, replaces the seeded starts and is
    sliced along with the chunks.

    The working set is dominated by the ``(R, k, V)`` projection, so the number of
    restarts that fit at once falls out of the free memory divided by that per-restart
    cost. ``restart_chunk`` overrides the estimate.
    """
    if restart_chunk is None:
        from fastfuncstuff.memory import get_available_memory

        k, v = n_components, X_white.shape[1]
        itemsize = X_white.element_size()
        # Live at once: wx (R,k,V), plus the g' reduction chunk and the (R,k,F) updates.
        # A factor of 3 on the dominant term covers those without a detailed model.
        per_restart = 3 * k * v * itemsize
        try:
            free = get_available_memory(X_white.device)
        except Exception:
            free = 0
        restart_chunk = max(1, int(free / max(1, per_restart))) if free else 8
        restart_chunk = min(restart_chunk, n_restarts)
        if verbose:
            print(f"    FastICA restart batching: {restart_chunk} at a time of {n_restarts}")

    outs: list[torch.Tensor] = []
    iters: list[torch.Tensor] = []
    convs: list[torch.Tensor] = []
    for start in range(0, n_restarts, restart_chunk):
        n_this = min(restart_chunk, n_restarts - start)
        w, it, cv = fastica_batch(
            X_white,
            n_this,
            n_components,
            fun=fun,
            max_iter=max_iter,
            tol=tol,
            base_seed=base_seed + start,
            verbose=verbose,
            w_init=None if w_init is None else w_init[start : start + n_this],
        )
        outs.append(w)
        iters.append(it)
        convs.append(cv)
    return torch.cat(outs, 0), torch.cat(iters, 0), torch.cat(convs, 0)
