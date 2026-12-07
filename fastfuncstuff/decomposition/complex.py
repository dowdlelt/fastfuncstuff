"""Complex-valued and time-lagged decompositions for fMRI (``ffs_plexica``).

Implements three closely related spatiotemporal decompositions on GPU or CPU:

1. **Complex PCA (CPCA)** — Bolt et al. (2022, *Nat Neurosci*): Hilbert analytic
   signal (conjugated so positive spatial phase = lagging in time) decomposed via
   a fast Hermitian Gram SVD (``O(T^2 F)`` instead of full ``(T, F)`` SVD), with
   optional Complex Varimax or Promax rotation.
2. **Complex FastICA (CICA)** — Bingham & Hyvärinen (2000): symmetric complex
   FastICA on the whitened CPCA subspace with ``log``, ``sqrt``, or ``pow2``
   contrast functions and Hermitian symmetric decorrelation.
3. **Time-Lagged ICA (TICA)** — Molgedey-Schuster / Belouchrani symmetrized
   lag-``tau`` covariance generalized eigenproblem in the whitened PCA subspace.

When inputs are cortical multi-depth series ``(V * D, T)`` (e.g. 3 equivolume
depths from white to pial), :func:`compute_depth_propagation` extracts per-vertex
cross-depth phase gradients, converts phase to lag in seconds via each
component's dominant frequency, and classifies components into monotonic
deep-to-pial vascular lag (CortiLag-ICA, Chen 2025), non-monotonic laminar
profiles, or depth-synchronous non-BOLD artifacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.dynamics.hilbert import analytic_signal, depth_fractions
from fastfuncstuff.memory import get_available_memory
from fastfuncstuff.utils import linalg_device


@dataclass
class DepthPropagationResult:
    """Per-component and per-vertex cross-depth phase/lag propagation metrics."""

    n_depths: int
    depth_fracs: np.ndarray  # (D,)
    # Per-vertex cross-depth phase relative to mid-depth, shape (K, V, D) in [-pi, pi].
    vertex_phase_rel: np.ndarray
    # Per-vertex linear phase slope across ribbon (rad / ribbon), shape (K, V).
    vertex_phase_slope: np.ndarray
    # Per-vertex lag slope (seconds / ribbon), shape (K, V).
    vertex_lag_slope_s: np.ndarray
    # Magnitude-weighted mean phase & lag per depth, shape (K, D).
    comp_depth_phase: np.ndarray
    comp_depth_lag_s: np.ndarray
    comp_depth_mag: np.ndarray
    # CortiLag-style summary per component, shape (K,).
    spearman_r: np.ndarray
    lag_span_s: np.ndarray  # pial - deep (seconds)
    lag_spread_s: np.ndarray  # max - min across depths (seconds)
    classification: list[str]  # length K


@dataclass
class ComplexDecompositionResult:
    """Result of CPCA, Complex FastICA, or TICA."""

    loadings: np.ndarray  # (K, F) complex64/complex128 (or float for TICA)
    scores: np.ndarray  # (T, K) complex64/complex128 (or float for TICA)
    singular_values: np.ndarray  # (K,) float64
    explained_variance_ratio: np.ndarray  # (K,) float64
    method: str  # "cpca", "cica", "tica"
    rotation: str | None = None
    tr: float = 1.0
    dominant_freq_hz: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    # Exact closed-form fraction of each component's variance in the quadrature (phase-lagged)
    # part after optimal global phase rotation: 0 = pure standing wave, 0.5 = pure traveling wave.
    phase_r2_share: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    n_iter: int = 0
    converged: bool = True
    depth_propagation: DepthPropagationResult | None = None

    @property
    def magnitude(self) -> np.ndarray:
        """Spatial magnitude maps ``(K, F)``."""
        return np.abs(self.loadings)

    @property
    def phase(self) -> np.ndarray:
        """Spatial phase maps ``(K, F)`` in ``[-pi, pi]``."""
        return np.angle(self.loadings)


def _zscore_rows(x: Tensor, *, ddof: int = 1) -> Tensor:
    """Standardize each feature row along time (dim=1); constant rows become 0."""
    mean = x.mean(dim=1, keepdim=True)
    xc = x - mean
    denom = max(int(x.shape[1]) - ddof, 1)
    sd = torch.sqrt((xc * xc).sum(dim=1, keepdim=True) / float(denom))
    return torch.where(sd > 1e-12, xc / sd.clamp_min(1e-12), torch.zeros_like(xc))


def prepare_analytic_matrix(
    runs: list[Tensor | np.ndarray],
    *,
    normalize: bool = True,
    conjugate: bool = True,
    taper_frac: float = 0.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Per-run standardization + Hilbert transform, concatenated to ``(F, T_total)`` complex."""
    dev = device or torch.device("cpu")
    parts: list[Tensor] = []
    for run in runs:
        x = torch.as_tensor(run, device=dev, dtype=dtype)
        if x.ndim != 2:
            raise ValueError(f"Expected 2-D (F, T) run array, got shape {tuple(x.shape)}")
        if normalize:
            x = _zscore_rows(x, ddof=1)
        z = analytic_signal(x, dim=1, conjugate=conjugate, taper_frac=taper_frac)
        parts.append(z)
    return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]


def _complex_svd_gram(
    z_tf: Tensor,
    n_components: int,
) -> tuple[Tensor, Tensor, Tensor, float]:
    """Truncated complex SVD of ``z_tf (T, F)`` via the smaller Hermitian Gram matrix.

    Returns ``(U, s, Vh, total_var)`` with ``U (T, K)``, ``s (K,)`` descending,
    ``Vh (K, F)``, and ``total_var = ||z_tf||_F^2``. Computed in float64/complex128
    on ``linalg_device`` for the small eigendecomposition so small eigenvalues stay
    accurate and MPS is never hit with unsupported complex eigh.
    """
    n_t, n_f = int(z_tf.shape[0]), int(z_tf.shape[1])
    k = min(int(n_components), n_t, n_f)
    if k < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")

    dev = z_tf.device
    lin_dev = linalg_device(dev)
    cdtype = z_tf.dtype
    elem_bytes = 16 if cdtype == torch.complex128 else 8

    if n_t <= n_f:
        # Form G = Z @ Z^H  (T x T), chunked over F.
        bytes_per_col = max(1, n_t * elem_bytes * 4)
        avail = max(get_available_memory(dev), bytes_per_col)
        step = max(1, min(n_f, int(avail // bytes_per_col)))
        gram = torch.zeros((n_t, n_t), device=dev, dtype=cdtype)
        for start in range(0, n_f, step):
            blk = z_tf[:, start : min(start + step, n_f)]
            gram = gram + blk @ blk.conj().T
        total_var = float(torch.real(torch.trace(gram)).item())

        gram_f64 = gram.to(lin_dev).to(torch.complex128)
        gram_f64 = 0.5 * (gram_f64 + gram_f64.conj().T)
        evals, evecs = plinalg.eigh(gram_f64)
        idx = torch.argsort(evals, descending=True)[:k]
        evals_k = evals[idx].clamp_min(0.0)
        s = torch.sqrt(evals_k)
        u_k = evecs[:, idx].to(dev).to(cdtype)  # (T, K)
        # V^H = diag(1/s) @ U^H @ Z_tf  (K, F)
        inv_s = torch.where(s > 1e-12, 1.0 / s.clamp_min(1e-12), torch.zeros_like(s))
        vh_k = inv_s.to(dev).to(cdtype).unsqueeze(1) * (u_k.conj().T @ z_tf)
        return u_k, s.cpu().to(torch.float64), vh_k, max(total_var, 1e-30)

    # Tall case (T > F): form G = Z^H @ Z (F x F).
    bytes_per_row = max(1, n_f * elem_bytes * 4)
    avail = max(get_available_memory(dev), bytes_per_row)
    step = max(1, min(n_t, int(avail // bytes_per_row)))
    gram = torch.zeros((n_f, n_f), device=dev, dtype=cdtype)
    for start in range(0, n_t, step):
        blk = z_tf[start : min(start + step, n_t), :]
        gram = gram + blk.conj().T @ blk
    total_var = float(torch.real(torch.trace(gram)).item())

    gram_f64 = gram.to(lin_dev).to(torch.complex128)
    gram_f64 = 0.5 * (gram_f64 + gram_f64.conj().T)
    evals, evecs = plinalg.eigh(gram_f64)
    idx = torch.argsort(evals, descending=True)[:k]
    evals_k = evals[idx].clamp_min(0.0)
    s = torch.sqrt(evals_k)
    v_k = evecs[:, idx].to(dev).to(cdtype)  # (F, K)
    vh_k = v_k.conj().T
    inv_s = torch.where(s > 1e-12, 1.0 / s.clamp_min(1e-12), torch.zeros_like(s))
    u_k = (z_tf @ v_k) * inv_s.to(dev).to(cdtype).unsqueeze(0)
    return u_k, s.cpu().to(torch.float64), vh_k, max(total_var, 1e-30)


def complex_varimax(
    loadings_fk: Tensor,
    *,
    gamma: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Complex orthogonal Varimax rotation on loadings ``(F, K)``.

    Maximizes the variance of squared magnitudes ``|A_fk|^2`` across features
    via unitary rotation ``A_rot = A @ R`` (``R^H R = I``).
    """
    n_f, n_k = loadings_fk.shape
    lin_dev = linalg_device(loadings_fk.device)
    a = loadings_fk.to(lin_dev).to(torch.complex128)
    # Break exact-symmetry saddle points (e.g. equal-variance 45-deg mixed modes)
    # with a tiny deterministic unitary perturbation of I.
    rng = np.random.default_rng(0)
    eps = 1e-3 * (rng.standard_normal((n_k, n_k)) + 1j * rng.standard_normal((n_k, n_k)))
    r0 = torch.eye(n_k, device=lin_dev, dtype=torch.complex128) + torch.as_tensor(
        eps, device=lin_dev, dtype=torch.complex128
    )
    u0, _, vh0 = plinalg.svd(r0, full_matrices=False)
    r_mat = u0 @ vh0
    d_prev = 0.0

    for it in range(max_iter):
        lam = a @ r_mat  # (F, K)
        mag2 = (lam * lam.conj()).real  # (F, K)
        col_mean = mag2.mean(dim=0, keepdim=True)  # (1, K)
        b = lam * (mag2 - gamma * col_mean)
        u, s, vh = plinalg.svd(a.conj().T @ b, full_matrices=False)
        r_mat = u @ vh
        d_cur = float(s.sum().item())
        if it >= 5 and d_prev > 0.0 and abs(d_cur - d_prev) / max(d_cur, 1e-12) < tol:
            break
        d_prev = d_cur

    rotated = (a @ r_mat).to(loadings_fk.device).to(loadings_fk.dtype)
    return rotated, r_mat.to(loadings_fk.device).to(loadings_fk.dtype)


def complex_promax(
    loadings_fk: Tensor,
    *,
    power: float = 4.0,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Complex oblique Promax rotation on loadings ``(F, K)``."""
    lin_dev = linalg_device(loadings_fk.device)
    v_rot, _ = complex_varimax(loadings_fk, max_iter=max_iter, tol=tol)
    a = v_rot.to(lin_dev).to(torch.complex128)
    # Target matrix preserves phase while sharpening magnitude by ``power``.
    mag = torch.abs(a).clamp_min(1e-12)
    q = a * (mag ** (power - 1.0))
    # Least-squares fit A @ T ≈ Q.
    gram = a.conj().T @ a + 1e-12 * torch.eye(a.shape[1], device=lin_dev, dtype=torch.complex128)
    t_mat = plinalg.solve(gram, a.conj().T @ q)
    # Normalize columns of T^{-1}^H so rotated factors retain unit scale.
    col_norm = torch.sqrt(
        torch.real(torch.sum(t_mat.conj() * t_mat, dim=0, keepdim=True))
    ).clamp_min(1e-12)
    t_mat = t_mat / col_norm
    rotated = (a @ t_mat).to(loadings_fk.device).to(loadings_fk.dtype)
    return rotated, t_mat.to(loadings_fk.device).to(loadings_fk.dtype)


def compute_phase_r2_share(loadings: np.ndarray) -> np.ndarray:
    """Exact fraction of each component's variance explained by spatial phase lags.

    Rotates each complex loading ``a_k`` by the optimal global phase
    ``theta_0 = 0.5 * angle(sum(a_k^2))`` maximizing the zero-lag standing-wave
    energy ``sum(Re(a_k e^{-i theta_0})^2)``. The remaining imaginary energy
    ``sum(Im(a_k e^{-i theta_0})^2) / sum(|a_k|^2)`` lies in ``[0, 0.5]``:
    ``0`` for a pure zero-lag standing wave and ``0.5`` for a pure circular
    traveling wave.
    """
    k = int(loadings.shape[0])
    if not np.iscomplexobj(loadings):
        return np.zeros(k, dtype=np.float64)
    out = np.zeros(k, dtype=np.float64)
    for ci in range(k):
        a = np.asarray(loadings[ci], dtype=np.complex128)
        theta0 = 0.5 * float(np.angle(np.sum(a * a)))
        a_rot = a * np.exp(-1j * theta0)
        e_re = float(np.sum(np.real(a_rot) ** 2))
        e_im = float(np.sum(np.imag(a_rot) ** 2))
        out[ci] = e_im / max(e_re + e_im, 1e-12)
    return out


def _dominant_frequencies(scores: np.ndarray, tr: float) -> np.ndarray:
    """Dominant frequency (Hz) of each component timecourse ``scores (T, K)``."""
    n_t, n_k = scores.shape
    if n_t < 4 or tr <= 0:
        return np.zeros(n_k, dtype=np.float64)
    # Use the real part of the score (the underlying BOLD oscillation).
    real_s = np.real(scores)
    real_s = real_s - real_s.mean(axis=0, keepdims=True)
    freqs = np.fft.rfftfreq(n_t, d=tr)
    power = np.abs(np.fft.rfft(real_s, axis=0)) ** 2
    # Skip DC bin (index 0).
    power[0] = 0.0
    peak_idx = np.argmax(power, axis=0)
    return freqs[peak_idx].astype(np.float64)


def fit_cpca(
    runs: list[Tensor | np.ndarray] | Tensor | np.ndarray,
    *,
    n_components: int = 10,
    rotate: str | None = None,
    promax_power: float = 4.0,
    normalize: bool = True,
    taper_frac: float = 0.0,
    tr: float = 1.0,
    device: torch.device | None = None,
) -> ComplexDecompositionResult:
    """Fit Complex PCA (Bolt et al. 2022) on one or more ``(F, T)`` runs.

    Follows Bolt et al.'s sign convention (conjugated Hilbert analytic signal)
    so positive spatial phase indicates a *later* peak in the cycle.
    """
    if rotate not in (None, "none", "varimax", "promax"):
        raise ValueError(f"rotate must be None, 'varimax', or 'promax', got {rotate!r}")
    if rotate == "none":
        rotate = None

    run_list = [runs] if not isinstance(runs, list) else runs
    z_ft = prepare_analytic_matrix(
        run_list,
        normalize=normalize,
        conjugate=True,
        taper_frac=taper_frac,
        device=device,
    )
    z_tf = z_ft.T  # (T, F)
    n_t = int(z_tf.shape[0])

    u, s_cpu, vh, total_var = _complex_svd_gram(z_tf, n_components)
    s_dev = s_cpu.to(z_tf.device).to(z_tf.dtype)
    scale = math.sqrt(max(n_t - 1, 1))
    # Loadings (F, K) = V^T * s / sqrt(T - 1), matching Bolt et al. complex_pca.py.
    loadings_fk = (vh.T * s_dev.unsqueeze(0)) / scale
    scores_tk = z_tf @ vh.T  # (T, K)

    if rotate is not None:
        if rotate == "varimax":
            loadings_fk, _ = complex_varimax(loadings_fk)
        else:
            loadings_fk, _ = complex_promax(loadings_fk, power=promax_power)
        lin_dev = linalg_device(loadings_fk.device)
        pinv_l = plinalg.pinv(loadings_fk.to(lin_dev).to(torch.complex128))
        scores_tk = (z_tf.to(lin_dev).to(torch.complex128) @ pinv_l.T).to(z_tf.dtype)

    exp_var_ratio = (s_cpu.numpy() ** 2) / total_var
    loadings_np = loadings_fk.T.detach().cpu().numpy()  # (K, F)
    scores_np = scores_tk.detach().cpu().numpy()  # (T, K)

    return ComplexDecompositionResult(
        loadings=loadings_np,
        scores=scores_np,
        singular_values=s_cpu.numpy(),
        explained_variance_ratio=exp_var_ratio,
        method="cpca",
        rotation=rotate,
        tr=float(tr),
        dominant_freq_hz=_dominant_frequencies(scores_np, tr),
        phase_r2_share=compute_phase_r2_share(loadings_np),
        n_iter=1,
        converged=True,
    )


def _symmetric_hermitian_decorrelate(w: Tensor) -> Tensor:
    """Symmetric unitary orthogonalization ``W <- (W W^H)^{-1/2} W`` in complex128."""
    lin_dev = linalg_device(w.device)
    w64 = w.to(lin_dev).to(torch.complex128)
    wwh = w64 @ w64.conj().T
    wwh = 0.5 * (wwh + wwh.conj().T)
    evals, evecs = plinalg.eigh(wwh)
    inv_sqrt = torch.rsqrt(evals.clamp_min(1e-12))
    mat = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.conj().T
    return (mat @ w64).to(w.device).to(w.dtype)


def fit_complex_ica(
    runs: list[Tensor | np.ndarray] | Tensor | np.ndarray,
    *,
    n_components: int = 10,
    nonlinearity: str = "log",
    a_param: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-4,
    seed: int = 42,
    normalize: bool = True,
    taper_frac: float = 0.0,
    tr: float = 1.0,
    device: torch.device | None = None,
) -> ComplexDecompositionResult:
    """Fit Complex FastICA (Bingham & Hyvärinen 2000) on ``(F, T)`` runs.

    Operates on the top-``n_components`` whitened complex PCA subspace and
    extracts statistically independent complex spatial components (spatial
    Complex ICA, the complex twin of ``ffs_ica``).
    """
    if nonlinearity not in ("log", "sqrt", "pow2"):
        raise ValueError(f"nonlinearity must be 'log', 'sqrt', or 'pow2', got {nonlinearity!r}")

    run_list = [runs] if not isinstance(runs, list) else runs
    z_ft = prepare_analytic_matrix(
        run_list,
        normalize=normalize,
        conjugate=True,
        taper_frac=taper_frac,
        device=device,
    )
    z_tf = z_ft.T  # (T, F)
    n_f = int(z_tf.shape[1])

    # Whitened spatial subspace: Vh has shape (K, F) with Vh @ Vh^H = I_K.
    u, s_cpu, vh, total_var = _complex_svd_gram(z_tf, n_components)
    k = int(vh.shape[0])
    # Run the FastICA fixed-point updates in complex128 on linalg_device so
    # convergence is not limited by float32 rounding in (1 - |w_new · w*|).
    lin_dev = linalg_device(z_tf.device)
    x_white = vh.to(lin_dev).to(torch.complex128) * math.sqrt(float(n_f))  # (K, F)

    # Deterministic complex unitary initialization.
    rng = np.random.default_rng(seed)
    w_init = rng.standard_normal((k, k)) + 1j * rng.standard_normal((k, k))
    w = torch.as_tensor(w_init, device=lin_dev, dtype=torch.complex128)
    w = _symmetric_hermitian_decorrelate(w)

    converged = False
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        y = w @ x_white  # (K, F)
        u_abs2 = (y * y.conj()).real  # (K, F)

        if nonlinearity == "log":
            denom = a_param + u_abs2
            g = 1.0 / denom
            gp = -1.0 / (denom * denom)
        elif nonlinearity == "sqrt":
            rt = torch.sqrt(a_param + u_abs2)
            g = 0.5 / rt
            gp = -0.25 / (rt * (a_param + u_abs2))
        else:  # "pow2" (kurtosis)
            g = u_abs2
            gp = torch.ones_like(u_abs2)

        # Bingham & Hyvärinen fixed-point update (row-wise W @ x = y):
        # w_new = E[(y * g(|y|^2)) x^H] - E[g(|y|^2) + |y|^2 g'(|y|^2)] w
        term1 = ((y * g) @ x_white.conj().T) / float(n_f)  # (K, K)
        coeff = (g + u_abs2 * gp).mean(dim=1, keepdim=True)  # (K, 1)
        w_new = term1 - coeff * w
        w_new = _symmetric_hermitian_decorrelate(w_new)

        # Convergence: |diag(W_new @ W^H)| -> 1 (up to phase).
        align = torch.abs(torch.sum(w_new * w.conj(), dim=1))
        lim = float((1.0 - align).abs().max().item())
        w = w_new
        if lim < tol:
            converged = True
            break

    # Spatial independent components S_kf = W @ X_white (K, F).
    s_kf = (w @ x_white).to(z_tf.device).to(z_tf.dtype)  # (K, F)
    w = w.to(z_tf.device).to(z_tf.dtype)
    # Corresponding temporal mixing courses A_tk = U @ diag(s) @ W^H / sqrt(F).
    s_dev = s_cpu.to(z_tf.device).to(z_tf.dtype)
    scores_tk = (u * s_dev.unsqueeze(0)) @ w.conj().T / math.sqrt(float(n_f))  # (T, K)

    # Sort components by explained temporal energy (descending).
    comp_energy = torch.real(torch.sum(scores_tk * scores_tk.conj(), dim=0)) * float(n_f)
    order = torch.argsort(comp_energy, descending=True)
    s_kf = s_kf[order]
    scores_tk = scores_tk[:, order]
    comp_energy = comp_energy[order]

    # Match CPCA loading scale: unit-RMS scores, loadings carry amplitude.
    score_rms = torch.sqrt(
        torch.real(torch.mean(scores_tk * scores_tk.conj(), dim=0, keepdim=True))
    ).clamp_min(1e-12)
    scores_tk = scores_tk / score_rms
    loadings_kf = s_kf * score_rms.T

    exp_var_ratio = (comp_energy.detach().cpu().numpy().astype(np.float64)) / total_var
    sing_vals = np.sqrt(np.maximum(comp_energy.detach().cpu().numpy().astype(np.float64), 0.0))
    loadings_np = loadings_kf.detach().cpu().numpy()
    scores_np = scores_tk.detach().cpu().numpy()

    return ComplexDecompositionResult(
        loadings=loadings_np,
        scores=scores_np,
        singular_values=sing_vals,
        explained_variance_ratio=exp_var_ratio,
        method="cica",
        rotation=None,
        tr=float(tr),
        dominant_freq_hz=_dominant_frequencies(scores_np, tr),
        phase_r2_share=compute_phase_r2_share(loadings_np),
        n_iter=n_iter,
        converged=converged,
    )


def fit_tica(
    runs: list[Tensor | np.ndarray] | Tensor | np.ndarray,
    *,
    n_components: int = 10,
    lag: int = 1,
    pca_dim: int | None = None,
    normalize: bool = True,
    tr: float = 1.0,
    device: torch.device | None = None,
) -> ComplexDecompositionResult:
    """Fit Time-Lagged ICA (TICA) maximizing temporal autocorrelation at ``lag`` TRs.

    Solves the symmetrized lagged covariance generalized eigenproblem
    ``C_sym(tau) v = lambda C(0) v`` inside the whitened PCA subspace so it
    scales cleanly to whole-brain / multi-depth vertex counts.
    """
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    dev = device or torch.device("cpu")
    run_list = [runs] if not isinstance(runs, list) else runs

    proc_runs: list[Tensor] = []
    for run in run_list:
        x = torch.as_tensor(run, device=dev, dtype=torch.float32)
        if x.ndim != 2:
            raise ValueError(f"Expected 2-D (F, T) run array, got shape {tuple(x.shape)}")
        if x.shape[1] <= lag:
            raise ValueError(f"Run length {x.shape[1]} must exceed lag={lag}")
        proc_runs.append(_zscore_rows(x, ddof=1) if normalize else x)

    x_ft = torch.cat(proc_runs, dim=1) if len(proc_runs) > 1 else proc_runs[0]
    x_tf = x_ft.T  # (T, F)
    n_t, n_f = int(x_tf.shape[0]), int(x_tf.shape[1])
    k_pca = min(pca_dim or max(n_components * 2, n_components + 5), n_t - 1, n_f)
    k_out = min(n_components, k_pca)

    # PCA whitening via real Gram matrix.
    u, s_cpu, vh, total_var = _complex_svd_gram(x_tf.to(torch.complex64), k_pca)
    u_r = u.real  # (T, k_pca), orthonormal columns -> whitened temporal coordinates!
    vh_r = vh.real  # (k_pca, F)
    s_r = s_cpu.to(dev).to(torch.float32)

    # Symmetrized lagged covariance in whitened space across runs (no cross-run bleed).
    lin_dev = linalg_device(dev)
    c_lag = torch.zeros((k_pca, k_pca), device=lin_dev, dtype=torch.float64)
    n_pairs = 0
    offset = 0
    for r in proc_runs:
        t_r = int(r.shape[1])
        seg = u_r[offset : offset + t_r].to(lin_dev).to(torch.float64)
        a = seg[:-lag]
        b = seg[lag:]
        c_lag = c_lag + 0.5 * (a.T @ b + b.T @ a)
        n_pairs += t_r - lag
        offset += t_r
    c_lag = c_lag * (float(n_t) / max(float(n_pairs), 1.0))

    evals, evecs = plinalg.eigh(c_lag)
    # Sort by absolute autocorrelation (largest slow modes first).
    idx = torch.argsort(evals.abs(), descending=True)[:k_out]
    evals_k = evals[idx].cpu().numpy()
    q_k = evecs[:, idx].to(dev).to(torch.float32)  # (k_pca, K)

    scores_tk = u_r @ q_k * math.sqrt(float(n_t))  # (T, K)
    loadings_kf = (q_k.T * s_r.unsqueeze(0)) @ vh_r / math.sqrt(float(n_t))  # (K, F)

    comp_var = torch.sum(loadings_kf * loadings_kf, dim=1).cpu().numpy().astype(np.float64) * n_t
    exp_var_ratio = comp_var / total_var

    scores_np = scores_tk.detach().cpu().numpy()
    loadings_np = loadings_kf.detach().cpu().numpy()

    return ComplexDecompositionResult(
        loadings=loadings_np,
        scores=scores_np,
        singular_values=np.abs(evals_k),
        explained_variance_ratio=exp_var_ratio,
        method="tica",
        rotation=None,
        tr=float(tr),
        dominant_freq_hz=_dominant_frequencies(scores_np, tr),
        phase_r2_share=compute_phase_r2_share(loadings_np),
        n_iter=1,
        converged=True,
    )


def reconstruct_phase_cycle(
    loading_k: np.ndarray,
    *,
    n_frames: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a smooth ``0 -> 2*pi`` phase-delay wave cycle from one complex loading.

    Returns ``(frames, angles)`` with ``frames`` shape ``(n_frames, F)`` real
    float32 and ``angles`` shape ``(n_frames,)`` in ``[0, 2*pi)``. Because Bolt's
    convention gives lagging voxels larger phase, ``Re(a * exp(-i * theta))``
    moves the wave crest from early-phase voxels to late-phase voxels as
    ``theta`` advances.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, n_frames, endpoint=False, dtype=np.float64)
    rot = np.exp(-1j * angles)[:, None]  # (n_frames, 1)
    frames = np.real(loading_k[None, :] * rot).astype(np.float32)
    return frames, angles


def reconstruct_phase_bins(
    score_k: np.ndarray,
    loading_k: np.ndarray,
    *,
    n_bins: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Bolt et al. empirical phase-binned reconstruction of a complex component."""
    phase_ts = np.mod(np.angle(score_k), 2.0 * np.pi)
    edges = np.linspace(0.0, 2.0 * np.pi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    recon = np.real(score_k[:, None] * np.conj(loading_k)[None, :])  # (T, F)
    out = np.zeros((n_bins, loading_k.size), dtype=np.float32)
    bin_idx = np.clip(np.digitize(phase_ts, edges) - 1, 0, n_bins - 1)
    for b in range(n_bins):
        mask = bin_idx == b
        if np.any(mask):
            out[b] = recon[mask].mean(axis=0)
    return out, centers


def compute_depth_propagation(
    loadings: np.ndarray,
    scores: np.ndarray,
    *,
    n_vertices: int,
    n_depths: int,
    tr: float = 1.0,
    mag_percentile: float = 75.0,
    lag_r_thresh: float = 0.2,
    lag_span_thresh_s: float = 0.15,
) -> DepthPropagationResult:
    """Quantify cross-cortical-depth phase/lag propagation for stacked ``(K, V*D)`` loadings.

    Extends ``ffs_ica``'s CortiLag-ICA (Chen 2025) to complex decompositions:
    instead of thresholding a real IC and cross-correlating depth averages,
    every component natively carries a complex amplitude & phase at every
    ``(vertex, depth)``.
    """
    if n_depths < 2:
        raise ValueError(f"Cross-depth propagation requires n_depths >= 2, got {n_depths}")
    if not np.iscomplexobj(loadings):
        raise ValueError("compute_depth_propagation requires complex loadings (CPCA or CICA)")

    k = int(loadings.shape[0])
    if loadings.shape[1] != n_vertices * n_depths:
        raise ValueError(
            f"loadings has {loadings.shape[1]} features, expected n_vertices*n_depths = {n_vertices * n_depths}"
        )

    l_kvd = loadings.reshape(k, n_vertices, n_depths)
    ref_d = n_depths // 2
    fracs = depth_fractions(n_depths)  # (D,) in (0, 1)
    dom_freq = _dominant_frequencies(scores, tr)  # (K,) Hz

    # Phase relative to mid-depth per (k, v, d), in [-pi, pi].
    ref_conj = np.conj(l_kvd[:, :, ref_d : ref_d + 1])
    phase_rel = np.angle(l_kvd * ref_conj).astype(np.float32)  # (K, V, D)
    mag = np.abs(l_kvd).astype(np.float32)

    # Linear phase slope across depth fractions per (k, v): cov(rho, phi) / var(rho).
    rho_c = fracs - fracs.mean()
    rho_var = float(np.sum(rho_c * rho_c))
    phase_slope = np.sum(phase_rel * rho_c[None, None, :], axis=2) / max(rho_var, 1e-12)  # (K, V)

    # Convert rad/ribbon -> seconds/ribbon via omega = 2 * pi * f_dom.
    omega = 2.0 * np.pi * np.maximum(dom_freq, 1e-4)  # (K,)
    lag_slope_s = (phase_slope / omega[:, None]).astype(np.float32)

    # Per-component magnitude-weighted circular mean phase at each depth.
    comp_depth_phase = np.zeros((k, n_depths), dtype=np.float64)
    comp_depth_lag_s = np.zeros((k, n_depths), dtype=np.float64)
    comp_depth_mag = np.zeros((k, n_depths), dtype=np.float64)
    spearman_r = np.zeros(k, dtype=np.float64)
    lag_span_s = np.zeros(k, dtype=np.float64)
    lag_spread_s = np.zeros(k, dtype=np.float64)
    classification: list[str] = []

    depth_idx = np.arange(n_depths, dtype=np.float64)
    for ci in range(k):
        v_mag = mag[ci].mean(axis=1)  # (V,)
        thr = float(np.percentile(v_mag, mag_percentile))
        sel = v_mag >= thr
        if not np.any(sel):
            sel = np.ones(n_vertices, dtype=bool)
        w = v_mag[sel]  # (V_sel,)
        w_sum = float(w.sum()) or 1.0
        for d in range(n_depths):
            # Magnitude-weighted circular mean of relative phase.
            vec = np.sum(w * np.exp(1j * phase_rel[ci, sel, d])) / w_sum
            comp_depth_phase[ci, d] = float(np.angle(vec))
            comp_depth_mag[ci, d] = float(np.mean(mag[ci, sel, d]))
        comp_depth_lag_s[ci] = comp_depth_phase[ci] / omega[ci]

        r_val = float(spearmanr(depth_idx, comp_depth_lag_s[ci]).statistic)
        if not np.isfinite(r_val):
            r_val = 0.0
        spearman_r[ci] = r_val
        span = float(comp_depth_lag_s[ci, -1] - comp_depth_lag_s[ci, 0])
        spread = float(comp_depth_lag_s[ci].max() - comp_depth_lag_s[ci].min())
        lag_span_s[ci] = span
        lag_spread_s[ci] = spread

        if r_val >= lag_r_thresh and span >= lag_span_thresh_s:
            classification.append("bold_vascular_lag")
        elif r_val <= -lag_r_thresh and span <= -lag_span_thresh_s:
            classification.append("laminar_inverted")
        elif spread >= lag_span_thresh_s:
            classification.append("laminar_nonmonotonic")
        else:
            classification.append("non_bold_sync")

    return DepthPropagationResult(
        n_depths=n_depths,
        depth_fracs=fracs,
        vertex_phase_rel=phase_rel,
        vertex_phase_slope=phase_slope.astype(np.float32),
        vertex_lag_slope_s=lag_slope_s,
        comp_depth_phase=comp_depth_phase,
        comp_depth_lag_s=comp_depth_lag_s,
        comp_depth_mag=comp_depth_mag,
        spearman_r=spearman_r,
        lag_span_s=lag_span_s,
        lag_spread_s=lag_spread_s,
        classification=classification,
    )
