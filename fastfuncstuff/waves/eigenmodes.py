"""Cotangent Laplace-Beltrami operator and geometric eigenmodes on cortical meshes.

Builds the discrete weak cotangent stiffness matrix ``L`` and lumped mass matrix
``M`` directly from ``(vertices, faces)``, solves the generalized eigenproblem
``L phi_k = lambda_k M phi_k``, projects 4D surface timeseries onto the geometric
eigenmode basis, and computes the spatiotemporal dispersion relation ``P(k, omega)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.memory import estimate_chunk_size
from fastfuncstuff.surface.smooth import torch_csr
from fastfuncstuff.utils import cpu_if_mps


@dataclass
class CotangentLaplacian:
    """Sparse cotangent stiffness matrix ``L`` and lumped mass diagonal ``mass``.

    ``L`` is symmetric positive semi-definite (``L 1 = 0``), so the discrete
    Laplace-Beltrami operator is ``Delta_M = -M^{-1} L``.
    """

    stiffness: sp.csr_matrix  # (V, V) float64, symmetric PSD
    mass: np.ndarray  # (V,) float64, strictly positive lumped vertex areas
    n_vertices: int
    n_faces: int

    def to_torch_sparse(
        self,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(L_torch, mass, inv_mass)`` as PyTorch tensors on ``device``.

        Uses CSR format on backends where ``sparse_csr_mm`` runs natively
        (CUDA and CPU) and coalesced COO otherwise.
        """
        dev = torch.device(device) if isinstance(device, str) else device
        if cpu_if_mps(dev, "sparse_csr_mm") == dev:
            if dtype == torch.float32:
                L_torch = torch_csr(self.stiffness, dev)
            else:
                csr = self.stiffness.tocsr()
                # Move to device before casting if float64 is requested (MPS safety rule).
                values = torch.as_tensor(csr.data, dtype=torch.float32).to(dev).to(dtype)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="Sparse CSR tensor support is in beta"
                    )
                    warnings.filterwarnings(
                        "ignore", message="Sparse invariant checks are implicitly"
                    )
                    L_torch = torch.sparse_csr_tensor(
                        torch.as_tensor(csr.indptr, dtype=torch.int64, device=dev),
                        torch.as_tensor(csr.indices, dtype=torch.int64, device=dev),
                        values,
                        size=(self.n_vertices, self.n_vertices),
                        check_invariants=False,
                    )
        else:
            coo = self.stiffness.tocoo()
            indices = torch.as_tensor(np.vstack([coo.row, coo.col]), dtype=torch.int64, device=dev)
            # Move to device before casting if float64 is requested (MPS safety rule).
            values = torch.as_tensor(coo.data, dtype=torch.float32).to(dev).to(dtype)
            L_torch = torch.sparse_coo_tensor(
                indices, values, size=(self.n_vertices, self.n_vertices), device=dev, dtype=dtype
            ).coalesce()
        mass_t = torch.as_tensor(self.mass, dtype=torch.float32).to(dev).to(dtype)
        inv_mass_t = 1.0 / torch.clamp(mass_t, min=1e-12)
        return L_torch, mass_t, inv_mass_t


@dataclass
class EigenmodeBasis:
    """First ``K`` geometric eigenmodes of the Laplace-Beltrami operator."""

    eigenvalues: np.ndarray  # (K,) float64, ascending, lambda_0 ~ 0
    eigenvectors: np.ndarray  # (V, K) float64, M-orthonormal (Phi^T M Phi = I)
    mass: np.ndarray  # (V,) float64
    wavenumbers: np.ndarray  # (K,) float64, k_m = sqrt(max(lambda_m, 0))
    wavelengths: np.ndarray  # (K,) float64, 2*pi / k_m (inf for k_0 = 0)


@dataclass
class DispersionResult:
    """Spatiotemporal dispersion spectrum ``P(k, omega)`` in eigenmode-frequency space."""

    wavenumbers: np.ndarray  # (K,) rad / length-unit
    eigenvalues: np.ndarray  # (K,)
    freqs_hz: np.ndarray  # (F,) Hz
    omega_rad_s: np.ndarray  # (F,) rad / s
    power_kw: np.ndarray  # (K, F) power spectral density
    spatial_power: np.ndarray  # (K,) total power per eigenmode
    estimated_wave_speed: float  # ridge-fitted c = omega / k (length-unit / s)
    mode_coeffs: np.ndarray  # (K, T) modal timeseries


def build_cotangent_laplacian(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    mass_type: str = "voronoi",
) -> CotangentLaplacian:
    """Build the weak cotangent stiffness matrix ``L`` and lumped mass ``M``.

    Parameters
    ----------
    vertices : (V, 3) array
        Mesh vertex coordinates.
    faces : (F, 3) integer array
        Triangle vertex indices.
    mass_type : {"voronoi", "barycentric"}
        Lumped area weighting. ``"voronoi"`` uses Meyer et al. (2003) mixed
        Voronoi area (exact on acute triangles, strictly positive on obtuse
        triangles); ``"barycentric"`` assigns one-third of each incident face.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    n_verts = verts.shape[0]
    n_faces = tris.shape[0]

    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    # Edge vectors opposite v0, v1, v2 respectively.
    e0 = v2 - v1  # opposite v0
    e1 = v0 - v2  # opposite v1
    e2 = v1 - v0  # opposite v2

    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    safe_dbl = np.maximum(dbl_area, 1e-18)
    face_area = 0.5 * dbl_area

    # Cotangents at corners 0, 1, 2: cot(angle_i) = (u . w) / ||u x w||
    dot0 = np.einsum("ij,ij->i", v1 - v0, v2 - v0)
    dot1 = np.einsum("ij,ij->i", v2 - v1, v0 - v1)
    dot2 = np.einsum("ij,ij->i", v0 - v2, v1 - v2)

    cot0 = dot0 / safe_dbl
    cot1 = dot1 / safe_dbl
    cot2 = dot2 / safe_dbl

    # Half-cotangent weights for each opposite edge.
    w0 = 0.5 * cot0  # edge (v1, v2)
    w1 = 0.5 * cot1  # edge (v2, v0)
    w2 = 0.5 * cot2  # edge (v0, v1)

    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    rows = np.concatenate([i1, i2, i2, i0, i0, i1])
    cols = np.concatenate([i2, i1, i0, i2, i1, i0])
    vals = np.concatenate([-w0, -w0, -w1, -w1, -w2, -w2])

    L = sp.coo_matrix((vals, (rows, cols)), shape=(n_verts, n_verts)).tocsr()
    L.sum_duplicates()
    # Set diagonal so each row sums to zero (L 1 = 0).
    diag = -np.asarray(L.sum(axis=1)).ravel()
    L = L + sp.diags(diag, format="csr")
    # Symmetrize explicitly against floating-point asymmetry.
    L = (0.5 * (L + L.T)).tocsr()

    if mass_type == "barycentric":
        mass = np.bincount(
            tris.ravel(),
            weights=np.repeat(face_area / 3.0, 3),
            minlength=n_verts,
        ).astype(np.float64)
    elif mass_type == "voronoi":
        l0_sq = np.einsum("ij,ij->i", e0, e0)
        l1_sq = np.einsum("ij,ij->i", e1, e1)
        l2_sq = np.einsum("ij,ij->i", e2, e2)

        obtuse0 = dot0 < 0.0
        obtuse1 = dot1 < 0.0
        obtuse2 = dot2 < 0.0
        any_obtuse = obtuse0 | obtuse1 | obtuse2

        a0 = np.where(
            any_obtuse,
            np.where(obtuse0, 0.5 * face_area, 0.25 * face_area),
            0.125 * (l2_sq * cot1 + l1_sq * cot2),
        )
        a1 = np.where(
            any_obtuse,
            np.where(obtuse1, 0.5 * face_area, 0.25 * face_area),
            0.125 * (l0_sq * cot2 + l2_sq * cot0),
        )
        a2 = np.where(
            any_obtuse,
            np.where(obtuse2, 0.5 * face_area, 0.25 * face_area),
            0.125 * (l1_sq * cot0 + l0_sq * cot1),
        )

        mass = np.zeros(n_verts, dtype=np.float64)
        np.add.at(mass, i0, a0)
        np.add.at(mass, i1, a1)
        np.add.at(mass, i2, a2)
    else:
        raise ValueError(f"unknown mass_type {mass_type!r}; expected 'voronoi' or 'barycentric'")

    # Guard isolated vertices (if any) from zero mass.
    pos = mass > 0.0
    fallback = float(np.median(mass[pos])) if np.any(pos) else 1.0
    mass = np.where(mass > 1e-18, mass, fallback)

    return CotangentLaplacian(stiffness=L, mass=mass, n_vertices=n_verts, n_faces=n_faces)


def _canonicalize_eigenpairs(
    evals: np.ndarray,
    evecs: np.ndarray,
    mass: np.ndarray,
) -> EigenmodeBasis:
    """Sort ascending, enforce M-orthonormality, and fix deterministic signs."""
    order = np.argsort(evals)
    evals = np.maximum(np.asarray(evals[order], dtype=np.float64), 0.0)
    evecs = np.asarray(evecs[:, order], dtype=np.float64)

    # Normalize each column under the M inner product: phi^T M phi = 1.
    norms = np.sqrt(np.maximum(np.einsum("vi,v,vi->i", evecs, mass, evecs), 1e-24))
    evecs = evecs / norms[None, :]

    # Deterministic sign: largest-magnitude entry positive.
    max_idx = np.argmax(np.abs(evecs), axis=0)
    signs = np.sign(evecs[max_idx, np.arange(evecs.shape[1])])
    signs[signs == 0.0] = 1.0
    evecs = evecs * signs[None, :]

    wavenumbers = np.sqrt(evals)
    with np.errstate(divide="ignore"):
        wavelengths = np.where(wavenumbers > 1e-10, 2.0 * np.pi / wavenumbers, np.inf)

    return EigenmodeBasis(
        eigenvalues=evals,
        eigenvectors=evecs,
        mass=mass.copy(),
        wavenumbers=wavenumbers,
        wavelengths=wavelengths,
    )


def compute_geometric_eigenmodes(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_modes: int = 50,
    *,
    laplacian: CotangentLaplacian | None = None,
    device: torch.device | None = None,
    method: str = "auto",
    tol: float = 1e-6,
) -> EigenmodeBasis:
    """Solve ``L phi_k = lambda_k M phi_k`` for the first ``n_modes`` eigenmodes.

    Parameters
    ----------
    vertices : (V, 3) array
        Mesh vertex coordinates.
    faces : (F, 3) integer array
        Mesh triangles.
    n_modes : int
        Number of lowest-frequency geometric eigenmodes to compute.
    laplacian : CotangentLaplacian, optional
        Precomputed operator; built from ``(vertices, faces)`` if omitted.
    device : torch.device, optional
        Compute device for dense / LOBPCG solves. Defaults to CPU.
    method : {"auto", "dense", "arpack", "lobpcg"}
        Eigensolver backend. ``"auto"`` uses ``plinalg.eigh`` on small meshes
        (``V <= 512``), LOBPCG on CUDA for larger meshes (with ARPACK fallback),
        and shift-invert SciPy ARPACK on CPU.
    tol : float
        Convergence tolerance for iterative solvers.
    """
    lap = laplacian if laplacian is not None else build_cotangent_laplacian(vertices, faces)
    n_verts = lap.n_vertices
    k = int(min(max(1, n_modes), n_verts - 1 if n_verts > 1 else 1))
    dev = device if device is not None else torch.device("cpu")

    chosen = method
    if chosen == "auto":
        if n_verts <= 512:
            chosen = "dense"
        elif dev.type == "cuda":
            chosen = "lobpcg"
        else:
            chosen = "arpack"

    inv_sqrt_m = 1.0 / np.sqrt(lap.mass)

    if chosen == "dense":
        # Symmetric normalized Laplacian: M^{-1/2} L M^{-1/2}
        d_inv = sp.diags(inv_sqrt_m, format="csr")
        L_norm = (d_inv @ lap.stiffness @ d_inv).toarray()
        L_norm = 0.5 * (L_norm + L_norm.T)
        t_mat = torch.as_tensor(L_norm, dtype=torch.float32).to(dev).to(torch.float64)
        evals_t, evecs_t = plinalg.eigh(t_mat)
        evals = evals_t[:k].detach().cpu().numpy()
        psi = evecs_t[:, :k].detach().cpu().numpy()
        evecs = psi * inv_sqrt_m[:, None]
        return _canonicalize_eigenpairs(evals, evecs, lap.mass)

    if chosen == "lobpcg":
        try:
            d_inv = sp.diags(inv_sqrt_m, format="csr")
            L_norm_sp = (d_inv @ lap.stiffness @ d_inv).tocsr()
            L_t = torch_csr(L_norm_sp, dev)
            gen = torch.Generator(device="cpu").manual_seed(0)
            x0 = torch.randn((n_verts, k), dtype=torch.float32, generator=gen).to(dev)
            evals_t, psi_t = torch.lobpcg(L_t, k=k, X=x0, largest=False, tol=tol, niter=500)
            evals = evals_t.detach().cpu().numpy().astype(np.float64)
            evecs = psi_t.detach().cpu().numpy().astype(np.float64) * inv_sqrt_m[:, None]
            return _canonicalize_eigenpairs(evals, evecs, lap.mass)
        except RuntimeError:
            chosen = "arpack"

    if chosen == "arpack":
        M_mat = sp.diags(lap.mass, format="csc")
        L_csc = lap.stiffness.tocsc()
        # Scale-invariant shift: 4*pi / Area ~ 1/R^2 matches the first non-zero eigenvalue
        # scale on both unit spheres and mm-scale cortical meshes, keeping the shifted-inverted
        # dynamic range modest so ARPACK resolves degenerate eigenspaces cleanly.
        area_scale = 4.0 * np.pi / max(float(np.sum(lap.mass)), 1e-12)
        sigma = -0.5 * area_scale
        k_ask = min(n_verts - 2, max(k + 8, int(1.25 * k))) if n_verts > k + 2 else k
        ncv = min(n_verts, max(2 * k_ask + 1, k_ask + 32))
        v0 = np.random.default_rng(0).standard_normal(n_verts)
        evals, evecs = spla.eigsh(
            L_csc,
            k=k_ask,
            M=M_mat,
            sigma=sigma,
            which="LM",
            ncv=ncv,
            v0=v0,
            tol=tol,
        )
        order = np.argsort(evals)[:k]
        return _canonicalize_eigenpairs(evals[order], evecs[:, order], lap.mass)

    raise ValueError(f"unknown method {method!r}; expected 'auto', 'dense', 'arpack', or 'lobpcg'")


def project_eigenmodes(
    timeseries: np.ndarray | torch.Tensor,
    basis: EigenmodeBasis,
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    """Project 4D surface timeseries ``(V, T)`` onto geometric eigenmodes.

    Uses the mass-weighted inner product ``A = Phi^T M X`` of shape ``(K, T)``.
    """
    dev = device if device is not None else torch.device("cpu")
    ts = torch.as_tensor(timeseries, dtype=torch.float32)
    if ts.ndim == 1:
        ts = ts[:, None]
    n_verts, n_time = ts.shape
    n_modes = basis.eigenvectors.shape[1]
    if n_verts != basis.eigenvectors.shape[0]:
        raise ValueError(
            f"timeseries has {n_verts} vertices, basis has {basis.eigenvectors.shape[0]}"
        )

    phi_m = torch.as_tensor(
        (basis.eigenvectors * basis.mass[:, None]).astype(np.float32),
        dtype=torch.float32,
        device=dev,
    )  # (V, K)

    chunk = estimate_chunk_size(
        n_voxels=n_verts,
        n_timepoints=n_time,
        n_regressors=n_modes,
        device=dev,
        operation="glm",
        empty_cache=False,
    )
    out = torch.zeros((n_modes, n_time), dtype=torch.float32, device=dev)
    for start in range(0, n_verts, chunk):
        end = min(start + chunk, n_verts)
        x_blk = ts[start:end].to(dev)
        out = out + phi_m[start:end].T @ x_blk

    res = out.detach().cpu().numpy()
    return res[:, 0] if np.ndim(timeseries) == 1 else res


def reconstruct_from_eigenmodes(
    coeffs: np.ndarray | torch.Tensor,
    basis: EigenmodeBasis,
    n_modes: int | None = None,
    *,
    device: torch.device | None = None,
) -> np.ndarray:
    """Reconstruct surface timeseries ``(V, T)`` from modal coefficients ``(K, T)``."""
    dev = device if device is not None else torch.device("cpu")
    a = torch.as_tensor(coeffs, dtype=torch.float32, device=dev)
    squeeze = a.ndim == 1
    if squeeze:
        a = a[:, None]
    k_use = a.shape[0] if n_modes is None else min(int(n_modes), a.shape[0])
    phi = torch.as_tensor(
        basis.eigenvectors[:, :k_use].astype(np.float32), dtype=torch.float32, device=dev
    )
    recon = (phi @ a[:k_use]).detach().cpu().numpy()
    return recon[:, 0] if squeeze else recon


def compute_mode_r2_curve(
    timeseries: np.ndarray | torch.Tensor,
    basis: EigenmodeBasis,
    mode_counts: np.ndarray | list[int] | None = None,
    *,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mass-weighted variance explained ``R^2(K)`` as a function of mode count ``K``.

    Because the eigenmodes are ``M``-orthonormal, the cumulative ``M``-weighted
    energy captured by the first ``K`` modes equals ``sum_{m<K} ||a_m||_2^2``.
    """
    dev = device if device is not None else torch.device("cpu")
    ts = torch.as_tensor(timeseries, dtype=torch.float32)
    if ts.ndim == 1:
        ts = ts[:, None]
    ts_centered = ts - ts.mean(dim=1, keepdim=True)
    coeffs = project_eigenmodes(ts_centered, basis, device=dev)

    mass = basis.mass.astype(np.float64)
    ts_np = ts_centered.detach().cpu().numpy().astype(np.float64)
    total_energy = float(np.sum(mass[:, None] * (ts_np**2)))
    mode_energy = np.sum(coeffs.astype(np.float64) ** 2, axis=1)
    cum_energy = np.cumsum(mode_energy)

    k_max = basis.eigenvectors.shape[1]
    if mode_counts is None:
        counts = np.arange(1, k_max + 1, dtype=np.int64)
    else:
        counts = np.asarray(mode_counts, dtype=np.int64)
        counts = np.clip(counts, 1, k_max)

    if total_energy <= 1e-24:
        return counts, np.zeros_like(counts, dtype=np.float64)
    r2 = np.clip(cum_energy[counts - 1] / total_energy, 0.0, 1.0)
    return counts, r2


def compute_dispersion_relation(
    timeseries: np.ndarray | torch.Tensor,
    basis: EigenmodeBasis,
    tr: float,
    *,
    detrend: bool = True,
    window: str = "hann",
    device: torch.device | None = None,
) -> DispersionResult:
    """Compute spatiotemporal dispersion spectrum ``P(k, omega)`` and ridge speed.

    Projects ``timeseries`` ``(V, T)`` onto ``basis``, applies a temporal FFT per
    eigenmode on ``device``, and estimates the dominant linear wave speed
    ``c = omega / k`` from the power-weighted dispersion ridge.
    """
    if tr <= 0.0:
        raise ValueError(f"tr must be positive, got {tr}")
    dev = device if device is not None else torch.device("cpu")

    coeffs = project_eigenmodes(timeseries, basis, device=dev)  # (K, T)
    a = torch.as_tensor(coeffs, dtype=torch.float32, device=dev)
    k_modes, n_time = a.shape

    if detrend:
        a = a - a.mean(dim=1, keepdim=True)
    if window == "hann" and n_time > 1:
        win = torch.hann_window(n_time, periodic=False, dtype=torch.float32, device=dev)
        a_win = a * win[None, :]
        win_norm = float(torch.sum(win**2).item())
    else:
        a_win = a
        win_norm = float(n_time)

    spec = torch.fft.rfft(a_win, dim=1)
    power_kw = (spec.real**2 + spec.imag**2) / max(win_norm, 1.0)
    power_np = power_kw.detach().cpu().numpy().astype(np.float64)

    freqs_hz = np.fft.rfftfreq(n_time, d=float(tr))
    omega_rad_s = 2.0 * np.pi * freqs_hz
    spatial_power = power_np.sum(axis=1)

    # Ridge-estimated wave speed c = omega / k over non-DC spatial & temporal bins.
    k_mask = basis.wavenumbers > 1e-8
    w_mask = omega_rad_s > 1e-8
    if np.any(k_mask) and np.any(w_mask):
        k_sub = basis.wavenumbers[k_mask]
        w_sub = omega_rad_s[w_mask]
        p_sub = power_np[np.ix_(k_mask, w_mask)]
        # Peak temporal frequency per eigenmode weighted by its peak power.
        peak_f_idx = np.argmax(p_sub, axis=1)
        peak_omega = w_sub[peak_f_idx]
        peak_power = p_sub[np.arange(len(k_sub)), peak_f_idx]
        denom = float(np.sum(peak_power * (k_sub**2)))
        if denom > 1e-24:
            est_c = float(np.sum(peak_power * k_sub * peak_omega) / denom)
        else:
            est_c = 0.0
    else:
        est_c = 0.0

    return DispersionResult(
        wavenumbers=basis.wavenumbers.copy(),
        eigenvalues=basis.eigenvalues.copy(),
        freqs_hz=freqs_hz,
        omega_rad_s=omega_rad_s,
        power_kw=power_np,
        spatial_power=spatial_power,
        estimated_wave_speed=est_c,
        mode_coeffs=coeffs,
    )
