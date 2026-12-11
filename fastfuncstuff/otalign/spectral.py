"""SpectralOT geometry embeddings via cotangent Laplace-Beltrami eigenmodes.

Provides:
- :func:`cotangent_laplacian`: cotangent stiffness matrix ``L`` and lumped
  Voronoi/barycentric vertex areas ``mass`` for a triangular surface mesh.
- :func:`compute_laplace_beltrami_eigenmodes`: smooth geometric eigenmodes
  solving ``L phi = lambda M phi`` (exact dense ``plinalg.eigh`` on small
  meshes, shift-invert sparse ``eigsh`` on large meshes).
- :func:`spectral_distance_embedding`: low-rank heat-kernel / diffusion
  embedding ``Phi`` whose Euclidean distance approximates intrinsic surface
  geodesic/diffusion distance without materializing an ``N x N`` matrix.
- :func:`align_spectral_embeddings`: sign-flip- and subspace-rotation-invariant
  alignment of two subjects' spectral bases guided by functional features via
  orthogonal Procrustes (using :mod:`fastfuncstuff.policy_linalg`).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from fastfuncstuff import policy_linalg as plinalg


def cotangent_laplacian(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    clamp_cot: float = 0.0,
) -> tuple[sp.csc_matrix, np.ndarray]:
    """Cotangent Laplace-Beltrami stiffness matrix ``L`` and lumped area ``mass``.

    Parameters
    ----------
    vertices : np.ndarray
        ``(N, 3)`` vertex coordinates.
    faces : np.ndarray
        ``(F, 3)`` integer triangle indices.
    clamp_cot : float, default=0.0
        Lower clamp on half-cotangent weights. ``0.0`` clamps negative obtuse
        cotangents so ``L`` is guaranteed symmetric positive semi-definite even
        on irregular meshes; pass ``-np.inf`` for unclamped cotangents.

    Returns
    -------
    L : scipy.sparse.csc_matrix
        ``(N, N)`` symmetric positive semi-definite stiffness matrix.
    mass : np.ndarray
        ``(N,)`` positive lumped barycentric vertex areas (1/3 of incident
        triangle areas).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {v.shape}")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {f.shape}")
    n = v.shape[0]

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    safe_dbl = np.where(dbl_area > 1e-15, dbl_area, 1e-15)

    # cot(angle at vertex 0) = (v1 - v0) . (v2 - v0) / (2 * area) = (-e2 . e1) / dbl_area
    cot0 = np.einsum("ij,ij->i", v1 - v0, v2 - v0) / safe_dbl
    cot1 = np.einsum("ij,ij->i", v2 - v1, v0 - v1) / safe_dbl
    cot2 = np.einsum("ij,ij->i", v0 - v2, v1 - v2) / safe_dbl

    w0 = np.maximum(0.5 * cot0, clamp_cot)  # weight for edge (1, 2)
    w1 = np.maximum(0.5 * cot1, clamp_cot)  # weight for edge (2, 0)
    w2 = np.maximum(0.5 * cot2, clamp_cot)  # weight for edge (0, 1)

    i = np.concatenate([f[:, 1], f[:, 2], f[:, 2], f[:, 0], f[:, 0], f[:, 1]])
    j = np.concatenate([f[:, 2], f[:, 1], f[:, 0], f[:, 2], f[:, 1], f[:, 0]])
    w = np.concatenate([w0, w0, w1, w1, w2, w2])

    adj = sp.coo_matrix((w, (i, j)), shape=(n, n)).tocsc()
    diag = np.asarray(adj.sum(axis=1)).ravel()
    lap = sp.diags(diag, format="csc") - adj

    # Lumped barycentric mass: 1/3 of each incident triangle's area.
    tri_area = 0.5 * dbl_area
    mass = np.bincount(
        f.ravel(),
        weights=np.repeat(tri_area / 3.0, 3),
        minlength=n,
    ).astype(np.float64)
    # Guard isolated vertices so M^{-1/2} never divides by zero.
    pos = mass > 0
    floor = float(np.median(mass[pos])) * 1e-6 if np.any(pos) else 1.0
    mass = np.maximum(mass, max(floor, 1e-15))
    return lap, mass


def compute_laplace_beltrami_eigenmodes(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_modes: int = 32,
    *,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the first ``n_modes`` non-trivial Laplace-Beltrami eigenmodes.

    Solves ``L phi = lambda M phi`` where ``(L, M)`` is the cotangent Laplacian
    and lumped mass matrix. Drops the constant zero mode and returns
    ``(eigenvalues, eigenfunctions)`` sorted in ascending frequency order.

    Parameters
    ----------
    vertices : np.ndarray
        ``(N, 3)`` mesh vertices.
    faces : np.ndarray
        ``(F, 3)`` triangle indices.
    n_modes : int, default=32
        Number of non-trivial eigenmodes to compute (capped at ``N - 2``).
    device : torch.device, optional
        Compute device for dense ``plinalg.eigh`` on small meshes (``N <= 400``).

    Returns
    -------
    eigenvalues : np.ndarray
        ``(k,)`` positive eigenvalues in ascending order (float32).
    eigenfunctions : np.ndarray
        ``(N, k)`` M-orthonormal eigenfunctions (float32).
    """
    lap, mass = cotangent_laplacian(vertices, faces)
    n = lap.shape[0]
    k = min(int(n_modes), max(1, n - 2))
    inv_sqrt_m = 1.0 / np.sqrt(mass)

    if n <= 400:
        # Exact dense eigendecomposition of M^{-1/2} L M^{-1/2} via policy_linalg.
        d_inv = sp.diags(inv_sqrt_m, format="csc")
        norm_lap = (d_inv @ lap @ d_inv).toarray()
        norm_lap = 0.5 * (norm_lap + norm_lap.T)
        dev = device if device is not None else torch.device("cpu")
        t_lap = torch.as_tensor(norm_lap, dtype=torch.float64).to(dev)
        evals_t, evecs_t = plinalg.eigh(t_lap)
        evals = evals_t.cpu().numpy()
        evecs = evecs_t.cpu().numpy()
        # Skip the trivial constant mode (smallest eigenvalue ~ 0).
        evals = np.maximum(evals[1 : k + 1], 0.0)
        phi = inv_sqrt_m[:, None] * evecs[:, 1 : k + 1]
    else:
        # Sparse shift-invert generalized eigenproblem L phi = lambda M phi.
        m_mat = sp.diags(mass, format="csc")
        evals, evecs = spla.eigsh(
            lap,
            k=k + 1,
            M=m_mat,
            sigma=-1e-6,
            which="LM",
        )
        order = np.argsort(evals)
        evals = np.maximum(evals[order][1 : k + 1], 0.0)
        phi = evecs[:, order][:, 1 : k + 1]

    # Canonicalize sign per mode so the larger-magnitude tail is positive.
    max_idx = np.argmax(np.abs(phi), axis=0)
    signs = np.sign(phi[max_idx, np.arange(phi.shape[1])])
    signs = np.where(signs == 0, 1.0, signs)
    phi = phi * signs[None, :]
    return evals.astype(np.float32), phi.astype(np.float32)


def spectral_distance_embedding(
    eigenvalues: np.ndarray,
    eigenfunctions: np.ndarray,
    *,
    diffusion_time: float = 0.0,
    normalize: bool = True,
) -> np.ndarray:
    """Build low-rank geometric embedding ``Phi`` whose distances proxy geodesics.

    With ``diffusion_time > 0``, weights mode ``m`` by
    ``exp(-lambda_m * t / 2)`` (heat-kernel diffusion distance). With
    ``diffusion_time == 0`` (default), weights mode ``m`` by
    ``1 / sqrt(lambda_m)`` (biharmonic / commute-time distance proxy,
    scale-free across mesh sizes).
    """
    lam = np.asarray(eigenvalues, dtype=np.float64)
    phi = np.asarray(eigenfunctions, dtype=np.float64)
    if diffusion_time > 0.0:
        # Scale t relative to the first non-trivial eigenvalue so t=1 is
        # always a sensible global-to-mesoscale diffusion time.
        lam_scale = max(float(lam[0]), 1e-12)
        weights = np.exp(-0.5 * (lam / lam_scale) * float(diffusion_time))
    else:
        lam_safe = np.maximum(lam, max(float(lam[0]) * 1e-6, 1e-12))
        weights = 1.0 / np.sqrt(lam_safe)

    emb = phi * weights[None, :]
    if normalize:
        emb = emb - emb.mean(axis=0, keepdims=True)
        rms = float(np.sqrt(np.mean(np.sum(emb**2, axis=1))))
        if rms > 1e-12:
            emb = emb / rms
    return emb.astype(np.float32)


def _standardize_features(feat: torch.Tensor) -> torch.Tensor:
    f = feat - feat.mean(dim=0, keepdim=True)
    std = f.std(dim=0, keepdim=True).clamp_min(1e-8)
    return f / std


def align_spectral_embeddings(
    phi_s: np.ndarray | torch.Tensor,
    phi_t: np.ndarray | torch.Tensor,
    *,
    feat_s: np.ndarray | torch.Tensor | None = None,
    feat_t: np.ndarray | torch.Tensor | None = None,
    allow_rotation: bool = True,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sign-flip- and rotation-invariant alignment of two spectral bases.

    Laplace-Beltrami eigenfunctions are only defined up to per-mode sign flips
    (and orthogonal rotations within degenerate eigenspaces). When functional
    features ``(feat_s, feat_t)`` are provided, projects both subjects'
    functional profiles into their spectral bases and solves orthogonal
    Procrustes (or per-mode sign resolution when ``allow_rotation=False``)
    via :func:`fastfuncstuff.policy_linalg.svd`.

    Parameters
    ----------
    phi_s : array_like
        ``(N_s, k)`` source spectral embedding.
    phi_t : array_like
        ``(N_t, k)`` target spectral embedding.
    feat_s, feat_t : array_like, optional
        ``(N_s, T)`` and ``(N_t, T)`` shared-stimulus functional features.
    allow_rotation : bool, default=True
        If True, solve full orthogonal Procrustes ``R in O(k)`` (handles both
        sign flips and degenerate-subspace rotations). If False, resolve only
        per-mode sign flips ``R = diag(+-1)``.
    device : torch.device, optional
        Compute device for linear algebra.

    Returns
    -------
    phi_s_aligned : np.ndarray
        ``(N_s, k)`` source spectral embedding aligned to ``phi_t``.
    transform : np.ndarray
        ``(k, k)`` orthogonal matrix ``R`` such that ``phi_s_aligned = phi_s @ R``.
    """
    dev = device if device is not None else torch.device("cpu")
    ps = torch.as_tensor(phi_s, dtype=torch.float32).to(dev)
    pt = torch.as_tensor(phi_t, dtype=torch.float32).to(dev)
    if ps.ndim != 2 or pt.ndim != 2 or ps.shape[1] != pt.shape[1]:
        raise ValueError(
            f"phi_s and phi_t must be 2-D with equal mode counts, "
            f"got {tuple(ps.shape)} and {tuple(pt.shape)}"
        )
    k = ps.shape[1]

    if feat_s is not None and feat_t is not None:
        fs = _standardize_features(torch.as_tensor(feat_s, dtype=torch.float32).to(dev))
        ft = _standardize_features(torch.as_tensor(feat_t, dtype=torch.float32).to(dev))
        if fs.shape[0] != ps.shape[0] or ft.shape[0] != pt.shape[0]:
            raise ValueError("Feature row counts must match spectral embedding row counts")
        if fs.shape[1] != ft.shape[1]:
            raise ValueError(
                f"Feature column counts must match, got {fs.shape[1]} and {ft.shape[1]}"
            )
        # Orthonormalize columns while preserving each mode's sign (positive R diagonal).
        qs, rs = plinalg.qr(ps)
        qt, rt = plinalg.qr(pt)
        qs = qs * torch.where(torch.diag(rs) < 0, -1.0, 1.0).unsqueeze(0)
        qt = qt * torch.where(torch.diag(rt) < 0, -1.0, 1.0).unsqueeze(0)
        cs = qs.T @ fs  # (k, T)
        ct = qt.T @ ft  # (k, T)

        if allow_rotation:
            # Orthogonal Procrustes: minimize || R^T C_s - C_t ||_F -> max tr(R^T C_s C_t^T).
            cross = cs @ ct.T  # (k, k)
            u_mat, _, vh_mat = plinalg.svd(cross)
            r_mat = u_mat @ vh_mat
        else:
            dots = (cs * ct).sum(dim=1)
            signs = torch.where(dots < 0, -torch.ones_like(dots), torch.ones_like(dots))
            r_mat = torch.diag(signs)
    else:
        # Geometry-only sign canonicalization via third central moment (skewness).
        skew_s = ((ps - ps.mean(0, keepdim=True)) ** 3).mean(0)
        skew_t = ((pt - pt.mean(0, keepdim=True)) ** 3).mean(0)
        signs = torch.where(
            skew_s * skew_t < 0,
            -torch.ones(k, dtype=ps.dtype, device=dev),
            torch.ones(k, dtype=ps.dtype, device=dev),
        )
        r_mat = torch.diag(signs)

    aligned = ps @ r_mat
    return aligned.cpu().numpy(), r_mat.cpu().numpy()
