"""Spatiotemporal Hilbert phase flow and Helmholtz-Hodge decomposition on curved meshes.

Implements GPU-accelerated FFT Hilbert phase extraction, Discrete Exterior
Calculus (DEC) tangent-space wrapped phase gradients, exact variational
Helmholtz-Hodge decomposition (Polthier & Preuss 2003) into curl-free
(sources/sinks), divergence-free (rotational spirals/vortices), and harmonic
components, plus topological vortex detection, Kuramoto synchrony, and
traveling-wave directionality.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from fastfuncstuff.memory import estimate_chunk_size
from fastfuncstuff.waves.eigenmodes import CotangentLaplacian, build_cotangent_laplacian


@dataclass
class VortexEvent:
    """Detected phase singularity (spiral vortex core) on a mesh face."""

    time_index: int
    face_index: int
    position: np.ndarray  # (3,) face centroid
    chirality: int  # +1 (CCW) or -1 (CW)


@dataclass
class HelmholtzResult:
    """Helmholtz-Hodge decomposition and wave-order summary on a cortical mesh."""

    # Per-face tangent vector fields, shape (F, 3) or (F, 3, T)
    velocity: np.ndarray
    curl_free: np.ndarray  # grad(phi), irrotational (sources / sinks)
    div_free: np.ndarray  # n x grad(psi), solenoidal (spirals / vortices)
    harmonic: np.ndarray  # residual harmonic field

    # Per-vertex potentials and scalar divergence / curl, shape (V,) or (V, T)
    scalar_potential: np.ndarray  # phi
    vector_potential: np.ndarray  # psi
    divergence: np.ndarray  # > 0 source, < 0 sink
    curl: np.ndarray  # scalar vorticity (+ CCW, - CW)

    # Integrated energies over time, shape (T,) (or scalar-length-1 for static)
    energy_total: np.ndarray
    energy_curl_free: np.ndarray
    energy_div_free: np.ndarray
    energy_harmonic: np.ndarray

    # Wave order & critical points (populated by analyze_wave_flow; optional for static HHD)
    kuramoto_r: np.ndarray | None = None  # (T,) synchrony R(t) in [0, 1]
    pgd: np.ndarray | None = None  # (T,) phase gradient directionality in [0, 1]
    vortices: list[VortexEvent] | None = None
    vortex_counts: np.ndarray | None = None  # (T,) number of phase singularities per frame
    source_vertices: list[np.ndarray] | None = None
    sink_vertices: list[np.ndarray] | None = None


@dataclass
class _FaceGeometry:
    """Precomputed per-face normals, areas, and piecewise-linear gradient basis vectors."""

    faces: np.ndarray  # (F, 3) int64
    normals: np.ndarray  # (F, 3) float64 unit outward normals
    areas: np.ndarray  # (F,) float64
    centroids: np.ndarray  # (F, 3) float64
    g0: np.ndarray  # (F, 3) grad of barycentric hat function for corner 0
    g1: np.ndarray  # (F, 3) grad of barycentric hat function for corner 1
    g2: np.ndarray  # (F, 3) grad of barycentric hat function for corner 2


def _build_face_geometry(vertices: np.ndarray, faces: np.ndarray) -> _FaceGeometry:
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    raw_n = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(raw_n, axis=1)
    safe_dbl = np.maximum(dbl_area, 1e-18)
    normals = raw_n / safe_dbl[:, None]
    areas = 0.5 * dbl_area
    centroids = (v0 + v1 + v2) / 3.0

    # Opposite edges: e0 opposite v0, e1 opposite v1, e2 opposite v2.
    e0 = v2 - v1
    e1 = v0 - v2
    e2 = v1 - v0

    inv_2a = 1.0 / safe_dbl[:, None]
    g0 = np.cross(normals, e0) * inv_2a
    g1 = np.cross(normals, e1) * inv_2a
    g2 = np.cross(normals, e2) * inv_2a
    return _FaceGeometry(tris, normals, areas, centroids, g0, g1, g2)


def _wrap_angle(diff: np.ndarray) -> np.ndarray:
    """Wrap angle differences to (-pi, pi] via atan2(sin, cos)."""
    return np.arctan2(np.sin(diff), np.cos(diff))


def hilbert_phase(
    timeseries: np.ndarray | torch.Tensor,
    *,
    device: torch.device | None = None,
    detrend: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute instantaneous Hilbert phase and amplitude via GPU/CPU FFT.

    Parameters
    ----------
    timeseries : (V, T) array or tensor
        Per-vertex real timeseries.
    device : torch.device, optional
        Compute device for FFT. Defaults to CPU.
    detrend : bool, default True
        Remove per-vertex temporal mean before Hilbert transform.

    Returns
    -------
    phase : (V, T) float32 ndarray in (-pi, pi]
    amplitude : (V, T) float32 ndarray >= 0
    """
    dev = device if device is not None else torch.device("cpu")
    ts = torch.as_tensor(timeseries, dtype=torch.float32)
    if ts.ndim != 2:
        raise ValueError(f"expected 2D (V, T) timeseries, got shape {tuple(ts.shape)}")
    n_verts, n_time = ts.shape

    # Standard Marple (1999) analytic-signal frequency multiplier.
    h = torch.zeros(n_time, dtype=torch.float32, device=dev)
    if n_time > 0:
        h[0] = 1.0
        if n_time % 2 == 0:
            h[1 : n_time // 2] = 2.0
            h[n_time // 2] = 1.0
        else:
            h[1 : (n_time + 1) // 2] = 2.0

    chunk = estimate_chunk_size(
        n_voxels=n_verts,
        n_timepoints=n_time,
        n_regressors=4,
        device=dev,
        operation="glm",
        empty_cache=False,
    )
    phase_out = np.empty((n_verts, n_time), dtype=np.float32)
    amp_out = np.empty((n_verts, n_time), dtype=np.float32)

    for start in range(0, n_verts, chunk):
        end = min(start + chunk, n_verts)
        x = ts[start:end].to(dev)
        if detrend:
            x = x - x.mean(dim=1, keepdim=True)
        xf = torch.fft.fft(x, dim=1)
        analytic = torch.fft.ifft(xf * h[None, :], dim=1)
        phase_out[start:end] = torch.angle(analytic).detach().cpu().numpy()
        amp_out[start:end] = torch.abs(analytic).detach().cpu().numpy()

    return phase_out, amp_out


def face_gradient(
    scalar: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    geom: _FaceGeometry | None = None,
) -> np.ndarray:
    """Piecewise-constant tangent gradient ``grad(u)`` on each triangle face.

    Parameters
    ----------
    scalar : (V,) or (V, T) array
        Vertex scalar field(s).

    Returns
    -------
    grad : (F, 3) or (F, 3, T) float64 array
    """
    fg = geom if geom is not None else _build_face_geometry(vertices, faces)
    u = np.asarray(scalar, dtype=np.float64)
    i0, i1, i2 = fg.faces[:, 0], fg.faces[:, 1], fg.faces[:, 2]
    if u.ndim == 1:
        return u[i0, None] * fg.g0 + u[i1, None] * fg.g1 + u[i2, None] * fg.g2
    return (
        fg.g0[:, :, None] * u[i0, None, :]
        + fg.g1[:, :, None] * u[i1, None, :]
        + fg.g2[:, :, None] * u[i2, None, :]
    )


def face_cogradient(
    scalar: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    geom: _FaceGeometry | None = None,
) -> np.ndarray:
    """Rotated tangent gradient ``n_f x grad(psi)`` (divergence-free field) on faces."""
    fg = geom if geom is not None else _build_face_geometry(vertices, faces)
    grad = face_gradient(scalar, vertices, faces, geom=fg)
    if grad.ndim == 2:
        return np.cross(fg.normals, grad)
    return np.cross(fg.normals[:, :, None], grad, axis=1)


def compute_phase_velocity(
    phase: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    tr: float = 1.0,
    *,
    eps: float = 1e-6,
    geom: _FaceGeometry | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute wrapped tangent phase gradient, propagation velocity, and face winding numbers.

    For a traveling wave ``cos(k . x - omega t)`` or ``cos(omega t - k . x)``,
    the instantaneous phase velocity
    ``v = -omega_f * grad(theta) / (||grad(theta)||^2 + eps)``
    points in the exact direction of wave propagation with speed ``|omega| / ||k||``.

    Parameters
    ----------
    phase : (V, T) array
        Instantaneous phase in radians.
    vertices : (V, 3) array
    faces : (F, 3) array
    tr : float
        Sampling interval in seconds.

    Returns
    -------
    velocity : (F, 3, T) float64
        Instantaneous wave propagation velocity on each face.
    phase_grad : (F, 3, T) float64
        Circularly unwrapped tangent phase gradient ``grad(theta)``.
    winding : (F, T) int8
        Topological winding number around each face in ``{-1, 0, +1}``.
    """
    fg = geom if geom is not None else _build_face_geometry(vertices, faces)
    th = np.asarray(phase, dtype=np.float64)
    if th.ndim == 1:
        th = th[:, None]
    n_time = th.shape[1]
    i0, i1, i2 = fg.faces[:, 0], fg.faces[:, 1], fg.faces[:, 2]

    th0, th1, th2 = th[i0], th[i1], th[i2]  # (F, T)
    d10 = _wrap_angle(th1 - th0)
    d21 = _wrap_angle(th2 - th1)
    d02 = _wrap_angle(th0 - th2)

    # Winding number around oriented face (0 -> 1 -> 2 -> 0)
    winding = np.rint((d10 + d21 + d02) / (2.0 * np.pi)).astype(np.int8)

    # Symmetrized circular tangent gradient (exact on non-singular faces).
    d20 = -d02
    t1 = fg.g1[:, :, None] * d10[:, None, :] + fg.g2[:, :, None] * d20[:, None, :]
    t2 = fg.g2[:, :, None] * d21[:, None, :] - fg.g0[:, :, None] * d10[:, None, :]
    t3 = -fg.g0[:, :, None] * d20[:, None, :] - fg.g1[:, :, None] * d21[:, None, :]
    phase_grad = (t1 + t2 + t3) / 3.0  # (F, 3, T)

    if n_time >= 2:
        # Instantaneous angular frequency d(theta)/dt via wrapped differences.
        omega_v = np.empty_like(th)
        if n_time >= 3:
            omega_v[:, 1:-1] = (
                _wrap_angle(th[:, 2:] - th[:, 1:-1]) + _wrap_angle(th[:, 1:-1] - th[:, :-2])
            ) / (2.0 * tr)
        omega_v[:, 0] = _wrap_angle(th[:, 1] - th[:, 0]) / tr
        omega_v[:, -1] = _wrap_angle(th[:, -1] - th[:, -2]) / tr
        omega_f = (omega_v[i0] + omega_v[i1] + omega_v[i2]) / 3.0  # (F, T)
    else:
        omega_f = np.ones((fg.faces.shape[0], 1), dtype=np.float64)

    grad_norm_sq = np.sum(phase_grad**2, axis=1)  # (F, T)
    scale = -omega_f / (grad_norm_sq + eps)
    velocity = phase_grad * scale[:, None, :]
    return velocity, phase_grad, winding


def _assemble_weak_div_rhs(
    vec: np.ndarray,
    fg: _FaceGeometry,
    n_verts: int,
) -> np.ndarray:
    """Compute ``b[i] = sum_{f ni i} A_f <g_{f, corner(i)}, v_f>`` for ``(F, 3, T)``."""
    n_time = vec.shape[2]
    i0, i1, i2 = fg.faces[:, 0], fg.faces[:, 1], fg.faces[:, 2]
    area = fg.areas[:, None]  # (F, 1)

    c0 = np.einsum("fd,fdt->ft", fg.g0, vec) * area
    c1 = np.einsum("fd,fdt->ft", fg.g1, vec) * area
    c2 = np.einsum("fd,fdt->ft", fg.g2, vec) * area

    rhs = np.zeros((n_verts, n_time), dtype=np.float64)
    np.add.at(rhs, i0, c0)
    np.add.at(rhs, i1, c1)
    np.add.at(rhs, i2, c2)
    return rhs


def helmholtz_hodge_decompose(
    vector_field: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    laplacian: CotangentLaplacian | None = None,
    reg: float = 1e-10,
    geom: _FaceGeometry | None = None,
) -> HelmholtzResult:
    """Exact discrete Helmholtz-Hodge decomposition of a tangent vector field on a mesh.

    Decomposes a piecewise-constant face vector field ``v`` of shape ``(F, 3)``
    or ``(F, 3, T)`` into mutually ``L^2``-orthogonal components:
    ``v = grad(phi) + (n x grad(psi)) + v_harmonic``.

    Solves the sparse Poisson systems ``L phi = G^T A v`` and
    ``L psi = (J G)^T A v`` using a single sparse LU factorization of the
    cotangent stiffness matrix ``L``.
    """
    fg = geom if geom is not None else _build_face_geometry(vertices, faces)
    lap = laplacian if laplacian is not None else build_cotangent_laplacian(vertices, faces)
    n_verts = lap.n_vertices

    v_in = np.asarray(vector_field, dtype=np.float64)
    is_static = v_in.ndim == 2
    v = v_in[:, :, None] if is_static else v_in.copy()
    if v.shape[0] != fg.faces.shape[0] or v.shape[1] != 3:
        raise ValueError(
            f"expected vector_field of shape ({fg.faces.shape[0]}, 3[, T]), got {v_in.shape}"
        )

    # Project onto face tangent planes.
    normal_comp = np.einsum("fd,fdt->ft", fg.normals, v)
    v = v - fg.normals[:, :, None] * normal_comp[:, None, :]

    # Weak divergence RHS for phi and rotated-divergence RHS for psi.
    b_phi = _assemble_weak_div_rhs(v, fg, n_verts)
    n_cross_v = np.cross(fg.normals[:, :, None], v, axis=1)
    b_psi = -_assemble_weak_div_rhs(n_cross_v, fg, n_verts)

    # Factorize regularized cotangent Laplacian once for all timepoints & both potentials.
    L_reg = (lap.stiffness + reg * sp.diags(lap.mass, format="csc")).tocsc()
    solver = spla.splu(L_reg)

    n_time = v.shape[2]
    rhs_both = np.concatenate([b_phi, b_psi], axis=1)  # (V, 2*T)
    sol_both = solver.solve(rhs_both)
    phi = sol_both[:, :n_time]
    psi = sol_both[:, n_time:]

    # Remove M-weighted spatial mean (gauge fix).
    mass = lap.mass[:, None]
    total_mass = float(np.sum(lap.mass))
    phi = phi - np.sum(mass * phi, axis=0, keepdims=True) / total_mass
    psi = psi - np.sum(mass * psi, axis=0, keepdims=True) / total_mass

    curl_free = face_gradient(phi, vertices, faces, geom=fg)
    div_free = face_cogradient(psi, vertices, faces, geom=fg)
    harmonic = v - curl_free - div_free

    # Integrated L^2 energies per frame.
    area = fg.areas[:, None]
    e_tot = np.sum(area * np.sum(v**2, axis=1), axis=0)
    e_cf = np.sum(area * np.sum(curl_free**2, axis=1), axis=0)
    e_df = np.sum(area * np.sum(div_free**2, axis=1), axis=0)
    e_harm = np.sum(area * np.sum(harmonic**2, axis=1), axis=0)

    # Pointwise divergence (>0 source, <0 sink) and vorticity (+ CCW, - CW).
    divergence = -b_phi / mass
    curl = -b_psi / mass

    if is_static:
        return HelmholtzResult(
            velocity=v[:, :, 0],
            curl_free=curl_free[:, :, 0],
            div_free=div_free[:, :, 0],
            harmonic=harmonic[:, :, 0],
            scalar_potential=phi[:, 0],
            vector_potential=psi[:, 0],
            divergence=divergence[:, 0],
            curl=curl[:, 0],
            energy_total=e_tot,
            energy_curl_free=e_cf,
            energy_div_free=e_df,
            energy_harmonic=e_harm,
        )

    return HelmholtzResult(
        velocity=v,
        curl_free=curl_free,
        div_free=div_free,
        harmonic=harmonic,
        scalar_potential=phi,
        vector_potential=psi,
        divergence=divergence,
        curl=curl,
        energy_total=e_tot,
        energy_curl_free=e_cf,
        energy_div_free=e_df,
        energy_harmonic=e_harm,
    )


def detect_critical_points(
    winding: np.ndarray,
    divergence: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    div_z_thresh: float = 2.0,
) -> tuple[list[VortexEvent], np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Detect phase singularities (spiral vortices) and divergence sources/sinks.

    Parameters
    ----------
    winding : (F, T) int array
        Face winding numbers in ``{-1, 0, +1}``.
    divergence : (V, T) float array
        Vertex divergence (>0 source, <0 sink).
    vertices : (V, 3) array
    faces : (F, 3) array
    div_z_thresh : float
        Z-score threshold for flagging strong sources/sinks per frame.

    Returns
    -------
    vortices : list[VortexEvent]
    vortex_counts : (T,) int64 array
    source_vertices : list of 1D int arrays, one per timepoint
    sink_vertices : list of 1D int arrays, one per timepoint
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    centroids = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0

    w = np.atleast_2d(winding)
    if w.shape[0] != tris.shape[0]:
        w = w.T
    div = np.atleast_2d(divergence)
    if div.shape[0] != verts.shape[0]:
        div = div.T

    n_time = w.shape[1]
    vortices: list[VortexEvent] = []
    vortex_counts = np.zeros(n_time, dtype=np.int64)
    sources: list[np.ndarray] = []
    sinks: list[np.ndarray] = []

    for t in range(n_time):
        nz = np.flatnonzero(w[:, t] != 0)
        vortex_counts[t] = nz.size
        for f_idx in nz:
            vortices.append(
                VortexEvent(
                    time_index=t,
                    face_index=int(f_idx),
                    position=centroids[f_idx].copy(),
                    chirality=int(np.sign(w[f_idx, t])),
                )
            )

        d_t = div[:, t]
        std = float(np.std(d_t))
        if std > 1e-12:
            z = (d_t - float(np.mean(d_t))) / std
            sources.append(np.flatnonzero(z >= div_z_thresh))
            sinks.append(np.flatnonzero(z <= -div_z_thresh))
        else:
            sources.append(np.zeros(0, dtype=np.int64))
            sinks.append(np.zeros(0, dtype=np.int64))

    return vortices, vortex_counts, sources, sinks


def analyze_wave_flow(
    timeseries: np.ndarray | torch.Tensor,
    vertices: np.ndarray,
    faces: np.ndarray,
    tr: float = 1.0,
    *,
    laplacian: CotangentLaplacian | None = None,
    device: torch.device | None = None,
    detrend: bool = True,
) -> tuple[HelmholtzResult, np.ndarray, np.ndarray]:
    """Full wave-flow pipeline: Hilbert phase -> phase velocity -> HHD -> order metrics.

    Returns
    -------
    hhd : HelmholtzResult
        Populated with ``kuramoto_r``, ``pgd``, ``vortices``, ``vortex_counts``,
        ``source_vertices``, and ``sink_vertices``.
    phase : (V, T) float32 ndarray
    amplitude : (V, T) float32 ndarray
    """
    lap = laplacian if laplacian is not None else build_cotangent_laplacian(vertices, faces)
    fg = _build_face_geometry(vertices, faces)

    phase, amplitude = hilbert_phase(timeseries, device=device, detrend=detrend)
    velocity, _phase_grad, winding = compute_phase_velocity(phase, vertices, faces, tr=tr, geom=fg)
    hhd = helmholtz_hodge_decompose(velocity, vertices, faces, laplacian=lap, geom=fg)

    # Kuramoto order parameter R(t) = |sum_v M_v exp(i theta_v(t))| / sum_v M_v
    mass_w = lap.mass / float(np.sum(lap.mass))
    phasors = np.exp(1j * phase.astype(np.float64))
    kuramoto_r = np.abs(mass_w @ phasors)  # (T,)

    # Phase Gradient Directionality (traveling-wave coherence index)
    area = fg.areas[:, None]
    v_norm = np.linalg.norm(hhd.velocity, axis=1)  # (F, T)
    vec_sum = np.linalg.norm(np.sum(hhd.velocity * area[:, :, None], axis=0), axis=0)  # (T,)
    norm_sum = np.sum(v_norm * area, axis=0)  # (T,)
    pgd = np.where(norm_sum > 1e-18, vec_sum / np.maximum(norm_sum, 1e-18), 0.0)

    vortices, vortex_counts, sources, sinks = detect_critical_points(
        winding, hhd.divergence, vertices, faces
    )

    hhd.kuramoto_r = kuramoto_r
    hhd.pgd = pgd
    hhd.vortices = vortices
    hhd.vortex_counts = vortex_counts
    hhd.source_vertices = sources
    hhd.sink_vertices = sinks
    return hhd, phase, amplitude
