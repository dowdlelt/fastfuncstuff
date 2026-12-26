"""Warp distortion penalty functions.

Implements AFNI's eight-corner ``hexahedron_energy`` from
``IW3D_load_energy()``, which penalizes excessive bulk distortion and
determinant-normalized shear/vorticity.
The penalty encourages the warp to be a smooth diffeomorphism.

The penalty has two components:
  - je: bulk volume distortion energy (Jacobian determinant deviation from 1)
  - se: shear and vorticity energy

Total penalty = pen_fac * (sum_of_energies)^0.25

Both single-volume and batched versions are provided. The batched version
processes B patches in parallel on GPU without Python loops.
"""

from __future__ import annotations

import os

import torch
from torch import Tensor

try:
    from .penalty_triton import penalty_sums_triton
except Exception:  # pragma: no cover - Triton is optional and CUDA-only
    penalty_sums_triton = None

_penalty_triton_unavailable = False


def _set_penalty_triton_unavailable(message: str) -> None:
    """Latch the fused penalty off for the rest of the process, saying so once."""
    global _penalty_triton_unavailable
    if not _penalty_triton_unavailable:
        _penalty_triton_unavailable = True
        print(f"** {message}")


def _central_diff_batched(vol: Tensor, dim: int) -> Tensor:
    """Central difference with one-sided differences on the volume faces."""
    tdim = dim - 3
    n = vol.shape[tdim]
    if n < 2:
        return torch.zeros_like(vol)
    result = torch.zeros_like(vol)
    result.narrow(tdim, 1, n - 2).copy_(
        0.5 * (vol.narrow(tdim, 2, n - 2) - vol.narrow(tdim, 0, n - 2))
    )
    result.narrow(tdim, 0, 1).copy_(vol.narrow(tdim, 1, 1) - vol.narrow(tdim, 0, 1))
    result.narrow(tdim, n - 1, 1).copy_(vol.narrow(tdim, n - 1, 1) - vol.narrow(tdim, n - 2, 1))
    return result


def compute_jacobian_energy(xd: Tensor, yd: Tensor, zd: Tensor) -> tuple[Tensor, Tensor]:
    """Legacy central-difference energy used by formwarp's sparse fold guard."""
    dxd_di = _central_diff_batched(xd, dim=2)
    dxd_dj = _central_diff_batched(xd, dim=1)
    dxd_dk = _central_diff_batched(xd, dim=0)
    dyd_di = _central_diff_batched(yd, dim=2)
    dyd_dj = _central_diff_batched(yd, dim=1)
    dyd_dk = _central_diff_batched(yd, dim=0)
    dzd_di = _central_diff_batched(zd, dim=2)
    dzd_dj = _central_diff_batched(zd, dim=1)
    dzd_dk = _central_diff_batched(zd, dim=0)

    a11, a12, a13 = 1.0 + dxd_di, dxd_dj, dxd_dk
    a21, a22, a23 = dyd_di, 1.0 + dyd_dj, dyd_dk
    a31, a32, a33 = dzd_di, dzd_dj, 1.0 + dzd_dk
    det = (
        a11 * (a22 * a33 - a23 * a32)
        - a12 * (a21 * a33 - a23 * a31)
        + a13 * (a21 * a32 - a22 * a31)
    )
    je = (det - 1.0).square()
    se = (
        (0.5 * (a12 + a21)).square()
        + (0.5 * (a13 + a31)).square()
        + (0.5 * (a23 + a32)).square()
        + (0.5 * (a12 - a21)).square()
        + (0.5 * (a13 - a31)).square()
        + (0.5 * (a23 - a32)).square()
        + 0.5 * ((a11 - 1.0).square() + (a22 - 1.0).square() + (a33 - 1.0).square())
    )
    return je, se


def compute_hexahedron_energy(xd: Tensor, yd: Tensor, zd: Tensor) -> tuple[Tensor, Tensor]:
    """Compute AFNI's hexahedral bulk and shear energy fields.

    Works for both single volumes (nz, ny, nx) and batched (B, nz, ny, nx).

    Args:
        xd, yd, zd: (..., nz, ny, nx) displacement fields.

    Returns:
        (je, se): Bulk distortion and shear/vorticity energy, same shape.
    """
    if xd.shape != yd.shape or xd.shape != zd.shape or xd.ndim < 3:
        raise ValueError("displacement components must share at least three spatial dimensions")

    shape = xd.shape

    def _corners(vol: Tensor) -> tuple[Tensor, ...]:
        flat = vol.reshape(-1, 1, *shape[-3:])
        p = torch.nn.functional.pad(flat, (0, 1, 0, 1, 0, 1), mode="replicate")[:, 0]
        nz, ny, nx = shape[-3:]
        return (
            p[:, :nz, :ny, :nx],
            p[:, :nz, :ny, 1 : nx + 1],
            p[:, :nz, 1 : ny + 1, :nx],
            p[:, :nz, 1 : ny + 1, 1 : nx + 1],
            p[:, 1 : nz + 1, :ny, :nx],
            p[:, 1 : nz + 1, :ny, 1 : nx + 1],
            p[:, 1 : nz + 1, 1 : ny + 1, :nx],
            p[:, 1 : nz + 1, 1 : ny + 1, 1 : nx + 1],
        )

    xc, yc, zc = _corners(xd), _corners(yd), _corners(zd)

    # Average first differences at the 000 and opposite 111 corners, exactly
    # as AFNI's hexahedron_energy(). Its matrix is transposed relative to the
    # conventional displacement-gradient layout; determinant and energy are
    # invariant to that transpose.
    fxx = 0.5 * ((xc[1] - xc[0]) + (xc[7] - xc[6])) + 1.0
    fxy = 0.5 * ((yc[1] - yc[0]) + (yc[7] - yc[6]))
    fxz = 0.5 * ((zc[1] - zc[0]) + (zc[7] - zc[6]))
    fyx = 0.5 * ((xc[2] - xc[0]) + (xc[7] - xc[5]))
    fyy = 0.5 * ((yc[2] - yc[0]) + (yc[7] - yc[5])) + 1.0
    fyz = 0.5 * ((zc[2] - zc[0]) + (zc[7] - zc[5]))
    fzx = 0.5 * ((xc[4] - xc[0]) + (xc[7] - xc[3]))
    fzy = 0.5 * ((yc[4] - yc[0]) + (yc[7] - yc[3]))
    fzz = 0.5 * ((zc[4] - zc[0]) + (zc[7] - zc[3])) + 1.0

    je, se = _strain_energies(fxx, fxy, fxz, fyx, fyy, fyz, fzx, fzy, fzz)
    return je.reshape(shape), se.reshape(shape)


def _strain_energies(
    fxx: Tensor, fxy: Tensor, fxz: Tensor,
    fyx: Tensor, fyy: Tensor, fyz: Tensor,
    fzx: Tensor, fzy: Tensor, fzz: Tensor,
) -> tuple[Tensor, Tensor]:  # fmt: skip
    det = (
        fxx * (fyy * fzz - fyz * fzy)
        - fxy * (fyx * fzz - fyz * fzx)
        + fxz * (fyx * fzy - fyy * fzx)
    ).clamp(0.1, 10.0)

    je = (1.0 / 3.0) * (det - det.reciprocal()).square()
    matrix_norm = sum(f.square() for f in (fxx, fxy, fxz, fyx, fyy, fyz, fzx, fzy, fzz))
    vorticity = 2.0 * ((fyz - fzy).square() + (fxz - fzx).square() + (fxy - fyx).square())
    se = ((matrix_norm + vorticity) / det.pow(2.0 / 3.0) - 3.0).clamp_min(0.0)
    return je, se


# Voxel-wise energy below this contributes NOTHING to the penalty (AFNI's
# Hpen_cut, mri_nwarp.c:2241). AFNI's reciprocal-Jacobian bulk energy is steep
# under compression: expansion above ~2.19 or compression below ~0.46 crosses
# this deadband. Ordinary deformation is free.
HPEN_CUT = 1.0


def penalty_energy(je: Tensor, se: Tensor, cut: float = HPEN_CUT) -> Tensor:
    """Per-voxel penalty contribution: the excess over ``cut``, to the 4th power.

    Both halves matter and we had neither, which quietly crippled every warp.

    The **deadband** is what makes the penalty local. AFNI charges nothing for
    benign deformation and only starts counting once a voxel is genuinely extreme;
    summing raw ``je + se`` instead taxes every voxel of a perfectly sound warp, so
    the penalty scales with how much the image deformed *at all* rather than with
    how badly it misbehaved. Measured on a T1->MNI pair, that flat tax shrank the
    warp to 22% of AFNI's displacement (mean 0.98 vs 4.46 voxels) and made every
    level past the second actively worse.

    The **4th power** is what makes it steep once it does bite. Paired with the
    ``^0.25`` applied to the total, a single dominant voxel contributes
    ``(ev^4)^0.25 = ev`` -- so the penalty behaves like a soft maximum over the
    worst excess in the field, not an average over all of it. Penalising the mean
    is what a flat tax does; penalising the worst is what a guard should do.
    """
    ej = (je - cut).clamp(min=0.0)
    es = (se - cut).clamp(min=0.0)
    return ej.pow(4) + es.pow(4)


def hexahedron_penalty_energy(xd: Tensor, yd: Tensor, zd: Tensor, cut: float = HPEN_CUT) -> Tensor:
    """``penalty_energy(*compute_hexahedron_energy(xd, yd, zd), cut)``: the per-voxel
    penalty field, any leading batch dimensions kept.

    On the CPU (float32, no autograd) one fused Numba stencil pass; it matches the
    torch route to float32 rounding -- not to the bit, because ATen's ``pow`` is
    Sleef's and Numba's is libm's -- and is exactly as far from a float64 reference.
    """
    if (
        xd.device.type == "cpu"
        and xd.dtype == yd.dtype == zd.dtype == torch.float32
        and xd.ndim >= 3
        and not (
            torch.is_grad_enabled() and (xd.requires_grad or yd.requires_grad or zd.requires_grad)
        )
        and not torch.compiler.is_compiling()
    ):
        from .numba_kernels import hexahedron_penalty_energy_cpu

        return hexahedron_penalty_energy_cpu(xd, yd, zd, cut)
    return penalty_energy(*compute_hexahedron_energy(xd, yd, zd), cut)


def compute_penalty(
    xd: Tensor,
    yd: Tensor,
    zd: Tensor,
    pen_fac: float = 0.033333,
    external_sum: float = 0.0,
) -> float:
    """Compute total warp distortion penalty (single volume, serial path)."""
    hsum = external_sum + float(hexahedron_penalty_energy(xd, yd, zd).sum().item())
    if hsum > 0:
        return pen_fac * (hsum**0.25)
    return 0.0


def compute_penalty_batched(
    xd: Tensor,
    yd: Tensor,
    zd: Tensor,
    pen_fac: float,
    external_sums: Tensor,
) -> Tensor:
    """Compute penalty for B patches in parallel. Returns (B,) tensor, differentiable.

    No Python loops - fully vectorized on GPU.

    Args:
        xd, yd, zd: (B, nz, ny, nx) composed displacement fields per patch.
        pen_fac: Penalty scaling factor.
        external_sums: (B,) pre-computed external penalty per patch.

    Returns:
        (B,) penalty values, differentiable.
    """
    patch_sums = None
    # The fused kernel keeps the nine difference fields and the forty expressions
    # over them in registers, so nothing between the displacements and this sum is
    # ever written down. It is not differentiable, so the Adam path -- which needs
    # a backward pass through exactly these terms -- keeps the tensor version.
    if (
        penalty_sums_triton is not None
        and not _penalty_triton_unavailable
        and xd.device.type == "cuda"
        and xd.dtype == torch.float32
        and xd.ndim == 4
        and not (xd.requires_grad or yd.requires_grad or zd.requires_grad)
        and os.environ.get("FFS_PENALTY_NO_TRITON") != "1"
    ):
        try:
            patch_sums = penalty_sums_triton(xd, yd, zd, HPEN_CUT)
        except AssertionError:
            raise  # a failed assertion is a bug here, not a missing GPU capability
        except Exception as exc:  # pragma: no cover - needs a Triton-hostile GPU
            _set_penalty_triton_unavailable(
                f"fused deformation penalty unavailable ({type(exc).__name__}: {exc}); "
                "falling back to the tensor implementation"
            )

    if patch_sums is None:
        patch_sums = hexahedron_penalty_energy(xd, yd, zd).sum(dim=(-3, -2, -1))

    hsum = (external_sums + patch_sums).clamp(min=0)

    return pen_fac * hsum.pow(0.25)


# (3 axes, 8 corners): a hexahedron's derivatives along x, y, z, each the mean of the first
# differences at its 000 and 111 corners; corners ordered as in compute_hexahedron_energy.
_CORNER_DIFFERENCES = 0.5 * torch.tensor(
    [[-1, 1, 0, 0, 0, 0, -1, 1], [-1, 0, 1, 0, 0, -1, 0, 1], [-1, 0, 0, -1, 1, 0, 0, 1]],
    dtype=torch.float32,
)


def basis_differences(basis: Tensor, shape: tuple[int, int, int]) -> Tensor:
    """(nb, V) basis functions -> (3, nb, V): how each hexahedron's strain follows them."""
    nz, ny, nx = shape
    vol = torch.nn.functional.pad(
        basis.reshape(-1, 1, nz, ny, nx), (0, 1, 0, 1, 0, 1), mode="replicate"
    )[:, 0]
    c = torch.stack(
        [vol[:, k : k + nz, j : j + ny, i : i + nx] for k in (0, 1) for j in (0, 1) for i in (0, 1)]
    )
    diff = _CORNER_DIFFERENCES.to(basis.device)
    return torch.tensordot(diff, c, 1).reshape(3, basis.shape[0], -1)


def _strain_energy_grads(f: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """:func:`_strain_energies` of (axis, direction, N) strains, with the derivative of each
    energy: ``(je, se, dje, dse)``."""
    cof = torch.stack([torch.linalg.cross(f[i - 2], f[i - 1], dim=0) for i in range(3)])
    raw = (f[0] * cof[0]).sum(0)
    det = raw.clamp(0.1, 10.0)
    cof = cof * (raw == det)  # no pull past the clamp, as in the cost
    inv = det.reciprocal()
    je = (det - inv).square() / 3.0
    dje = cof * (2.0 / 3.0 * (det - inv) * (1.0 + inv * inv))
    twist = f - f.transpose(0, 1)
    total = (f.square() + twist.square()).sum((0, 1))
    scale = det.pow(-2.0 / 3.0)
    se = (total * scale - 3.0).clamp_min(0.0)
    dse = (2.0 * f + 4.0 * twist) * scale - cof * (2.0 / 3.0 * total * scale * inv)
    return je, se, dje, dse


def penalty_curvature(
    xd: Tensor,
    yd: Tensor,
    zd: Tensor,
    pen_fac: float,
    external_sums: Tensor,
    dbasis: Tensor,
    half_widths: Tensor,
    dims: list[int],
    cut: float = HPEN_CUT,
    live: Tensor | None = None,
    total: Tensor | None = None,
) -> Tensor:
    """Gauss-Newton curvature of :func:`compute_penalty_batched` in a patch's parameters,
    (B, n, n) with ``n = len(dims) * nb`` (direction, then basis function).

    Only voxels past the deadband curve it, and they are few, so their strains are
    worked out one by one. With ``S`` the sum of ``(e - cut)^4`` and ``P = f S^(1/4)``:
    ``P'' = f/4 S^(-3/4) (sum 12 (e - cut)^2 e'e'^T - 3/4 S'S'^T / S)``, never negative.
    ``dbasis`` is :func:`basis_differences`; ``half_widths`` one per direction in ``dims``;
    ``live`` (B, V) and ``total`` (B,), if at hand, say which voxels are past the deadband
    and what ``S`` is.
    """
    b, nz, ny, nx = xd.shape
    nb = dbasis.shape[1]
    n = len(dims) * nb
    out = torch.zeros((b, n, n), device=xd.device, dtype=torch.float32)
    if live is None or total is None:
        energy = hexahedron_penalty_energy(xd, yd, zd, cut).reshape(b, -1)
        live, total = energy > 0, external_sums + energy.sum(1)
    at = live.nonzero()
    if at.shape[0] == 0:
        return out
    pb, v = at.unbind(1)
    z, y, x = v // (ny * nx), v // nx % ny, v % nx
    cz, cy, cx = (
        torch.stack([i, (i + 1).clamp(max=m - 1)]) for i, m in ((z, nz), (y, ny), (x, nx))
    )
    corner = ((pb * nz + cz[:, None, None]) * ny + cy[:, None]) * nx + cx
    moved = torch.stack([xd, yd, zd]).reshape(3, -1)[:, corner.reshape(8, -1)]  # (dir, 8, N)
    f = torch.einsum("ac,dcv->adv", _CORNER_DIFFERENCES.to(xd.device), moved)
    f = f + torch.eye(3, device=xd.device)[:, :, None]
    je, se, dje, dse = _strain_energy_grads(f)
    db = dbasis[:, :, v]  # (axis, nb, N)
    ds = torch.zeros((b, n), device=xd.device, dtype=torch.float32)
    rows = []
    for e, de in ((je, dje), (se, dse)):
        over = (e - cut).clamp(min=0.0)
        g = torch.einsum("adv,amv->vdm", de[:, dims], db)
        g = (g * half_widths.view(1, -1, 1)).reshape(-1, n)
        ds.index_add_(0, pb, g * (4.0 * over**3)[:, None])
        rows.append(g * (12.0**0.5 * over)[:, None])
    # Line the voxels up by patch, so the products are one batched multiply. A patch far
    # fuller than the rest would pad the others out; then they go in one by one.
    count = torch.bincount(pb, minlength=b)
    widest = int(count.max())
    if b * widest <= 4 * pb.shape[0] + (1 << 20):
        slot = torch.arange(pb.shape[0], device=pb.device) - (count.cumsum(0) - count)[pb]
        h = torch.zeros((b, 2 * widest, n), device=xd.device, dtype=torch.float32)
        h[pb, slot], h[pb, slot + widest] = rows
        out = torch.bmm(h.transpose(1, 2), h)
    else:
        step = 1 << 18
        for lo in range(0, pb.shape[0], step):
            h = torch.stack([r[lo : lo + step] for r in rows], 2)  # (N, n, 2)
            out.index_add_(0, pb[lo : lo + step], h @ h.transpose(1, 2))
    total = total.clamp_min(1e-30)
    out -= (ds[:, :, None] * ds[:, None, :]) * (0.75 / total).float()[:, None, None]
    return out * (0.25 * pen_fac * total.pow(-0.75)).float()[:, None, None]


def penalty_value_and_grad(
    xd: Tensor, yd: Tensor, zd: Tensor, pen_fac: float, external_sums: Tensor
) -> tuple[Tensor, Tensor]:
    """:func:`compute_penalty_batched` and its gradient, ``(B,)`` and ``(3, B, nz, ny, nx)``.

    On CUDA two fused kernels (energy derivative per hexahedron, then a gather onto
    the corners) -- the analytic polish's reason to exist is to keep the eager
    eighty-pass chain and its backward out of the loop. Elsewhere, autograd through
    the tensor route.
    """
    if (
        penalty_sums_triton is not None
        and not _penalty_triton_unavailable
        and xd.device.type == "cuda"
        and xd.dtype == torch.float32
        and xd.ndim == 4
        and os.environ.get("FFS_PENALTY_NO_TRITON") != "1"
    ):
        from .penalty_triton import penalty_value_and_grad_triton

        return penalty_value_and_grad_triton(xd, yd, zd, HPEN_CUT, pen_fac, external_sums)
    if (
        xd.device.type == "cpu"
        and xd.dtype == yd.dtype == zd.dtype == torch.float32
        and xd.ndim == 4
        and not torch.compiler.is_compiling()
    ):
        from .numba_kernels import hexahedron_penalty_value_and_grad_cpu

        return hexahedron_penalty_value_and_grad_cpu(xd, yd, zd, HPEN_CUT, pen_fac, external_sums)
    with torch.enable_grad():
        leaves = [t.detach().requires_grad_(True) for t in (xd, yd, zd)]
        value = compute_penalty_batched(*leaves, pen_fac, external_sums)
        grads = torch.autograd.grad(value.sum(), leaves)
    # hsum == 0 gives inf * 0 from the fourth root; nothing bites there, so zero.
    return value.detach(), torch.nan_to_num(torch.stack(grads), nan=0.0, posinf=0.0, neginf=0.0)


def penalty_newton(
    xd: Tensor,
    yd: Tensor,
    zd: Tensor,
    pen_fac: float,
    external_sums: Tensor,
    dbasis: Tensor,
    half_widths: Tensor,
    dims: list[int],
) -> tuple[Tensor, Tensor]:
    """The penalty's gradient in the displacements, (3, B, nz, ny, nx), and its curvature in
    the parameters (:func:`penalty_curvature`), from one look at the strains where CUDA's
    fused kernel can give both."""
    live = total = None
    if (
        penalty_sums_triton is not None
        and not _penalty_triton_unavailable
        and xd.device.type == "cuda"
        and xd.dtype == torch.float32
        and os.environ.get("FFS_PENALTY_NO_TRITON") != "1"
    ):
        from .penalty_triton import penalty_parts_triton

        _, grad, live, total = penalty_parts_triton(xd, yd, zd, HPEN_CUT, pen_fac, external_sums)
    else:
        _, grad = penalty_value_and_grad(xd, yd, zd, pen_fac, external_sums)
    curv = penalty_curvature(
        xd, yd, zd, pen_fac, external_sums, dbasis, half_widths, dims, live=live, total=total
    )
    return grad, curv
