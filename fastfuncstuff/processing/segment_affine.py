"""Affine registration of an image to a tissue-probability map (``spm_maff8`` port).

Unified Segmentation needs the subject roughly in template space before the
generative fit starts. SPM gets there by registering the image *to the TPM itself*:
there is no intensity template. For a candidate affine, each sample voxel looks up its
prior tissue probabilities ``b_k(x)``, an EM loop learns one 256-bin intensity
histogram per class (``P(g|k)``), and the score is the mutual information between
intensity and tissue class. The affine that best explains the intensities with the
tissue the TPM expects at each location wins. Gauss-Newton on 12 polar-decomposition
parameters, with a Gaussian prior on the 6 zoom/shear parameters learned from real
brains (``spm_affine_priors``), keeps the zooms from running away.

:func:`register_to_tpm` is ``spm_maff8``; :func:`affine_to_tpm` is
``spm_preproc_run.m:run_affine`` (up to three coarse starts — header origin, FoV centre,
and intensity-weighted centroid when off-centre — then two refinements at ``samp``).

Coordinates are 0-based nibabel voxel indices throughout; SPM's 1-based ``y3>=1``
"above the bottom of the TPM" test becomes ``z >= 0``. The returned matrix maps
subject world mm → TPM world mm, i.e. SPM's ``Affine`` and ``fit_segment``'s
``world_affine``.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg
import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg

from .segment import apply_affine_pts, fudge_factor, sample_tpm_prior

# spm_affine_priors.m: mean and inverse covariance of the 6 zoom/shear parameters
# (log of the symmetric polar factor), by population.
_MNI_MU = [0.0667, 0.0039, 0.0008, 0.0333, 0.0071, 0.1071]
_MNI_ISIG = [
    [0.0902, -0.0345, -0.0106, -0.0025, -0.0005, -0.0163],
    [-0.0345, 0.7901, 0.3883, 0.0041, -0.0103, -0.0116],
    [-0.0106, 0.3883, 2.2599, 0.0113, 0.0396, -0.0060],
    [-0.0025, 0.0041, 0.0113, 0.0925, 0.0471, -0.0440],
    [-0.0005, -0.0103, 0.0396, 0.0471, 0.2964, -0.0062],
    [-0.0163, -0.0116, -0.0060, -0.0440, -0.0062, 0.1144],
]
_EASTERN_MU = [0.0719, -0.0040, -0.0032, 0.1416, 0.0601, 0.2578]
_EASTERN_ISIG = [
    [0.0757, 0.0220, -0.0224, -0.0049, 0.0304, -0.0327],
    [0.0220, 0.3125, -0.1555, 0.0280, -0.0012, -0.0284],
    [-0.0224, -0.1555, 1.9727, 0.0196, -0.0019, 0.0122],
    [-0.0049, 0.0280, 0.0196, 0.0576, -0.0282, -0.0200],
    [0.0304, -0.0012, -0.0019, -0.0282, 0.2128, -0.0275],
    [-0.0327, -0.0284, 0.0122, -0.0200, -0.0275, 0.0511],
]
_SUBJ_ISIG = [
    [0.8876, 0.0784, 0.0784, -0.1749, 0.0784, -0.1749],
    [0.0784, 5.3894, 0.2655, 0.0784, 0.2655, 0.0784],
    [0.0784, 0.2655, 5.3894, 0.0784, 0.2655, 0.0784],
    [-0.1749, 0.0784, 0.0784, 0.8876, 0.0784, -0.1749],
    [0.0784, 0.2655, 0.2655, 0.0784, 5.3894, 0.0784],
    [-0.1749, 0.0784, 0.0784, -0.1749, 0.0784, 0.8876],
]

AFFINE_REG_TYPES = ("mni", "imni", "eastern", "subj", "rigid", "none")


def affine_priors(regtype: str) -> tuple[np.ndarray, np.ndarray]:
    """``spm_affine_priors``: ``(mu, isig)`` for the 6 zoom/shear parameters."""
    regtype = regtype.lower()
    if regtype in ("mni", "imni"):
        mu = np.array(_MNI_MU) * (-1.0 if regtype == "imni" else 1.0)
        return mu, 1e4 * np.array(_MNI_ISIG)
    if regtype == "eastern":
        return np.array(_EASTERN_MU), 1e4 * np.array(_EASTERN_ISIG)
    if regtype == "subj":
        return np.zeros(6), 1e3 * np.array(_SUBJ_ISIG)
    if regtype == "rigid":
        return np.zeros(6), np.eye(6) * 1e8
    if regtype == "none":
        return np.zeros(6), np.zeros((6, 6))
    raise ValueError(f"affine regularisation {regtype!r} not one of {AFFINE_REG_TYPES}")


# Polar-decomposition parametrisation: M = [V·R  t], R = expm(skew), V = expm(sym).
# The index lists are MATLAB column-major positions into a 3x3, kept as (row, col).
_ROT_IDX = ((1, 0), (2, 0), (2, 1))
_SYM_IDX = ((0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (2, 2))


def params_to_affine(p: np.ndarray) -> np.ndarray:
    """``P2M``: 12 polar parameters → 4×4 affine."""
    t = np.zeros((3, 3))
    for (r, c), v in zip(_ROT_IDX, p[3:6], strict=True):
        t[r, c] = -v
    rot = scipy.linalg.expm(t - t.T)
    t = np.zeros((3, 3))
    for (r, c), v in zip(_SYM_IDX, p[6:12], strict=True):
        t[r, c] = v
    sym = scipy.linalg.expm(t + t.T - np.diag(np.diag(t)))
    m = np.eye(4)
    m[:3, :3] = sym @ rot
    m[:3, 3] = p[:3]
    return m


def affine_to_params(m: np.ndarray) -> np.ndarray:
    """``M2P``: 4×4 affine → 12 polar parameters (inverse of :func:`params_to_affine`)."""
    j = m[:3, :3]
    v = np.real(scipy.linalg.sqrtm(j @ j.T))
    r = np.linalg.solve(v, j)
    lv = np.real(scipy.linalg.logm(v))
    lr = -scipy.linalg.logm(r)
    if np.sum(np.imag(lr) ** 2) > 1e-6:
        raise ValueError("affine_to_params: rotations by pi are not representable")
    lr = np.real(lr)
    p = np.zeros(12)
    p[:3] = m[:3, 3]
    p[3:6] = [lr[r_, c_] for r_, c_ in _ROT_IDX]
    p[6:12] = [lv[r_, c_] for r_, c_ in _SYM_IDX]
    return p


def _smooth_kernel(fwhm: float, x: np.ndarray) -> np.ndarray:
    """``spm_smoothkern(fwhm, x, 0)``: a Gaussian integrated over each unit bin."""
    s = (fwhm / math.sqrt(8.0 * math.log(2.0))) ** 2 + np.finfo(float).eps
    w1 = 1.0 / math.sqrt(2.0 * s)
    erf = np.vectorize(math.erf)
    k = 0.5 * (erf(w1 * (x + 0.5)) - erf(w1 * (x - 0.5)))
    return np.clip(k, 0.0, None)


def _round_half_up(x: Tensor) -> Tensor:
    """MATLAB ``round`` for the non-negative values used here (torch rounds half-to-even)."""
    return torch.floor(x + 0.5)


class _Samples:
    """``loadbuf``: the strided, uint8-quantised image samples one registration uses."""

    def __init__(
        self,
        volume: Tensor,
        subj_affine: np.ndarray,
        samp: float,
        *,
        dither: float,
        seed: int,
        empty_is_air: bool = False,
    ):
        vox = np.sqrt((subj_affine[:3, :3] ** 2).sum(axis=0))  # (vx, vy, vz)
        sk = _stride(vox, samp)

        g = volume[:: sk[2], :: sk[1], :: sk[0]].to(torch.float64)  # (nz, ny, nx) layout
        dev = g.device
        finite = torch.isfinite(g)
        # 4000-bin histogram for the 0.05/99.95% intensity quantiles
        gmin = float(g[finite].min())
        gmax = float(g[finite].max())
        a = 3999.0 / (gmax - gmin) if gmax > gmin else 1.0
        b = 1.0 - a * gmin
        keep = finite & (g != 0) & (g != -3024)  # -3024: CT air, never tissue
        idx = _round_half_up(g[keep] * a + b).long().clamp(1, 4000) - 1
        h = torch.bincount(idx, minlength=4000).to(torch.float64)
        h = torch.cumsum(h, 0) / h.sum()
        lo = (float(torch.nonzero(h > 0.0005)[0]) + 1 - b) / a
        hi = (float(torch.nonzero(h > 0.9995)[0]) + 1 - b) / a
        a2 = 255.0 / (hi - lo) if hi > lo else 1.0
        b2 = -a2 * lo

        # Zeros carry no intensity, but round a brain without its skull they say where the
        # brain ends; there they join the darkest bin.
        msk = finite if empty_is_air else finite & (g != 0)
        vals = g[msk]
        if dither:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.rand(vals.shape, generator=gen, dtype=torch.float64).to(dev)
            vals = vals + noise * dither - dither / 2
        self.g = _round_half_up(vals * a2 + b2).clamp(0, 255).long()
        zz, yy, xx = torch.nonzero(msk, as_tuple=True)
        # subject voxel coords (x, y, z) of each sample, in the full-resolution grid
        self.coords = torch.stack([xx * sk[0], yy * sk[1], zz * sk[2]], dim=1).to(torch.float64)


def _jacobian_params(tpm_affine: np.ndarray, p: np.ndarray, subj_affine: np.ndarray) -> np.ndarray:
    """``derivs``: d vec(T[:3,:]) / d params (12×12, row-major vec), numerically."""
    tpm_inv = np.linalg.inv(tpm_affine)
    m0 = (tpm_inv @ params_to_affine(p) @ subj_affine)[:3].reshape(-1)
    out = np.zeros((12, 12))
    dp = 1e-7
    for i in range(12):
        p1 = p.copy()
        p1[i] += dp
        out[:, i] = ((tpm_inv @ params_to_affine(p1) @ subj_affine)[:3].reshape(-1) - m0) / dp
    return out


def register_to_tpm(
    volume: Tensor,
    subj_affine: np.ndarray,
    log_prior: Tensor,
    tpm_affine: np.ndarray,
    bg_low: Tensor,
    bg_high: Tensor,
    *,
    samp: float = 3.0,
    fwhm: float = 0.0,
    init: np.ndarray | None = None,
    regtype: str = "mni",
    max_iter: int = 200,
    dither: float = 0.0,
    seed: int = 1,
    dtype: torch.dtype = torch.float32,
    samples: _Samples | None = None,
) -> tuple[np.ndarray, float]:
    """``spm_maff8``: affine (subject world → TPM world) maximising intensity–tissue MI.

    Args:
        volume: ``(nz, ny, nx)`` image, unmasked (zeros and non-finite are excluded).
        subj_affine, tpm_affine: nibabel voxel→world affines.
        log_prior, bg_low, bg_high: from :func:`segment.load_tpm`.
        samp: sampling stride in mm.
        fwhm: smoothness for the fudge factor only — it scales the prior, it smooths
            nothing. SPM's "closer to rigid" passes use ``(fwhm+1)*16``.
        init: starting affine; ``None`` starts at the prior mean.
        regtype: zoom/shear prior (:data:`AFFINE_REG_TYPES`).
        dither: integer-quantisation step to dither by (SPM's ``scrand``).
        dtype: precision of the TPM sampling; histogram and normal equations are float64.
        samples: precomputed :class:`_Samples` to reuse across calls at the same samp.

    Returns:
        ``(affine, ll)`` — the 4×4 world→world map and its final log-likelihood (bits per
        sample, penalised), comparable between starts at the same ``samp``.
    """
    if samples is None:
        samples = _Samples(volume, subj_affine, samp, dither=dither, seed=seed)
    dev = volume.device
    s = samples
    vox = np.sqrt((subj_affine[:3, :3] ** 2).sum(axis=0))
    ff = fudge_factor(tuple(float(v) for v in vox), tuple(_stride(vox, samp)), fwhm)
    mu6, isig = affine_priors(regtype)
    mu = np.concatenate([np.zeros(6), mu6])
    alpha0 = np.zeros((12, 12))
    alpha0[:6, :6] = np.eye(6) * 1e-5
    alpha0[6:, 6:] = isig
    alpha0 *= ff

    sol = affine_to_params(init) if init is not None else mu.copy()
    n_tissue = log_prior.shape[0]
    tpm_inv = np.linalg.inv(tpm_affine)
    coords = s.coords.to(dtype)
    gidx = s.g
    lp = log_prior.to(dtype)
    # The histogram blur as a (256, 256) matrix: a 513-tap conv1d of 256 bins took 1 ms on CUDA.
    bins = np.arange(256, dtype=np.float64)
    blur = torch.as_tensor(
        _smooth_kernel(4.0, (bins[:, None] - bins).ravel()).reshape(256, 256),
        dtype=torch.float64,
        device=dev,
    )
    eps = float(np.finfo(float).eps)
    h1 = torch.ones((256, n_tissue), dtype=torch.float64, device=dev)

    def tpm_coords(p: np.ndarray) -> tuple[Tensor, Tensor]:
        t = torch.as_tensor(tpm_inv @ params_to_affine(p) @ subj_affine, dtype=dtype, device=dev)
        y = apply_affine_pts(coords, t)
        keep = y[:, 2] >= 0  # drop samples below the bottom of the TPM
        return y[keep], keep

    def evaluate(p: np.ndarray) -> float:
        """EM-fit the class histograms at ``p``; returns the penalised log-likelihood."""
        nonlocal h1
        d = p - mu
        penalty = 0.5 * d @ alpha0 @ d
        y, keep = tpm_coords(p)
        prior = sample_tpm_prior(lp, y, bg_low, bg_high, kernel="bspline2").to(torch.float64)
        g = gidx[keep]
        ll1 = 0.0
        for subit in range(1, 33):
            check = subit % 4 == 0
            if check:
                ll0, ll1 = ll1, 0.0
            q = h1[g] * prior
            sq = q.sum(dim=1, keepdim=True) + eps
            if check:
                ll1 = float(plinalg.stable_sum(torch.log(sq)))
            h0 = torch.full((256, n_tissue), eps, dtype=torch.float64, device=dev)
            h0.index_add_(0, g, q / sq)
            p_joint = (h0 + eps) / (h0 + eps).sum()
            sm = plinalg.stable_mm(blur, p_joint)
            # dividing out both marginals makes sum(h0·log h1) a mutual information
            h1 = sm / (sm.sum(dim=1, keepdim=True) * sm.sum(dim=0, keepdim=True))
            if check and (ll1 - ll0) / float(h0.sum()) < 1e-5:
                break
        ssh = float(h0.sum())
        return (float((h0 * torch.log(h1)).sum()) - penalty) / ssh / math.log(2.0)

    def gauss_newton_step(p: np.ndarray) -> np.ndarray:
        y, keep = tpm_coords(p)
        y = y.detach().requires_grad_(True)
        prior = sample_tpm_prior(lp, y, bg_low, bg_high, kernel="bspline2")
        mi = (h1[gidx[keep]].to(dtype) * prior).sum(dim=1) + eps
        (dy,) = torch.autograd.grad(torch.log(mi).sum(), y)  # (n, 3) = dmi/mi per sample
        xh = torch.cat([s.coords[keep], torch.ones_like(s.coords[keep, :1])], dim=1)
        a = (dy.to(torch.float64)[:, :, None] * xh[:, None, :]).reshape(-1, 12)
        # Thread-invariant sums over the samples (MKL/ATen split them by thread count).
        alpha = plinalg.stable_mm(a.T, a).cpu().numpy()
        beta = -plinalg.stable_sum(a, dim=0).cpu().numpy()
        r = _jacobian_params(tpm_affine, p, subj_affine)
        alpha = r.T @ alpha @ r
        beta = r.T @ beta
        return np.linalg.solve(alpha + alpha0, beta + alpha0 @ (p - mu))

    ll = -math.inf
    dsol = np.zeros(12)
    for it in range(max_iter):
        stepsize = 1.0
        for search in range(12):
            sol1 = sol - stepsize * dsol if it > 0 else sol
            ll1 = evaluate(sol1)
            if it == 0:
                break
            if abs(ll1 - ll) < 1e-4:
                return params_to_affine(sol1), ll
            if ll1 < ll:
                stepsize *= 0.5
                if search == 11:  # SPM returns the last (worse) trial; keep the best instead
                    return params_to_affine(sol), ll
            else:
                break
        ll, sol = ll1, sol1
        dsol = gauss_newton_step(sol)
    return params_to_affine(sol), ll


def _stride(vox: np.ndarray, samp: float) -> list[int]:
    """Voxel stride ``sk = max(1, round(samp/vx))`` (MATLAB rounding)."""
    return [max(1, int(math.floor(samp / float(v) + 0.5))) for v in vox]


def _spread(mask: Tensor, steps: int = 1) -> Tensor:
    """``mask`` grown ``steps`` times by the six voxels next to each."""
    for _ in range(steps):
        out = mask.clone()
        for axis in range(3):
            n = mask.shape[axis] - 1
            out.narrow(axis, 1, n).logical_or_(mask.narrow(axis, 0, n))
            out.narrow(axis, 0, n).logical_or_(mask.narrow(axis, 1, n))
        mask = out
    return mask


def _within(mask: Tensor, size: np.ndarray, reach: float) -> Tensor:
    """Voxels at most ``reach`` mm from ``mask``, whose voxels are ``size`` mm by axis."""
    # Squared distances, one axis after the other, looked for no further than ``reach``.
    far = torch.where(mask, 0.0, torch.inf).to(torch.float32)
    for axis, mm in enumerate(size):
        near, n = far.clone(), far.shape[axis]
        for k in range(1, min(int(reach / mm + 1e-4), n - 1) + 1):
            add = (k * float(mm)) ** 2
            low, high = far.narrow(axis, 0, n - k), far.narrow(axis, k, n - k)
            part = near.narrow(axis, k, n - k)
            torch.minimum(part, low + add, out=part)
            part = near.narrow(axis, 0, n - k)
            torch.minimum(part, high + add, out=part)
        far = near
    return far <= reach**2 + 1e-4


def head_mask(volume: Tensor, vox: np.ndarray, margin_mm: float = 3.0) -> Tensor:
    """(nz, ny, nx) bool: the head and ``margin_mm`` around it, without the air beyond.

    The head is what is brighter than a tenth of the 95th percentile, in pieces of at least
    a tenth of the largest: where the image ends above the neck, nothing bright joins scalp
    and brain. Gaps are closed and cavities filled, so that most of the dark skull and the
    sinuses stay in it. ``vox`` holds the voxel size along x, y and z.
    """
    from scipy import ndimage as ndi

    v = torch.nan_to_num(volume).cpu()
    size = np.asarray(vox, float)[::-1].copy()
    lit = v[v > 0].numpy()
    if lit.size == 0:
        return torch.ones(volume.shape, dtype=torch.bool, device=volume.device)
    lit = v > 0.1 * float(np.quantile(lit[:: max(1, lit.size // 1_000_000)], 0.95))
    # Opened, with whatever lies past the faces of the array taken for more of the same.
    thick = _spread(~_spread(~lit))
    pieces, n = ndi.label(thick.numpy())
    if n == 0:  # nothing thicker than a voxel
        return torch.ones(volume.shape, dtype=torch.bool, device=volume.device)
    count = np.bincount(pieces.ravel())
    count[0] = 0
    head = torch.as_tensor((count >= 0.1 * count.max())[pieces])
    steps = max(1, round(3.0 / float(size.min())))
    # Closing shrinks back from the faces of the array too: where the image ends in the
    # neck or the scalp it would take tissue away, so it is done in a larger one.
    wide = torch.nn.functional.pad(head, (steps,) * 6)
    wide = ~_spread(~_spread(wide, steps), steps)
    head = head | wide[(slice(steps, -steps),) * 3]
    # Cavities: pieces of the rest that do not reach a face of the array.
    pieces, n = ndi.label(~head.numpy())
    outside = np.zeros(n + 1, bool)
    for axis in range(3):
        for end in (0, -1):
            outside[pieces.take(end, axis)] = True
    outside[0] = False
    head = torch.as_tensor(~outside[pieces])
    return _within(head, size, margin_mm).to(volume.device)


def small_and_surrounded(volume: Tensor, subj_affine: np.ndarray) -> bool:
    """Whether what is not zero is small enough for a brain alone, with zeros round it.

    A brain and its fluid fill 1.0 to 2.0 litres, a grown head three or more. Little of a
    brain touches the faces of the image, which tells it from a slab with empty corners.
    """
    there = torch.isfinite(volume) & (volume != 0)
    litres = float(there.sum()) * abs(float(np.linalg.det(subj_affine[:3, :3]))) / 1e6
    if not 0 < litres < 2.3:
        return False
    faces = [there.select(axis, end) for axis in range(3) for end in (0, -1)]
    return max(float(f.float().mean()) for f in faces) < 0.25


def skull_removed(
    volume: Tensor,
    subj_affine: np.ndarray,
    log_prior: Tensor,
    tpm_affine: np.ndarray,
    bg_low: Tensor,
    bg_high: Tensor,
    *,
    dither: float = 0.0,
) -> bool:
    """Whether ``volume`` holds a brain alone, its skull removed and set to zero.

    A child's head with empty air can be as small, and taking it for a brain puts the
    template 20 mm off. So whatever is small enough is aligned both ways, and either sign
    will do, by the share that then lies in the template's brain (five people, brains cut
    out closely or with one voxel round them, whole heads shrunk to 1.5 and 2.2 litres):
    as a head, brains 52-98% and heads 32-56%; by its outline, 94-97% and 68-90%. The first
    fails where that alignment goes wrong, the second where much was left round the brain.
    """
    if not small_and_surrounded(volume, subj_affine):
        return False
    there = torch.nonzero(torch.isfinite(volume) & (volume != 0))
    at = there[:: max(1, len(there) // 20000)].flip(1).to(torch.float64)
    for brain_only, least in ((True, 0.92), (False, 0.65)):
        world = affine_to_tpm(
            volume, subj_affine, log_prior, tpm_affine, bg_low, bg_high,
            dither=dither, brain_only=brain_only,
        )  # fmt: skip
        to_tpm = torch.as_tensor(np.linalg.inv(tpm_affine) @ world @ subj_affine).to(at)
        prior = sample_tpm_prior(log_prior, at @ to_tpm[:3, :3].T + to_tpm[:3, 3], bg_low, bg_high)
        if float((prior[:, :3].sum(dim=1) > 0.5).double().mean()) > least:
            return True
    return False


def affine_to_tpm(
    volume: Tensor,
    subj_affine: np.ndarray,
    log_prior: Tensor,
    tpm_affine: np.ndarray,
    bg_low: Tensor,
    bg_high: Tensor,
    *,
    samp: float = 3.0,
    fwhm: float = 0.0,
    regtype: str = "mni",
    dither: float = 0.0,
    brain_only: bool = False,
    dtype: torch.dtype = torch.float32,
    verbose: bool = False,
) -> np.ndarray:
    """``run_affine``: SPM Segment's automatic subject→TPM affine.

    ``brain_only`` is for a brain without its skull (see :func:`skull_removed`), where
    nothing outside holds the template's size. The zeros, which SPM leaves out, count as
    well, and the tissues after the first three (gray, white, fluid) become one: "not
    brain" is all a zero says. On one brain the template was up to 33 mm off at the corners
    of its box as SPM does it, 9 mm with the zeros and 2 mm with both.

    Headers often put the origin somewhere arbitrary, so coarse (8 mm) registrations
    start from identity — with the header origin, with the origin moved to the centre of
    the field of view, and (when off-centre) at the intensity-weighted data centroid —
    and the better log-likelihood seeds two refinements at ``samp``: first with the prior
    inflated ``(fwhm+1)*16`` ("closer to rigid"), then at the real ``fwhm``.

    Returns:
        4×4 subject world → TPM world (SPM's ``Affine``; ``fit_segment``'s ``world_affine``).
    """
    if brain_only and log_prior.shape[0] > 4:
        rest = torch.logsumexp(log_prior[3:], dim=0, keepdim=True)
        log_prior = torch.cat([log_prior[:3], rest])
        bg_low, bg_high = (
            torch.cat([b[:3], b[3:].sum(dim=0, keepdim=True)]) for b in (bg_low, bg_high)
        )
    common = dict(log_prior=log_prior, tpm_affine=tpm_affine, bg_low=bg_low, bg_high=bg_high)
    kw = dict(regtype=regtype, dither=dither, dtype=dtype)
    coarse = _Samples(volume, subj_affine, 8.0, dither=dither, seed=1, empty_is_air=brain_only)

    # The FoV-centre and data-centroid starts only change the origin; the samples (in
    # voxels) are shared. A small/child head sitting off-centre in a large padded FoV
    # (e.g. ds004440 sub-CLC06) can leave both header-origin and FoV-centre >30 mm off
    # the TPM brain in opposite directions; centring the intensity-weighted centroid
    # handles both zero-padded and Rician-noise air while skipping a redundant 3rd start
    # when the head is already near FoV centre.
    dims = np.array(volume.shape[::-1], dtype=np.float64)  # (nx, ny, nz)
    fov_mid = (dims - 1) / 2
    centred = subj_affine.copy()
    centred[:3, 3] = -subj_affine[:3, :3] @ fov_mid
    a1, ll1 = register_to_tpm(
        volume, centred, **common, samp=8.0, fwhm=(fwhm + 1) * 16, samples=coarse, **kw
    )
    a1 = a1 @ centred @ np.linalg.inv(subj_affine)
    a2, ll2 = register_to_tpm(
        volume, subj_affine, **common, samp=8.0, fwhm=(fwhm + 1) * 16, samples=coarse, **kw
    )
    starts = [(a1, ll1), (a2, ll2)]
    ll3_str = ""
    if coarse.coords.numel() > 0:
        w = coarse.g.to(torch.float64)
        wsum = float(plinalg.stable_sum(w))
        com_ijk = (
            (plinalg.stable_sum(coarse.coords * w[:, None], dim=0) / wsum).cpu().numpy()
            if wsum > 0
            else coarse.coords.mean(dim=0).cpu().numpy()
        )
        if float(np.linalg.norm(subj_affine[:3, :3] @ (com_ijk - fov_mid))) >= 5.0:
            com_aff = subj_affine.copy()
            com_aff[:3, 3] = -subj_affine[:3, :3] @ com_ijk
            a3, ll3 = register_to_tpm(
                volume, com_aff, **common, samp=8.0, fwhm=(fwhm + 1) * 16, samples=coarse, **kw
            )
            a3 = a3 @ com_aff @ np.linalg.inv(subj_affine)
            starts.append((a3, ll3))
            ll3_str = f", data-centroid ll={ll3:.4f}"
    if verbose:
        print(f"  affine starts: FoV-centre ll={ll1:.4f}, header-origin ll={ll2:.4f}{ll3_str}")
    aff = max(starts, key=lambda pair: pair[1] if math.isfinite(pair[1]) else float("-inf"))[0]

    fine = _Samples(volume, subj_affine, samp, dither=dither, seed=1, empty_is_air=brain_only)
    aff, _ = register_to_tpm(
        volume, subj_affine, **common, samp=samp, fwhm=(fwhm + 1) * 16, init=aff, samples=fine, **kw
    )
    aff, ll = register_to_tpm(
        volume, subj_affine, **common, samp=samp, fwhm=fwhm, init=aff, samples=fine, **kw
    )
    if verbose:
        print(f"  affine refined: ll={ll:.4f}")
    return aff
