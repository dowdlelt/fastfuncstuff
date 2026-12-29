"""spm_maff8 port: TPM-driven affine registration (processing/segment_affine.py)."""

from __future__ import annotations

import math

import numpy as np
import torch

from fastfuncstuff.processing.segment_affine import (
    _Samples,
    affine_to_params,
    affine_to_tpm,
    params_to_affine,
    register_to_tpm,
    skull_removed,
    small_and_surrounded,
)

CPU = torch.device("cpu")


def test_polar_params_round_trip():
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.normal(0, 10, 3), rng.normal(0, 0.2, 3), rng.normal(0, 0.05, 6)])
    np.testing.assert_allclose(affine_to_params(params_to_affine(p)), p, atol=1e-9)


def _rotation(deg: float) -> np.ndarray:
    a = math.radians(deg)
    m = np.eye(4)
    m[1:3, 1:3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    return m


def _synthetic_tpm(n: int = 40, vox: float = 3.0):
    """Nested soft shells (GM-like rim, WM-like core, CSF-like edge) + background."""
    aff = np.diag([vox, vox, vox, 1.0])
    aff[:3, 3] = -vox * (n - 1) / 2
    idx = torch.arange(n, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(idx, idx, idx, indexing="ij")
    c = (n - 1) / 2
    # an ellipsoid, so rotation about x is observable
    r = vox * torch.sqrt((xx - c) ** 2 + ((yy - c) / 1.3) ** 2 + ((zz - c) / 0.8) ** 2)

    def shell(lo, hi):
        return torch.sigmoid((r - lo) / 2.0) * torch.sigmoid((hi - r) / 2.0)

    # an off-centre core-tissue lobe in the rim breaks the remaining symmetry
    lobe = torch.sigmoid(
        (8.0 - vox * torch.sqrt((xx - c - 7) ** 2 + (yy - c - 4) ** 2 + (zz - c + 3) ** 2)) / 2.0
    )
    rim = shell(18, 30) * (1 - lobe)
    core = shell(-99, 18) + shell(18, 30) * lobe
    p = torch.stack([core, rim, shell(30, 38)])
    p = torch.cat([p, (1 - p.sum(0, keepdim=True)).clamp_min(0)])
    p = p / p.sum(0, keepdim=True)
    log_prior = torch.log(p + 1e-4).float()
    return log_prior, aff, p[:, 0, 0, 0].float(), p[:, -1, 0, 0].float()


def test_register_to_tpm_recovers_known_affine():
    """Subject = the TPM's tissue seen through a known affine; registration undoes it."""
    log_prior, tpm_aff, bg_lo, bg_hi = _synthetic_tpm()
    true = _rotation(10.0)
    true[:3, 3] = [5.0, -4.0, 3.0]  # subject world -> TPM world

    n, vox = 48, 2.5
    subj_aff = np.diag([vox, vox, vox, 1.0])
    subj_aff[:3, 3] = -vox * (n - 1) / 2
    idx = torch.arange(n, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(idx, idx, idx, indexing="ij")
    pts = torch.stack([xx, yy, zz], -1).reshape(-1, 3)
    vox2vox = np.linalg.inv(tpm_aff) @ true @ subj_aff
    from fastfuncstuff.processing.segment import apply_affine_pts, sample_tpm_prior

    prior = sample_tpm_prior(
        log_prior, apply_affine_pts(pts, torch.as_tensor(vox2vox)).float(), bg_lo, bg_hi
    )
    means = torch.tensor([60.0, 110.0, 30.0, 5.0])
    gen = torch.Generator().manual_seed(0)
    # each voxel is ONE class drawn from the prior — the model's own generative story. A
    # partial-volume blend (prior @ means) has a genuinely shifted MI optimum, and argmax
    # labels leave a local optimum on the way in from identity.
    label = torch.multinomial(prior.double(), 1, generator=gen)[:, 0]
    img = means[label].reshape(n, n, n) + 3.0 * torch.randn(n, n, n, generator=gen)

    est, _ = register_to_tpm(
        img, subj_aff, log_prior, tpm_aff, bg_lo, bg_hi, samp=2.5, regtype="rigid"
    )
    # compare where it matters: displacement over the head
    corners = np.array([[x, y, z, 1.0] for x in (-40, 40) for y in (-40, 40) for z in (-40, 40)])
    err = np.abs(corners @ (est - true).T)[:, :3].max()
    start = np.abs(corners @ (np.eye(4) - true).T)[:, :3].max()
    assert start > 8.0
    assert err < 1.0, f"max displacement error {err:.2f} mm (started at {start:.1f})"


def test_affine_to_tpm_recovers_off_centre_head_in_zero_padded_fov():
    """A small/child head sitting low in a zero-padded FoV (ds004440 sub-CLC06) can leave
    both the header-origin and FoV-centre starts far off the TPM; the data-centroid start
    must still land inside the basin of attraction."""
    from fastfuncstuff.processing.segment import apply_affine_pts, sample_tpm_prior

    log_prior, tpm_aff, bg_lo, bg_hi = _synthetic_tpm(n=40, vox=3.0)
    # Place the head offset by +45 mm in z inside a large zero-padded FoV, and shift
    # the header origin so header-origin puts it at -45 mm while FoV-centre puts it at +45 mm.
    nz, ny, nx, vox = 72, 48, 48, 2.5
    subj_aff = np.diag([vox, vox, vox, 1.0])
    subj_aff[:3, 3] = [-vox * (nx - 1) / 2, -vox * (ny - 1) / 2, -vox * (nz - 1) / 2 - 45.0]
    # Put the head near the bottom (z_subj = -90), so header-origin puts it at -90 mm
    # and FoV-centre puts it at -45 mm, both far off 0.
    true = np.eye(4)
    true[2, 3] = 90.0

    idx_z = torch.arange(nz, dtype=torch.float64)
    idx_y = torch.arange(ny, dtype=torch.float64)
    idx_x = torch.arange(nx, dtype=torch.float64)
    zz, yy, xx = torch.meshgrid(idx_z, idx_y, idx_x, indexing="ij")
    pts = torch.stack([xx, yy, zz], -1).reshape(-1, 3)
    vox2vox = np.linalg.inv(tpm_aff) @ true @ subj_aff
    prior = sample_tpm_prior(
        log_prior, apply_affine_pts(pts, torch.as_tensor(vox2vox)).float(), bg_lo, bg_hi
    )
    means = torch.tensor([60.0, 110.0, 30.0, 0.0])  # background = 0 (like air-masked T1w)
    gen = torch.Generator().manual_seed(1)
    label = torch.multinomial(prior.double(), 1, generator=gen)[:, 0]
    img = means[label].reshape(nz, ny, nx)
    img = torch.where(img > 0, img + 2.0 * torch.randn(nz, ny, nx, generator=gen), img)

    est = affine_to_tpm(img, subj_aff, log_prior, tpm_aff, bg_lo, bg_hi, samp=3.0, regtype="rigid")
    assert abs(est[2, 3] - true[2, 3]) < 5.0, f"z translation {est[2, 3]:.1f} vs {true[2, 3]:.1f}"


def _brain_in_a_head():
    """A 1.4 l ball of brain in a 4 l ball of head, 3 mm voxels, on a 65-voxel cube."""
    n = 65
    ax = torch.arange(n, dtype=torch.float64) - n // 2
    zz, yy, xx = torch.meshgrid(ax, ax, ax, indexing="ij")
    r = torch.sqrt(xx**2 + yy**2 + zz**2) * 3.0
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    return (r < 69.4).double() * 100, (r < 98.5).double() * 50, affine


def test_small_and_surrounded_knows_a_brain_from_a_head_and_from_a_slab():
    brain, head, affine = _brain_in_a_head()
    assert small_and_surrounded(brain, affine)
    assert not small_and_surrounded(torch.maximum(brain, head), affine)
    assert not small_and_surrounded(torch.zeros_like(brain), affine)
    # A slab of a head fills little, but its cut faces are full of tissue.
    slab = torch.maximum(brain, head)[28:38]
    assert 0 < float((slab != 0).sum()) * 27e-6 < 2.3
    assert not small_and_surrounded(slab, affine)


def test_empty_voxels_count_only_when_asked():
    brain, _, affine = _brain_in_a_head()
    kw = dict(dither=0.0, seed=1)
    without = _Samples(brain, affine, 9.0, **kw)
    counted = _Samples(brain, affine, 9.0, empty_is_air=True, **kw)
    assert counted.coords.shape[0] == brain[::3, ::3, ::3].numel()
    assert without.coords.shape[0] == int((brain[::3, ::3, ::3] != 0).sum())


def test_a_small_whole_head_is_not_taken_for_a_bare_brain(monkeypatch):
    """Both are small with zeros all round; only their place in the template differs."""
    from fastfuncstuff.processing import segment_affine

    brain, head, affine = _brain_in_a_head()
    outside = torch.where(brain > 0, 0.01, 0.97)
    log_prior = torch.stack([torch.where(brain > 0, 0.33, 0.01)] * 3 + [outside]).log()
    bg = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    # Heads differ in size; the alignment takes that out, so here it is known.
    small = affine @ np.diag([0.8, 0.8, 0.8, 1.0])
    monkeypatch.setattr(segment_affine, "affine_to_tpm", lambda *a, **k: np.diag([1.25] * 3 + [1]))
    whole = torch.maximum(brain, head)
    assert small_and_surrounded(whole, small)
    assert not skull_removed(whole, small, log_prior, affine, bg, bg)
    assert skull_removed(brain, small, log_prior, affine, bg, bg)


def test_head_mask_leaves_out_air_and_no_tissue():
    from fastfuncstuff.processing.segment_affine import head_mask

    n = 48
    ax = np.arange(n) - n / 2 + 0.5
    # Voxels of 2, 3 and 4 mm along x, y and z. The image ends in the middle of the head, at
    # z = 0, so that dark skull parts the scalp from the brain everywhere.
    z, y, x = np.meshgrid(4.0 * np.arange(n), 3.0 * ax, 2.0 * ax, indexing="ij")
    r = np.sqrt((z / 1.5) ** 2 + y**2 + x**2)
    head = r < 44
    air = np.abs(np.random.default_rng(0).normal(0, 2, head.shape))
    image = np.where(head, 100.0, air)
    skull = (r > 26) & (r < 34)
    image[skull] = 1.0
    image[2, 2, 2] = 500.0  # a stray bright voxel is no head
    got = head_mask(torch.as_tensor(image), np.array([2.0, 3.0, 4.0])).numpy()
    assert got[head & ~skull].all()
    assert not got[r > 44 + 1.5 * 8].any()
    # Three mm reach the next voxel along y, but not along z.
    side = np.flatnonzero(head[0, :, n // 2])[-1]
    assert got[0, side + 1, n // 2] and not got[0, side + 3, n // 2]
    top = np.flatnonzero(head[:, n // 2, n // 2])[-1]
    assert not got[top + 1, n // 2, n // 2]


def test_a_mask_leaves_voxels_out_of_the_fit_as_zeros_would():
    from fastfuncstuff.processing.segment import fit_segment

    brain, head, affine = _brain_in_a_head()
    noise = torch.randn(brain.shape, generator=torch.Generator().manual_seed(0))
    image = (torch.maximum(brain, head) + 5 + noise).float()
    inside = head > 0
    outside = torch.where(inside, 0.02, 0.94)
    gray = torch.where(brain > 0, 0.9, 0.02)
    log_prior = torch.stack([gray, 1 - gray - outside, outside]).clamp_min(1e-3).log().float()
    bg = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    at = torch.as_tensor(affine)
    kw = dict(samp=6.0, n_iter=2, min_iter=1, fit_warp=False, verbose=False)

    def fit(volume, **more):
        eye = torch.eye(4, dtype=torch.float64)
        return fit_segment(volume, at, log_prior, at, bg, bg, eye, **kw, **more)

    masked = fit(image, fit_mask=inside)
    zeroed = fit(torch.where(inside, image, 0.0))
    torch.testing.assert_close(masked["means"], zeroed["means"])
    torch.testing.assert_close(masked["coef"], zeroed["coef"])
    assert not torch.allclose(masked["means"], fit(image)["means"], rtol=1e-3)


def test_writing_only_a_box_around_the_brain_changes_nothing_in_it():
    from fastfuncstuff.processing.segment import box_in_input, cast_labels_to_input, segment_apply

    n = (34, 40, 46)  # z, y, x, all different, to catch a swapped axis
    z, y, x = torch.meshgrid(*(torch.arange(k, dtype=torch.float64) for k in n), indexing="ij")
    affine = torch.diag(torch.tensor([3.0, 3.0, 3.0, 1.0], dtype=torch.float64))
    r = 3.0 * torch.sqrt((z - 14) ** 2 + (y - 18) ** 2 + (x - 26) ** 2)
    gray, white = torch.sigmoid((24 - r) / 2), torch.sigmoid((14 - r) / 2)
    prior = torch.stack([gray - white, white, 1 - gray]).clamp_min(1e-4)
    bg = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    rng = torch.Generator().manual_seed(0)
    image = 20 + 50 * (r < 24) + 40 * (r < 14) + 3 * torch.randn(n, generator=rng)
    sk, grid = (3, 3, 3), tuple(len(range(0, k, 3)) for k in n)
    fit = {
        "n_tissue": 3, "sk": sk, "vox": (3.0, 3.0, 3.0), "bias_shape": (2, 2, 2),
        "coef": 0.5 * torch.randn(1, 2, 2, 2, generator=rng),
        "twarp": torch.randn(*grid, 3, generator=rng), "vox2vox": torch.eye(4).double(),
        "means": torch.tensor([[70.0, 110.0, 20.0]]).double(),
        "covs": torch.full((1, 1, 3), 60.0).double(), "mix": torch.ones(3).double(),
        "tissue_of": torch.arange(3), "wp": torch.ones(3).double() / 3,
    }  # fmt: skip
    box = box_in_input(gray > 0.1, fit, n)
    assert all((s.stop - s.start) < k for s, k in zip(box, n, strict=True))
    args = (image.float(), prior.log().float(), bg, bg, fit)
    whole = segment_apply(*args, verbose=False)
    part = segment_apply(*args, box=box, verbose=False)
    torch.testing.assert_close(part["corrected"], whole["corrected"])
    torch.testing.assert_close(part["bias"], whole["bias"])
    brain = whole["posteriors"][:2].sum(0) > 0.3
    assert brain.any()
    a, b = whole["posteriors"][:, brain], part["posteriors"][:, brain]
    torch.testing.assert_close(b, a, atol=1e-5, rtol=1e-5)
    assert torch.equal(part["posteriors"][:2].sum(0) > 0.3, brain)

    labels = (gray > 0.5).int() + (white > 0.5).int()
    every = cast_labels_to_input(labels, affine, affine, fit, n)
    assert torch.equal(cast_labels_to_input(labels, affine, affine, fit, n, box=box), every)
    assert set(every.unique().tolist()) == {0, 1, 2}
