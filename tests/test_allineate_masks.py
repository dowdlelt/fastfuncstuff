"""-source_mask / -base_mask: masking for the fit without a 3dcalc step."""

from __future__ import annotations

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as ndshift

from fastfuncstuff.cli.allineate import main


def _save(path, arr, affine):  # arr is (nx, ny, nz), NIfTI order
    nib.save(nib.Nifti1Image(np.asarray(arr, np.float32), affine), str(path))


def _textured(n=32, seed=1):
    rng = np.random.default_rng(seed)
    vol = gaussian_filter(rng.normal(size=(n, n, n)), 2.0)
    vol = (vol - vol.min()) / np.ptp(vol)
    vol[:4], vol[-4:], vol[:, :4], vol[:, -4:], vol[:, :, :4], vol[:, :, -4:] = 0, 0, 0, 0, 0, 0
    return vol * 100


def test_base_mask_restricts_the_weight_even_from_another_grid(tmp_path):
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    vol = _textured(n=20)
    _save(tmp_path / "base.nii", vol, aff)
    _save(tmp_path / "src.nii", vol, aff)
    # The mask on a 1 mm grid covering the same space: its left half is "in".
    fine = np.zeros((40, 40, 40), np.float32)
    fine[:20] = 1
    _save(tmp_path / "mask.nii", fine, np.diag([1.0, 1.0, 1.0, 1.0]))
    main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / "src.nii"),
          "-prefix", str(tmp_path / "out.nii"), "-base_mask", str(tmp_path / "mask.nii"),
          "-save_weight", str(tmp_path / "w.nii"), "-rigid", "-superfast", "-device", "cpu",
          "-verb", "0"])  # fmt: skip
    w = nib.load(tmp_path / "w.nii").get_fdata()
    assert w[10:].max() == 0  # base x >= 20 mm is outside the mask
    assert w[:10].max() > 0


def test_source_mask_masks_the_fit_but_not_the_output(tmp_path):
    """The mask applies to the fit only (the user's 3dcalc step), never the output."""
    n = 24
    rng = np.random.default_rng(2)
    tex = gaussian_filter(rng.normal(size=(n, n, n)), 1.5)
    tex = (tex - tex.min()) / np.ptp(tex) * 100 + 20
    r = np.linalg.norm(np.indices((n, n, n)) - (n - 1) / 2, axis=0)
    base = tex * (r < 8)
    src = ndshift(base, (1.5, -1.0, 0.0), order=3)
    src[1:6, 1:6, 1:22] = 300.0  # something outside the object, as a VASO edge might be
    for name, arr in (("base", base), ("src", src), ("keep", r < 10)):
        _save(tmp_path / f"{name}.nii", arr, np.eye(4))
    mat = tmp_path / "m.aff12.1D"
    main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / "src.nii"),
          "-source_mask", str(tmp_path / "keep.nii"), "-prefix", str(tmp_path / "out.nii"),
          "-1Dmatrix_save", str(mat), "-rigid", "-cost", "ls", "-nocmass", "-superfast",
          "-device", "cpu", "-verb", "0"])  # fmt: skip
    m = np.loadtxt(mat).reshape(3, 4)
    # DICOM x/y are negated from NIfTI: the 1.5 / -1.0 voxel shift reads -1.5 / +1.0
    np.testing.assert_allclose(m[:, 3], [-1.5, 1.0, 0.0], atol=0.1)
    assert nib.load(tmp_path / "out.nii").get_fdata().max() > 250  # output unmasked


def test_base_mask_survives_a_coarser_work_grid(tmp_path):
    """A source coarser than the base moves the search onto a work grid (-work_dxyz auto,
    the EPI -> T1 case). The mask, given on the base grid, must follow it there: it
    used to raise 'base_mask is not on the base grid', so -base_mask could not be used
    for EPI to T1 at all. The fit must also still respect it on the final base grid."""
    fine = np.diag([1.0, 1.0, 1.0, 1.0])
    vol = _textured(n=40)
    _save(tmp_path / "base.nii", vol, fine)
    coarse = vol[::2, ::2, ::2]
    _save(tmp_path / "src.nii", coarse, np.diag([2.0, 2.0, 2.0, 1.0]))
    half = np.zeros((40, 40, 40), np.float32)
    half[:20] = 1
    _save(tmp_path / "mask.nii", half, fine)
    main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / "src.nii"),
          "-prefix", str(tmp_path / "out.nii"), "-base_mask", str(tmp_path / "mask.nii"),
          "-save_weight", str(tmp_path / "w.nii"), "-rigid", "-superfast", "-device", "cpu",
          "-verb", "0"])  # fmt: skip
    w = nib.load(tmp_path / "w.nii").get_fdata()
    assert w.shape == (40, 40, 40)  # the final rung's weight, on the base grid
    assert w[20:].max() == 0
    assert w[:20].max() > 0


def test_ov_partial_off_drops_the_overlap_term_for_a_slab_only(tmp_path, monkeypatch):
    """-ov_partial off: a slab's true pose does not cover 99.5% of the smaller automask,
    so AFNI's overlap term pulls it off the answer (synthbench: ov 0.92 at the truth on a
    25% slab). The term must go for the slab and stay for a full-FoV source, and keep
    must leave both as AFNI has them."""
    import importlib

    A = importlib.import_module("fastfuncstuff.processing.allineate")
    seen: list[float] = []
    real = A.CostContext

    def spy(**kw):
        seen.append(kw["ov_weight"])
        return real(**kw)

    monkeypatch.setattr(A, "CostContext", spy)
    vol = _textured(n=40)
    _save(tmp_path / "base.nii", vol, np.eye(4))
    _save(tmp_path / "full.nii", vol, np.eye(4))
    slab_aff = np.eye(4)
    slab_aff[2, 3] = 14.0
    _save(tmp_path / "slab.nii", vol[:, :, 14:24], slab_aff)

    def ov_weights(src, mode, cost="lpc+"):
        seen.clear()
        main(["-base", str(tmp_path / "base.nii"), "-source", str(tmp_path / src),
              "-prefix", str(tmp_path / f"o_{src}_{mode}.nii"), "-cost", cost,
              "-ov_partial", mode, "-rigid", "-superfast", "-device", "cpu", "-verb", "0"])  # fmt: skip
        return set(seen)

    assert ov_weights("slab.nii", "off") == {0.0}
    assert ov_weights("full.nii", "off") == {0.4}
    assert ov_weights("slab.nii", "keep") == {0.4}
    # the default: -cost auto drops it by itself (ds002295 3495 kept headers 25 mm off),
    # an explicit +ZZ cost stays AFNI's
    assert ov_weights("slab.nii", "auto", "auto") == {0.0}
    assert ov_weights("full.nii", "auto", "auto") == {0.4}
    assert ov_weights("slab.nii", "auto") == {0.4}
