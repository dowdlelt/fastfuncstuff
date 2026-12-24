"""Tests for processing/b0fmap.py (B0 GRE fieldmap -> undistortion warp)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from fastfuncstuff.processing.b0fmap import (
    condition_field,
    extend_field_along_pe,
    field_to_pe_warp,
    read_echo_times,
    read_epi_geometry,
    synthesize_distorted,
)
from fastfuncstuff.processing.blipflip import _jacobian_pe


def _smooth_field(shape=(12, 20, 20), amp=60.0):
    """A smooth, sign-changing Hz field — a caricature of a sinus dropout."""
    nz, ny, nx = shape
    z, y, x = torch.meshgrid(
        torch.linspace(-1, 1, nz),
        torch.linspace(-1, 1, ny),
        torch.linspace(-1, 1, nx),
        indexing="ij",
    )
    return amp * torch.exp(-((y + 0.4) ** 2 + x**2) / 0.3) - 0.3 * amp * z


class TestExtendAlongPE:
    """Growth beyond the mask must be 1-D along PE. Isotropic fill propagates the field
    along the boundary *normal*, so at a curved skull it carries a large value out
    sideways that was inherited from tissue lying medially — and the subsequent decay of
    that value then folds the warp. Folds were overwhelmingly extra-cerebral because of it.
    """

    def test_boundary_value_is_held_then_decays(self):
        f = torch.zeros(4, 20, 4)
        m = torch.zeros_like(f, dtype=torch.bool)
        m[:, 8:12, :] = True
        f[:, 8:12, :] = 50.0
        out, sup = extend_field_along_pe(f, m, 1, hold_vox=3, decay_vox=4)

        assert torch.allclose(out[:, 8:12, :], torch.full_like(out[:, 8:12, :], 50.0))
        assert torch.allclose(out[:, 12:15, :], torch.full_like(out[:, 12:15, :], 50.0))
        assert out[0, 19, 0] < 25.0, "must decay far from the object"
        assert bool(sup.all()), "every column touching the object is defined"

    def test_no_growth_orthogonal_to_pe(self):
        """A column that never touches the object stays exactly zero, so its warp is the
        identity — the property isotropic filling destroys."""
        f = torch.zeros(6, 20, 6)
        m = torch.zeros_like(f, dtype=torch.bool)
        m[2:4, 8:12, 2:4] = True
        f[2:4, 8:12, 2:4] = 80.0
        out, sup = extend_field_along_pe(f, m, 1, hold_vox=4, decay_vox=4)

        off = torch.ones_like(f, dtype=torch.bool)
        off[2:4, :, 2:4] = False  # every column NOT passing through the object
        assert float(out[off].abs().max()) == 0.0
        assert not bool(sup[off].any())

    def test_jac_margin_guarantees_no_fold(self):
        """The decay length is widened per column so |d(disp)/d(PE)| stays under the
        margin — which is what actually keeps the Jacobian positive out in the halo."""
        f = torch.zeros(2, 40, 2)
        m = torch.zeros_like(f, dtype=torch.bool)
        m[:, 18:22, :] = True
        f[:, 18:22, :] = 300.0  # a big field: 300 Hz * 0.035 s ~ 10 voxels of shift
        readout = 0.035

        loose, _ = extend_field_along_pe(f, m, 1, hold_vox=0, decay_vox=2, disp_per_unit=0.0)
        safe, _ = extend_field_along_pe(
            f, m, 1, hold_vox=0, decay_vox=2, disp_per_unit=readout, jac_margin=0.5
        )
        assert float(_jacobian_pe(loose * readout, 1).min()) < 0, "short decay must fold"
        assert float(_jacobian_pe(safe * readout, 1).min()) > 0.4, "margin must prevent it"

    def test_interior_gaps_are_interpolated(self):
        """A dropout hole inside the object is bridged, not left as a spike to zero."""
        f = torch.zeros(2, 12, 2)
        m = torch.ones_like(f, dtype=torch.bool)
        f[:, :, :] = torch.linspace(0, 110, 12).reshape(1, 12, 1)
        m[:, 5:7, :] = False
        out, _ = extend_field_along_pe(f * m, m, 1, hold_vox=2, decay_vox=4)
        expected = torch.linspace(0, 110, 12)[5:7]
        assert torch.allclose(out[0, 5:7, 0], expected, atol=1e-4)

    @pytest.mark.parametrize("pe_tdim", [0, 1, 2])
    def test_axis_selection(self, pe_tdim):
        f = torch.zeros(9, 9, 9)
        m = torch.zeros_like(f, dtype=torch.bool)
        sl = [slice(None)] * 3
        sl[pe_tdim] = slice(4, 5)
        f[tuple(sl)] = 40.0
        m[tuple(sl)] = True
        out, _ = extend_field_along_pe(f, m, pe_tdim, hold_vox=1, decay_vox=2)
        # Growth happens only along pe_tdim, so the result is constant on the other axes.
        moved = out.movedim(pe_tdim, -1)
        assert torch.allclose(moved, moved[0:1, 0:1, :].expand_as(moved))


class TestConditionField:
    def test_taper_reaches_zero_far_from_the_object(self):
        field = _smooth_field(shape=(16, 32, 32))
        mask = torch.zeros_like(field, dtype=torch.bool)
        mask[6:10, 13:19, 13:19] = True
        out, support = condition_field(
            field, mask, (2.0, 2.0, 2.0), 1, fwhm_mm=0.0, extend_mm=4.0, rolloff_mm=4.0
        )
        assert float(out[0, 0, 0].abs()) < 1e-3, "far air must decay to zero"
        assert float(out[mask].abs().mean()) > 1.0, "the object's field must survive"
        assert support.sum() >= mask.sum()

    def test_smoothing_is_weighted_not_diluted_at_the_edge(self):
        """Normalised convolution must not drag the mask-edge field toward the zeros
        outside it — that would be a systematic underestimate exactly at the brain edge."""
        field = torch.full((8, 16, 16), 50.0)
        mask = torch.zeros_like(field, dtype=torch.bool)
        mask[:, 4:12, 4:12] = True
        out, _ = condition_field(
            field, mask, (2.0, 2.0, 2.0), 1, fwhm_mm=6.0, extend_mm=0.0, rolloff_mm=0.0
        )
        # A constant field stays constant inside the mask, edge included.
        assert torch.allclose(out[mask], torch.full_like(out[mask], 50.0), atol=1e-2)

    def test_anisotropic_voxels_use_per_axis_sigma(self):
        """A physical FWHM on an anisotropic grid must smooth fewer voxels along the
        thick axis; a scalar sigma would over-smooth it."""
        field = torch.zeros((16, 16, 16))
        field[8, 8, 8] = 100.0
        mask = torch.ones_like(field, dtype=torch.bool)
        out, _ = condition_field(
            field, mask, (8.0, 1.0, 1.0), 1, fwhm_mm=6.0, extend_mm=0.0, rolloff_mm=0.0
        )
        spread_z = float(out[:, 8, 8].abs().sum() - out[8, 8, 8].abs())
        spread_x = float(out[8, 8, :].abs().sum() - out[8, 8, 8].abs())
        assert spread_x > 3 * spread_z


class TestFieldToWarp:
    @pytest.mark.parametrize("pe_dir", ["i", "j", "k", "j-"])
    def test_pull_and_inverse_compose_to_identity(self, pe_dir):
        field = _smooth_field(shape=(16, 24, 24), amp=25.0)
        pull, inv, pe_tdim = field_to_pe_warp(field, readout_s=0.03, pe_dir=pe_dir)

        # Applying the pull warp then the inverse must return each voxel to itself.
        g = pull.movedim(pe_tdim, -1)
        h = inv.movedim(pe_tdim, -1)
        n = g.shape[-1]
        idx = torch.arange(n, dtype=g.dtype).expand_as(g)
        from fastfuncstuff.processing.medic import _interp_along_last_axis

        residual = (h + _interp_along_last_axis(g, idx + h)).abs()
        # Ignore the two edge voxels, where the 1-D inverse clamps by construction.
        assert float(residual[..., 2:-2].max()) < 0.05

    def test_sign_flips_with_pe_polarity(self):
        field = _smooth_field()
        pos, _, _ = field_to_pe_warp(field, 0.03, "j")
        neg, _, _ = field_to_pe_warp(field, 0.03, "j-")
        assert torch.allclose(pos, -neg)

    def test_displacement_scales_with_readout(self):
        field = _smooth_field()
        a, _, _ = field_to_pe_warp(field, 0.02, "j")
        b, _, _ = field_to_pe_warp(field, 0.04, "j")
        assert torch.allclose(2 * a, b)

    def test_bad_pe_dir_rejected(self):
        with pytest.raises(ValueError, match="phase-encode"):
            field_to_pe_warp(_smooth_field(), 0.03, "q")


class TestSynthesizeDistorted:
    def test_round_trip_recovers_the_undistorted_image(self):
        """Forward-warp an image through the field, pull it back with the warp, and the
        original must return. This is the whole correctness claim of the warp convention:
        the GRE field IS the pull warp, no inversion."""
        torch.manual_seed(0)
        nz, ny, nx = 12, 32, 32
        # A smooth image — an interpolation round trip cannot preserve sharp edges.
        z, y, x = torch.meshgrid(
            torch.linspace(-1, 1, nz),
            torch.linspace(-1, 1, ny),
            torch.linspace(-1, 1, nx),
            indexing="ij",
        )
        img = torch.exp(-(y**2 + x**2 + z**2) / 0.5) + 0.3 * torch.cos(3 * y)

        field = _smooth_field(shape=(nz, ny, nx), amp=20.0)
        pull, inv, pe_tdim = field_to_pe_warp(field, readout_s=0.03, pe_dir="j")
        assert float(pull.abs().max()) > 0.5, "test needs a non-trivial displacement"

        distorted = synthesize_distorted(img, inv, pe_tdim)
        from fastfuncstuff.processing.blipflip import _resample_pe

        back = _resample_pe(distorted, pull, pe_tdim)

        interior = (slice(None), slice(6, -6), slice(6, -6))
        err = (back[interior] - img[interior]).abs().max()
        assert float(err) < 0.05, f"round-trip error {float(err):.4f}"

    def test_identity_field_is_a_no_op(self):
        img = _smooth_field()
        zero = torch.zeros_like(img)
        _, inv, pe_tdim = field_to_pe_warp(zero, 0.03, "j")
        assert torch.allclose(synthesize_distorted(img, inv, pe_tdim), img, atol=1e-5)

    def test_jacobian_is_positive_for_a_mild_field(self):
        field = _smooth_field(amp=15.0)
        pull, _, pe_tdim = field_to_pe_warp(field, 0.03, "j")
        assert float(_jacobian_pe(pull, pe_tdim).min()) > 0


class TestSidecars:
    def test_echo_times_from_multi_echo_sidecars(self, tmp_path):
        paths = []
        for i, te in enumerate([0.004, 0.00711], start=1):
            nii = tmp_path / f"sub-1_phase{i}.nii.gz"
            nii.touch()
            (tmp_path / f"sub-1_phase{i}.json").write_text(json.dumps({"EchoTime": te}))
            paths.append(str(nii))
        assert read_echo_times(paths) == pytest.approx([4.0, 7.11])

    def test_phasediff_sidecar_collapses_to_delta_te(self, tmp_path):
        nii = tmp_path / "sub-1_phasediff.nii.gz"
        nii.touch()
        (tmp_path / "sub-1_phasediff.json").write_text(
            json.dumps({"EchoTime1": 0.004, "EchoTime2": 0.00646})
        )
        assert read_echo_times([str(nii)], phasediff=True) == pytest.approx([2.46])

    def test_missing_sidecar_returns_none(self, tmp_path):
        nii = tmp_path / "sub-1_phase1.nii.gz"
        nii.touch()
        assert read_echo_times([str(nii)]) is None

    def test_epi_geometry(self, tmp_path):
        nii = tmp_path / "sub-1_bold.nii.gz"
        nii.touch()
        (tmp_path / "sub-1_bold.json").write_text(
            json.dumps({"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.03465})
        )
        assert read_epi_geometry(str(nii)) == ("j-", pytest.approx(0.03465))

    def test_epi_geometry_falls_back_to_echo_spacing(self, tmp_path):
        nii = tmp_path / "sub-1_bold.nii.gz"
        nii.touch()
        (tmp_path / "sub-1_bold.json").write_text(
            json.dumps(
                {
                    "PhaseEncodingDirection": "j",
                    "EffectiveEchoSpacing": 0.00055,
                    "ReconMatrixPE": 64,
                }
            )
        )
        pe, trt = read_epi_geometry(str(nii))
        assert pe == "j"
        assert trt == pytest.approx(0.00055 * 63)


class TestPhaseScaling:
    """Raw scanner phase is converted to radians by us, never by ROMEO, and every echo
    is scaled from its OWN min/max. Measured: ROMEO pools the whole 4-D, so widening one
    echo's range halves another echo's scaling (6.2832 -> 3.1424 rad). SPM does it per
    image (``pm_scale_phase.m``), and so do we.
    """

    def test_scaling_is_independent_across_echoes(self, monkeypatch):
        """Widening one echo's range must not change what another echo maps to — the
        property ROMEO's pooled rescale violates."""
        from fastfuncstuff.processing import b0fmap as B

        monkeypatch.setattr(B, "romeo_available", lambda _binary: True)

        base = np.linspace(1024, 3072, 64, dtype=np.float32).reshape(1, 1, 64, 1)

        def scaled(second):
            ph = np.concatenate([base, second], axis=-1)
            captured = {}

            def fake(cmd, **kw):  # stop before ROMEO; we only want the converted phase
                import nibabel as nib

                captured["phase"] = np.asarray(
                    nib.load(str(cmd[cmd.index("-p") + 1])).dataobj, dtype=np.float32
                )
                raise RuntimeError("stop")

            monkeypatch.setattr(B.subprocess, "run", fake)
            with pytest.raises(RuntimeError, match="stop"):
                B.run_romeo(ph, np.ones_like(ph), [4.0, 8.0], np.eye(4), verbose=False)
            return captured["phase"][..., 0]

        narrow_mate = scaled(base.copy())
        wide_mate = scaled(np.linspace(0, 4095, 64, dtype=np.float32).reshape(1, 1, 64, 1))
        assert np.allclose(narrow_mate, wide_mate, atol=1e-5)
        assert narrow_mate.min() == pytest.approx(-np.pi, abs=1e-5)
        assert narrow_mate.max() == pytest.approx(np.pi, abs=1e-5)


def test_phasediff_with_two_magnitudes_uses_the_first(tmp_path, monkeypatch):
    """Bug of record (ds003427): a Siemens phasediff ships magnitude1 AND
    magnitude2; both went to ROMEO beside the one phase image and it refused."""
    import nibabel as nib
    import numpy as np

    from fastfuncstuff.cli import util_b0fmap
    from fastfuncstuff.processing import b0fmap as B

    def img(name, value):
        p = tmp_path / name
        nib.save(nib.Nifti1Image(np.full((4, 4, 4), value, np.float32), np.eye(4)), p)
        return str(p)

    pd, m1, m2 = img("pd.nii.gz", 0.5), img("m1.nii.gz", 100.0), img("m2.nii.gz", 50.0)
    seen = {}

    class StopError(Exception):
        pass

    def fake_romeo(phase, magnitude, tes_ms, affine, **kw):
        seen["mag"] = magnitude
        raise StopError

    monkeypatch.setattr(B, "run_romeo", fake_romeo)
    argv = [
        "-phasediff",
        pd,
        "-magnitude",
        m1,
        m2,
        "-te",
        "4.08",
        "5.1",
        "-pe_dir",
        "j-",
        "-readout",
        "0.06",
        "-no_match",
        "-prefix",
        str(tmp_path / "out"),
        "-device",
        "cpu",
        "-verb",
        "0",
    ]
    with pytest.raises(StopError):
        util_b0fmap.main(argv)
    assert seen["mag"].shape[-1] == 1 and float(seen["mag"].max()) == 100.0


def test_sign_flag_parses_both_forced_values():
    """Bug of record: choices '1'/'-1' could never be given, because the parser
    also has -1Dmatrix_apply and so reads '-1' as an option."""
    from fastfuncstuff.cli.util_b0fmap import create_parser

    for v in ("auto", "keep", "flip"):
        assert create_parser().parse_args(["-prefix", "x", "-sign", v]).sign == v


def test_the_configured_romeo_is_used_unless_one_is_named(monkeypatch, tmp_path):
    # ffs_util_config's romeo entry was read by nothing: only a romeo on PATH ever ran.
    from fastfuncstuff.processing.b0fmap import find_romeo, romeo_available

    exe = tmp_path / "romeo"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setenv("ROMEO_PATH", str(exe))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert find_romeo() == str(exe) and romeo_available()
    assert find_romeo("/other/romeo") == "/other/romeo"
