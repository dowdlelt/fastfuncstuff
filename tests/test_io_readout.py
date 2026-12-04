"""total_readout_time: the BIDS readout, derived from echo spacing when absent."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest

from fastfuncstuff.io.headers import total_readout_time


def test_explicit_value_wins():
    meta = {"TotalReadoutTime": 0.05, "EffectiveEchoSpacing": 0.001, "ReconMatrixPE": 64}
    assert total_readout_time(meta) == 0.05


def test_echo_spacing_times_recon_matrix_minus_one():
    # NARPS ds001734: 0.000275 s x (106 - 1)
    meta = {"EffectiveEchoSpacing": 0.000275, "ReconMatrixPE": 106}
    assert total_readout_time(meta) == pytest.approx(0.028875)


def test_recon_matrix_beats_caller_matrix():
    # ReconMatrixPE is the BIDS definition; an interpolated image matrix is not.
    meta = {"EffectiveEchoSpacing": 0.001, "ReconMatrixPE": 64}
    assert total_readout_time(meta, n_pe=128) == pytest.approx(0.063)


@pytest.mark.parametrize(("pe", "expected_n"), [("j-", 30), ("i", 20), ("k", 10)])
def test_matrix_read_along_the_pe_axis_of_the_header(tmp_path, pe, expected_n):
    path = tmp_path / "bold.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((20, 30, 10, 2), np.float32), np.eye(4)), path)
    meta = {"EffectiveEchoSpacing": 0.001, "PhaseEncodingDirection": pe}
    assert total_readout_time(meta, path) == pytest.approx(0.001 * (expected_n - 1))


def test_unknown_when_nothing_to_derive_from(tmp_path):
    assert total_readout_time({}) is None
    assert total_readout_time({"EffectiveEchoSpacing": 0.001}) is None  # no matrix, no image
    meta = {"EffectiveEchoSpacing": 0.001, "PhaseEncodingDirection": "j"}
    assert total_readout_time(meta, tmp_path / "missing.nii.gz") is None
