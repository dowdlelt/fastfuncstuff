"""Physiological noise from the data (processing/physio.py).

Synthetic multiband runs carry a heartbeat in the magnitude and breathing in the
phase, each sampled at every slice's own acquisition time -- so the volume rate
aliases the heartbeat and only an excitation-rate reading can recover it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from fastfuncstuff.processing import physio

CPU = torch.device("cpu")
TR = 1.0
F_CARD = 1.15  # Hz: aliased to 0.15 Hz at the 1 Hz volume rate
F_RESP = 0.25


def _mb_slice_times(nz: int, mb: int, fill: float = 1.0) -> np.ndarray:
    """Interleaved multiband timing: slice k and k + nz/mb share an excitation. The
    excitations span ``fill`` of the TR, leaving a gap before the next volume, as real
    sequences do (TASKFORCE: 17 excitations 0.0575-0.06 s apart, then 0.08 s)."""
    n_exc = nz // mb
    order = list(range(0, n_exc, 2)) + list(range(1, n_exc, 2))
    st = np.zeros(nz)
    for pos, g in enumerate(order):
        for m in range(mb):
            st[g + m * n_exc] = pos * fill * TR / n_exc
    return st


def _synthetic_run(
    nt=240,
    shape=(12, 12, 20),
    mb=2,
    card=0.01,
    resp=0.15,
    noise=0.01,
    seed=0,
    fill=1.0,
    harmonic=0.0,
):
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    st = _mb_slice_times(nz, mb, fill)
    t = np.arange(nt)[None, :] * TR + st[:, None]  # (nz, nt) acquisition times
    base = 100.0 + 20.0 * rng.random(shape)
    theta = 2 * np.pi * F_CARD * t
    heart = card * (np.cos(theta) + harmonic * np.cos(2 * theta - 0.5))  # fractional
    breath = resp * np.sin(2 * np.pi * F_RESP * t)  # radians of field phase
    mag = base[..., None] * (
        1.0 + heart[None, None] + noise * rng.standard_normal((nx, ny, nz, nt))
    )
    static = rng.uniform(-np.pi, np.pi, shape)
    ph = static[..., None] + breath[None, None] + 0.02 * rng.standard_normal((nx, ny, nz, nt))
    ph = np.angle(np.exp(1j * ph)) * (4096 / np.pi)  # raw Siemens units, wrapped
    return mag.astype(np.float32), ph.astype(np.float32), st, t


def test_excitation_groups_order_by_time_and_tolerate_rounding():
    st = np.array([0.5, 0.0, 0.25, 0.5004, 0.0, 0.2499])
    group, times = physio.excitation_groups(st)
    assert list(group) == [2, 0, 1, 2, 0, 1]
    np.testing.assert_allclose(times, [0.0, 0.2499, 0.5])


def test_trailing_noise_volumes_counts_only_the_collapsed_tail():
    means = np.r_[np.full(50, 100.0), 98.0, 3.0, 2.0, 4.0]
    assert physio.trailing_noise_volumes(means) == 3
    assert physio.trailing_noise_volumes(np.full(20, 100.0)) == 0


def test_heart_rate_comes_from_the_excitation_rate_not_the_aliased_volume_rate():
    """1.15 Hz is invisible at 1 Hz sampling (it lands at 0.15 Hz); at the excitation
    rate (10 Hz here) it is recovered, and so is breathing from phase."""
    mag, ph, st, _ = _synthetic_run()
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    t, x = tr_.series("magnitude")
    _, f_card, _ = physio.track_rate(t, x, physio.CARDIAC_BAND, 20.0)
    t, x = tr_.series("phase")
    _, f_resp, _ = physio.track_rate(t, x, physio.RESP_BAND, 40.0)
    assert abs(np.median(f_card) - F_CARD) < 0.02
    assert abs(np.median(f_resp) - F_RESP) < 0.02


def test_rates_are_right_when_excitations_leave_a_gap_in_the_tr():
    """Excitations packed into 90 % of the TR: read as evenly spaced at 1/median spacing
    the series runs 10 % slow, and every frequency comes out 10 % low (2 % on TASKFORCE,
    1.3-1.7/min under the reviewed beats). Rates must come out at the true frequencies,
    and the cardiac regressor must still fit each slice's own heartbeat."""
    mag, ph, st, t = _synthetic_run(nt=240, fill=0.9)
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    X, _, diag = physio.slice_regressors(tr_, "magnitude", "phase")
    assert abs(np.median(diag["cardiac_rate_hz"][1]) - F_CARD) < 0.01
    assert abs(np.median(diag["respiration_rate_hz"][1]) - F_RESP) < 0.01
    k = int(np.argmax(st))  # the last excitation, next to the gap
    heart = np.cos(2 * np.pi * F_CARD * t[k])
    card = X[:, k * 13 + 5 : k * 13 + 7]
    A = np.column_stack([np.ones(len(heart)), card])
    fit = A @ np.linalg.lstsq(A, heart, rcond=None)[0]
    assert np.corrcoef(fit, heart)[0, 1] > 0.9


def test_regressors_explain_the_signal_each_slice_actually_carried():
    """Each slice's cardiac terms must span the heartbeat AT THAT SLICE'S TIMES --
    which differ by up to a TR across slices, a full cycle at 1.15 Hz."""
    mag, ph, st, t = _synthetic_run()
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    X, labels, diag = physio.slice_regressors(tr_, "magnitude", "phase")
    nz = st.size
    m = X.shape[1] // nz
    assert m == 13 and len(labels) == X.shape[1]
    assert labels[:13] == [
        "s000.rvt00", "s000.rvt01", "s000.rvt02", "s000.rvt03", "s000.rvt04",
        "s000.card.c1", "s000.card.s1", "s000.card.c2", "s000.card.s2",
        "s000.resp.c1", "s000.resp.s1", "s000.resp.c2", "s000.resp.s2",
    ]  # fmt: skip
    for k in range(nz):
        truth = np.cos(2 * np.pi * F_CARD * t[k])
        A = np.c_[np.ones(len(truth)), X[:, k * m + 5 : k * m + 9]]
        fit = A @ np.linalg.lstsq(A, truth, rcond=None)[0]
        r2 = 1 - ((truth - fit) ** 2).sum() / ((truth - truth.mean()) ** 2).sum()
        assert r2 > 0.9, f"slice {k}: cardiac terms explain only {r2:.2f} of its heartbeat"
    # Slices sharing an excitation share their regressors exactly.
    group = tr_.group
    k0, k1 = np.flatnonzero(group == group[0])[:2]
    np.testing.assert_array_equal(X[:, k0 * m : (k0 + 1) * m], X[:, k1 * m : (k1 + 1) * m])


def test_tr_comb_from_a_slow_signal_seen_with_different_gains_is_removed():
    """A slow fluctuation scaled differently in each excitation, stitched in time order,
    is a line at 1/TR -- inside the cardiac band. Regressing on the slow volume mean
    removes it."""
    rng = np.random.default_rng(1)
    nt, G = 300, 10
    slow = np.sin(2 * np.pi * 0.01 * np.arange(nt))
    gain = 1.0 + 0.5 * rng.standard_normal(G)
    trace = np.outer(slow, gain) + 0.01 * rng.standard_normal((nt, G))

    def line_power(tr_):
        x = tr_.ravel()  # (nt, G) row-major = time order
        P = np.abs(np.fft.rfft(x - x.mean())) ** 2
        f = np.fft.rfftfreq(x.size, d=TR / G)
        return P[np.abs(f - 1.0 / TR) < 0.02].sum()

    assert line_power(physio.remove_tr_comb(trace, TR)) < 0.01 * line_power(trace)


def test_heart_rate_tracker_does_not_lock_onto_a_tr_harmonic():
    """A sharp line at 2/TR, stronger than the heartbeat, must not capture the track."""
    fs = 17.0
    t = np.arange(0, 360, 1 / fs)
    rng = np.random.default_rng(2)
    x = (
        0.5 * np.cos(2 * np.pi * 1.1 * t)
        + 2.0 * np.cos(2 * np.pi * 2.0 * t)
        + rng.standard_normal(t.size)
    )
    _, f, _ = physio.track_rate(t, x, physio.CARDIAC_BAND, 20.0, avoid=(1.0, 2.0))
    assert abs(np.median(f) - 1.1) < 0.02


def test_peak_refinement_only_moves_at_a_maximum_and_at_most_half_a_bin():
    """Off a maximum (a peak's shoulder) or at zero curvature the parabola's vertex is
    meaningless; the unguarded form moved 0.7 and 4e15 bins there."""
    assert physio._refine_peak(np.array([1.0, 0.9, 0.5]), 1) == 1.0  # shoulder
    assert physio._refine_peak(np.array([1.0, 0.8, 0.64]), 1) == 1.0  # zero curvature
    j = physio._refine_peak(np.array([0.5, 1.0, 0.9]), 1)  # true max, skewed right
    assert 1.0 < j <= 1.5
    assert physio._refine_peak(np.array([1.0, 2.0]), 1) == 1.0  # at the edge


def test_heart_rate_crossing_the_tr_line_does_not_send_the_track_away():
    """A heart rate that drifts through 1/TR (60/min at TR 1 s) puts the heartbeat inside
    the band the tracker may not choose. Taking the shoulder of that peak, then refining
    a parabola that is not around a maximum, sent a TASKFORCE track from 63 to ~110/min for
    the rest of the run. It must hold near the true rate and come back."""
    fs = 17.0
    t = np.arange(0, 360, 1 / fs)
    f_inst = np.interp(t, [0, 100, 140, 180, 360], [1.08, 1.06, 0.99, 1.06, 1.07])
    rng = np.random.default_rng(4)
    x = np.cos(2 * np.pi * np.cumsum(f_inst) / fs) + 0.8 * rng.standard_normal(t.size)
    cen, f, _ = physio.track_rate(t, x, physio.CARDIAC_BAND, 20.0, avoid=(1.0, 2.0))
    truth = np.interp(cen, t, f_inst)
    assert np.max(np.abs(f - truth)) < 0.08, np.max(np.abs(f - truth)) * 60
    late = cen > 220
    assert np.median(np.abs(f[late] - truth[late])) < 0.02


@pytest.mark.parametrize("with_phase", [True, False])
@pytest.mark.parametrize("with_disp", [True, False])
def test_source_choice_follows_the_measured_mapping(with_phase, with_disp):
    mag, ph, st, _ = _synthetic_run(nt=120)
    tr_ = physio.excitation_traces(
        mag, st, TR, phase=ph if with_phase else None, device=CPU, pe_axis=1 if with_disp else None
    )
    card, _ = physio.choose_source(tr_, physio.CARDIAC_BAND, 20.0)
    resp, _ = physio.choose_source(tr_, physio.RESP_BAND, 40.0)
    assert card == "magnitude"
    assert resp == ("phase" if with_phase else "displacement" if with_disp else "magnitude")


def test_cli_writes_a_slibase_that_ffs_reml_reads_slice_major(tmp_path):
    """End to end: the file's 13-per-slice blocks land on the right slices when read
    the way ffs_reml -slibase_sm (and afni_proc -ricor_regs) reads them."""
    import json

    import nibabel as nib

    from fastfuncstuff.cli.physio import main
    from fastfuncstuff.design.slibase import deinterleave_slibase, load_1d_matrix

    mag, ph, st, _ = _synthetic_run(nt=150)
    mag = np.concatenate([mag, np.full(mag.shape[:3] + (2,), 1.0, np.float32)], -1)  # noise scans
    ph = np.concatenate([ph, np.zeros(ph.shape[:3] + (2,), np.float32)], -1)
    aff = np.eye(4)
    nib.save(nib.Nifti1Image(mag, aff), tmp_path / "run_mag.nii.gz")
    nib.save(nib.Nifti1Image(ph, aff), tmp_path / "run_ph.nii.gz")
    (tmp_path / "run_mag.json").write_text(
        json.dumps({"SliceTiming": st.tolist(), "RepetitionTime": TR})
    )
    prefix = tmp_path / "out" / "run"
    rc = main(["-input", str(tmp_path / "run_mag.nii.gz"), "-phase", str(tmp_path / "run_ph.nii.gz"),
               "-prefix", str(prefix), "-device", "cpu", "-verb", "0", "-no_qc"])  # fmt: skip
    assert rc == 0
    summary = json.loads((tmp_path / "out" / "run.json").read_text())
    assert summary["dropped_last"] == 2 and summary["n_volumes"] == 150
    assert abs(summary["heart_rate_per_min_median"] - F_CARD * 60) < 1.5
    mat = load_1d_matrix(tmp_path / "out" / "run.slibase.1D")
    assert mat.shape == (150, st.size * 13)
    blocks = deinterleave_slibase(mat, st.size, slice_major=True)  # (n_slices, nt, 13)
    group, _ = physio.excitation_groups(st)
    k0, k1 = np.flatnonzero(group == group[0])[:2]
    torch.testing.assert_close(blocks[k0], blocks[k1])  # same excitation, same regressors
    other = int(np.flatnonzero(group != group[0])[0])
    assert not torch.allclose(blocks[k0][:, 5:9], blocks[other][:, 5:9])  # different times


def _write_cli_inputs(tmp_path, nt=150):
    import json

    import nibabel as nib

    # a pulse with its second harmonic, which the found test needs to line up too
    mag, ph, st, _ = _synthetic_run(nt=nt, harmonic=0.5)
    nib.save(nib.Nifti1Image(mag, np.eye(4)), tmp_path / "run_mag.nii.gz")
    nib.save(nib.Nifti1Image(ph, np.eye(4)), tmp_path / "run_ph.nii.gz")
    (tmp_path / "run_mag.json").write_text(
        json.dumps({"SliceTiming": st.tolist(), "RepetitionTime": TR})
    )
    return ["-input", str(tmp_path / "run_mag.nii.gz"), "-phase", str(tmp_path / "run_ph.nii.gz")]


def test_cli_qc_writes_rates_and_maps_with_a_record(tmp_path):
    import json

    from fastfuncstuff.cli.physio import main

    args = _write_cli_inputs(tmp_path)
    rc = main([*args, "-prefix", str(tmp_path / "o" / "run"), "-qc", str(tmp_path / "qc"),
               "-qc_label", "run-01", "-device", "cpu", "-verb", "0", "-no_qc"])  # fmt: skip
    assert rc == 0
    rec = json.loads((tmp_path / "qc" / "records" / "12.physio.run-01.json").read_text())
    assert [f["check"] for f in rec["figures"]] == ["rates", "maps", "cardiac_mip"]
    for f in rec["figures"]:
        assert (tmp_path / "qc" / f["file"]).stat().st_size > 10_000
    m = rec["metrics"]
    assert abs(m["heart_rate"]["value"] - F_CARD * 60) < 2
    assert abs(m["breathing_rate"]["value"] - F_RESP * 60) < 2
    assert m["cardiac_r2_p95"]["value"] > 0.2  # the synthetic heartbeat is in every voxel
    assert m["cardiac_found"]["value"] == 1


def test_cli_tapas_nuisance_set_writes_physio_default_columns(tmp_path):
    from fastfuncstuff.cli.physio import main
    from fastfuncstuff.design.slibase import load_1d_matrix

    args = _write_cli_inputs(tmp_path)
    prefix = tmp_path / "o" / "run"
    rc = main([*args, "-prefix", str(prefix), "-tzero", "0.5", "-nuisance_set", "tapas",
               "-device", "cpu", "-verb", "0", "-no_qc"])  # fmt: skip
    assert rc == 0
    X = load_1d_matrix(str(prefix) + ".nuisance.1D")
    assert X.shape == (150, 20)  # card 6 + resp 8 + interaction 4 + HRV + RVT
    header = str(prefix) + ".nuisance.1D"
    assert "hrv.crf" in open(header).read() and "cxr.c1p" in open(header).read()


def test_regress_out_removes_the_heartbeat_and_keeps_mean_and_drift():
    """Cleaning must take the physiology and nothing a later step relies on: each
    voxel's mean and slow drift survive, the heartbeat at its slice's times goes."""
    mag, ph, st, t = _synthetic_run(nt=200, noise=0.002)
    drift = np.linspace(0.0, 5.0, mag.shape[-1], dtype=np.float32)
    mag = mag + drift
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    X, _, _ = physio.slice_regressors(tr_, "magnitude", "phase")
    clean, removed = physio.regress_out(mag, X, TR, device=CPU)
    np.testing.assert_allclose(clean.mean(-1), mag.mean(-1), rtol=1e-4)
    k = 7
    v = clean[3, 4, k]
    heart = np.cos(2 * np.pi * F_CARD * t[k])
    n = np.arange(v.size)

    def detrended(y):
        return y - np.polyval(np.polyfit(n, y, 1), n)

    before = abs(np.corrcoef(detrended(mag[3, 4, k]), heart)[0, 1])
    after = abs(np.corrcoef(detrended(v), heart)[0, 1])
    # The cardiac terms explain ~0.95 of this synthetic heartbeat, which leaves a residual
    # correlation near 0.12. An earlier < 0.1 bound passed only because the old envelope
    # RVT happened to carry a sliver of the aliased heartbeat (0.955 -> 0.994 with it).
    assert before > 0.5 and after < 0.2 and after < 0.25 * before, (before, after)
    assert abs(np.polyfit(np.arange(v.size), v, 1)[0] - drift[1]) < 0.2 * drift[1]  # drift kept
    assert 0.3 < float(np.median(removed)) < 1.0


def test_fortran_ordered_integer_series_give_the_same_traces_maps_and_cleaning():
    """A NIfTI series arrives Fortran-ordered and as stored integers (the CLI no longer
    converts the whole run to float32); slices are copied in memory order and reordered
    on the device, so every voxel must still land where it came from."""
    mag, ph, st, _ = _synthetic_run(nt=160, shape=(10, 14, 20))
    mag_i = np.round(mag * 50).astype(np.uint16)
    ph_i = np.round(ph + 4096).astype(np.uint16)  # positive-slope copy of the raw phase
    mag_f, ph_f = np.asfortranarray(mag_i), np.asfortranarray(ph_i)
    assert mag_f.flags.f_contiguous and not mag_i.flags.f_contiguous
    a = physio.excitation_traces(mag_i, st, TR, phase=ph_i, device=CPU)
    b = physio.excitation_traces(mag_f, st, TR, phase=ph_f, device=CPU)
    np.testing.assert_allclose(b.magnitude, a.magnitude, atol=1e-9)
    np.testing.assert_allclose(b.phase, a.phase, atol=1e-7)
    np.testing.assert_allclose(b.field_coef, a.field_coef, atol=1e-6)
    X, labels, _ = physio.slice_regressors(a, "magnitude", "phase")
    ca, ra = physio.regress_out(mag_i, X, TR, device=CPU)
    cb, rb = physio.regress_out(mag_f, X, TR, device=CPU)
    np.testing.assert_allclose(cb, ca, rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(rb, ra, atol=1e-6)
    groups = {"cardiac": [5, 6, 7, 8]}
    ma = physio.explained_maps(mag_i, X, TR, groups, device=CPU)
    mb = physio.explained_maps(mag_f, X, TR, groups, device=CPU)
    np.testing.assert_allclose(mb["cardiac"], ma["cardiac"], atol=1e-6)
    # and the reordering is not a no-op that hides a transpose: a voxel's own series
    # survives cleaning at its own (x, y)
    assert np.corrcoef(cb[2, 9, 5], mag_i[2, 9, 5])[0, 1] > 0.5


def test_a_global_phase_step_does_not_drop_the_brain_from_the_phase_trace():
    """One TASKFORCE run's whole-head phase stepped by 2.4 rad at 70 % of the run (a
    head movement or frequency adjustment). Against each voxel's whole-run mean
    phasor every voxel then failed the stability cut, the trace came from 0.3 % of the
    brain, and its breath depth was noise. Against a running mean the step costs a
    transient, and breathing is still read everywhere."""
    mag, ph, st, t = _synthetic_run(nt=300, resp=0.3)
    step = np.where(np.arange(300) >= 210, 2.4, 0.0) * (4096 / np.pi)
    ph = np.angle(np.exp(1j * (ph + step) * (np.pi / 4096))) * (4096 / np.pi)
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph.astype(np.float32), device=CPU)
    assert tr_.phase is not None
    tt, x = tr_.series("phase")
    breath = np.sin(2 * np.pi * F_RESP * tt)
    away = np.abs(tt - 210 * TR) > 40  # outside the running mean's transient
    assert np.corrcoef(x[away], breath[away])[0, 1] > 0.9


def test_unique_r2_from_projections_matches_nested_least_squares():
    """explained_maps uses projections onto a drift-orthogonal basis instead of a
    least-squares solve per model; it must still be the nested-model unique R^2,
    including when a regressor is constant (rank lost)."""
    rng = np.random.default_rng(3)
    nt, nz = 120, 2
    data = rng.standard_normal((3, 4, nz, nt)).astype(np.float32) + 50
    X = rng.standard_normal((nt, nz * 4))
    X[:, 3] = 1.0  # constant column in slice 0: in the drift space already
    groups = {"a": [0, 1], "b": [2, 3]}
    maps = physio.explained_maps(data, X, TR, groups, device=CPU)
    L = np.polynomial.legendre.legvander(np.linspace(-1, 1, nt), physio._drift_degree(nt, TR))

    def sse(A, y):
        return float(((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2).sum())

    for k in range(nz):
        Xk = X[:, 4 * k : 4 * k + 4]
        y = data[1, 2, k].astype(np.float64)
        s0, sf = sse(L, y), sse(np.c_[L, Xk], y)
        assert maps["all"][1, 2, k] == pytest.approx((s0 - sf) / s0, abs=1e-6)
        for g, cols in groups.items():
            rest = [c for c in range(4) if c not in cols]
            want = (sse(np.c_[L, Xk[:, rest]], y) - sf) / s0
            assert maps[g][1, 2, k] == pytest.approx(max(want, 0.0), abs=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_traces_on_cuda_with_tf32_match_the_cpu():
    """TF32 matmuls (setup_device turns them on) keep ~3 digits; projecting drift out
    of raw intensities with them left the cardiac trace 1 % off the CPU's on real data
    and moved cardiac regressors by up to 1.5 near weak beats."""
    mag, ph, st, _ = _synthetic_run(nt=200, card=0.002, noise=0.001)
    mag = mag * 30  # raw-scanner-sized intensities
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        g = physio.excitation_traces(mag, st, TR, phase=ph, device=torch.device("cuda"))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    c = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    err = np.sqrt(((g.magnitude - c.magnitude) ** 2).mean()) / c.magnitude.std()
    assert err < 1e-3, err


def test_volume_regressors_at_tzero_equal_a_slice_acquired_at_tzero():
    """The GLM nuisance (one set at f*TR + tzero) and the per-slice terms are one model:
    at a slice acquired exactly at tzero all 13 columns must coincide, cardiac included."""
    mag, ph, st, _ = _synthetic_run(nt=150)
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    X, slabels, diag = physio.slice_regressors(tr_, "magnitude", "phase")
    k0 = int(np.flatnonzero(st == 0.0)[0])
    V, labels = physio.volume_regressors(diag, np.arange(150) * TR + 0.0)
    assert [f"s{k0:03d}.{lab}" for lab in labels] == slabels[k0 * 13 : (k0 + 1) * 13]
    np.testing.assert_allclose(V, X[:, k0 * 13 : (k0 + 1) * 13], atol=1e-6)
    V9, labels9 = physio.volume_regressors(diag, np.arange(150) * TR, cardiac=False)
    assert V9.shape[1] == 9 and not any(lab.startswith("card") for lab in labels9)


def test_cardiac_at_tzero_survives_slice_timing():
    """Slice timing shifts an aliased heartbeat by the wrong phase, but by a constant one
    per slice; the cardiac pair evaluated at tzero still fits the corrected data. Guards the
    reason cardiac is in the tzero nuisance (it was once left out as 'aliased')."""
    from fastfuncstuff.processing.slicetime import slicetime_correct

    nt = 240
    mag, ph, st, t = _synthetic_run(nt=nt, card=0.02, noise=0.004)
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    _, _, diag = physio.slice_regressors(tr_, "magnitude", "phase")
    tzero = float(st.mean())
    vol = torch.from_numpy(np.ascontiguousarray(mag.transpose(3, 2, 1, 0)))
    corr = slicetime_correct(vol, list(st), TR, tzero=tzero, method="heptic", device=CPU)
    corr = corr.numpy().transpose(3, 2, 1, 0)
    V, labels = physio.volume_regressors(diag, np.arange(nt) * TR + tzero)
    card = V[:, [i for i, lab in enumerate(labels) if lab.startswith("card")]]
    n = np.arange(nt, dtype=float)
    base = np.column_stack([np.ones(nt), n, n**2])
    for k in (0, st.size // 3, st.size - 1):  # slices far from tzero included
        y = corr[3, 4, k]
        r0 = y - base @ np.linalg.lstsq(base, y, rcond=None)[0]
        A = np.column_stack([base, card])
        r1 = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        assert 1 - (r1 @ r1) / (r0 @ r0) > 0.5, k


def test_breathing_rate_is_not_captured_by_slow_power_at_the_band_edge():
    """Task blocks put slow power near 0.1 Hz -- the respiratory band's floor. With twice
    the breathing amplitude there, a plain periodogram argmax picked the floor (6/min) on
    TASKFORCE task runs; the rate must still come out at the breathing frequency."""
    fs = 17.0
    t = np.arange(0, 400, 1 / fs)
    rng = np.random.default_rng(0)
    x = np.sin(2 * np.pi * 0.25 * t) + 2.0 * np.sin(2 * np.pi * 0.105 * t + 0.3)
    x += 0.2 * rng.standard_normal(t.size)
    _, rate, _ = physio.peak_rate(t, x, physio.RESP_BAND)
    assert abs(np.median(rate) - 0.25) < 0.02, np.median(rate) * 60


def test_breathing_rate_is_not_captured_by_upper_edge_or_tr_comb():
    """The old P * f^2 weighting boosted 0.6 Hz by 36x over 0.1 Hz, locking magnitude-only
    runs onto high-frequency noise or 1/TR lines (e.g. 30/min at TR=2 s, 33.3/min at TR=1.8 s)."""
    fs = 17.0
    t = np.arange(0, 400, 1 / fs)
    rng = np.random.default_rng(5)
    # Real breathing at 0.22 Hz (13.2/min) + smaller bump at 0.57 Hz (34.2/min)
    x = 1.0 * np.sin(2 * np.pi * 0.22 * t) + 0.6 * np.sin(2 * np.pi * 0.57 * t + 0.7)
    x += 0.8 * rng.standard_normal(t.size)
    _, rate, _ = physio.peak_rate(t, x, physio.RESP_BAND)
    assert abs(np.median(rate) - 0.22) < 0.02, np.median(rate) * 60

    # Strong 1/TR comb line at 0.50 Hz (TR=2.0 s) on a magnitude trace must be notched & avoided.
    x_comb = (
        1.0 * np.sin(2 * np.pi * 0.23 * t)
        + 3.0 * np.sin(2 * np.pi * 0.50 * t)
        + 0.4 * rng.standard_normal(t.size)
    )
    _, xn, avoid = physio._resp_input("magnitude", t, x_comb, tr=2.0)
    _, rate_comb, _ = physio.peak_rate(t, xn, physio.RESP_BAND, avoid=avoid)
    assert abs(np.median(rate_comb) - 0.23) < 0.02, np.median(rate_comb) * 60


@pytest.mark.parametrize("f_true", [0.14, 0.45])
def test_breathing_rate_tracks_slow_and_fast_breathers(f_true):
    """The soft physiological prior must not prevent tracking genuinely slow or fast breathing."""
    fs = 17.0
    t = np.arange(0, 400, 1 / fs)
    rng = np.random.default_rng(6)
    x = np.sin(2 * np.pi * f_true * t) + 0.3 * rng.standard_normal(t.size)
    _, rate, _ = physio.peak_rate(t, x, physio.RESP_BAND)
    assert abs(np.median(rate) - f_true) < 0.02, np.median(rate) * 60


def test_explained_maps_put_each_group_where_its_signal_is():
    """A heartbeat only in one half of the volume and breathing (in magnitude) only in
    the other: the cardiac map must light the first half, respiration the second."""
    mag, ph, st, t = _synthetic_run(nt=200, card=0.0)
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    X, labels, _ = physio.slice_regressors(tr_, "magnitude", "phase")
    m = X.shape[1] // st.size
    one = labels[:m]
    card = [i for i, lab in enumerate(one) if ".card." in lab]
    resp = [i for i, lab in enumerate(one) if ".resp." in lab]
    rng = np.random.default_rng(1)
    data = 100 + rng.standard_normal(mag.shape).astype(np.float32)
    for k in range(st.size):
        Xk = X[:, k * m : (k + 1) * m]
        data[:6, :, k] += 3 * Xk[:, card[0]]  # left half: cardiac
        data[6:, :, k] += 3 * Xk[:, resp[0]]  # right half: respiration
    maps = physio.explained_maps(data, X, TR, {"cardiac": card, "respiration": resp}, device=CPU)
    c, r = maps["cardiac"], maps["respiration"]
    assert np.median(c[:6]) > 0.5 and np.median(c[6:]) < 0.1
    assert np.median(r[6:]) > 0.5 and np.median(r[:6]) < 0.1
    assert (maps["all"] >= c - 1e-6).all()


def test_response_functions_have_their_published_shapes():
    """Birn 2008 RRF peaks near 3 s and undershoots near 14 s; Chang 2009 CRF peaks
    near 4 s and undershoots near 12 s -- a typo in a constant moves these."""
    t = np.arange(0, 40, 0.01)
    rrf, crf = physio.respiration_response(t), physio.cardiac_response(t)
    assert 2.5 < t[np.argmax(rrf)] < 4.0 and 10 < t[np.argmin(rrf)] < 18 and rrf.min() < 0
    assert 3.0 < t[np.argmax(crf)] < 5.5 and 10 < t[np.argmin(crf)] < 14 and crf.min() < 0


def test_beat_phase_is_linear_between_beats_and_counts_cycles():
    peaks = np.array([0.0, 1.0, 1.8, 3.0])
    ph = physio.beat_phase(peaks, np.array([0.0, 0.5, 1.0, 1.4, 1.8, 2.4]))
    np.testing.assert_allclose(ph / (2 * np.pi), [0.0, 0.5, 1.0, 1.5, 2.0, 2.5])


def test_breath_rvt_follows_depth_and_rate():
    """A breath twice as deep, or twice as fast, doubles RVT."""
    fs = 50.0
    t = np.arange(0, 240, 1 / fs)
    depth = np.where(t < 120, 1.0, 2.0)
    x = depth * np.sin(2 * np.pi * 0.25 * t)
    bt, rvt = physio.breath_rvt(t, x, 0.25)
    early, late = np.median(rvt[(bt > 20) & (bt < 100)]), np.median(rvt[(bt > 140) & (bt < 220)])
    assert 1.8 < late / early < 2.2


def test_histogram_phase_spans_minus_pi_to_pi_and_tracks_the_cycle():
    fs = 50.0
    t = np.arange(0, 120, 1 / fs)
    x = np.sin(2 * np.pi * 0.25 * t)
    ph = physio.respiration_phase_histogram(t, x)
    assert ph.min() < -2.8 and ph.max() > 2.8
    # the cos of the phase follows the breath (peak inhale <-> phase near +-pi... sign-free check)
    assert abs(np.corrcoef(np.cos(ph[500:-500]), x[500:-500])[0, 1]) > 0.8


def test_standard_regressors_tapas_layout():
    """c3 r4 cr1 + HRV + RVT: TAPAS PhysIO's common 20-column set, in its group order."""
    fs = 100.0
    t = np.arange(0, 200, 1 / fs)
    card = np.sin(2 * np.pi * 1.1 * t) ** 21  # pulse-like
    resp = np.sin(2 * np.pi * 0.25 * t)
    model = physio.model_from_series(t, card, t, resp, source="test")
    X, labels = physio.standard_regressors(model, np.arange(10, 190, 1.0))
    assert X.shape == (180, 20) and np.isfinite(X).all()
    assert labels[:6] == ["card.c1", "card.s1", "card.c2", "card.s2", "card.c3", "card.s3"]
    assert labels[14:] == ["cxr.c1p", "cxr.s1p", "cxr.c1m", "cxr.s1m", "hrv.crf", "rvt.rrf"]


def test_field_gradient_trace_follows_breath_depth():
    """Breathing that reaches the head as an anterior-posterior field GRADIENT, its depth
    changing slowly: the field-gradient trace must follow that depth. (On real data the
    mean phase does not -- 91 TASKFORCE runs, belt RVT after RRF: gradient component
    +0.71, mean phase +0.20 -- but a synthetic this clean lets the mean see it too, so
    that half is not asserted here.)"""
    rng = np.random.default_rng(4)
    nt, (nx, ny, nz), mb = 240, (16, 16, 20), 2
    st = _mb_slice_times(nz, mb)
    t = np.arange(nt)[None, :] * TR + st[:, None]
    depth = 1.0 + 0.6 * np.sin(2 * np.pi * t / 80.0)  # breath depth, slow
    breath = 0.2 * depth * np.sin(2 * np.pi * F_RESP * t)  # rad per unit of y
    y = (np.arange(ny) - ny / 2) / (ny / 2)
    mag = (100.0 + rng.random((nx, ny, nz)))[..., None] * np.ones(nt, np.float32)
    mag = mag * (1 + 0.005 * rng.standard_normal(mag.shape))
    static = rng.uniform(-np.pi, np.pi, (nx, ny, nz))
    ph = (
        static[..., None]
        + y[None, :, None, None] * breath[None, None]
        + 0.02 * rng.standard_normal(mag.shape)
    )
    ph = np.angle(np.exp(1j * ph)) * (4096 / np.pi)
    traces = physio.excitation_traces(
        mag.astype(np.float32),
        st,
        TR,
        phase=ph.astype(np.float32),
        device=CPU,
        voxel_size=(2.0, 2.0, 2.0),
    )
    tf, xf = physio.field_breathing_trace(traces)
    bt, rvt = physio.breath_rvt(tf, xf, F_RESP)
    truth = 1.0 + 0.6 * np.sin(2 * np.pi * bt / 80.0)
    keep = (bt > 20) & (bt < nt - 20)
    assert np.corrcoef(rvt[keep], truth[keep])[0, 1] > 0.8


def _vascular_run(
    nt=240,
    shape=(16, 16, 20),
    mb=2,
    frac=0.05,
    card=0.03,
    seed=1,
    heart=True,
    volume_locked=False,
    harmonic=0.5,
):
    """The heartbeat only in a few 'vessel' voxels, each with its own delay and sign
    (70 % positive, so the brain mean keeps a weak, partly cancelled heartbeat), plus
    breathing in the phase. Everywhere else: noise."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    st = _mb_slice_times(nz, mb)
    t = np.arange(nt)[None, :] * TR + st[:, None]
    vessel = rng.random(shape) < frac
    # 0.15 s of spread: what held-out heartbeats' second-harmonic alignment (median
    # 0.36 over their top voxels) implies; 0.3 s scatters the harmonic's angles
    delay = rng.uniform(0, 0.15, shape)
    sign = np.where(rng.random(shape) < 0.7, 1.0, -1.0)
    # volume_locked: the pulsation is the same in every slice of a volume, as drift,
    # task or denoising residue are, instead of sampled at each slice's own time
    tb = np.arange(nt)[None, :] * TR + 0 * st[:, None] if volume_locked else t
    # a pulse, not a sinusoid: the waveform carries a second harmonic, which the found
    # test requires to line up as well
    theta = 2 * np.pi * F_CARD * (tb[None, None] - delay[..., None])
    beat = np.cos(theta) + harmonic * np.cos(2 * theta - 0.5)
    pulse = card * sign[..., None] * beat * vessel[..., None] if heart else 0.0
    base = 100.0 + 20.0 * rng.random(shape)
    mag = base[..., None] * (1.0 + pulse + 0.01 * rng.standard_normal((nx, ny, nz, nt)))
    breath = 0.15 * np.sin(2 * np.pi * F_RESP * t)
    static = rng.uniform(-np.pi, np.pi, shape)
    ph = static[..., None] + breath[None, None] + 0.02 * rng.standard_normal((nx, ny, nz, nt))
    ph = np.angle(np.exp(1j * ph)) * (4096 / np.pi)
    return mag.astype(np.float32), ph.astype(np.float32), st


def _locking_to_truth(traces, card_from):
    """Phase locking of the regressors' cardiac phase to the true heartbeat."""
    _, _, diag = physio.slice_regressors(traces, card_from, "phase")
    s = diag["series"]
    return abs(np.exp(1j * (s["phi_card"] - 2 * np.pi * F_CARD * s["t_card"])).mean())


def test_weighted_cardiac_beats_the_brain_mean_when_only_vessels_pulse():
    """The case the brain mean handles badly: pulsation in 5 % of voxels with mixed
    sign and delay. Rebuilt from the voxels that follow it, the trace must lock to
    the heartbeat better than the mean does, and the two halves must agree."""
    mag, ph, st = _vascular_run()
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    ref = physio.refine_cardiac(mag, tr_, st, TR, split_axis=0, device=CPU)
    tr_.cardiac = ref.trace
    assert ref.found and ref.split_half > 0.9
    assert abs(ref.heart_rate_per_min - F_CARD * 60) < 1.5
    mean_lock, weighted_lock = (
        _locking_to_truth(tr_, "magnitude"),
        _locking_to_truth(tr_, "weighted"),
    )
    assert weighted_lock > 0.95 and weighted_lock > mean_lock
    # the weight map is the vessels: their median signal-to-residual far above the rest
    rng = np.random.default_rng(1)
    vessel = rng.random(mag.shape[:3]) < 0.05
    assert np.median(ref.weight[vessel]) > 10 * np.median(ref.weight[~vessel & (ref.weight > 0)])


def test_no_heartbeat_is_reported_as_not_found():
    """Noise and breathing only: whatever the iteration settles on, its vessel phases
    must line up no better under the true slice times than under shuffled ones."""
    mag, ph, st = _vascular_run(heart=False)
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    ref = physio.refine_cardiac(mag, tr_, st, TR, split_axis=0, device=CPU)
    assert ref.testable and not ref.found and ref.alignment <= ref.alignment_null


def test_cardiac_avoid_covers_tr_lines_and_their_breathing_sidebands():
    """HiHiFaces (TR 0.67, breathing 8.6/min): the lines that captured the cardiac
    track were 1/TR - 2 f_r, 1/TR - f_r and 1/TR + f_r = 72, 81, 98 per minute."""
    avoid = dict(physio.cardiac_avoid(0.67, 8.6 / 60))
    for per_min in (89.55, 72.35, 80.95, 98.15, 106.75):
        assert any(abs(f * 60 - per_min) < 0.1 for f in avoid), per_min
    assert avoid[min(avoid, key=lambda f: abs(f - 1 / 0.67))] == 0.05  # widened at k/TR


def test_cli_drops_unfound_cardiac_from_the_nuisance_and_keeps_the_slibase(tmp_path):
    import json

    import nibabel as nib

    from fastfuncstuff.cli.physio import main
    from fastfuncstuff.design.slibase import load_1d_matrix

    # The subject is the drop/keep wiring, so a seed where nothing is found: noise
    # passes the 90-derangement test about 1 run in 100 (seed 1 here, 1 of 83 seeds).
    mag, ph, st = _vascular_run(nt=200, heart=False, seed=2)
    nib.save(nib.Nifti1Image(mag, np.eye(4)), tmp_path / "run_mag.nii.gz")
    nib.save(nib.Nifti1Image(ph, np.eye(4)), tmp_path / "run_ph.nii.gz")
    (tmp_path / "run_mag.json").write_text(
        json.dumps(
            {"SliceTiming": st.tolist(), "RepetitionTime": TR, "PhaseEncodingDirection": "i"}
        )
    )
    args = ["-input", str(tmp_path / "run_mag.nii.gz"), "-phase", str(tmp_path / "run_ph.nii.gz")]
    for mode, n_cols in (("drop", 9), ("keep", 13)):
        prefix = tmp_path / mode / "run"
        rc = main([*args, "-prefix", str(prefix), "-tzero", "0.5", "-card_unfound", mode, "-card_smooth", "-waveforms",
                   "-device", "cpu", "-verb", "0", "-no_qc"])  # fmt: skip
        assert rc == 0
        assert load_1d_matrix(str(prefix) + ".nuisance.1D").shape == (200, n_cols)
        assert load_1d_matrix(str(prefix) + ".slibase.1D").shape == (200, 13 * st.size)
        summ = json.loads(Path(str(prefix) + ".json").read_text())
        assert summ["cardiac_weighted"]["found"] is False
        assert summ["cardiac_weighted"]["in_nuisance"] is (mode == "keep")
        assert not summ["measurements"]["card_smoothed"]
        assert "card_phase_rad" not in summ["measurements"]["columns"]
        assert Path(summ["cardiac_weighted"]["weight_map"]).exists()


def test_refine_cardiac_frees_its_voxel_store_without_the_garbage_collector(monkeypatch):
    """A self-calling closure once kept the device-resident voxel store alive until
    the garbage collector happened to run: 15 GB of CUDA memory over a loop of runs in
    one process, then out-of-memory. The store must die when the call returns."""
    import gc
    import weakref

    mag, ph, st = _vascular_run(nt=160)
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    refs = []
    real = physio._store_voxels

    def spy(Ys, device):
        out, dt = real(Ys, device)
        refs.extend(weakref.ref(Y) for Y in out)
        return out, dt

    monkeypatch.setattr(physio, "_store_voxels", spy)
    gc.disable()
    try:
        physio.refine_cardiac(mag, tr_, st, TR, split_axis=0, device=CPU, ica=False)
        alive = sum(r() is not None for r in refs)
    finally:
        gc.enable()
    assert refs and alive == 0, f"{alive} of {len(refs)} stored voxel blocks outlived the call"


def test_refine_pass_streams_from_the_host_past_an_empty_excitation():
    """A host-stored voxel block with no rows (an excitation whose slices all fall
    outside the mask, as at the end of a sequential whole-brain stack) crashed the
    host-streaming path with torch.cat([]). cpu:0 differs from cpu, so the store
    counts as off-device and the streaming branch runs without a GPU."""
    rng = np.random.default_rng(0)
    nt, G = 120, 3
    times = np.arange(nt)[:, None] * TR + np.arange(G)[None] * TR / G
    phase = 2 * np.pi * 1.1 * times
    Ys = [
        torch.from_numpy(np.cos(phase[:, g])[None] + 0.1 * rng.standard_normal((40, nt)))
        for g in range(G - 1)
    ]
    Ys.append(torch.zeros((0, nt), dtype=torch.float64))
    mem = physio._refine_pass(
        Ys,
        times,
        [physio._Member(None, phase)],
        physio.cardiac_avoid(TR, 0.3),
        TR,
        torch.device("cpu", 0),
        torch.float64,
        n_iter=1,
    )
    assert np.isfinite(mem[0].phase).all()


def test_ica_starts_survive_empty_and_sparse_excitations():
    """Excitations with no voxels, or fewer voxels than components, divided by zero
    inside FastICA and broke the stack of per-excitation time courses."""
    rng = np.random.default_rng(0)
    nt, G = 160, 4
    times = np.arange(nt)[:, None] * TR + np.arange(G)[None] * TR / G
    beat = np.cos(2 * np.pi * 1.1 * times)
    Ys = [
        torch.from_numpy(
            rng.standard_normal((60, 1)) * beat[:, g][None] + 0.3 * rng.standard_normal((60, nt))
        )
        for g in range(2)
    ]
    Ys += [
        torch.zeros((0, nt), dtype=torch.float64),
        torch.from_numpy(rng.standard_normal((3, nt))),
    ]
    starts = list(physio._ica_starts(Ys, times, TR, physio.cardiac_avoid(TR, 0.3), CPU))
    assert all(np.isfinite(ph).all() for _, ph in starts)


def test_a_pulsation_the_same_in_every_slice_of_a_volume_is_not_a_heartbeat():
    """The found test is slice timing: a real heartbeat is sampled at each slice's own
    time, so its vessel phases line up only under the true slice times. The same
    periodic signal stamped identically on every slice of a volume (what drift, task
    and NORDIC residue look like) is perfectly periodic in the vessels and passes any
    spectral or split-half test -- it must still be reported as not found."""
    for locked in (False, True):
        mag, ph, st = _vascular_run(volume_locked=locked, card=0.05)
        tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
        ref = physio.refine_cardiac(mag, tr_, st, TR, split_axis=0, device=CPU)
        assert ref.found is (not locked), (locked, ref.alignment, ref.alignment_null)


def test_a_slice_locked_sinusoid_without_a_harmonic_is_not_a_heartbeat():
    """Slow physical signals aliased into the cardiac band follow the slice times too,
    and on held-out data beat their shuffles at the fundamental (8 wrong finds in 66
    runs); what they lack is a pulse's second harmonic. A pure sinusoid at the heart
    rate, sampled at each slice's own time, must therefore not be found."""
    mag, ph, st = _vascular_run(harmonic=0.0, card=0.05)
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    ref = physio.refine_cardiac(mag, tr_, st, TR, split_axis=0, device=CPU)
    assert not ref.found and ref.harmonic <= ref.harmonic_null, (ref.harmonic, ref.harmonic_null)


def test_a_single_excitation_time_is_untestable():
    """All slices at one instant (3D EPI, or no slice timing): nothing to shuffle, so
    the heartbeat can be neither confirmed nor rejected -- untestable, not found."""
    mag, ph, _ = _vascular_run()
    st = np.zeros(mag.shape[2])
    tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=CPU)
    ref = physio.refine_cardiac(mag, tr_, st, TR, split_axis=0, device=CPU)
    assert not ref.testable and not ref.found


def test_slice_resolvability_reads_how_sharp_the_slice_timing_is():
    """Many excitations spread over the TR resolve alias steps; a few bunched ones do
    not (5 excitations over 0.17 of a 0.227 s TR, as ds004645)."""
    spread = physio.slice_resolvability(np.linspace(0, 0.95, 17), 1.0)
    bunched = physio.slice_resolvability(np.repeat(np.linspace(0, 0.17, 5), 3), 0.227)
    assert spread["excitations"] == 17 and spread["alias_leak"] < 0.05
    assert bunched["excitations"] == 5 and bunched["alias_leak"] > 0.3


# ---------------------------------------------------------------------------
# Multi-echo
# ---------------------------------------------------------------------------


def test_stacked_echoes_tile_off_the_split_axis_and_view_back_without_copying():
    """The halves test splits along ``split_axis``; tiling the echoes along it would
    hand one half a whole echo. Views must come back as the arrays given, uncopied."""
    rng = np.random.default_rng(0)
    echoes = [rng.integers(0, 1000, (4, 5, 3, 6)).astype(np.int16) for _ in range(3)]
    for split in (0, 1):
        st, axis = physio.stack_echoes(3, lambda e: echoes[e], split)
        assert axis == 1 - split and st.flags.f_contiguous and st.dtype == np.int16
        assert st.shape[axis] == 3 * echoes[0].shape[axis] and st.shape[split] == 4 + split
        for v, a in zip(physio.echo_views(st, 3, axis), echoes, strict=True):
            np.testing.assert_array_equal(v, a)
            assert np.shares_memory(v, st)
    # a later echo stored as float is not truncated into the first one's integers
    mixed = [echoes[0], echoes[1] + np.float32(0.5)]
    st, axis = physio.stack_echoes(2, lambda e: mixed[e], 0)
    np.testing.assert_array_equal(physio.echo_views(st, 2, axis)[1], mixed[1])


def _multiecho_phase(tes, nt=200, shape=(10, 10, 12), mb=2, seed=0, t2s=0.03):
    """Breathing as a field change (Hz), so each echo's phase change grows with TE;
    magnitude decays with T2*, and phase noise is 1/magnitude."""
    rng = np.random.default_rng(seed)
    nx, ny, nz = shape
    st = _mb_slice_times(nz, mb)
    t = np.arange(nt)[None, :] * TR + st[:, None]
    field = 1.0 * np.sin(2 * np.pi * F_RESP * t)  # Hz
    s0 = 100.0 + 20.0 * rng.random(shape)
    mags, phs = [], []
    for te in tes:
        s = s0 * np.exp(-te / t2s)
        m = s[..., None] * (1 + 0.01 * rng.standard_normal((nx, ny, nz, nt)))
        static = rng.uniform(-np.pi, np.pi, shape)
        noise = 3.0 / s[..., None] * rng.standard_normal((nx, ny, nz, nt))
        p = static[..., None] + 2 * np.pi * field[None, None] * te + noise
        mags.append(m.astype(np.float32))
        phs.append((np.angle(np.exp(1j * p)) * (4096 / np.pi)).astype(np.float32))
    return mags, phs, st, t, field


def test_multiecho_phase_is_the_middle_echo_and_magnitude_pools_every_echo():
    """Respiration is read from the middle echo's phase alone (a fit across echoes did
    not beat it on ds006926 and lost breath depth); the magnitude trace pools every
    echo's voxels, so it differs from any single echo's."""
    tes = [0.012, 0.030, 0.048]
    mags, phs, st, _, _ = _multiecho_phase(tes)
    me = physio.excitation_traces(mags, st, TR, phase=phs, device=CPU)
    mid = physio.excitation_traces(mags[1], st, TR, phase=phs[1], device=CPU)
    np.testing.assert_array_equal(me.phase, mid.phase)
    np.testing.assert_array_equal(me.field_coef, mid.field_coef)
    assert not np.array_equal(me.magnitude, mid.magnitude)
    with pytest.raises(ValueError, match="phase echoes"):
        physio.excitation_traces(mags, st, TR, phase=phs[:2], device=CPU)


def test_a_heartbeat_carried_by_one_echo_is_found_from_the_stack():
    """Vessels that pulse only on the last echo (dephasing, not inflow): the stacked
    detector must draw its voxels from that echo and say so in echo_share."""
    mag, ph, st = _vascular_run()
    rng = np.random.default_rng(5)
    flat = [(100.0 + 20.0 * rng.random(mag.shape[:3]))[..., None]
            * (1 + 0.01 * rng.standard_normal(mag.shape)) for _ in range(2)]  # fmt: skip
    echoes = [flat[0].astype(np.float32), flat[1].astype(np.float32), mag]
    stacked, axis = physio.stack_echoes(3, lambda e: echoes[e], split_axis=0)
    views = physio.echo_views(stacked, 3, axis)
    tr_ = physio.excitation_traces(views, st, TR, phase=[ph, ph, ph], device=CPU)
    ref = physio.refine_cardiac(stacked, tr_, st, TR, split_axis=0, device=CPU,
                                n_echoes=3, echo_axis=axis)  # fmt: skip
    assert ref.found and abs(ref.heart_rate_per_min - F_CARD * 60) < 1.5
    assert ref.weight.shape == mag.shape[:3]
    assert ref.echo_share[2] > 0.5 and abs(sum(ref.echo_share) - 1) < 1e-6
    with pytest.raises(ValueError, match="split axis"):
        physio.refine_cardiac(stacked, tr_, st, TR, split_axis=axis, device=CPU,
                              n_echoes=3, echo_axis=axis)  # fmt: skip


def test_cli_multiecho_checks_echo_order_and_cleans_each_echo(tmp_path):
    import json

    import nibabel as nib

    from fastfuncstuff.cli.physio import main

    tes = [0.012, 0.030]
    mags, phs, st, _, _ = _multiecho_phase(tes, nt=150)
    heart = 1 + 0.01 * np.cos(2 * np.pi * F_CARD * (np.arange(150)[None, :] * TR + st[:, None]))
    args = ["-input"]
    for e, te in enumerate(tes):
        name = tmp_path / f"run_echo-{e + 1}_mag.nii.gz"
        nib.save(nib.Nifti1Image(mags[e] * heart[None, None], np.eye(4)), name)
        (tmp_path / f"run_echo-{e + 1}_mag.json").write_text(
            json.dumps({"SliceTiming": st.tolist(), "RepetitionTime": TR, "EchoTime": te})
        )
        nib.save(nib.Nifti1Image(phs[e], np.eye(4)), tmp_path / f"run_echo-{e + 1}_ph.nii.gz")
        args.append(str(name))
    phase = ["-phase", *(str(tmp_path / f"run_echo-{e + 1}_ph.nii.gz") for e in range(2))]
    common = ["-prefix", str(tmp_path / "o" / "run"), "-device", "cpu", "-verb", "0", "-no_qc"]
    rc = main([*args, *phase, *common, "-clean", str(tmp_path / "o" / "clean.nii.gz")])
    assert rc == 0
    summary = json.loads((tmp_path / "o" / "run.json").read_text())
    assert summary["echoes"] == 2 and summary["echo_times_ms"] == [12.0, 30.0]
    assert summary["phase_echo"] == 2
    assert abs(summary["breathing_rate_per_min_median"] - F_RESP * 60) < 1.5
    assert len(summary["cardiac_weighted"]["echo_share"]) == 2
    for e in (1, 2):
        out = nib.load(tmp_path / "o" / f"clean.echo-{e}.nii.gz")
        assert out.shape == mags[0].shape
        assert (tmp_path / "o" / f"clean.echo-{e}_physio_removed.nii.gz").exists()
    with pytest.raises(SystemExit, match="-phase files"):
        main([*args, "-phase", phase[1], *common])
    with pytest.raises(SystemExit, match="must increase"):
        main(["-input", args[2], args[1], *common])


def test_find_beats_at_a_10khz_recording_rate():
    """ds003192 records pulse at 10 kHz: a ~1 Hz band in (b, a) form had its poles on
    z = 1 and filtfilt raised; second-order sections keep it stable."""
    from fastfuncstuff.processing.physio import CARDIAC_BAND, find_beats

    fs, hr = 10_000.0, 1.15
    t = np.arange(0, 60, 1 / fs)
    x = np.sin(2 * np.pi * hr * t) ** 15 + 0.05 * np.random.default_rng(0).standard_normal(t.size)
    pk = find_beats(t, x, CARDIAC_BAND)
    assert abs(1 / np.median(np.diff(pk)) - hr) < 0.02


def test_resp_input_narrow_tr_harmonic_exclusion_preserves_nearby_breathing():
    """At TR=4s (1/TR = 0.25 Hz), a 0.03 Hz exclusion band would block 13.2-16.8/min;
    matching the Q=30 notch keeps normal breathing at 14/min (~0.233 Hz) recoverable."""
    from fastfuncstuff.processing.physio import RESP_BAND, _resp_input, peak_rate

    tr = 4.0
    t = np.arange(0, 300.0, 0.2)
    f_resp = 14.0 / 60.0  # 0.233 Hz: within 0.017 Hz of 1/TR = 0.25 Hz
    x = np.sin(2 * np.pi * f_resp * t) + 1.5 * np.sin(2 * np.pi * (1.0 / tr) * t)
    t_r, x_r, avoid = _resp_input("magnitude", t, x, tr)
    assert all(isinstance(a, tuple) and a[1] <= 0.02 for a in avoid if a[0] <= RESP_BAND[1])
    _, rate_f, _ = peak_rate(t_r, x_r, RESP_BAND, avoid=avoid)
    assert abs(float(np.median(rate_f)) * 60.0 - 14.0) < 0.5


@pytest.mark.gpu
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Metal")
def test_refine_cardiac_on_metal_matches_cpu():
    """ffs_physio -device mps died on one float64 step after another (Grams, phase
    uploads, voxel fits); the whole refinement has to run there and agree."""
    mag, ph, st = _vascular_run()
    refs = []
    for dev in (CPU, torch.device("mps")):
        tr_ = physio.excitation_traces(mag, st, TR, phase=ph, device=dev)
        refs.append(physio.refine_cardiac(mag, tr_, st, TR, split_axis=0, device=dev))
    cpu, mps = refs
    assert mps.found and cpu.found
    assert abs(mps.heart_rate_per_min - cpu.heart_rate_per_min) < 0.1
    assert abs(mps.split_half - cpu.split_half) < 0.01


def test_direct_harmonic_coupling_needs_the_true_rate():
    """Unaliased sampling (TR 0.227 s): a pulse-shaped trace locks to its own phase at the
    fundamental and second harmonic above every non-harmonic control; the same trace with
    a phase 3% fast, or pure noise, does not."""
    import numpy as np

    from fastfuncstuff.processing.physio import direct_harmonic_coupling

    rng = np.random.default_rng(5)
    tr, G, nt = 0.227, 5, 1100
    times = np.arange(nt)[:, None] * tr + (np.arange(G) * tr / G)[None, :]
    f = 0.9 + 0.03 * np.sin(2 * np.pi * times / 60)  # a heart rate that drifts
    phase = 2 * np.pi * np.cumsum(np.r_[0, np.diff(times.ravel())] * f.ravel()).reshape(times.shape)
    pulse = np.cos(phase) + 0.5 * np.cos(2 * phase + 0.7)
    trace = pulse + 3.0 * rng.standard_normal(times.shape)
    a1, a2, ctrl = direct_harmonic_coupling(times, trace, phase)
    assert a1 > ctrl and a2 > ctrl
    a1, a2, ctrl = direct_harmonic_coupling(times, trace, phase * 1.03)
    assert not (a1 > ctrl and a2 > ctrl)
    a1, a2, ctrl = direct_harmonic_coupling(times, rng.standard_normal(times.shape), phase)
    assert not (a1 > ctrl and a2 > ctrl)


def test_pe_shift_recovers_a_sub_voxel_shift_along_phase_encode():
    """Breathing moves an EPI slice along phase-encode; the brain-mean magnitude cancels
    that. _pe_shift reads the displacement from the profile's phase slope."""
    import numpy as np
    import torch

    from fastfuncstuff import policy_linalg as plinalg
    from fastfuncstuff.glm.core import construct_polynomial_matrix
    from fastfuncstuff.processing.physio import _pe_shift

    nx, ny, nt = 32, 40, 120
    true = 0.4 * np.sin(2 * np.pi * np.arange(nt) / 9.0)  # voxels
    yy, xx = np.meshgrid(np.arange(ny), np.arange(nx))
    vol = np.zeros((nx, ny, 1, nt), np.float32)
    for i, d in enumerate(true):
        r2 = ((xx - nx / 2) / 10.0) ** 2 + ((yy - ny / 2 - d) / 13.0) ** 2
        vol[:, :, 0, i] = 100.0 / (1 + np.exp((r2 - 1) * 12))
    dev = torch.device("cpu")
    sel = torch.ones(nx * ny, dtype=torch.bool)
    L = construct_polynomial_matrix(nt, 1, device=dev)
    proj = L @ plinalg.pinv(L)
    d = _pe_shift(vol, 0, sel, 1, proj.to(torch.float32), dev)
    assert np.corrcoef(d, true)[0, 1] > 0.98
    other = _pe_shift(vol, 0, sel, 0, proj.to(torch.float32), dev)  # the read-out axis
    assert abs(np.corrcoef(other, true)[0, 1]) < 0.5


def test_mri_waveforms_and_weighted_slice_volume_parity():
    """Variable breathing and a gapped acquisition, with known cardiac jitter."""
    st = _mb_slice_times(20, 2, fill=0.85)
    groups, offsets = physio.excitation_groups(st)
    t = np.arange(180)[:, None] + offsets
    depth = 1 + 0.6 * np.sin(2 * np.pi * 0.023 * t)
    resp = depth * np.cos(2 * np.pi * F_RESP * t)
    true = 2 * np.pi * F_CARD * t
    raw = true + 0.25 * np.sin(2 * np.pi * 2.4 * t)
    mag = 0.02 * np.cos(true) + 0.01 * np.cos(2 * true)
    traces = physio.ExcitationTraces(t, groups, mag, resp, cardiac=np.cos(raw), cardiac_phase=raw)
    base, labels, _ = physio.slice_regressors(traces, "weighted", "phase")
    export, _, _ = physio.slice_regressors(traces, "weighted", "phase", waveforms=True)
    np.testing.assert_array_equal(base, export)
    x, names, diag = physio.slice_regressors(
        traces, "weighted", "phase", resp_amplitude="source", card_smooth=True, waveforms=True
    )
    assert names == labels and x.shape == base.shape
    assert diag["card_smoothed"]
    wave = physio.brain_waveforms(traces, diag, cardiac=True)
    np.testing.assert_array_equal(wave["time_s"], t.ravel())
    assert np.corrcoef(wave["resp_amplitude"], depth.ravel())[0, 1] > 0.95
    assert np.corrcoef(wave["resp_wave"], resp.ravel())[0, 1] > 0.97
    assert np.corrcoef(wave["card_wave"], mag.ravel())[0, 1] > 0.99
    assert np.std(wave["card_phase_rad"] - true.ravel()) < 0.03
    for k, g in enumerate(groups):
        block = x[:, 13 * k : 13 * (k + 1)]
        amp = wave["resp_amplitude"].reshape(t.shape)[:, g, None]
        np.testing.assert_array_equal(block[:, :5], base[:, 13 * k : 13 * k + 5])
        np.testing.assert_allclose(block[:, 9:], base[:, 13 * k + 9 : 13 * k + 13] * amp)
        np.testing.assert_allclose(block, physio.volume_regressors(diag, t[:, g])[0])
    assert "card_wave" not in physio.brain_waveforms(traces, diag, cardiac=False)


def test_cli_experimental_waveforms(tmp_path):
    import json

    from fastfuncstuff.cli.physio import main

    args = _write_cli_inputs(tmp_path)
    prefix = str(tmp_path / "measure")
    assert (
        main(
            [
                *args,
                "-prefix",
                prefix,
                "-device",
                "cpu",
                "-no_qc",
                "-waveforms",
                "-card_smooth",
                "-resp_amplitude",
                "field",
                "-tzero",
                "0",
                "-nuisance_set",
                "tapas",
            ]
        )
        == 0
    )
    report = json.loads(Path(prefix + ".json").read_text())
    info = report["measurements"]
    assert info["cardiac_status"] == "found" and info["card_smoothed"]
    wave = np.genfromtxt(info["file"], names=True, delimiter="\t")
    assert tuple(info["columns"]) == wave.dtype.names
    assert np.all(np.diff(wave["time_s"]) > 0)
    assert np.isfinite(wave["card_wave"]).all()
    vols = np.loadtxt(prefix + ".nuisance.1D")
    first = wave[:: report["excitations_per_tr"]]
    np.testing.assert_allclose(vols[:, 0], np.cos(first["card_phase_rad"]), atol=2e-6)
    np.testing.assert_allclose(np.hypot(vols[:, 6], vols[:, 7]), first["resp_amplitude"], atol=2e-6)
    with pytest.raises(SystemExit, match="requires 2D EPI with -phase"):
        main([*args[:2], "-prefix", prefix, "-device", "cpu", "-resp_amplitude", "field"])
