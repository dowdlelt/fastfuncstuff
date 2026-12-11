"""ffs_reml and events past the end of their run.

A scan stopped early while the stimulus ran on leaves a few onsets after the last
volume; that is routine and must not need hand-trimmed timing files (ds000030 sub-50056,
bench 12-10). A condition whose every event is late is the signature of events paired
with the wrong runs, and stays an error.
"""

import subprocess
import sys

import nibabel as nib
import numpy as np

TR = 2.0
N = 80


def _write(tmp_path, late_rows=""):
    rng = np.random.default_rng(5)
    paths, events = [], []
    for r in range(2):
        t = np.arange(N) * TR
        arr = 100 + rng.normal(0, 1, (4, 4, 2, N))
        onsets = np.arange(8.0, N * TR - 20, 20.0)
        for o in onsets:
            arr += 2 * np.exp(-0.5 * ((t - o - 5) / 2) ** 2)
        p = tmp_path / f"run{r}.nii.gz"
        img = nib.Nifti1Image(arr.astype(np.float32), np.eye(4))
        img.header.set_zooms((1, 1, 1, TR))
        nib.save(img, p)
        ev = tmp_path / f"ev{r}.tsv"
        rows = "".join(f"{o}\t1\ta\n" for o in onsets) + (late_rows if r == 0 else "")
        ev.write_text("onset\tduration\ttrial_type\n" + rows)
        paths.append(str(p))
        events.append(str(ev))
    return paths, events


def _reml(tmp_path, paths, events, prefix, *extra):
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "fastfuncstuff.cli.reml", "-input", *paths, "-events", *events]
        + ["-hrf_model", "SPMG1", "-device", "cpu", "-tout", "-Obuck", prefix, *extra],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        cwd=tmp_path,
    )


def test_an_event_after_the_last_volume_is_dropped_with_a_warning(tmp_path):
    late = f"{N * TR + 0.1}\t1\ta\n"
    res = _reml(tmp_path, *_write(tmp_path, late), "late")
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    assert "Dropping 1 event(s)" in res.stdout
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    ok = _reml(clean_dir, *_write(clean_dir), "clean")
    assert ok.returncode == 0, ok.stdout[-3000:] + ok.stderr[-3000:]
    got = np.asanyarray(nib.load(tmp_path / "late.nii.gz").dataobj)
    want = np.asanyarray(nib.load(clean_dir / "clean.nii.gz").dataobj)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)  # as if never listed


def test_a_condition_with_only_late_events_is_still_an_error(tmp_path):
    late = f"{N * TR + 4}\t1\tb\n{N * TR + 30}\t1\tb\n"
    res = _reml(tmp_path, *_write(tmp_path, late), "bad")
    assert res.returncode != 0
    assert "no events at all for: b" in res.stdout + res.stderr
