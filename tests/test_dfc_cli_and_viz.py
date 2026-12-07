"""End-to-end CLI, figure, and movie tests for ffs_plexica and ffs_dynaica."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from fastfuncstuff.cli.dynaica import main as dynaica_main
from fastfuncstuff.cli.plexica import main as plexica_main


def test_plexica_cli_volume_plot_and_movie(tmp_path: Path) -> None:
    rng = np.random.default_rng(10)
    shape = (8, 8, 6)
    n_t = 60
    t = np.arange(n_t, dtype=np.float32)
    vol = 0.2 * rng.standard_normal((*shape, n_t)).astype(np.float32)
    # Inject a traveling wave along the x-axis.
    for x in range(shape[0]):
        vol[x, :, :, :] += np.cos(2.0 * np.pi * 0.08 * t - 0.3 * x)[None, None, :]

    img = nib.Nifti1Image(vol, np.eye(4))
    img.header.set_zooms((2.0, 2.0, 2.0, 1.0))
    vol_path = tmp_path / "wave.nii.gz"
    nib.save(img, vol_path)

    prefix = tmp_path / "out_cpca"
    rc = plexica_main(
        [
            "-input",
            str(vol_path),
            "-n_comps",
            "3",
            "-method",
            "cpca",
            "-rotate",
            "varimax",
            "-movie",
            "-movie_comps",
            "1",
            "-movie_frames",
            "8",
            "-movie_fps",
            "6",
            "-device",
            "cpu",
            "-prefix",
            str(prefix),
        ]
    )
    assert rc == 0
    assert (tmp_path / "out_cpca_results.npz").is_file()
    assert (tmp_path / "out_cpca_magnitude.nii.gz").is_file()
    assert (tmp_path / "out_cpca_phase.nii.gz").is_file()
    assert (tmp_path / "out_cpca_summary.png").is_file()
    summary = json.loads((tmp_path / "out_cpca_summary.json").read_text())
    assert summary["method"] == "cpca"
    assert summary["rotation"] == "varimax"
    # Either mp4 (if ffmpeg installed) or gif fallback should exist.
    assert (tmp_path / "out_cpca_comp01_wave.mp4").is_file() or (
        tmp_path / "out_cpca_comp01_wave.gif"
    ).is_file()


def test_dynaica_cli_window_and_leida_with_dashboard_and_movie(tmp_path: Path) -> None:
    rng = np.random.default_rng(21)
    n_nodes, n_t = 10, 120
    t = np.arange(n_t, dtype=np.float64)
    ts = np.zeros((n_nodes, n_t), dtype=np.float32)
    ts[:, :60] = np.cos(2.0 * np.pi * 0.06 * t[:60])[None, :]
    ts[:7, 60:] = np.cos(2.0 * np.pi * 0.06 * t[60:])[None, :]
    ts[7:, 60:] = np.cos(2.0 * np.pi * 0.06 * t[60:] + np.pi)[None, :]
    ts += 0.15 * rng.standard_normal((n_nodes, n_t)).astype(np.float32)

    ts_path = tmp_path / "rois.npy"
    np.save(ts_path, ts)

    # 1) Sliding-window dFC + movie
    p_win = tmp_path / "out_win"
    rc1 = dynaica_main(
        [
            "-input",
            str(ts_path),
            "-method",
            "window",
            "-window",
            "20",
            "-step",
            "4",
            "-n_states",
            "2",
            "-movie",
            "-movie_frames",
            "10",
            "-device",
            "cpu",
            "-prefix",
            str(p_win),
        ]
    )
    assert rc1 == 0
    assert (tmp_path / "out_win_states.npz").is_file()
    assert (tmp_path / "out_win_dashboard.png").is_file()
    assert (tmp_path / "out_win_state_kinetics.tsv").is_file()
    assert (tmp_path / "out_win_dfc_movie.mp4").is_file() or (
        tmp_path / "out_win_dfc_movie.gif"
    ).is_file()

    # 2) LEiDA + auto K
    p_leida = tmp_path / "out_leida"
    rc2 = dynaica_main(
        [
            "-input",
            str(ts_path),
            "-method",
            "leida",
            "-n_states",
            "auto",
            "-k_range",
            "2",
            "4",
            "-device",
            "cpu",
            "-prefix",
            str(p_leida),
        ]
    )
    assert rc2 == 0
    summary = json.loads((tmp_path / "out_leida_summary.json").read_text())
    assert summary["method"] == "leida"
    assert summary["n_states"] == 2
