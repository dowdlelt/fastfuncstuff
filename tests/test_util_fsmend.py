import numpy as np
import pytest

from fastfuncstuff.cli.util_fsmend import main
from fastfuncstuff.surface.fault_figure import cut
from tests.test_surface_faults import PIAL, _ball
from tests.test_surface_repair import subject  # noqa: F401


def test_a_ball_cut_by_a_plane_is_a_circle():
    out, topo = _ball()
    lines = cut(out * PIAL, topo.faces, axis=1, at=6.0)
    np.testing.assert_allclose(lines[..., 1], 6.0, atol=1e-4)
    r = np.linalg.norm(lines[..., (0, 2)], axis=-1)
    np.testing.assert_allclose(r, np.sqrt(PIAL**2 - 36), rtol=0.01)
    around = np.linalg.norm(lines[:, 0] - lines[:, 1], axis=1).sum()
    assert around == pytest.approx(2 * np.pi * np.sqrt(PIAL**2 - 36), rel=0.01)  # closed, once


def test_the_command_mends_a_copy_or_only_lists(subject, tmp_path, capsys):  # noqa: F811
    folder, _ = subject
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    common = ["-subject", str(folder), "-hemi", "lh", "-workers", "1"]
    assert main([*common, "-out", str(tmp_path / "found"), "-find_only"]) == 0
    assert {p.name for p in (tmp_path / "found").iterdir()} == {"faults.tsv", "faults.png"}
    assert main([*common, "-out", str(tmp_path / "new" / "sub-01"), "-pictures", "2"]) == 0
    new = tmp_path / "new" / "sub-01"
    assert (new / "faults.png").stat().st_size > 10_000
    found, mended = (
        [r.split("\t") for r in (d / "faults.tsv").read_text().splitlines()[1:]]
        for d in (tmp_path / "found", new)
    )
    assert [r[:6] for r in found] == [r[:6] for r in mended]
    assert float(found[0][6]) == 0 and float(mended[0][6]) > 1
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before


def test_a_folder_that_is_no_finished_subject_is_refused_by_name(subject, tmp_path):  # noqa: F811
    folder, _ = subject
    (folder / "surf" / "lh.pial").unlink()
    with pytest.raises(SystemExit, match="surf/lh.pial"):
        main(["-subject", str(folder), "-out", str(tmp_path / "new"), "-hemi", "lh"])
    assert not (tmp_path / "new").exists()
