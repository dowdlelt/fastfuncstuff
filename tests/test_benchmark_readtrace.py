from __future__ import annotations

import json

import nibabel as nib
import numpy as np

from fastfuncstuff.benchmark.readtrace import trace_reads


def test_records_reads_below_the_work_dir_and_not_writes(tmp_path):
    work, other = tmp_path / "work", tmp_path / "other"
    work.mkdir()
    other.mkdir()
    img = nib.Nifti1Image(np.zeros((8, 8, 8), np.float32), np.eye(4))
    nib.save(img, work / "out.nii.gz")  # .nii.gz goes through indexed_gzip, no audit event
    nib.save(img, work / "out.nii")
    np.savez(work / "maps.npz", x=np.ones(3))
    (work / "m.json").write_text("{}")
    (other / "input.json").write_text("{}")
    with trace_reads(work) as found:
        nib.load(work / "out.nii.gz").get_fdata()
        np.asarray(nib.load(str(work / "out.nii")).dataobj)
        np.load(work / "maps.npz")["x"]
        json.loads((work / "m.json").read_text())
        json.loads((other / "input.json").read_text())  # outside: an input, not an output
        nib.save(img, work / "written.nii.gz")
        (work / "log.txt").write_text("x")
        with open(work / "log.txt", "a") as f:
            f.write("y")
    names = {p.name for p in found}
    assert names == {"out.nii.gz", "out.nii", "maps.npz", "m.json"}
    with trace_reads(work) as again:
        pass
    assert not again  # nothing leaks into the next unit
