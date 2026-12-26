"""Every benched tool gives the same bytes at 1 and 3 CPU threads, end to end.

The primitive tests in test_thread_reproducibility.py pin the arithmetic (stable_mm,
stable_sum, ...). This runs the tools themselves, as the benchmark does, because the
leaks it found lived between primitives: allineate's float32 cmass seeding the
optimizer, deconvolve's long inner X'Y sum, blipflip workhard's warps, melodic's
component order. Thread splits depend on array sizes, so the inputs are a synthetic
head at real sizes (2 mm anatomy, 3 mm EPI with motion, drift, slice timing), not toy
volumes. Run on the CPU only; a tool that differs is a leak to trace (scratchpad
optrace.py in the thread-reproducibility wiki note), never a tolerance to widen.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

# each tool runs twice in its own process: 5-170 s a tool (segment 171 s, allineate
# 122 s), the 19 in 5 min at -n 3 on a 6-core Xeon
pytestmark = pytest.mark.slow

THREADS = (1, 3)
TR = 1.0
N_VOL = 60


def _head(shape, vox, rng, contrast):
    """A head on a grid of ``shape`` x ``vox`` mm centred on the origin: scalp, skull,
    CSF, folded cortex, white matter, ventricles. ``contrast`` maps tissue -> value."""
    ax = [(np.arange(n) - (n - 1) / 2) * vox for n in shape]
    x, y, z = np.meshgrid(*ax, indexing="ij")
    r = np.sqrt((x / 70) ** 2 + (y / 88) ** 2 + (z / 68) ** 2)
    theta, phi = np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))
    fold = 0.035 * np.sin(7 * theta) * np.cos(5 * phi)  # gyri: the cortex is not a shell
    img = np.zeros(shape, np.float32)
    img[r < 1.0] = contrast["scalp"]
    img[r < 0.93] = contrast["skull"]
    img[r < 0.88] = contrast["csf"]
    img[r < 0.84 + fold] = contrast["gm"]
    img[r < 0.72 + fold] = contrast["wm"]
    vent = np.sqrt((np.abs(x) - 8) ** 2 / 6**2 + (y / 22) ** 2 + ((z - 6) / 9) ** 2) < 1
    img[vent] = contrast["csf"]
    bias = 1 + 0.15 * (x / 70) - 0.1 * (z / 68)
    img = img * bias + rng.normal(0, 0.02, shape).astype(np.float32)
    return np.clip(img, 0, None).astype(np.float32), (r < 0.84 + fold) & (r >= 0.72 + fold)


def _affine(shape, vox):
    a = np.diag([vox, vox, vox, 1.0])
    a[:3, 3] = -(np.array(shape) - 1) / 2 * vox
    return a


def _save(arr, aff, path, tr=None):
    img = nib.Nifti1Image(arr, aff)
    img.header.set_xyzt_units("mm", "sec")
    if tr is not None:
        img.header.set_zooms((*img.header.get_zooms()[:3], tr))
    nib.save(img, path)
    return path


@pytest.fixture(scope="module")
def head(tmp_path_factory):
    from scipy import ndimage

    rng = np.random.default_rng(7)
    d = tmp_path_factory.mktemp("head")
    t1c = {"scalp": 0.8, "skull": 0.25, "csf": 0.2, "gm": 0.6, "wm": 1.0}
    t2c = {"scalp": 0.5, "skull": 0.1, "csf": 1.0, "gm": 0.75, "wm": 0.55}
    t1, _ = _head((80, 96, 80), 2.0, rng, t1c)
    _save(t1 * 1000, _affine(t1.shape, 2.0), d / "t1.nii.gz")
    wm = _head((80, 96, 80), 2.0, np.random.default_rng(7), {**t1c, "gm": 0, "scalp": 0,
               "skull": 0, "csf": 0})[0] > 0.5  # fmt: skip
    _save(wm.astype(np.uint8), _affine(t1.shape, 2.0), d / "wm.nii.gz")
    _save((t1 > 0.45).astype(np.float32) * t1 * 1000, _affine(t1.shape, 2.0), d / "t1_brain.nii.gz")

    shape = (48, 56, 34)
    base, gm = _head(shape, 3.0, rng, t2c)
    base = ndimage.gaussian_filter(base, 0.7)
    t = np.arange(N_VOL) * TR
    task = ((t // 12) % 2 == 1).astype(np.float32)  # 12 s blocks
    pulse = np.sin(2 * np.pi * 1.1 * t)[None, None, None, :]  # a heartbeat for ffs_physio
    vols = np.empty((*shape, N_VOL), np.float32)
    for k in range(N_VOL):
        rot = np.deg2rad(0.4 * np.sin(k / 9))
        c, s = np.cos(rot), np.sin(rot)
        m = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        ctr = (np.array(shape) - 1) / 2
        moved = ndimage.affine_transform(base, m, ctr - m @ ctr + [0.3 * np.sin(k / 7), 0, 0],
                                         order=1)  # fmt: skip
        vols[..., k] = moved * (1 + 0.002 * k / N_VOL) + 0.03 * task[k] * gm
    vols += 0.01 * pulse * (vols > 0.6)
    vols = vols * 800 + rng.normal(0, 8, vols.shape).astype(np.float32)
    aff = _affine(shape, 3.0)
    _save(vols, aff, d / "epi.nii.gz", TR)
    _save(vols.mean(-1), aff, d / "epi_mean.nii.gz")
    mask = ndimage.binary_erosion(vols.mean(-1) > 300, iterations=1)
    _save(mask.astype(np.uint8), aff, d / "mask.nii.gz")
    resid = rng.normal(0, 1, vols.shape).astype(np.float32)
    resid = ndimage.gaussian_filter(resid, (1.2, 1.2, 1.2, 0)) * mask[..., None]
    _save(resid, aff, d / "resid.nii.gz", TR)
    rois = np.zeros(shape, np.int16)
    rois[mask] = (np.indices(shape)[0][mask] // 12) * 4 + np.indices(shape)[1][mask] // 14 + 1
    _save(rois, aff, d / "rois.nii.gz")

    phase = np.angle(np.exp(1j * (0.4 * np.indices(shape)[1] / shape[1] * 2 * np.pi)))[..., None]
    phase = phase + rng.normal(0, 0.3, vols.shape) / np.maximum(vols / 800, 0.1)
    _save(np.angle(np.exp(1j * phase)).astype(np.float32), aff, d / "phase.nii.gz", TR)

    # interleaved, 2 shots of 17 slices: what a 2-D EPI's SliceTiming looks like
    st = np.empty(shape[2])
    order = list(range(0, shape[2], 2)) + list(range(1, shape[2], 2))
    st[order] = np.arange(shape[2]) * TR / shape[2]
    (d / "identity.aff12.1D").write_text("1 0 0 0 0 1 0 0 0 0 1 0\n")
    (d / "tpattern.txt").write_text("\n".join(f"{v:.6f}" for v in st) + "\n")
    on = np.arange(12, N_VOL, 24, dtype=float)
    (d / "c01.1D").write_text(" ".join(f"{v:g}" for v in on) + "\n")
    (d / "c02.1D").write_text(" ".join(f"{v:g}" for v in on + 6) + "\n")
    (d / "events.tsv").write_text(
        "onset\tduration\ttrial_type\n" + "".join(f"{o:g}\t6\ta\n{o + 6:g}\t6\tb\n" for o in on)
    )

    # a blip pair: the mean EPI pushed +/- along y by a smooth field
    yy = np.indices(shape)[1].astype(float)
    shift = 1.5 * np.exp(-((np.indices(shape)[2] - 8) ** 2) / 40)
    up = ndimage.map_coordinates(
        base, [np.indices(shape)[0], yy - shift, np.indices(shape)[2]], order=1
    )
    dn = ndimage.map_coordinates(
        base, [np.indices(shape)[0], yy + shift, np.indices(shape)[2]], order=1
    )
    _save(np.stack([up, up], -1) * 800, aff, d / "up.nii.gz", TR)
    _save(np.stack([dn, dn], -1) * 800, aff, d / "down.nii.gz", TR)

    # second-level: 8 subject maps per group, one with an effect
    for g in range(16):
        m = rng.normal(0, 1, shape).astype(np.float32)
        m = ndimage.gaussian_filter(m, 1.5) * mask + (0.5 * gm * (g < 8))
        _save(m.astype(np.float32), aff, d / f"s{g:02d}.nii.gz")
    return d


def _tools(d: Path) -> dict[str, list[str]]:
    """tool -> argv after the tool name; {out} is replaced by the run's output folder."""
    tpm = os.environ.get("FFS_TPM", "")
    g = [str(d / f"s{i:02d}.nii.gz") for i in range(16)]
    return {
        "ffs_moco": ["-input", f"{d}/epi.nii.gz", "-base", "0", "-prefix", "{out}/moco.nii.gz"],
        "ffs_slicetime": ["-input", f"{d}/epi.nii.gz", "-tzero", "0", "-wsinc9", "-tpattern",
                          f"{d}/tpattern.txt", "-prefix", "{out}/st.nii.gz"],
        "ffs_allineate": ["-base", f"{d}/t1_brain.nii.gz", "-source", f"{d}/epi_mean.nii.gz",
                          "-cost", "lpc", "-source_automask", "-final", "wsinc5",
                          "-prefix", "{out}/al.nii.gz", "-1Dmatrix_save", "{out}/al.aff12.1D"],
        "ffs_locomoco": ["-input", f"{d}/epi.nii.gz", "-prefix", "{out}/lm.nii.gz", "-pe_dir", "y",
                         "-ref", "median", "-no_movie", "-no_flow"],
        "ffs_physio": ["-input", f"{d}/epi.nii.gz", "-tpattern", f"{d}/tpattern.txt",
                       "-TR", f"{TR:g}", "-prefix", "{out}/run", "-no_qc"],
        "ffs_reml": ["-input", f"{d}/epi.nii.gz", "-events", f"{d}/events.tsv", "-TR", f"{TR:g}",
                     "-afni_mode", "-mask", f"{d}/mask.nii.gz", "-tout", "-fout", "-no_guard",
                     "-Obuck", "{out}/ols.nii.gz", "-Rbuck", "{out}/reml.nii.gz"],
        "ffs_deconvolve": ["-input", f"{d}/epi.nii.gz", "-onsets", f"{d}/c01.1D", f"{d}/c02.1D",
                           "-labels", "a", "b", "-model", "TENT", "-window", "0", "12",
                           "-tent-n-basis", "7", "-polort", "2", "-tr", f"{TR:g}",
                           "-mask", f"{d}/mask.nii.gz", "-dont_scale", "-prefix", "{out}/dec"],
        "ffs_blipflip": ["-blip_up", f"{d}/up.nii.gz", "-blip_down", f"{d}/down.nii.gz",
                         "-pe_dir", "j-", "-readout", "0.05", "-config", "workhard",
                         "-prefix", "{out}/dc"],
        "ffs_ica": ["-input", f"{d}/epi.nii.gz", "-mask", f"{d}/mask.nii.gz", "-tr", f"{TR:g}",
                    "-prefix", "{out}/ica"],
        "ffs_util_fwhm": ["-input", f"{d}/resid.nii.gz", "-mask", f"{d}/mask.nii.gz",
                          "-acf1D", "{out}/acf.1D"],
        "ffs_util_localstat": ["-stat", "ACF", "-nbhd", "SPHERE(-6.5)", "-mask", f"{d}/mask.nii.gz",
                               "-input", f"{d}/resid.nii.gz", "-prefix", "{out}/lacf.nii.gz"],
        "ffs_clustsim": ["-mask", f"{d}/mask.nii.gz", "-acf", "0.43", "0.42", "9.3", "-niter",
                         "2000", "-pthr", "0.01", "0.001", "-athr", "0.05", "-seed", "1",
                         "-batch", "200",  # -seed repeats a run only at a fixed batch
                         "-prefix", "{out}/cs"],
        "ffs_util_tproject": ["-input", f"{d}/epi.nii.gz", "-mask", f"{d}/mask.nii.gz", "-tr",
                              f"{TR:g}", "-polort", "2", "-passband", "0.01", "0.1",
                              "-prefix", "{out}/tp.nii.gz", "-quiet"],
        "ffs_fc": ["-input", f"{d}/epi.nii.gz", "-atlas", f"{d}/rois.nii.gz", "-mask",
                   f"{d}/mask.nii.gz", "-prefix", "{out}/fc", "-quiet"],
        "ffs_nordic": ["-input-magn", f"{d}/epi.nii.gz", "-input-phase", f"{d}/phase.nii.gz",
                       "-prefix", "{out}/nordic", "-noise-volume-last", "0", "-save-gfactor-map"],
        "ffs_group": ["-overwrite", "-mask", f"{d}/mask.nii.gz",
                      "-setA", "G1", *[x for i in range(8) for x in (f"s{i:02d}", g[i])],
                      "-setB", "G2", *[x for i in range(8, 16) for x in (f"s{i:02d}", g[i])],
                      "-prefix", "{out}/two.nii.gz"],
        "ffs_bbr": ["-epi", f"{d}/epi_mean.nii.gz", "-1Dmatrix", f"{d}/identity.aff12.1D",
                    "-wm_mask", f"{d}/wm.nii.gz",
                    "-anat", f"{d}/t1_brain.nii.gz", "-target", "wm", "-prefix", "{out}/bbr"],
        "ffs_qwarp": ["-base", f"{d}/t1_brain.nii.gz", "-source", f"{d}/t1_brain.nii.gz",
                      "-minpatch", "25", "-blur", "0", "3", "-prefix", "{out}/qw"],
        "ffs_segment": ["-input", f"{d}/t1.nii.gz", "-tpm", tpm, "-prefix", "{out}/t1",
                        "-no_invwarp"],
    }  # fmt: skip


# Leaks known and open: a fix should flip these (strict xfail fails when they pass).
# (ffs_nordic's 1-vs-6-thread leak on ds006926, bench 12-05, does not show on this head
# at 3 threads; it is traced on the real run.)
KNOWN: dict[str, str] = {
    # Not threads: the Lanczos shift switches from eager to a compiled kernel once its
    # measured eager seconds pass a compile-cost estimate, so the path (and the last
    # bits, ~1e-6 rel) depends on the wall clock; identical at 1 and 3 threads and run to
    # run with FFS_NWARP_NO_COMPILE=1 (2026-12-06).
    # Accepted (user, 2026-12-06): a 7th-digit difference is not a concern; left as is.
    "ffs_locomoco": "eager-vs-compiled choice by wall clock (processing/locomoco.py shift1d)",
}
ACCEPTED = {"ffs_locomoco"}  # known and accepted: xfail without strict


def _run(tool: str, argv: list[str], out: Path, n: int) -> subprocess.CompletedProcess:
    from fastfuncstuff.benchmark.workers import thread_env

    out.mkdir(parents=True, exist_ok=True)
    # The installed command would run the main checkout, whatever worktree this test is in.
    here = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, **thread_env(n), "PYTHONPATH": here}
    exe = shutil.which(tool)
    cmd = [exe] if exe else [sys.executable, "-m", f"fastfuncstuff.cli.{tool.removeprefix('ffs_')}"]
    args = [a.replace("{out}", str(out)) for a in argv] + ["-device", f"cpu,{n}"]
    return subprocess.run(cmd + args, capture_output=True, text=True, env=env, timeout=900)


def _outputs(folder: Path, n: int) -> dict[str, bytes]:
    """name -> comparable bytes: decoded voxels for images (gzip headers carry times),
    text with its echoed command line made run-neutral (output folder, -device cpu,N)
    and lines that record wall time dropped."""
    out = {}
    for f in sorted(folder.rglob("*")):
        if not f.is_file() or f.suffix in (".png", ".html", ".log"):
            continue
        rel = str(f.relative_to(folder))
        if rel.endswith((".nii", ".nii.gz")):
            out[rel] = np.asarray(nib.load(f).dataobj).tobytes()
        elif f.suffix in (".json",):
            continue  # provenance: device spec, threads, timings
        else:
            text = f.read_bytes().replace(str(folder).encode(), b"{out}")
            text = text.replace(f"cpu,{n}".encode(), b"cpu,N")
            out[rel] = b"\n".join(ln for ln in text.splitlines() if b"elapsed" not in ln.lower())
    return out


# Their fused kernels sum in float32 with multiply-adds: from an empty kernel cache the first
# run compiles and the second loads, and the two copies must do the same arithmetic.
FRESH_KERNELS = {"ffs_allineate", "ffs_blipflip"}


@pytest.mark.parametrize("tool", sorted(_tools(Path("."))))
def test_tool_gives_the_same_bytes_at_1_and_3_threads(tool, head, tmp_path, request, monkeypatch):
    if tool == "ffs_segment" and not Path(os.environ.get("FFS_TPM", "")).is_file():
        pytest.skip("ffs_segment needs FFS_TPM (SPM's tpm/TPM.nii)")
    if tool in KNOWN:
        request.applymarker(pytest.mark.xfail(reason=KNOWN[tool], strict=tool not in ACCEPTED))
    if tool in FRESH_KERNELS:
        monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "kernels"))
    argv = _tools(head)[tool]
    seen = {}
    for n in THREADS:
        r = _run(tool, argv, tmp_path / f"t{n}", n)
        assert r.returncode == 0, f"{tool} at {n} threads:\n{r.stderr[-3000:]}"
        seen[n] = _outputs(tmp_path / f"t{n}", n)
    assert seen[1], f"{tool} wrote nothing comparable"
    assert seen[1].keys() == seen[3].keys()
    differ = [k for k in seen[1] if seen[1][k] != seen[3][k]]
    assert not differ, f"{tool}: {differ} differ between 1 and 3 threads"
