"""
Tests for the threaded run loader in io/afni.py.

Loading runs concurrently is only safe if it is *invisible*: same data, same
order, same run_starts, whatever the thread count. These tests compare the
threaded path against the serial one on the formats we actually ship
(.nii, .nii.gz, and .nii.zst when zstd is installed).
"""

from __future__ import annotations

import shutil
import subprocess

import nibabel as nib
import numpy as np
import pytest
import torch

from fastfuncstuff.io.afni import (
    _peek_run_length,
    _to_file_order,
    _voxel_major_cuda,
    _voxel_major_masked_numpy,
    _voxel_major_numpy,
    fill_layout,
    from_voxel_major,
    load_and_concatenate_runs,
    resolve_load_threads,
    save_nifti,
)

SHAPE = (5, 6, 4)
RUN_LENS = [7, 9, 5, 8]


def _write_runs(tmp_path, ext=".nii.gz"):
    """One file per run, each with a distinct, checkable pattern."""
    paths = []
    rng = np.random.default_rng(0)
    for i, n_tp in enumerate(RUN_LENS):
        arr = rng.normal(100 + 10 * i, 1, (*SHAPE, n_tp)).astype(np.float32)
        img = nib.Nifti1Image(arr, np.eye(4))
        img.header.set_zooms((2.0, 2.0, 2.0, 2.0))
        base = tmp_path / f"run{i}.nii.gz"
        nib.save(img, base)
        if ext == ".nii.zst":
            plain = tmp_path / f"run{i}.nii"
            nib.save(img, plain)
            out = tmp_path / f"run{i}.nii.zst"
            subprocess.run(["zstd", "-q", "-f", str(plain), "-o", str(out)], check=True)
            plain.unlink()
            paths.append(str(out))
        else:
            paths.append(str(base))
    return paths


@pytest.mark.parametrize("ext", [".nii.gz", ".nii.zst"])
def test_threaded_load_matches_serial(tmp_path, ext):
    if ext == ".nii.zst" and shutil.which("zstd") is None:
        pytest.skip("zstd not installed")
    files = _write_runs(tmp_path, ext)

    serial, starts_serial = load_and_concatenate_runs(files, keep_on_cpu=True, load_threads=1)
    for n in (2, 3, 8):  # more threads than runs must also be fine
        threaded, starts = load_and_concatenate_runs(files, keep_on_cpu=True, load_threads=n)
        assert starts == starts_serial, f"run_starts differ at {n} threads"
        assert torch.equal(serial, threaded), f"data differs at {n} threads"

    assert starts_serial == [0, 7, 16, 21]
    assert serial.shape == (int(np.prod(SHAPE)), sum(RUN_LENS))


def test_threaded_load_preserves_run_order(tmp_path):
    """Each run has a distinct mean; out-of-order assembly would scramble them."""
    files = _write_runs(tmp_path)
    data, starts = load_and_concatenate_runs(files, keep_on_cpu=True, load_threads=4)
    ends = starts[1:] + [data.shape[1]]
    means = [float(data[:, s:e].mean()) for s, e in zip(starts, ends, strict=True)]
    assert means == sorted(means), f"runs are out of order: {means}"
    for i, m in enumerate(means):
        assert abs(m - (100 + 10 * i)) < 1.0


def test_masked_threaded_load_matches_serial(tmp_path):
    files = _write_runs(tmp_path)
    n_vox = int(np.prod(SHAPE))
    mask = np.zeros(n_vox, dtype=bool)
    mask[::3] = True

    serial, _ = load_and_concatenate_runs(files, keep_on_cpu=True, mask_flat=mask, load_threads=1)
    threaded, _ = load_and_concatenate_runs(files, keep_on_cpu=True, mask_flat=mask, load_threads=4)
    assert serial.shape[0] == mask.sum()
    assert torch.equal(serial, threaded)


@pytest.mark.parametrize("ext", [".nii.gz", ".nii.zst"])
def test_peek_run_length_matches_the_real_load(tmp_path, ext):
    """The peek feeds the preallocated (single-copy) path; a wrong answer there
    silently truncates or over-allocates the dataset."""
    if ext == ".nii.zst" and shutil.which("zstd") is None:
        pytest.skip("zstd not installed")
    files = _write_runs(tmp_path, ext)
    assert [_peek_run_length(f) for f in files] == RUN_LENS


@pytest.mark.parametrize("selector", ["", "[0]", "[1..$]", "[0,2,4]"])
def test_header_only_load_matches_load_nifti(tmp_path, selector):
    """Metadata callers swap load_nifti for this; any field that disagrees is a
    wrong affine, TR or grid downstream with nothing to flag it."""
    if shutil.which("zstd") is None:
        pytest.skip("zstd not installed")
    from fastfuncstuff.io.afni import load_nifti, load_nifti_header_only

    path = _write_runs(tmp_path, ".nii.zst")[0] + selector
    full, head = load_nifti(path), load_nifti_header_only(path)
    assert head.shape == full.shape
    np.testing.assert_array_equal(head.affine, full.affine)
    assert head.header.get_zooms() == full.header.get_zooms()
    np.testing.assert_array_equal(head.header["dim"], full.header["dim"])
    with pytest.raises(RuntimeError, match="header-only"):
        np.asarray(head.dataobj)


def test_run_loader_decodes_each_zst_run_once(tmp_path, monkeypatch):
    """Run 0 used to be decoded in full just to read its header, then again for
    the data -- a whole extra decompression of the largest input at startup."""
    if shutil.which("zstd") is None:
        pytest.skip("zstd not installed")
    import fastfuncstuff.io.afni as afni
    from fastfuncstuff.cli_utils import load_and_preprocess_runs

    files = _write_runs(tmp_path, ".nii.zst")
    decoded = []
    real = afni._decode_zst_to_image
    monkeypatch.setattr(afni, "_decode_zst_to_image", lambda p, t: decoded.append(p) or real(p, t))
    load_and_preprocess_runs(files, device=torch.device("cpu"), verbose=False, load_threads=1)
    assert sorted(map(str, decoded)) == sorted(files)


def test_peek_returns_none_for_unreadable_file(tmp_path):
    bad = tmp_path / "not_a_nifti.nii.gz"
    bad.write_bytes(b"definitely not a nifti")
    assert _peek_run_length(bad) is None


def test_resolve_load_threads_bounds():
    assert resolve_load_threads(1) == 1  # single run: nothing to overlap
    assert resolve_load_threads(4, requested=1) == 1  # explicit opt-out
    assert resolve_load_threads(2, requested=99) == 2  # never exceeds run count
    assert 1 <= resolve_load_threads(10) <= 8
    # A run that eats the whole RAM budget forces serial loading.
    assert resolve_load_threads(10, bytes_per_run=10**15) == 1


def test_load_threads_leave_the_inner_pool_fed(monkeypatch):
    """Concurrency must not starve the per-run reorder, which is >80% of a load.

    The old rule took as many runs in flight as the core count allowed, so 5
    runs on a 6-core budget got 1 inner thread each and the whole load came out
    slower than reading the runs one at a time (17.5 s vs 13.6 s measured).
    Two in flight is a double buffer -- enough to hide a decode behind the
    previous reorder -- and everything else goes to the inner pool.
    """
    for var in ("FFS_LOAD_THREADS", "FFS_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    assert resolve_load_threads(5) == 2
    monkeypatch.setenv("OMP_NUM_THREADS", "12")
    assert resolve_load_threads(5) == 2
    # Only once the inner pool is capped out do spare cores buy concurrency.
    monkeypatch.setenv("OMP_NUM_THREADS", "32")
    assert resolve_load_threads(8) == 4


def test_load_threads_respect_the_cpu_budget(monkeypatch):
    """The loader draws from the same budget as compute: a 2-core cap must not
    become 8 loader threads just because there are 20 runs to read."""
    for var in ("FFS_LOAD_THREADS", "FFS_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert resolve_load_threads(20) <= 2


# --- volume-major -> voxel-major reorder ------------------------------------
#
# The reorder is the bulk of load time, so it has fast paths (threaded host
# copy, device-side permute). They are only allowed to be fast: the result must
# be bit-identical to the naive reshape, including the C-order voxel index that
# the mask.flatten() convention depends on.


def _naive_voxel_major(arr):
    n_voxels = arr.shape[0] * arr.shape[1] * arr.shape[2]
    return np.ascontiguousarray(arr.reshape(n_voxels, arr.shape[3]), dtype=np.float32)


@pytest.mark.parametrize("n_threads", [1, 2, 5])
def test_voxel_major_numpy_matches_naive_reshape(n_threads):
    rng = np.random.default_rng(1)
    arr = np.asfortranarray(rng.normal(0, 1, (5, 6, 4, 9)).astype(np.float32))
    got = _voxel_major_numpy(arr, n_threads)
    assert np.array_equal(got, _naive_voxel_major(arr))
    assert got.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("n_threads", [1, 3])
@pytest.mark.parametrize("as_index", [False, True])
def test_voxel_major_masked_numpy_matches_reorder_then_mask(n_threads, as_index):
    rng = np.random.default_rng(4)
    arr = np.asfortranarray(rng.normal(0, 1, (5, 6, 4, 9)).astype(np.float32))
    mask = rng.random(5 * 6 * 4) < 0.3
    # an integer index keeps the caller's order, unsorted included
    sel = rng.permutation(np.flatnonzero(mask)) if as_index else mask
    got = _voxel_major_masked_numpy(arr, sel, n_threads)
    assert np.array_equal(got, _naive_voxel_major(arr)[sel])
    assert got.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("masked", [False, True])
def test_from_voxel_major_inverts_the_masked_gather(masked):
    rng = np.random.default_rng(5)
    arr = rng.normal(0, 1, (5, 6, 4, 7)).astype(np.float32)
    mask = rng.random(5 * 6 * 4) < 0.4 if masked else None
    rows = _naive_voxel_major(arr) if mask is None else _naive_voxel_major(arr)[mask]
    got = from_voxel_major(rows, arr.shape[:3], mask, n_threads=3)
    expected = arr.copy()
    if mask is not None:
        expected[~mask.reshape(arr.shape[:3])] = 0
    if masked:
        assert got.flags["F_CONTIGUOUS"]
    else:  # the caller's own rows: a run saved whole is not held twice
        assert np.shares_memory(got, rows)
    assert np.array_equal(got, expected)
    assert from_voxel_major(rows.astype(np.float64), arr.shape[:3], mask).dtype == np.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("masked", [False, True])
def test_voxel_major_cuda_matches_naive_reshape(masked):
    rng = np.random.default_rng(2)
    arr = np.asfortranarray(rng.normal(0, 1, (5, 6, 4, 9)).astype(np.float32))
    expected = _naive_voxel_major(arr)
    mask = None
    if masked:
        mask = np.zeros(arr.shape[0] * arr.shape[1] * arr.shape[2], dtype=bool)
        mask[::3] = True
        expected = expected[mask]
    got = _voxel_major_cuda(arr, torch.device("cuda"), mask)
    assert got is not None
    assert np.array_equal(got.cpu().numpy(), expected)


def test_voxel_major_cuda_declines_non_file_order():
    # A C-order array has already been copied by nibabel; the host finishes it.
    arr = np.ascontiguousarray(np.zeros((3, 3, 3, 2), dtype=np.float32))
    assert _voxel_major_cuda(arr, torch.device("cuda"), None) is None


def test_to_file_order_preserves_values(tmp_path):
    rng = np.random.default_rng(3)
    arr = rng.normal(0, 1, (5, 6, 4, 3)).astype(np.float32)  # C-order
    out = _to_file_order(arr, n_threads=3)
    assert out.flags["F_CONTIGUOUS"]
    assert np.array_equal(out, arr)
    # and an already-F array is passed straight through, no copy
    f_arr = np.asfortranarray(arr)
    assert _to_file_order(f_arr, n_threads=3) is f_arr


def test_fill_layout_scales_and_clips_into_any_layout():
    # The fused scale/clip must equal doing it in C order and then transposing, on a
    # strided destination slab too (the 5-D warp writes one component into [..., axis]).
    rng = np.random.default_rng(5)
    src = rng.normal(0, 1, (7, 5, 4, 6)).astype(np.float32)
    dst = np.zeros((7, 5, 4, 6, 3), dtype=np.float32, order="F")
    fill_layout(dst[..., 1], src, scale=-2.5, n_threads=3)
    assert np.array_equal(dst[..., 1], np.float32(-2.5) * src)
    assert not dst[..., 0].any() and not dst[..., 2].any()
    out = np.empty(src.shape, dtype=np.float32, order="F")
    fill_layout(out, src, clip_min=0.0, n_threads=4)
    assert np.array_equal(out, np.clip(src, 0.0, None))


def test_save_nifti_roundtrip_is_exact_for_c_order(tmp_path):
    rng = np.random.default_rng(4)
    arr = rng.normal(0, 1, (5, 6, 4, 3)).astype(np.float32)
    path = tmp_path / "c_order.nii"
    save_nifti(arr, path, affine=np.diag([2.0, 2.0, 2.0, 1.0]))
    assert np.array_equal(np.asarray(nib.load(str(path)).dataobj), arr)


def test_per_run_fn_sees_each_run_once_in_order(tmp_path):
    paths = _write_runs(tmp_path, ".nii.gz")
    baseline, _ = load_and_concatenate_runs(paths, device=torch.device("cpu"))
    seen = []

    def scale_by_run(run_data, run_idx):
        seen.append((run_idx, run_data.shape[1]))
        return run_data * (run_idx + 1)

    got, run_starts = load_and_concatenate_runs(
        paths, device=torch.device("cpu"), per_run_fn=scale_by_run
    )
    assert seen == list(zip(range(len(RUN_LENS)), RUN_LENS, strict=True))
    for i, start in enumerate(run_starts):
        stop = start + RUN_LENS[i]
        assert torch.equal(got[:, start:stop], baseline[:, start:stop] * (i + 1))


def test_per_run_fn_runs_before_the_mask(tmp_path):
    # A spatial blur needs whole volumes, so the callback must see every voxel
    # even when the caller asked for a masked load.
    paths = _write_runs(tmp_path, ".nii.gz")
    n_voxels = int(np.prod(SHAPE))
    mask = np.zeros(n_voxels, dtype=bool)
    mask[::4] = True
    widths = []

    def note_width(run_data, _run_idx):
        widths.append(run_data.shape[0])
        return run_data

    got, _ = load_and_concatenate_runs(
        paths, device=torch.device("cpu"), mask_flat=mask, per_run_fn=note_width
    )
    assert widths == [n_voxels] * len(paths)  # full volume, not the mask
    expected, _ = load_and_concatenate_runs(paths, device=torch.device("cpu"), mask_flat=mask)
    assert torch.equal(got, expected)


def test_zst_reference_geometry_is_header_only_and_identical(tmp_path, monkeypatch):
    """save_nifti's reference header for a .nii.zst comes from the header bytes alone,
    and is byte-identical (extensions too) to what a full load_nifti gives."""
    if shutil.which("zstd") is None:
        pytest.skip("zstd not installed")
    from fastfuncstuff.io import afni
    from fastfuncstuff.io.afni import _reference_geometry_cached, load_nifti, save_nifti

    ref = tmp_path / "ref.nii.zst"
    data = np.random.default_rng(0).normal(size=(5, 4, 3, 6)).astype(np.float32)
    save_nifti(data, str(ref), affine=np.diag([0.8, 0.8, 0.8, 1.0]), brick_labels=list("abcdef"))
    full = load_nifti(str(ref))

    def no_full_load(*a, **k):
        raise AssertionError("reference geometry decoded the whole file")

    monkeypatch.setattr(afni, "load_nifti", no_full_load)
    affine, header = _reference_geometry_cached(str(ref), 0, 0)
    assert np.allclose(affine, full.affine)
    assert header.binaryblock == full.header.binaryblock
    assert [e.get_content() for e in header.extensions] == [
        e.get_content() for e in full.header.extensions
    ]
