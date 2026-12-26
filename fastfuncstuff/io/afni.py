"""
AFNI file I/O utilities for reading and processing AFNI design matrices

This module provides utilities for:
- Reading AFNI onset timing files
- Reading AFNI design matrices (X.xmat.1D format)
- Working with design matrix metadata (ColumnGroups, RunStart, GoodList)
- Selecting regressors by type (stimulus, baseline, polynomial)
- Handling censored timepoints

Key Functions
-------------
read_afni_design_matrix:
    Read AFNI design matrix with full metadata parsing

get_regressor_groups:
    Organize regressors by ColumnGroups (polort, baseline, stimuli)

select_regressors_by_group:
    Extract specific regressor types from design matrix

get_censored_mask:
    Get boolean mask of censored timepoints from GoodList

select_uncensored_timepoints:
    Filter design matrix and data to uncensored timepoints

Examples
--------
# Read design matrix and inspect metadata
>>> design = read_afni_design_matrix('X.xmat.1D')
>>> print(f"TR: {design['tr']}s")
>>> print(f"Runs: {len(design['run_starts'])} runs")
>>> print(f"Stimuli: {design['stim_labels']}")

# Select only stimulus regressors
>>> groups = get_regressor_groups(design)
>>> X_stim = design['matrix'][:, groups['all_stimuli']]

# Handle censored data
>>> censored = get_censored_mask(design)
>>> X_clean, Y_clean = select_uncensored_timepoints(design, fmri_data)
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

try:
    import nibabel as nib
except ImportError as exc:  # pragma: no cover - nibabel is required for AFNI interoperability
    raise ImportError(
        "nibabel is required for AFNI mask and imaging utilities. Install it with `pip install nibabel`."
    ) from exc

# Header-only primitives live in a torch-free module so that reading a header
# (ffs_info, run-length peeks) does not pay for the torch import. Re-exported
# here because every caller in the tree imports them from io.afni.
from fastfuncstuff.io.headers import (
    _NIFTI_ECODE_AFNI as _NIFTI_ECODE_AFNI,
)
from fastfuncstuff.io.headers import (
    _NIFTI_XFORM_ALIGNED_ANAT as _NIFTI_XFORM_ALIGNED_ANAT,
)
from fastfuncstuff.io.headers import (
    _NIFTI_XFORM_MNI_152 as _NIFTI_XFORM_MNI_152,
)
from fastfuncstuff.io.headers import (
    _NIFTI_XFORM_SCANNER_ANAT as _NIFTI_XFORM_SCANNER_ANAT,
)
from fastfuncstuff.io.headers import (
    _NIFTI_XFORM_TALAIRACH as _NIFTI_XFORM_TALAIRACH,
)
from fastfuncstuff.io.headers import (
    _NIFTI_XFORM_TEMPLATE_OTHER as _NIFTI_XFORM_TEMPLATE_OTHER,
)
from fastfuncstuff.io.headers import (
    _XML_LABS_RE as _XML_LABS_RE,
)
from fastfuncstuff.io.headers import (
    _XML_STATAUX_RE as _XML_STATAUX_RE,
)
from fastfuncstuff.io.headers import (
    _afni_ext_text as _afni_ext_text,
)
from fastfuncstuff.io.headers import (
    _parse_selector as _parse_selector,
)
from fastfuncstuff.io.headers import (
    _range_with_sentinel as _range_with_sentinel,
)
from fastfuncstuff.io.headers import (
    _read_leading_bytes as _read_leading_bytes,
)
from fastfuncstuff.io.headers import (
    _resolve_indices as _resolve_indices,
)
from fastfuncstuff.io.headers import (
    drop_degenerate_xforms as drop_degenerate_xforms,
)
from fastfuncstuff.io.headers import (
    header_tr as header_tr,
)
from fastfuncstuff.io.headers import (
    nifti_shape as nifti_shape,
)
from fastfuncstuff.io.headers import (
    parse_subbrick_selector as parse_subbrick_selector,
)
from fastfuncstuff.io.headers import (
    read_brick_labels as read_brick_labels,
)
from fastfuncstuff.io.headers import (
    read_brick_stataux as read_brick_stataux,
)
from fastfuncstuff.io.headers import (
    read_nifti_header as read_nifti_header,
)
from fastfuncstuff.unique import sorted_unique
from fastfuncstuff.utils import (
    get_device,
    io_progress_suppressed,
    resolve_cpu_threads,
    to_tensor,
)

# Writes at or above this uncompressed size announce themselves and report elapsed time;
# below it the routine stays quiet so the many small per-run parameter maps don't spam.
_BIG_WRITE_BYTES = 256 << 20


class _DeferredWrites:
    """One writer thread that encodes and writes NIfTIs while the caller computes.

    Inside :func:`deferred_writes`, :func:`save_nifti` builds the header (history
    note included) on the calling thread and hands this the reorder into file
    order and the encode/write. ``max_bytes`` bounds the arrays held for pending
    writes; past it a save blocks until the writer catches up.
    """

    def __init__(self, max_bytes: int) -> None:
        import threading

        self.max_bytes = max_bytes
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ffs-write")
        self.cond = threading.Condition()
        self.bytes = 0
        self.pending: dict[str, Future] = {}
        self.errors: list[tuple[str, BaseException]] = []

    def submit(self, path: str, nbytes: int, fn) -> None:
        with self.cond:
            while self.bytes and self.bytes + nbytes > self.max_bytes:
                self.cond.wait()
            self.bytes += nbytes

        def run() -> None:
            try:
                fn()
            except BaseException as exc:
                with self.cond:
                    self.errors.append((path, exc))
                raise
            finally:
                with self.cond:
                    self.bytes -= nbytes
                    self.cond.notify_all()

        fut = self.pool.submit(run)
        with self.cond:
            self.pending[path] = fut

    def wait_for(self, path: str) -> None:
        with self.cond:
            fut = self.pending.get(path)
        if fut is not None:
            with contextlib.suppress(BaseException):
                fut.result()  # its error is reported by drain()

    def drain(self) -> list[tuple[str, BaseException]]:
        with self.cond:
            futs = list(self.pending.values())
        for fut in futs:
            with contextlib.suppress(BaseException):
                fut.result()
        with self.cond:
            self.pending.clear()
            errors, self.errors = self.errors, []
        return errors


_deferred: _DeferredWrites | None = None


def _pending_key(path: str | Path) -> str:
    return os.path.abspath(str(path))


@contextlib.contextmanager
def deferred_writes(max_bytes: int | None = None):
    """Write NIfTIs in the background while the caller goes on computing.

    For loops of independent jobs (``cli_utils.run_batch_jobs``): one job's
    outputs encode and hit the disk while the next job's GPU work runs, where
    each write used to leave the GPU idle. Yields a ``drain()`` that waits for
    every pending write and returns ``(path, exception)`` for those that failed;
    leaving the block drains too. :func:`load_nifti` of a path still being
    written waits for it.

    The contract is ownership: an array handed to :func:`save_nifti` here must
    not be modified afterwards, since the write may not have read it yet.
    Nested use joins the outer writer.
    """
    global _deferred
    if _deferred is not None:
        yield _deferred.drain
        return
    if max_bytes is None:
        import torch

        from fastfuncstuff.memory import get_available_memory

        # Held arrays are full outputs (a 4-D series is a GB); a quarter of free
        # RAM keeps a run or two in flight without competing with the next one.
        max_bytes = max(1 << 30, int(get_available_memory(torch.device("cpu")) // 4))
    writer = _DeferredWrites(max_bytes)
    _deferred = writer
    try:
        yield writer.drain
    finally:
        _deferred = None
        errors = writer.drain()
        writer.pool.shutdown(wait=True)
        if errors:
            path, exc = errors[0]
            raise OSError(f"{len(errors)} deferred write(s) failed; first {path}: {exc}") from exc


@functools.lru_cache(maxsize=1)
def _require_zstd() -> None:
    """Raise unless a usable ``zstd`` is on PATH.

    Cached: this used to fork a `zstd --version` subprocess on *every*
    ``load_nifti`` of a .nii.zst, which on a threaded multi-run load is one
    fork per run for an answer that cannot change within a process.
    """
    try:
        subprocess.run(["zstd", "--version"], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as err:
        raise RuntimeError(
            "zstd is not installed or not available in PATH. Install zstd to load .nii.zst files."
        ) from err


def _zstd_decode_command(filepath: str | Path, threads: int | None = None) -> list[str]:
    """Return the fastest available safe command for decoding one zstd file.

    Pzstd can only decode concurrently when the writer split the stream into
    independent frames. Its output is still ordinary concatenated zstd, so
    stock ``zstd`` remains a complete fallback for files written on another
    machine or in an environment without pzstd.
    """
    if threads is None:
        n_cpu, _ = resolve_cpu_threads()
        threads = min(8, n_cpu)
    threads = max(1, int(threads))
    if threads > 1 and shutil.which("pzstd") is not None:
        return ["pzstd", "-q", "-d", "-p", str(threads), "-c", str(filepath)]
    return ["zstd", "-dc", str(filepath)]


def _run_zstd_decode(filepath: str | Path, out_file, threads: int | None = None) -> None:
    """Decode to an open file, retrying stock zstd if pzstd is unusable."""
    cmd = _zstd_decode_command(filepath, threads)
    try:
        subprocess.run(cmd, stdout=out_file, check=True, stderr=subprocess.PIPE)
    except (subprocess.CalledProcessError, FileNotFoundError):
        if cmd[0] == "zstd":
            raise
        out_file.seek(0)
        out_file.truncate()
        subprocess.run(
            ["zstd", "-dc", str(filepath)],
            stdout=out_file,
            check=True,
            stderr=subprocess.PIPE,
        )


# sizeof_hdr as it appears in the first 4 bytes of a NIfTI file, native and
# byte-swapped. The value is how a reader tells NIfTI-1 from NIfTI-2 and, by
# which spelling matched, the file's endianness.
_NIFTI1_MAGIC_SIZES = (348, 1543569408)
_NIFTI2_MAGIC_SIZES = (540, 471072768)


def _grow_pipe(fileobj) -> None:
    """Ask for a 1 MiB pipe buffer, which is the default limit for unprivileged processes.

    Linux's 64 KiB default makes the two processes take turns many times per megabyte.
    Reading 894 MB from pzstd into an array took 0.65 s with it and 0.44 s with this,
    against 0.26 s of actual decoding. Purely an optimisation: macOS has no such call,
    and a user over their pipe quota is refused, so a failure changes nothing.
    """
    try:
        import fcntl

        fcntl.fcntl(fileobj.fileno(), fcntl.F_SETPIPE_SZ, 1 << 20)
    except (ImportError, AttributeError, OSError):
        pass


def _read_exactly(stream: Any, n: int) -> bytes:
    """Read exactly *n* bytes from a pipe, or raise.

    A pipe hands back short reads whenever the writer is mid-block, so a bare
    ``read(n)`` silently truncates.
    """
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.readinto(view[got:])
        if not chunk:
            raise EOFError(f"stream ended after {got} of {n} bytes")
        got += chunk
    return bytes(buf)


def _read_nifti_prefix(stream: Any, filepath: str | Path) -> Any:
    """Read a NIfTI-1/2 header and its extensions off a raw decompressed stream.

    Leaves the stream positioned at the first data byte.
    """
    head = _read_exactly(stream, 4)
    sizeof_hdr = int(np.frombuffer(head, dtype="<i4")[0])
    if sizeof_hdr in _NIFTI1_MAGIC_SIZES:
        hdr_cls: Any = nib.Nifti1Header
        hdr_len = 348
    elif sizeof_hdr in _NIFTI2_MAGIC_SIZES:
        hdr_cls = nib.Nifti2Header
        hdr_len = 540
    else:
        raise ValueError(f"{filepath}: not a NIfTI stream (sizeof_hdr={sizeof_hdr})")

    # Header, then everything up to vox_offset -- the AFNI extension lives
    # in that gap. Parse twice: the first pass only to learn where the data
    # starts, the second over the whole block so the extensions come with it.
    prefix = head + _read_exactly(stream, hdr_len - 4)
    offset = int(hdr_cls.from_fileobj(io.BytesIO(prefix), check=False).get_data_offset())
    if offset > len(prefix):
        prefix += _read_exactly(stream, offset - len(prefix))
    return hdr_cls.from_fileobj(io.BytesIO(prefix), check=False)


class _NoData:
    """Stands in for the voxels of a header-only image; reading them raises."""

    def __init__(self, shape: tuple[int, ...], dtype: Any):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = np.dtype(dtype)

    def __array__(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise RuntimeError("header-only image: load the file with load_nifti for its data")


def load_nifti_header_only(filepath: str | Path) -> nib.Nifti1Image:
    """The image :func:`load_nifti` would return -- header, affine, shape --
    without its voxels, which raise if read.

    For a .nii.zst this decodes only up to vox_offset (header plus the AFNI
    extension) and kills zstd: a full load_nifti there decodes the whole run,
    which callers wanting only metadata threw away before decoding it again.
    Every other format goes through load_nifti, where .nii/.nii.gz are lazy
    already. A sub-brick selector is applied to the shape alone.
    """
    clean_path, indices = parse_subbrick_selector(str(filepath))
    if not clean_path.endswith(".nii.zst"):
        return load_nifti(filepath)
    if _deferred is not None:
        _deferred.wait_for(_pending_key(clean_path))
    path = Path(clean_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    _require_zstd()

    proc = subprocess.Popen(
        ["zstd", "-dc", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
    )
    try:
        assert proc.stdout is not None
        header = _read_nifti_prefix(proc.stdout, path)
    finally:
        proc.kill()
        proc.wait()
    drop_degenerate_xforms(header, path)

    shape = tuple(int(d) for d in header.get_data_shape())
    if indices is not None:
        # Same axis rule and header edits as _apply_selector_to_image.
        if len(shape) < 4:
            raise ValueError(f"Sub-brick selector requires a 4D image, got {len(shape)}D")
        axis = 4 if len(shape) > 4 and shape[3] == 1 else 3
        n_sel = len(_resolve_indices(indices, shape[axis]))
        # List indexing keeps the axis even for one volume; the bucket case
        # then squeezes away the singleton time axis.
        shape = shape[:3] + (n_sel,) + shape[axis + 1 :]
        header["dim"][4] = shape[3] if len(shape) == 4 else 1
        header["dim"][0] = len(shape)
        header["dim"][5] = 1
    # float32, as _decode_zst_to_image returns.
    img = nib.Nifti1Image(_NoData(shape, np.float32), header.get_best_affine(), header)
    _record_grid_space(img)
    return img


def _decode_zst_to_image(filepath: Path, threads: int | None) -> nib.Nifti1Image:
    """Decode a .nii.zst straight off the zstd pipe into one array.

    The alternative -- and what this replaced -- is decompressing to a temp file
    and letting nibabel read it back, which costs a full uncompressed write plus
    a read per run (1.5 GB each way for a typical run) and leaves the data cold
    in page cache for the reorder that immediately follows.

    Reading the header first is what makes a single allocation possible: it
    gives the shape and dtype, so the rest of the stream lands directly in the
    array that is returned. Peak memory is one copy of the data, never two.

    Raises on anything unexpected -- a NIfTI flavour we did not anticipate, a
    truncated stream, a scaled or non-float32 brick -- so the caller can fall
    back to the temp-file path rather than this guessing.
    """
    cmd = _zstd_decode_command(filepath, threads)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    _grow_pipe(proc.stdout)
    try:
        # bufsize=0 makes this a raw FileIO, which supports readinto; the stub
        # only promises the buffered IO[Any] interface.
        stream: Any = proc.stdout
        assert stream is not None

        header = _read_nifti_prefix(stream, filepath)

        shape = tuple(int(d) for d in header.get_data_shape())
        dtype = np.dtype(header.get_data_dtype())
        # nibabel's rule: a slope of 0 or NaN means "no scaling recorded".
        slope = float(header["scl_slope"]) if np.isfinite(header["scl_slope"]) else 0.0
        inter = float(header["scl_inter"]) if np.isfinite(header["scl_inter"]) else 0.0
        if (slope not in (0.0, 1.0)) or inter != 0.0:
            raise ValueError(f"{filepath}: scaled data, leave it to nibabel")

        # Allocate flat and C-contiguous so the raw bytes can be read straight
        # in; the F-order reshape that follows is a stride change, not a copy,
        # and gives the x-fastest layout NIfTI stores.
        flat = np.empty(int(np.prod(shape)) if shape else 0, dtype=dtype)
        view = memoryview(flat).cast("B")
        got = 0
        while got < flat.nbytes:
            chunk = stream.readinto(view[got:])
            if not chunk:
                raise EOFError(f"{filepath}: stream ended after {got} of {flat.nbytes} data bytes")
            got += chunk
        data = flat.reshape(shape, order="F")
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        err = proc.stderr.read() if proc.stderr is not None else b""
        if proc.stderr is not None:
            proc.stderr.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{cmd[0]} failed on {filepath}: {err.decode(errors='replace')[:200]}")

    # float32 for the same reason the temp-file path passed dtype to get_fdata:
    # float64 doubles peak RAM per volume for no benefit on a 4D load.
    if data.dtype != np.float32:
        data = data.astype(np.float32)
    return nib.Nifti1Image(data, header.get_best_affine(), header)


# Template space of every grid read in this process, keyed by the grid itself.
#
# A tool that writes a statistical map on its input's grid hands save_nifti an
# affine and nothing else -- it has no header to inherit from, because the map
# is something it computed, not something it read. The result is a file that is
# geometrically correct but claims +orig, so AFNI refuses to overlay an MNI
# analysis on the MNI template it came from. Threading a header through every
# such writer is ~100 call sites of the same plumbing, each of which can be
# forgotten again; recording the space at the single read path and looking it
# up at the single write path cannot be.
#
# Keyed on the grid so the inheritance is only ever applied to output that
# lives in a space we actually read. A tool that resamples or warps writes on a
# grid nobody loaded (or on its master's grid, which it did load), so it either
# gets no answer -- the pre-existing behaviour -- or the right one. Only grids
# whose space is a named template are recorded; ORIG is what a fresh header
# already says.
_SPACE_BY_GRID: dict[bytes, str] = {}
_SPACE_BY_GRID_MAX = 16


def _grid_key(affine: np.ndarray) -> bytes:
    """Hashable identity for a grid, tolerant of float round-tripping."""
    return np.round(np.asarray(affine, dtype=np.float64), 4).tobytes()


def _record_grid_space(img: nib.Nifti1Image) -> None:
    """Remember the template space of a dataset we just read. Never raises."""
    try:
        header = img.header
        space = str(get_afni_space_info(header).get("space") or "")
        if space_to_nifti_code(space) <= _NIFTI_XFORM_ALIGNED_ANAT:
            # The extension does not name a template; the xform code may still.
            code = int(header["sform_code"]) or int(header["qform_code"])
            named = nifti_code_to_space(code) if code > _NIFTI_XFORM_ALIGNED_ANAT else None
            if named is None:
                return
            space = named
        key = _grid_key(img.affine)
        if key in _SPACE_BY_GRID:
            del _SPACE_BY_GRID[key]
        elif len(_SPACE_BY_GRID) >= _SPACE_BY_GRID_MAX:
            del _SPACE_BY_GRID[next(iter(_SPACE_BY_GRID))]
        _SPACE_BY_GRID[key] = space
    except Exception:
        pass


def _names_a_template(header: Any) -> bool:
    """True when *header* already claims a template space, in either half."""
    if header is None:
        return False
    try:
        space = str(get_afni_space_info(header).get("space") or "")
        if space_to_nifti_code(space) > _NIFTI_XFORM_ALIGNED_ANAT:
            return True
        code = int(header["sform_code"]) or int(header["qform_code"])
        return code > _NIFTI_XFORM_ALIGNED_ANAT
    except Exception:
        return True


def _inherited_grid_space(affine: np.ndarray | None) -> str | None:
    """Template space recorded for *affine*, or None if that grid is unknown."""
    if affine is None:
        return None
    try:
        return _SPACE_BY_GRID.get(_grid_key(affine))
    except Exception:
        return None


def load_nifti(filepath: str | Path, *, zstd_threads: int | None = None) -> nib.Nifti1Image:
    """
    Load NIfTI files with support for .nii, .nii.gz, and .nii.zst formats.

    Supports AFNI-style sub-brick selectors appended to the path::

        load_nifti("func.nii.gz[0]")          # first volume
        load_nifti("func.nii.gz[1..$]")       # 2nd through last
        load_nifti("func.nii.gz[0..250]")     # first 251 volumes
        load_nifti("func.nii.gz[0..$(2)]")    # every 2nd volume
        load_nifti("func.nii.gz[1,2,3,5]")    # specific volumes

    Parameters
    ----------
    filepath : str or Path
        Path to NIfTI file, optionally with ``[selector]`` suffix. Supports:
        - .nii (uncompressed)
        - .nii.gz (gzip compressed)
        - .nii.zst (zstandard compressed)
        - .mgz / .mgh (FreeSurfer; converted to NIfTI in memory)

    Returns
    -------
    nib.Nifti1Image
        Loaded NIfTI image (sub-selected if a selector was given)

    Examples
    --------
    >>> img = load_nifti('func.nii.gz')
    >>> img = load_nifti('func.nii.gz[0]')
    >>> data = img.get_fdata()

    Notes
    -----
    For .nii.zst files, requires zstd to be installed and available in PATH.
    The stream is decoded straight into memory (a temp file only as fallback);
    use :func:`load_nifti_header_only` when only the metadata is needed.
    """
    # Parse sub-brick selector before resolving the path
    clean_path, indices = parse_subbrick_selector(str(filepath))
    if _deferred is not None:
        _deferred.wait_for(_pending_key(clean_path))  # our own background write
    filepath = Path(_afni_head_path(clean_path))

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Handle .nii.zst files by decompressing through zstd
    if str(filepath).endswith(".nii.zst"):
        _require_zstd()

        try:
            img_out = _decode_zst_to_image(filepath, zstd_threads)
        except Exception:
            img_out = _load_zst_via_tempfile(filepath, zstd_threads)

    elif str(filepath).lower().endswith(".gii"):
        # Surface data: a (V, 1, 1, T) image, AFNI's 1-D-volume convention, so every
        # reader downstream is unchanged. See io/gifti.py.
        from fastfuncstuff.io.gifti import gifti_as_nifti

        img_out = gifti_as_nifti(filepath)
    elif filepath.name.endswith(".HEAD"):
        img_out = _afni_as_nifti(filepath)
    elif str(filepath).lower().endswith((".mgz", ".mgh")):
        # FreeSurfer volumes: same voxels and scanner affine, as a NIfTI, so
        # everything downstream of this function is unchanged.
        img_out = nib.Nifti1Image.from_image(nib.load(str(filepath)))
    else:
        # Standard nibabel loading for .nii and .nii.gz; a .gz decodes on every
        # core when rapidgzip is installed (io/fastgzip.py), lazily as before.
        if str(filepath).lower().endswith(".gz"):
            from fastfuncstuff.io.fastgzip import install

            install(resolve_cpu_threads()[0])
        img_out = nib.load(str(filepath))
        # Stub gap (see above); this function's contract is to always return
        # Nifti1Image, matching the .nii.zst branch above.
        assert isinstance(img_out, nib.Nifti1Image)

    if isinstance(img_out, (nib.Nifti1Image, nib.Nifti2Image)):
        hdr = img_out.header.copy()
        if drop_degenerate_xforms(hdr, filepath):
            img_out = type(img_out)(img_out.dataobj, hdr.get_best_affine(), hdr)

    _record_grid_space(img_out)

    return _apply_selector_to_image(img_out, indices)


def _afni_head_path(path: str) -> str:
    """Any spelling of an AFNI dataset -> its .HEAD; anything else unchanged.

    AFNI accepts ``dset+orig``, ``dset+orig.``, ``.HEAD``, ``.BRIK`` and
    ``.BRIK.gz`` for the same dataset; nibabel wants the header.
    """
    m = re.match(r"^(.*\+(?:orig|acpc|tlrc))(?:\.|\.HEAD|\.BRIK|\.BRIK\.gz)?$", path)
    return f"{m.group(1)}.HEAD" if m else path


def _afni_as_nifti(head: Path) -> nib.Nifti1Image:
    """An AFNI HEAD/BRIK(.gz) as a NIfTI, same voxels and RAS affine.

    nibabel's AFNI reader does the work (RAI->RAS, per-brick float factors, a
    gzipped BRIK); converting here keeps this function's NIfTI-only contract, so
    nothing downstream needs to know the file was AFNI. Bricks of mixed datum
    are the one thing it refuses -- 3dcalc -datum float them first.
    """
    if Path(str(head)[: -len(".HEAD")] + ".BRIK.gz").exists():
        from fastfuncstuff.io.fastgzip import install

        install(resolve_cpu_threads()[0])
    from nibabel.brikhead import AFNIImage

    afni = nib.load(str(head))
    assert isinstance(afni, AFNIImage)
    info = afni.header.info
    data = afni.get_fdata(dtype=np.float32)
    img = nib.Nifti1Image(data, afni.affine)
    zooms = tuple(afni.header.get_zooms()[:3])
    if data.ndim == 4:
        # A bucket (no time axis) keeps its bricks in plain 4-D, not AFNI's
        # (x,y,z,1,n): every non-AFNI reader, and every [i] selector, expects 4-D.
        # Its step is 0 rather than a 1 s TR it never had.
        zooms += (float(afni.header.get_zooms()[3]) if "TAXIS_NUMS" in info else 0.0,)
    img.header.set_zooms(zooms)
    img.header.set_xyzt_units("mm", "sec")
    _afni_atrs_to_extension(img.header, info, head, n_bricks=int(np.prod(data.shape[3:])))
    # NIfTI's xform code is the nearest thing to AFNI's view: scanner for +orig,
    # a template for +tlrc (MNI when the header says so, else Talairach).
    code = 1
    if str(head).endswith("+tlrc.HEAD"):
        space = str(afni.header.info.get("TEMPLATE_SPACE", ""))
        code = 4 if "MNI" in space.upper() else 3
    img.set_qform(afni.affine, code=code)
    img.set_sform(afni.affine, code=code)
    return img


def _afni_atrs_to_extension(header: Any, info: dict, head: Path, n_bricks: int) -> None:
    """The HEAD attributes that describe the data, as AFNI's NIfTI extension.

    What AFNI itself carries when it writes a NIfTI: brick labels, stat types and
    DOF (thresholding, p-values), history and the template space. The FDR/MDF
    curves are left behind on purpose -- they describe this grid's voxel
    distribution and go stale on any resample; ``3drefit -addFDR`` rebuilds them.
    """
    if info.get("HISTORY_NOTE"):
        set_afni_atr(header, "HISTORY_NOTE", str(info["HISTORY_NOTE"]))
    labels = [s for s in str(info.get("BRICK_LABS", "")).split("~")]
    if len(labels) == n_bricks and any(labels):
        _set_afni_brick_labels(header, labels)
    aux = [float(v) for v in np.atleast_1d(info.get("BRICK_STATAUX", []))]
    stataux: dict[int, tuple[int, tuple[float, ...]]] = {}
    i = 0
    while i + 3 <= len(aux):
        n_par = int(aux[i + 2])
        stataux[int(aux[i])] = (int(aux[i + 1]), tuple(aux[i + 3 : i + 3 + n_par]))
        i += 3 + n_par
    if stataux:
        _set_afni_brick_stataux(header, stataux, n_bricks)
    view = {"+orig": 0, "+acpc": 1, "+tlrc": 2}.get(
        head.name[-len("+orig.HEAD") : -len(".HEAD")], 0
    )
    set_afni_space_info(header, view=view, space=str(info.get("TEMPLATE_SPACE", "ORIG")))


def _load_zst_via_tempfile(filepath: Path, zstd_threads: int | None) -> nib.Nifti1Image:
    """Decompress to a temp file and let nibabel read it back.

    The fallback for anything :func:`_decode_zst_to_image` declines to handle
    (scaled bricks, an unfamiliar NIfTI flavour, a pzstd that dies mid-stream):
    slower by a full uncompressed write and read, but it delegates every parsing
    decision to nibabel.
    """
    with tempfile.NamedTemporaryFile(suffix=".nii", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        # Pzstd-written files contain independent frames and decode in
        # parallel. Stock-zstd files and installations without pzstd take
        # the unchanged serial fallback path.
        with open(tmp_path, "wb") as out_file:
            _run_zstd_decode(filepath, out_file, zstd_threads)

        img = nib.load(tmp_path)
        # nib.load()'s stub return type is the loose FileBasedImage base;
        # a .nii is always a real Nifti1Image/Nifti2Image at runtime.
        assert isinstance(img, (nib.Nifti1Image, nib.Nifti2Image))

        # Materialise before the temp file goes away. Read as float32:
        # get_fdata() defaults to float64, which doubles peak RAM per volume
        # (catastrophic for whole-dataset 4D loads) for no benefit -- callers
        # that need float64 recast downstream.
        data = img.get_fdata(dtype=np.float32)
        return nib.Nifti1Image(data, img.affine, img.header.copy())
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _apply_selector_to_image(img_out: nib.Nifti1Image, indices: list | None) -> nib.Nifti1Image:
    """Apply a parsed AFNI sub-brick selector to a loaded image."""
    if indices is None:
        return img_out

    data = np.asarray(img_out.dataobj)
    if data.ndim < 4:
        raise ValueError(f"Sub-brick selector requires a 4D image, got {data.ndim}D")
    # AFNI buckets are not always stored along dim[4]: MNI152_2009_template_SSW
    # is (x,y,z,1,5) — five sub-bricks in dim[5] with a singleton time axis.
    # Selecting on axis 3 there returns the whole bucket (a 1-long axis indexed
    # by [0]), which is how `template.nii.gz[0]` silently became all five
    # volumes instead of the skull-off one.
    axis = 4 if data.ndim > 4 and data.shape[3] == 1 else 3
    resolved = _resolve_indices(indices, data.shape[axis])
    data = (
        np.squeeze(np.take(data, resolved, axis=axis), axis=3)
        if axis == 4
        else data[:, :, :, resolved]
    )
    header = img_out.header.copy()
    # Update dim[4] for the new volume count
    if data.ndim == 4:
        header["dim"][4] = data.shape[3]
    elif data.ndim == 3:
        header["dim"][4] = 1
    header["dim"][0] = data.ndim
    header["dim"][5] = 1
    return nib.Nifti1Image(data, img_out.affine, header)


def read_afni_onset_file(filepath: str | Path) -> list[np.ndarray]:
    """
    Read AFNI onset timing file

    AFNI onset files contain one row per run, with space-separated onset times in seconds.

    Parameters
    ----------
    filepath : str or Path
        Path to AFNI onset timing file

    Returns
    -------
    onsets_per_run : list of np.ndarray
        List of onset time arrays, one per run
        Each array contains onset times in seconds for that run

    Examples
    --------
    >>> onsets = read_afni_onset_file('onsets_condition1.txt')
    >>> print(f"Run 1 onsets: {onsets[0]}")
    >>> print(f"Run 2 onsets: {onsets[1]}")
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Onset file not found: {filepath}")

    with open(filepath) as f:
        lines = f.readlines()

    onsets_per_run = []
    for line in lines:
        line = line.strip()

        # Skip empty lines and comments
        if not line or line.startswith("#"):
            continue

        # Parse space-separated onset times
        onsets = np.array([float(x) for x in line.split()])
        onsets_per_run.append(onsets)

    return onsets_per_run


def read_afni_onset_files(filepaths: list[str | Path]) -> list[list[np.ndarray]]:
    """
    Read multiple AFNI onset timing files (one per condition)

    Parameters
    ----------
    filepaths : list of str or Path
        Paths to AFNI onset timing files, one per condition

    Returns
    -------
    onsets_per_condition : list of list of np.ndarray
        onsets_per_condition[cond][run] = onset times for condition cond, run run

    Examples
    --------
    >>> files = ['onsets_condition1.txt', 'onsets_condition2.txt']
    >>> onsets = read_afni_onset_files(files)
    >>> print(f"Condition 1, Run 1: {onsets[0][0]}")
    """
    return [read_afni_onset_file(fp) for fp in filepaths]


def onsets_to_tr_matrix(
    onsets_per_condition: list[list[np.ndarray]],
    n_timepoints: int,
    tr: float,
) -> np.ndarray:
    """
    Convert AFNI onset times to binary onset matrix at TR resolution.

    This is a simpler version of onsets_to_binary_matrix for use with
    FIR/TENT models that work at TR resolution (no convolution).

    Parameters
    ----------
    onsets_per_condition : list of list of np.ndarray
        onsets_per_condition[cond][run] = onset times in seconds
        For single run: [[cond1_onsets, cond2_onsets, ...]]
    n_timepoints : int
        Total number of timepoints (TRs)
    tr : float
        TR in seconds

    Returns
    -------
    onset_matrix : np.ndarray
        Binary onset matrix at TR resolution
        Shape: (n_timepoints, n_conditions)
        Values are 1.0 at onset TRs, 0.0 elsewhere

    Examples
    --------
    >>> onsets = [[np.array([2.0, 6.0, 10.0]), np.array([4.0, 8.0])]]
    >>> matrix = onsets_to_tr_matrix(onsets, n_timepoints=20, tr=1.0)
    >>> matrix.shape
    (20, 2)
    >>> matrix[2, 0]  # Onset at 2.0s for condition 0
    1.0
    """
    n_conditions = len(onsets_per_condition)
    n_runs = len(onsets_per_condition[0])

    # Initialize matrix
    onset_matrix = np.zeros((n_timepoints, n_conditions), dtype=np.float32)

    # Convert onset times to TR indices
    for cond_idx in range(n_conditions):
        for run_idx in range(n_runs):
            onset_times = onsets_per_condition[cond_idx][run_idx]

            for onset_time in onset_times:
                # Convert time to TR index (round to nearest TR)
                tr_idx = int(np.round(onset_time / tr))

                if 0 <= tr_idx < n_timepoints:
                    onset_matrix[tr_idx, cond_idx] = 1.0

    return onset_matrix


def onsets_to_binary_matrix(
    onsets_per_condition: list[list[np.ndarray]],
    n_timepoints: int,
    tr: float,
    run_starts: list[int] | None = None,
    device: torch.device | None = None,
    microtime_dt: float = 0.1,
) -> torch.Tensor:
    """
    Convert AFNI onset times to binary onset matrix at microtime resolution.

    Parameters
    ----------
    onsets_per_condition : list of list of np.ndarray
        onsets_per_condition[cond][run] = onset times in seconds
    n_timepoints : int
        Total number of timepoints across all runs (at TR resolution)
    tr : float
        TR in seconds
    run_starts : list of int, optional
        Starting timepoint index for each run (from AFNI RunStart parameter)
        If None, assumes equal-length runs
        Example: [0, 300, 600, 900] for 4 runs of 300 TRs each
    device : torch.device, optional
        Device for output tensor
    microtime_dt : float, default=0.1
        Microtime resolution in seconds. Default 0.1s is the standard throughout
        the pipeline. Output matrix has shape (n_microtime_points, n_conditions)
        where n_microtime_points = n_timepoints * (tr / microtime_dt).

    Returns
    -------
    onset_matrix : torch.Tensor
        Binary onset matrix at microtime_dt resolution.
        Shape: (n_microtime_points, n_conditions)

    Examples
    --------
    >>> files = ['onsets_cond1.txt', 'onsets_cond2.txt']
    >>> onsets = read_afni_onset_files(files)
    >>> # Standard 0.1s microtime resolution
    >>> onset_mat = onsets_to_binary_matrix(onsets, n_timepoints=200, tr=2.0)
    >>> onset_mat.shape  # (4000, n_conditions) for TR=2s, dt=0.1s
    """
    if device is None:
        device = get_device()

    if microtime_dt <= 0:
        raise ValueError(f"microtime_dt must be > 0, got {microtime_dt}")

    n_conditions = len(onsets_per_condition)
    n_runs = len(onsets_per_condition[0])

    # Validate all conditions have same number of runs
    for cond_idx, cond_onsets in enumerate(onsets_per_condition):
        if len(cond_onsets) != n_runs:
            raise ValueError(f"Condition {cond_idx} has {len(cond_onsets)} runs, expected {n_runs}")

    # Calculate bins per TR and total microtime points
    bins_per_tr = int(round(tr / microtime_dt))
    n_microtime_points = n_timepoints * bins_per_tr

    # Create binary onset matrix at microtime resolution
    onset_matrix = np.zeros((n_microtime_points, n_conditions))

    # Determine run boundaries (scale to microtime resolution)
    if run_starts is not None:
        # Use provided run starts (in TR units, scale to microtime)
        if len(run_starts) != n_runs:
            raise ValueError(
                f"run_starts has {len(run_starts)} entries, but data has {n_runs} runs"
            )
        timepoint_offsets = [rs * bins_per_tr for rs in run_starts]
    else:
        # Assume equal-length runs
        microtime_per_run = n_microtime_points // n_runs
        timepoint_offsets = [run_idx * microtime_per_run for run_idx in range(n_runs)]

    for cond_idx, cond_onsets in enumerate(onsets_per_condition):
        for run_idx, run_onsets in enumerate(cond_onsets):
            # Convert onset times to microtime indices
            timepoint_offset = timepoint_offsets[run_idx]

            for onset_time in run_onsets:
                # Convert onset time to microtime bin (precise placement)
                microtime_bin = int(np.round(onset_time / microtime_dt))
                global_microtime = timepoint_offset + microtime_bin

                if 0 <= global_microtime < n_microtime_points:
                    onset_matrix[global_microtime, cond_idx] = 1

    return to_tensor(onset_matrix, device=device, dtype=torch.float32)


def parse_afni_matrix_notation(notation: str) -> np.ndarray:
    """
    Parse AFNI matrix notation (e.g., "1,48,20@0,2@0.5,26@0")

    AFNI uses compact notation like "N@value" meaning N repetitions of value.
    Format: "n_rows,n_cols,values" where values can be "N@value" or just "value"

    Parameters
    ----------
    notation : str
        AFNI matrix notation string

    Returns
    -------
    matrix : np.ndarray
        Parsed matrix

    Examples
    --------
    >>> mat = parse_afni_matrix_notation("1,48,20@0,2@0.5,26@0")
    >>> print(mat.shape)  # (1, 48)
    """
    parts = notation.split(",")
    n_rows = int(parts[0])
    n_cols = int(parts[1])

    # Parse values
    values = []
    for part in parts[2:]:
        if "@" in part:
            # Repeat notation: "N@value"
            count, value = part.split("@")
            values.extend([float(value)] * int(count))
        else:
            # Single value
            values.append(float(part))

    # Total expected value count is n_rows * n_cols (F-tests have r > 1).
    expected = n_rows * n_cols
    if len(values) != expected:
        raise ValueError(
            f"Expected {expected} values ({n_rows} rows × {n_cols} cols), got {len(values)}"
        )

    matrix = np.array(values).reshape(n_rows, n_cols)
    return matrix


def read_afni_design_matrix(filepath: str | Path) -> dict:
    """
    Read AFNI design matrix file (X.xmat.1D format)

    Parses both the header metadata and the data matrix from AFNI's 3dDeconvolve output.

    Parameters
    ----------
    filepath : str or Path
        Path to X.xmat.1D file

    Returns
    -------
    design_info : dict
        Dictionary containing:
        - 'matrix': np.ndarray (n_timepoints, n_regressors) - design matrix
        - 'tr': float - repetition time
        - 'n_timepoints': int - number of timepoints
        - 'n_regressors': int - number of regressors
        - 'column_labels': list of str - regressor names
        - 'column_groups': list of int - group assignments for regressors
        - 'run_starts': list of int - starting indices for each run (for ARMA modeling)
        - 'good_list': list of int - uncensored TR indices (for REML with censoring)
        - 'stim_labels': list of str - stimulus/condition names
        - 'stim_bots': list of int - bottom indices for stimulus columns
        - 'stim_tops': list of int - top indices for stimulus columns
        - 'n_glt': int - number of GLT contrasts (0 if none)
        - 'glt_labels': list of str - contrast names
        - 'glt_matrices': list of np.ndarray - contrast matrices
        - 'basis_info': dict - HRF basis function information per stimulus
        - 'command_line': str - original 3dDeconvolve command

    Examples
    --------
    >>> design = read_afni_design_matrix('X.xmat.1D')
    >>> print(f"Design shape: {design['matrix'].shape}")
    >>> print(f"TR: {design['tr']}s")
    >>> print(f"Stimulus labels: {design['stim_labels']}")
    >>> print(f"Contrast labels: {design['glt_labels']}")
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Design matrix file not found: {filepath}")

    # Initialize metadata
    metadata = {
        "column_labels": None,
        "column_groups": None,
        "tr": None,
        "run_starts": None,
        "good_list": None,  # List of uncensored TR indices (for REML with censoring)
        "stim_labels": None,
        "stim_bots": None,
        "stim_tops": None,
        "n_glt": 0,  # Number of GLT contrasts (0 if none)
        "glt_labels": None,
        "glt_matrices": [],
        "basis_info": {},
        "command_line": None,
        "n_timepoints": None,
        "n_regressors": None,
    }

    data_lines = []

    with open(filepath) as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            # Parse header lines
            if line.startswith("#"):
                # Remove leading '# ' or '#'
                line = line.lstrip("#").strip()

                if "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"')

                    # Parse specific fields
                    if key == "ColumnLabels":
                        metadata["column_labels"] = [x.strip() for x in value.split(";")]

                    elif key == "ColumnGroups":
                        # Parse format like "20@-1,1..4,24@0"
                        groups = []
                        for part in value.split(","):
                            if "@" in part:
                                count, val = part.split("@")
                                groups.extend([int(val)] * int(count))
                            elif ".." in part:
                                start, end = map(int, part.split(".."))
                                groups.extend(range(start, end + 1))
                            else:
                                groups.append(int(part))
                        metadata["column_groups"] = groups

                    elif key == "RowTR":
                        metadata["tr"] = float(value)

                    elif key == "NRowFull":
                        metadata["n_timepoints"] = int(value)

                    elif key == "RunStart":
                        metadata["run_starts"] = [int(x) for x in value.split(",")]

                    elif key == "GoodList":
                        # Parse formats: "0..719", "0..100,102..719", etc.
                        # This lists TR indices that were NOT censored
                        indices = []
                        for part in value.split(","):
                            if ".." in part:
                                start, end = map(int, part.split(".."))
                                indices.extend(range(start, end + 1))
                            else:
                                indices.append(int(part))
                        metadata["good_list"] = indices

                    elif key == "StimLabels":
                        metadata["stim_labels"] = [x.strip() for x in value.split(";")]

                    elif key == "StimBots":
                        # Parse formats: "20..23", "20,21,22", or mixed "20..23,25,26"
                        indices = []
                        for part in value.split(","):
                            if ".." in part:
                                start, end = map(int, part.split(".."))
                                indices.extend(range(start, end + 1))
                            else:
                                indices.append(int(part))
                        metadata["stim_bots"] = indices

                    elif key == "StimTops":
                        # Parse formats: "20..23", "20,21,22", or mixed "20..23,25,26"
                        indices = []
                        for part in value.split(","):
                            if ".." in part:
                                start, end = map(int, part.split(".."))
                                indices.extend(range(start, end + 1))
                            else:
                                indices.append(int(part))
                        metadata["stim_tops"] = indices

                    elif key == "Nglt":
                        # Number of GLT contrasts - used to determine if var_betas needed
                        metadata["n_glt"] = int(value)

                    elif key == "GltLabels":
                        metadata["glt_labels"] = [x.strip() for x in value.split(";")]

                    elif key.startswith("GltMatrix_"):
                        # Parse contrast matrix
                        glt_matrix = parse_afni_matrix_notation(value)
                        metadata["glt_matrices"].append(glt_matrix)

                    elif key.startswith("BasisName_"):
                        stim_idx = key.split("_")[1]
                        if stim_idx not in metadata["basis_info"]:
                            metadata["basis_info"][stim_idx] = {}
                        metadata["basis_info"][stim_idx]["name"] = value

                    elif key.startswith("BasisFormula_"):
                        stim_idx = key.split("_")[1]
                        if stim_idx not in metadata["basis_info"]:
                            metadata["basis_info"][stim_idx] = {}
                        metadata["basis_info"][stim_idx]["formula"] = value

                    elif key.startswith("BasisColumns_"):
                        stim_idx = key.split("_")[1]
                        if stim_idx not in metadata["basis_info"]:
                            metadata["basis_info"][stim_idx] = {}
                        # Parse "20:20" format
                        start, end = map(int, value.split(":"))
                        metadata["basis_info"][stim_idx]["columns"] = (start, end)

                    elif key == "CommandLine":
                        metadata["command_line"] = value

                    elif key == "ni_dimen":
                        metadata["n_timepoints"] = int(value)

                    elif key == "ni_type":
                        # Parse "48*double" format
                        n_cols = int(value.split("*")[0])
                        metadata["n_regressors"] = n_cols

            else:
                # Data line
                data_lines.append(line)

    # Parse data matrix
    data_matrix = []
    for line in data_lines:
        values = [float(x) for x in line.split()]
        data_matrix.append(values)

    data_matrix = np.array(data_matrix)

    # Add matrix to metadata
    metadata["matrix"] = data_matrix

    # Infer n_regressors if not set
    if metadata["n_regressors"] is None:
        metadata["n_regressors"] = data_matrix.shape[1]

    # Infer n_timepoints if not set
    if metadata["n_timepoints"] is None:
        metadata["n_timepoints"] = data_matrix.shape[0]

    return metadata


def extract_stimulus_columns(
    design_info: dict,
    stim_indices: list[int] | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Extract stimulus/task regressor columns from AFNI design matrix

    Parameters
    ----------
    design_info : dict
        Output from read_afni_design_matrix()
    stim_indices : list of int, optional
        Indices of stimulus columns to extract (0-indexed into stim_labels)
        If None, extracts all stimulus columns
    device : torch.device, optional
        Device for output tensor

    Returns
    -------
    stim_design : torch.Tensor
        Stimulus design matrix (n_timepoints, n_stim)

    Examples
    --------
    >>> design = read_afni_design_matrix('X.xmat.1D')
    >>> stim_design = extract_stimulus_columns(design)
    >>> print(f"Stimulus design shape: {stim_design.shape}")
    """
    if device is None:
        device = get_device()

    matrix = design_info["matrix"]
    stim_bots = design_info["stim_bots"]
    stim_tops = design_info["stim_tops"]

    if stim_indices is None:
        # Extract all stimulus columns
        stim_cols = []
        for bot, top in zip(stim_bots, stim_tops, strict=False):
            stim_cols.extend(range(bot, top + 1))
    else:
        # Extract specified stimulus columns
        stim_cols = []
        for idx in stim_indices:
            bot = stim_bots[idx]
            top = stim_tops[idx]
            stim_cols.extend(range(bot, top + 1))

    stim_design = matrix[:, stim_cols]

    return to_tensor(stim_design, device=device, dtype=torch.float32)


def extract_nuisance_columns(design_info: dict, device: torch.device | None = None) -> torch.Tensor:
    """
    Extract nuisance regressor columns (polynomials + motion) from AFNI design matrix

    Parameters
    ----------
    design_info : dict
        Output from read_afni_design_matrix()
    device : torch.device, optional
        Device for output tensor

    Returns
    -------
    nuisance_design : torch.Tensor
        Nuisance design matrix (n_timepoints, n_nuisance)

    Examples
    --------
    >>> design = read_afni_design_matrix('X.xmat.1D')
    >>> nuisance = extract_nuisance_columns(design)
    >>> print(f"Nuisance design shape: {nuisance.shape}")
    """
    if device is None:
        device = get_device()

    matrix = design_info["matrix"]
    stim_bots = design_info["stim_bots"]
    stim_tops = design_info["stim_tops"]

    # Find nuisance columns (everything except stimulus columns)
    stim_cols = set()
    for bot, top in zip(stim_bots, stim_tops, strict=False):
        stim_cols.update(range(bot, top + 1))

    nuisance_cols = [i for i in range(matrix.shape[1]) if i not in stim_cols]

    nuisance_design = matrix[:, nuisance_cols]

    return to_tensor(nuisance_design, device=device, dtype=torch.float32)


def _peek_run_length(run_file: str | Path) -> int | None:
    """Number of timepoints in a run, without decoding its data.

    For ``.nii.zst`` this decompresses only as far as the 348-byte header and
    kills zstd, so peeking 22 runs costs milliseconds rather than gigabytes.
    Returns None when the length cannot be determined cheaply; callers fall
    back to the concatenate path.
    """
    path = Path(str(run_file))
    try:
        if str(path).endswith(".nii.zst"):
            proc = subprocess.Popen(
                ["zstd", "-dc", str(path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            try:
                assert proc.stdout is not None
                head = proc.stdout.read(348)
            finally:
                proc.kill()
                proc.wait()
            if head is None or len(head) < 348:
                return None
            hdr = nib.Nifti1Header.from_fileobj(io.BytesIO(head), check=False)
            shape = hdr.get_data_shape()
        elif str(path).lower().endswith(".gii"):
            # nib.load(...).shape would parse the whole file and then fail: a
            # GiftiImage has no shape. A series is one array per time point
            # (gifti_as_nifti), so the array count is the length.
            from fastfuncstuff.io.gifti import gifti_header

            n_arrays = gifti_header(path).n_arrays
            return n_arrays if n_arrays > 1 else 1
        else:
            shape = nib.load(str(path)).shape  # ty: ignore[missing-attribute]  # stub gap: FileBasedImage
        return int(shape[3]) if len(shape) > 3 else 1
    except Exception:
        return None


def _voxel_major_numpy(data_np: np.ndarray, n_threads: int = 1) -> np.ndarray:
    """Reorder a volume-major ``(x, y, z, t)`` array to C-order ``(n_voxels, t)``.

    NIfTI stores x fastest and t slowest; every consumer here wants the exact
    opposite, with the voxel index a C-order flatten of (x, y, z) to match the
    ``mask.flatten()`` convention. That is a full four-axis memory reversal, and
    as a single-threaded strided pass it dominates load time (~82%, 10 s for a
    2 GB run). Splitting it over the slowest axis gives each worker a disjoint
    output block, and the copy releases the GIL, so plain threads get ~5x.
    """
    n_voxels = data_np.shape[0] * data_np.shape[1] * data_np.shape[2]
    n_tps = data_np.shape[3]

    # Already C-order (e.g. a sub-brick selection that landed C-contiguous):
    # the reshape is a free view and there is nothing to reorder.
    if data_np.flags["C_CONTIGUOUS"]:
        return data_np.reshape(n_voxels, n_tps)

    if n_threads <= 1:
        return np.ascontiguousarray(data_np.reshape(n_voxels, n_tps), dtype=np.float32)

    out = np.empty(data_np.shape, dtype=np.float32)
    bounds = np.linspace(0, data_np.shape[0], n_threads + 1).astype(int)

    def _copy_block(k: int) -> None:
        lo, hi = bounds[k], bounds[k + 1]
        np.copyto(out[lo:hi], data_np[lo:hi])

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(pool.map(_copy_block, range(n_threads)))
    return out.reshape(n_voxels, n_tps)


def _file_order_index(mask_flat: np.ndarray, shape3d: tuple[int, ...]) -> np.ndarray:
    """File-order (x fastest) position of each voxel a C-order mask selects.

    A boolean mask selects in C order; an integer index keeps its own order.
    """
    nx, ny, nz = shape3d
    mask = np.asarray(mask_flat)
    idx_c = np.flatnonzero(mask) if mask.dtype == bool else mask.astype(np.int64)
    x, rem = np.divmod(idx_c, ny * nz)
    y, z = np.divmod(rem, nz)
    return x + nx * (y + ny * z)


def _voxel_major_masked_numpy(
    data_np: np.ndarray, mask_flat: np.ndarray, n_threads: int = 1
) -> np.ndarray:
    """``_voxel_major_numpy(data_np)[mask_flat]`` without reordering the rest.

    Gathers the in-mask voxels straight out of the file layout, so the cost
    scales with the mask rather than the grid: a 25% brain mask on a 4.4 GB run
    is 0.5 s against 2.4 s for reorder-then-mask. Needs the untouched layout
    (x fastest), as ``_voxel_major_cuda`` does.
    """
    nt = data_np.shape[3]
    file_idx = _file_order_index(mask_flat, data_np.shape[:3])
    by_time = data_np.T.reshape(nt, -1)  # (t, voxels in file order), a view
    out = np.empty((file_idx.size, nt), dtype=np.float32)

    # Blocks over time keep each worker's reads within a few volumes.
    n_blocks = max(1, min(nt, 4 * n_threads))
    bounds = np.linspace(0, nt, n_blocks + 1).astype(int)

    def _gather(k: int) -> None:
        lo, hi = bounds[k], bounds[k + 1]
        out[:, lo:hi] = np.take(by_time[lo:hi], file_idx, axis=1).T

    if n_threads <= 1:
        for k in range(n_blocks):
            _gather(k)
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            list(pool.map(_gather, range(n_blocks)))
    return out


def to_voxel_major(
    data_4d: np.ndarray, n_threads: int | None = None, mask_flat: np.ndarray | None = None
) -> np.ndarray:
    """Reorder a volume-major ``(x, y, z, t)`` array to C-order ``(n_voxels, t)``, only the
    voxels a C-order ``mask_flat`` selects when it is given.

    The shared primitive for code that has already got a 4D array in hand and
    cannot use :func:`load_and_concatenate_runs` (which does this itself, and
    should be preferred whenever you are loading from disk). A plain
    ``reshape`` here is a single-threaded four-axis memory reversal and the
    slowest step in most loads; this threads it.
    """
    if n_threads is None:
        n_cpu, _ = resolve_cpu_threads()
        n_threads = max(1, min(8, n_cpu))
    if mask_flat is not None:
        return _voxel_major_masked_numpy(data_4d, mask_flat, n_threads)
    return _voxel_major_numpy(data_4d, n_threads)


def from_voxel_major(
    data: np.ndarray,
    shape3d: tuple[int, int, int],
    mask_flat: np.ndarray | None = None,
    n_threads: int | None = None,
) -> np.ndarray:
    """Inverse of :func:`to_voxel_major`: ``(n_voxels, t)`` to a 4D volume to save.

    With ``mask_flat`` the rows are the in-mask voxels (boolean C-order mask or
    integer index, as the loader takes it) and everything else is 0. The
    result is F-contiguous, so ``save_nifti`` writes it without a reorder; the
    usual route (scatter into a C-order volume, then reorder for the write)
    costs two full passes over the grid where this is one over the mask.
    Without a mask it is ``data`` itself, reshaped: ``save_nifti`` turns that as it writes.
    """
    nt = data.shape[1]
    if mask_flat is None:
        return np.asarray(data, dtype=np.float32).reshape(*shape3d, nt)
    if n_threads is None:
        n_cpu, _ = resolve_cpu_threads()
        n_threads = max(1, min(8, n_cpu))
    out = np.zeros((*shape3d, nt), dtype=np.float32, order="F")
    by_time = out.T.reshape(nt, -1)  # view: (t, voxels in file order)
    file_idx = _file_order_index(mask_flat, shape3d)
    n_blocks = max(1, min(nt, 4 * n_threads))
    bounds = np.linspace(0, nt, n_blocks + 1).astype(int)

    def _scatter(k: int) -> None:
        lo, hi = bounds[k], bounds[k + 1]
        by_time[lo:hi, file_idx] = data[:, lo:hi].T

    if n_threads <= 1:
        for k in range(n_blocks):
            _scatter(k)
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            list(pool.map(_scatter, range(n_blocks)))
    return out


def _voxel_major_cuda(
    data_np: np.ndarray,
    device: torch.device,
    mask_flat: np.ndarray | None,
) -> torch.Tensor | None:
    """Do the volume-major → voxel-major reorder on the GPU.

    The source bytes are already a contiguous ``(t, z, y, x)`` block, so the
    upload is one plain memcpy and the transpose becomes a device-side permute:
    ~0.3 s for a 2 GB run against ~10 s on the host. Consumers that wanted the
    data on the GPU anyway get it for free.

    Returns ``None`` when the layout or the VRAM budget rules the path out, so
    the caller can fall back to the host path.
    """
    # Requires the untouched file layout (x fastest); anything else has already
    # been copied by nibabel and is cheaper to finish on the host.
    if not data_np.flags["F_CONTIGUOUS"]:
        return None

    n_x, n_y, n_z, n_tps = data_np.shape
    n_voxels = n_x * n_y * n_z
    n_out = n_voxels if mask_flat is None else int(np.count_nonzero(mask_flat))
    bytes_per_tp = n_voxels * 4

    from fastfuncstuff.memory import get_available_memory

    # The result has to live on the device regardless; what this path adds is
    # two chunk-sized transients (the uploaded block and its permuted copy).
    budget = get_available_memory(device)
    chunk_tps = int((budget - n_out * n_tps * 4) // (2 * bytes_per_tp))
    if chunk_tps < 1:
        return None
    chunk_tps = min(chunk_tps, n_tps)

    host = torch.from_numpy(data_np.T)  # (t, z, y, x) view of the same bytes
    mask_t = None
    if mask_flat is not None:
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_flat)).to(device)

    out = torch.empty((n_out, n_tps), dtype=torch.float32, device=device)
    for start in range(0, n_tps, chunk_tps):
        stop = min(start + chunk_tps, n_tps)
        block = host[start:stop].to(device)
        # permute is a view; reshape materialises the reordered chunk on device
        block = block.permute(3, 2, 1, 0).reshape(n_voxels, stop - start)
        out[:, start:stop] = block if mask_t is None else block[mask_t]
        del block
    return out


def _load_run_array(
    run_file: str | Path,
    mask_flat: np.ndarray | None,
    n_threads: int = 1,
    device: torch.device | None = None,
) -> np.ndarray | torch.Tensor:
    """Decode one run to a ``(n_voxels, n_timepoints)`` float32 array.

    Everything expensive here — zstd in a subprocess, nibabel's read, the
    C-order copy out of the volume-major file layout — releases the GIL, which
    is what makes plain threads enough to overlap runs.

    With ``device`` on CUDA the reorder happens on the GPU and a device tensor
    is returned; otherwise the result is a numpy array, reordered with
    ``n_threads`` host threads.
    """
    img = load_nifti(run_file, zstd_threads=n_threads)
    data_np = img.get_fdata(dtype=np.float32)

    if data_np.ndim not in (2, 4):
        raise ValueError(f"Data must be 2D or 4D, got shape {data_np.shape}")

    if mask_flat is not None:
        n_voxels = (
            data_np.shape[0]
            if data_np.ndim == 2
            else data_np.shape[0] * data_np.shape[1] * data_np.shape[2]
        )
        if mask_flat.shape[0] != n_voxels:
            raise ValueError(
                f"mask_flat length {mask_flat.shape[0]} does not match "
                f"n_voxels {n_voxels} for {run_file}"
            )

    if data_np.ndim == 4:
        if device is not None and device.type == "cuda":
            out = _voxel_major_cuda(data_np, device, mask_flat)
            if out is not None:
                return out
        if mask_flat is not None and data_np.flags["F_CONTIGUOUS"]:
            return _voxel_major_masked_numpy(data_np, mask_flat, n_threads)
        data_np = _voxel_major_numpy(data_np, n_threads)

    if mask_flat is not None:
        data_np = data_np[mask_flat, :]

    return np.ascontiguousarray(data_np, dtype=np.float32)


# Ceiling on the per-run inner pool (the voxel-major reorder, and zstd). Past
# this the reorder is memory-bandwidth bound, so extra threads buy nothing --
# which is also what makes it safe to spend surplus cores on run concurrency.
_MAX_INNER_THREADS = 8


def resolve_load_threads(
    n_runs: int,
    bytes_per_run: int | None = None,
    requested: int | None = None,
) -> int:
    """Decide how many runs to decode concurrently.

    Loading is three per-run stages that all release the GIL (zstd subprocess,
    nibabel read, the transpose-shaped copy), so threads overlap them. The cost
    is that *k* runs are in flight at once, so the count is bounded by host RAM
    through the memory module, never hardcoded. ``FFS_LOAD_THREADS`` overrides,
    and 1 disables threading.

    Concurrency is deliberately kept low. It exists to hide one run's decode
    behind the previous run's reorder, and a single spare run does that; beyond
    a double buffer the runs in flight only divide the cores away from the
    reorder, which is over 80% of a load and scales near-linearly to this
    module's inner cap. Measured on 5 x 1.5 GB runs over 6 cores: 2 in flight
    12.7 s, 3 -> 14.0 s, and 5 -- what the old "as concurrent as the core count
    allows" rule chose -- 17.5 s, slower than loading the runs one at a time,
    because each got a single inner thread. Grow past the double buffer only
    once the inner pool is capped out and there are still cores spare.
    """
    import os

    from fastfuncstuff.memory import get_available_memory
    from fastfuncstuff.utils import resolve_cpu_threads

    if requested is None:
        env = os.environ.get("FFS_LOAD_THREADS")
        if env:
            try:
                requested = int(env)
            except ValueError:
                requested = None
    if requested is not None:
        return max(1, min(int(requested), n_runs))

    if n_runs < 2:
        return 1

    # Same budget as compute: whatever FFS_NUM_THREADS / OMP_NUM_THREADS / the
    # scheduler says this process may use, not the size of the machine.
    n_cpu, _ = resolve_cpu_threads()
    workers = min(n_runs, n_cpu, max(2, n_cpu // _MAX_INNER_THREADS))

    if bytes_per_run:
        # Each in-flight run costs roughly two copies: nibabel's array and the
        # contiguous (voxels, time) result it is copied into.
        budget = get_available_memory(torch.device("cpu"))
        workers = min(workers, max(1, int(budget // (2 * bytes_per_run))))
    return max(1, workers)


def load_and_concatenate_runs(
    run_files: list[str | Path],
    device: torch.device | None = None,
    keep_on_cpu: bool = False,
    mask_flat: np.ndarray | None = None,
    total_timepoints: int | None = None,
    load_threads: int | None = None,
    per_run_fn: Callable[[torch.Tensor, int], torch.Tensor] | None = None,
    drop_first: int = 0,
    drop_last: int = 0,
    mask_before_fn: bool = False,
) -> tuple[torch.Tensor, list[int]]:
    """
    Load multiple fMRI run files and concatenate them (memory-efficient)

    Parameters
    ----------
    run_files : list of str or Path
        Paths to neuroimaging files, one per run
        Supports: NIfTI (.nii, .nii.gz, .nii.zst) and AFNI (.HEAD, .BRIK, .BRIK.gz)
        For AFNI files, provide either .HEAD or .BRIK path
        Note: .nii.zst requires zstd to be installed
    device : torch.device, optional
        Device for output tensor (ignored if keep_on_cpu=True)
    keep_on_cpu : bool, default=False
        If True, load data to CPU regardless of device.
        Use this for large datasets where GPU memory is limited,
        and you'll process data in chunks.
    mask_flat : np.ndarray, optional
        Boolean (or integer-index) mask over the flattened voxel dimension,
        applied to each run BEFORE it is stored. This shrinks the resident
        dataset to in-mask voxels only, which for a whole-brain mask on a big
        FOV can be a ~10x memory saving on the load itself.
    total_timepoints : int, optional
        Total concatenated length (sum of run lengths), when known ahead of
        time from the design matrix. When given, the runs are streamed into a
        single preallocated ``(n_voxels, total_timepoints)`` buffer, freeing
        each run as it lands, so peak RAM stays ~data + one run. When None,
        falls back to the list + ``torch.cat`` path, which briefly holds two
        full copies (~2x peak) -- fine for small datasets, but at 100-run /
        130+ GB scale that doubling OOM-kills the host. When not given, the
        total is peeked from the run headers (cheap, even for ``.nii.zst``)
        so the single-copy path is used anyway.
    load_threads : int, optional
        Runs to decode concurrently. Default: auto (see
        :func:`resolve_load_threads`); 1 disables threading. Overridden by
        the ``FFS_LOAD_THREADS`` environment variable.
    per_run_fn : callable, optional
        ``fn(run_data, run_idx) -> run_data``, applied to each run's
        ``(n_voxels, n_timepoints)`` block before it lands in the output, while
        that run is the only copy in flight. This is where per-run
        preprocessing belongs (spatial blur, for instance): doing it afterwards
        would need the whole concatenated dataset resident twice. Must return
        the same shape and device it was given. Applied after ``mask_flat``.
    drop_first, drop_last : int, default=0
        TRs to drop from the start / end of *each* run before concatenation, so
        ``run_starts`` and every downstream step describe the trimmed data.
        Trimming here rather than after concatenation keeps dropped volumes out
        of per-run steps that would otherwise be contaminated by them (percent
        signal change divides by a run mean; a blur is unaffected either way).
        Callers that also have event timing must shift it -- see
        ``design/trim.py``.

    Returns
    -------
    concatenated_data : torch.Tensor
        Concatenated data (n_voxels, total_timepoints)
        On CPU if keep_on_cpu=True, else on specified device
    run_starts : list of int
        Starting timepoint index for each run

    Examples
    --------
    >>> # Standard GPU loading (for smaller datasets)
    >>> run_files = ['run01.nii.gz', 'run02.nii.gz', 'run03.nii.gz']
    >>> data, run_starts = load_and_concatenate_runs(run_files)
    >>> print(f"Total timepoints: {data.shape[1]}")

    >>> # CPU loading for large datasets
    >>> data_cpu, run_starts = load_and_concatenate_runs(run_files, keep_on_cpu=True)
    >>> print(f"Data device: {data_cpu.device}")  # cpu

    Notes
    -----
    Memory-efficient implementation that converts each run to torch immediately
    and concatenates to avoid holding multiple copies in memory.

    For large datasets with GPU acceleration, use keep_on_cpu=True and process
    voxel chunks on GPU in your analysis code.
    """
    import gc

    if device is None and not keep_on_cpu:
        device = get_device()

    # Force CPU if requested
    if keep_on_cpu:
        device = torch.device("cpu")

    run_starts = [0]
    current_start = 0

    # When the total length is known up front we stream each run into a single
    # preallocated buffer (peak ~data + one run). Otherwise we fall back to the
    # list + torch.cat path, which briefly holds two full copies (~2x peak) --
    # tolerable for small datasets but an OOM-killer at whole-dataset scale.
    # Headers are cheap, so try to learn the total rather than accept the 2x.
    if total_timepoints is None and len(run_files) > 1:
        peeked = [_peek_run_length(f) for f in run_files]
        if all(p is not None for p in peeked):
            # The buffer holds what survives trimming, not what is on disk.
            total_timepoints = int(
                sum(max(0, p - drop_first - drop_last) for p in peeked if p is not None)
            )

    concatenated: torch.Tensor | None = None
    torch_runs: list[torch.Tensor] = []
    n_voxels_out: int | None = None

    # Decode runs concurrently: each run's zstd/nibabel/copy work releases the
    # GIL, so threads overlap them. Results are consumed in order through a
    # bounded window, so at most n_threads+1 runs are ever in flight.
    n_threads = resolve_load_threads(len(run_files), requested=load_threads)

    # The volume-major -> voxel-major reorder inside each run is the bulk of the
    # load, so give it whatever cores the outer run-level pool left unused. With
    # one run in flight (single-run tools) that is the whole budget.
    n_cpu, _ = resolve_cpu_threads()
    inner_threads = max(1, min(_MAX_INNER_THREADS, n_cpu // n_threads))
    # On CUDA the reorder happens device-side instead -- but only with a single
    # run in flight, so the VRAM budget is not raced by concurrent workers.
    reorder_device = (
        device if (n_threads == 1 and device is not None and device.type == "cuda") else None
    )

    # per_run_fn has to see full-volume data -- a spatial blur cannot be
    # computed on a masked voxel list -- so when one is given the mask moves out
    # of the decode and is applied in the consumer loop, after the callback.
    # ``mask_before_fn`` is for callbacks that work voxel by voxel (a validity
    # check), which then see the in-mask rows only.
    decode_mask = None if per_run_fn is not None and not mask_before_fn else mask_flat
    deferred_mask: torch.Tensor | None = None
    if per_run_fn is not None and mask_flat is not None and not mask_before_fn:
        deferred_mask = torch.from_numpy(np.ascontiguousarray(mask_flat))

    def _iter_runs():
        if n_threads <= 1:
            for i, run_file in enumerate(run_files):
                yield (
                    i,
                    run_file,
                    _load_run_array(run_file, decode_mask, inner_threads, reorder_device),
                )
            return
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            pending: dict[int, Future] = {}
            next_submit = 0
            window = n_threads + 1
            for i in range(len(run_files)):
                while next_submit < len(run_files) and len(pending) < window:
                    pending[next_submit] = pool.submit(
                        _load_run_array,
                        run_files[next_submit],
                        decode_mask,
                        inner_threads,
                        reorder_device,
                    )
                    next_submit += 1
                yield i, run_files[i], pending.pop(i).result()

    run_iterator = _iter_runs()
    if len(run_files) > 1:
        desc = "Loading fMRI runs" + (f" ({n_threads} threads)" if n_threads > 1 else "")
        run_iterator = tqdm(run_iterator, total=len(run_files), desc=desc, unit="run")

    for i, run_file, data_np in run_iterator:
        # Convert to torch immediately and move to device
        # This avoids keeping numpy copy around (the CUDA reorder path already
        # hands back a device tensor).
        if isinstance(data_np, torch.Tensor):
            data_torch = data_np
        else:
            data_torch = torch.from_numpy(data_np).to(device)

        # Delete numpy array immediately to free memory
        del data_np

        # Trim before anything else sees the run: run_starts, the percent-signal
        # run mean and any per-run callback must all describe the retained window.
        if drop_first or drop_last:
            nt_disk = data_torch.shape[1]
            if drop_first + drop_last >= nt_disk:
                raise ValueError(
                    f"-drop_first {drop_first} + -drop_last {drop_last} removes all "
                    f"{nt_disk} TRs of run {i} ({run_file})."
                )
            data_torch = data_torch[:, drop_first : nt_disk - drop_last].contiguous()

        # Per-run preprocessing (blur, etc.) happens here, while the run is the
        # only copy in flight -- doing it after concatenation would need the
        # whole dataset resident twice.
        if per_run_fn is not None:
            data_torch = per_run_fn(data_torch, i)
            if deferred_mask is not None:
                data_torch = data_torch[deferred_mask.to(data_torch.device)]

        n_tps_run = data_torch.shape[1]

        # All runs must share the voxel dimension to concatenate along time.
        # A mismatch means the runs are on different spatial grids (e.g. resampled
        # to a template without a shared -master), which would otherwise surface
        # only as an opaque size error -- name the offending run instead.
        if n_voxels_out is None:
            n_voxels_out = data_torch.shape[0]
        elif data_torch.shape[0] != n_voxels_out:
            raise ValueError(
                f"Run {i} ({run_file}) has {data_torch.shape[0]} voxels but run 0 "
                f"({run_files[0]}) has {n_voxels_out}. All runs must be on the same "
                f"spatial grid; resample every run to a shared -master."
            )

        if total_timepoints is not None:
            # Single-copy path: fill a preallocated buffer, freeing each run.
            if concatenated is None:
                concatenated = torch.empty(
                    (n_voxels_out, total_timepoints), dtype=data_torch.dtype, device=device
                )
            if current_start + n_tps_run > total_timepoints:
                raise ValueError(
                    f"Run data exceeds total_timepoints: run {i} would fill to "
                    f"{current_start + n_tps_run} but total_timepoints={total_timepoints}"
                )
            concatenated[:, current_start : current_start + n_tps_run] = data_torch
            del data_torch
        else:
            torch_runs.append(data_torch)

        # Track run start for next run
        current_start += n_tps_run
        run_starts.append(current_start)

    # Remove last entry (it's the end, not a start)
    run_starts = run_starts[:-1]

    if total_timepoints is not None:
        if concatenated is None:
            raise ValueError("No runs were loaded; run_files is empty")
        if current_start != total_timepoints:
            raise ValueError(
                f"Loaded {current_start} timepoints but total_timepoints={total_timepoints}; "
                "check that the input runs match the design matrix."
            )
        result = concatenated
    elif len(torch_runs) == 1:
        # Nothing to concatenate: torch.cat would still copy the whole run,
        # doubling peak for the single-file case.
        result = torch_runs[0]
        del torch_runs
    else:
        # Concatenate on device (no numpy intermediate)
        result = torch.cat(torch_runs, dim=1)
        del torch_runs

    gc.collect()

    return result, run_starts


def load_afni_mask(
    mask_file: str | Path,
    threshold: float = 0.0,
) -> np.ndarray:
    """Load an AFNI-style mask and return a boolean volume.

    Parameters
    ----------
    mask_file : str or Path
        Path to the mask file (NIfTI .nii/.nii.gz/.nii.zst or AFNI BRIK/HEAD format).
    threshold : float, optional
        Values strictly greater than this threshold are treated as inside the mask.

    Returns
    -------
    mask : np.ndarray
        Boolean mask array with shape matching the NIfTI volume (nx, ny, nz).

    Notes
    -----
    Handles singleton dimensions automatically. For example, AFNI masks with
    shape (64, 64, 35, 1) are automatically squeezed to (64, 64, 35).
    """

    mask_path = Path(mask_file)
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    img = load_nifti(mask_path)
    data = img.get_fdata(dtype=np.float32)

    # Squeeze out trailing singleton dimensions (common in AFNI masks)
    # e.g., (64, 64, 35, 1) → (64, 64, 35). Only past the third axis: a surface
    # mask is (V, 1, 1), and squeezing it to 1-D would lose that it is a grid of
    # one row of vertices like its data (io/gifti.py).
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]

    if data.ndim != 3:
        raise ValueError(
            f"Mask file must be 3D after squeezing singleton dimensions "
            f"(received shape {data.shape} after squeeze). "
            f"Ensure a volumetric mask is provided."
        )

    mask = data > float(threshold)
    if not np.any(mask):
        raise ValueError(
            f"Mask '{mask_path}' is empty after thresholding at {threshold}. Lower the threshold or verify the file."
        )

    return mask


def get_run_lengths(run_starts: list[int], n_timepoints: int) -> list[int]:
    """
    Calculate run lengths from run starts

    Parameters
    ----------
    run_starts : list of int
        Starting timepoint indices for each run
    n_timepoints : int
        Total number of timepoints

    Returns
    -------
    run_lengths : list of int
        Number of timepoints in each run

    Examples
    --------
    >>> run_starts = [0, 300, 600, 900]
    >>> run_lengths = get_run_lengths(run_starts, 1200)
    >>> print(run_lengths)  # [300, 300, 300, 300]
    """
    run_lengths = []
    for i in range(len(run_starts)):
        if i < len(run_starts) - 1:
            length = run_starts[i + 1] - run_starts[i]
        else:
            length = n_timepoints - run_starts[i]
        run_lengths.append(length)

    return run_lengths


def get_contrast_matrix(
    design_info: dict, contrast_index: int, device: torch.device | None = None
) -> torch.Tensor:
    """
    Get a specific contrast matrix from AFNI design info

    Parameters
    ----------
    design_info : dict
        Output from read_afni_design_matrix()
    contrast_index : int
        Index of contrast to retrieve (0-indexed)
    device : torch.device, optional
        Device for output tensor

    Returns
    -------
    contrast : torch.Tensor
        Contrast matrix (n_contrasts, n_regressors)

    Examples
    --------
    >>> design = read_afni_design_matrix('X.xmat.1D')
    >>> contrast = get_contrast_matrix(design, 0)
    >>> print(f"Contrast '{design['glt_labels'][0]}': {contrast}")
    """
    if device is None:
        device = get_device()

    if contrast_index >= len(design_info["glt_matrices"]):
        raise ValueError(
            f"Contrast index {contrast_index} out of range "
            f"(only {len(design_info['glt_matrices'])} contrasts)"
        )

    contrast = design_info["glt_matrices"][contrast_index]

    return to_tensor(contrast, device=device, dtype=torch.float32)


def extract_design_metadata(
    design_info: dict,
) -> tuple[list[str], list[str], list[int]]:
    """
    Extract metadata from design_info dictionary with clear, unambiguous names.

    This helper consolidates the common pattern of extracting stimulus indices
    and labels from AFNI design matrices. Use this instead of duplicating the
    extraction logic across multiple files.

    Parameters
    ----------
    design_info : dict
        Dictionary returned by read_afni_design_matrix()

    Returns
    -------
    full_labels : list of str
        All column labels from the design matrix (length = n_regressors_full)
    stim_labels : list of str
        Labels for stimulus columns only (length = n_stim)
    stim_column_indices : list of int
        Column indices for stimulus regressors in the full design matrix

    Examples
    --------
    >>> design_info = read_afni_design_matrix('X.xmat.1D')
    >>> full_labels, stim_labels, stim_indices = extract_design_metadata(design_info)
    >>> print(f"Full design: {len(full_labels)} columns")
    >>> print(f"Stimulus only: {len(stim_labels)} columns")
    >>> print(f"Stimulus indices: {stim_indices[0]}..{stim_indices[-1]}")

    Notes
    -----
    This function implements the clean naming convention:
    - `full_labels`: ALL labels from design matrix
    - `stim_labels`: ONLY stimulus labels (filtered subset)
    - `stim_column_indices`: Indices to extract stim columns from full design
    """
    # A plain table of numbers has no labels, but the outputs need a name for every column
    full_labels = design_info.get("column_labels") or [
        f"Col#{i}" for i in range(design_info.get("n_regressors", 0))
    ]

    # Extract stimulus indices from StimBots/StimTops
    stim_bots = design_info.get("stim_bots", [])
    stim_tops = design_info.get("stim_tops", [])
    stim_column_indices = []

    if stim_bots and stim_tops:
        for bot, top in zip(stim_bots, stim_tops, strict=False):
            stim_column_indices.extend(range(bot, top + 1))

    # Extract stimulus labels (subset of full labels)
    if stim_column_indices and full_labels:
        stim_labels = [full_labels[i] for i in stim_column_indices]
    else:
        stim_labels = []

    return full_labels, stim_labels, stim_column_indices


def stimulus_column_sets(design_info: dict) -> list[list[int]]:
    """Full-design column indices of each stimulus (StimBots..StimTops), in order.

    The column sets 3dREMLfit -fout tests one F per stimulus over.
    """
    bots = design_info.get("stim_bots") or []
    tops = design_info.get("stim_tops") or []
    return [list(range(int(b), int(t) + 1)) for b, t in zip(bots, tops, strict=True)]


def get_regressor_groups(design_info: dict) -> dict[str, list[int]]:
    """
    Get regressor indices organized by ColumnGroups

    AFNI ColumnGroups convention:
      -1 = polynomial drift regressors
       0 = motion and other baseline regressors (non-polort)
       1,2,3,... = stimuli of interest (experimental conditions)

    Parameters
    ----------
    design_info : dict
        Output from read_afni_design_matrix()

    Returns
    -------
    groups : dict
        Dictionary mapping group names to column indices:
        - 'polort': list of polynomial regressor indices
        - 'baseline': list of motion/baseline regressor indices (group 0)
        - 'stimulus_1', 'stimulus_2', ...: lists of stimulus regressor indices
        - 'all_stimuli': combined list of all stimulus indices
        - 'all_nuisance': combined list of all nuisance indices (polort + baseline)

    Examples
    --------
    >>> design = read_afni_design_matrix('X.xmat.1D')
    >>> groups = get_regressor_groups(design)
    >>> print(f"Polynomial regressors: {groups['polort']}")
    >>> print(f"Stimulus 1 regressors: {groups['stimulus_1']}")
    >>> print(f"All stimuli: {groups['all_stimuli']}")
    """
    column_groups = design_info.get("column_groups")
    if column_groups is None:
        raise ValueError("Design matrix does not have ColumnGroups information")

    groups = {
        "polort": [],
        "baseline": [],
        "all_stimuli": [],
        "all_nuisance": [],
    }

    # Organize columns by group
    for col_idx, group_id in enumerate(column_groups):
        if group_id == -1:
            groups["polort"].append(col_idx)
            groups["all_nuisance"].append(col_idx)
        elif group_id == 0:
            groups["baseline"].append(col_idx)
            groups["all_nuisance"].append(col_idx)
        elif group_id > 0:
            # Stimulus group
            stim_key = f"stimulus_{group_id}"
            if stim_key not in groups:
                groups[stim_key] = []
            groups[stim_key].append(col_idx)
            groups["all_stimuli"].append(col_idx)

    return groups


def select_regressors_by_group(
    design_info: dict,
    include_groups: list[str] | None = None,
    exclude_groups: list[str] | None = None,
) -> np.ndarray:
    """
    Select regressor columns by group type

    Parameters
    ----------
    design_info : dict
        Output from read_afni_design_matrix()
    include_groups : list of str, optional
        Groups to include. Options:
        - 'polort': polynomial drift
        - 'baseline': motion/baseline (group 0)
        - 'stimulus_1', 'stimulus_2', ...: specific stimuli
        - 'all_stimuli': all stimulus regressors
        - 'all_nuisance': all nuisance regressors
        If None, includes all regressors
    exclude_groups : list of str, optional
        Groups to exclude (applied after include)

    Returns
    -------
    design_matrix : np.ndarray
        Subset of design matrix (n_timepoints, n_selected)

    Examples
    --------
    >>> design = read_afni_design_matrix('X.xmat.1D')
    >>> # Get only stimulus regressors
    >>> stim_design = select_regressors_by_group(design, include_groups=['all_stimuli'])
    >>> # Get design without polynomials
    >>> X = select_regressors_by_group(design, exclude_groups=['polort'])
    """
    groups = get_regressor_groups(design_info)
    matrix = design_info["matrix"]

    # Start with all columns if no include specified
    if include_groups is None:
        selected_cols = list(range(matrix.shape[1]))
    else:
        selected_cols = []
        for group_name in include_groups:
            if group_name in groups:
                selected_cols.extend(groups[group_name])
            else:
                available = [k for k in groups.keys() if groups[k]]
                raise ValueError(f"Unknown group '{group_name}'. Available groups: {available}")
        selected_cols = sorted(set(selected_cols))

    # Apply exclusions
    if exclude_groups is not None:
        exclude_cols = []
        for group_name in exclude_groups:
            if group_name in groups:
                exclude_cols.extend(groups[group_name])
        selected_cols = [c for c in selected_cols if c not in exclude_cols]

    return matrix[:, selected_cols]


def read_censor_1d(
    filepath: str | Path,
    n_expected: int | None = None,
    run_lengths_tr: list[int] | None = None,
    trim=None,
) -> list[int]:
    """Read an AFNI-style censor ``.1D`` file into a GoodList.

    The file is one value per concatenated timepoint (length = total TRs across
    all runs, in order): ``1`` = keep this TR, ``0`` = censor it. This is the
    format ``3dDeconvolve``/``1d_tool.py`` write (e.g. ``-censor_motion`` output).

    Parameters
    ----------
    filepath : str or Path
        Path to the censor ``.1D`` (single column of 0/1).
    n_expected : int, optional
        Expected number of timepoints (total concatenated length). If given and
        the file length differs, a ValueError is raised — a length mismatch
        almost always means the censor file does not match the data/design.
    run_lengths_tr : list[int], optional
        Per-run TR counts *after* trimming. With *trim*, lets an untrimmed
        censor file be trimmed here rather than rejected.
    trim : TrimSpec, optional
        The ``-drop_first``/``-drop_last`` spec the data was loaded with.

    Returns
    -------
    good_list : list[int]
        Indices (0-based, into the concatenated timeline) of the kept TRs — the
        same convention as the xmat ``GoodList`` header, so it can be dropped
        straight into ``design_info["good_list"]``.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Censor file not found: {filepath}")

    values = np.loadtxt(filepath).reshape(-1)
    if values.ndim != 1:
        raise ValueError(
            f"Censor file {filepath} must be a single column; got shape {values.shape}"
        )

    uniq = set(sorted_unique(values).tolist())
    if not uniq <= {0.0, 1.0}:
        raise ValueError(
            f"Censor file {filepath} must contain only 0 and 1; found values {sorted(uniq)}"
        )

    # Censor files are produced from the untrimmed run (1d_tool.py reads the raw
    # motion params), so under -drop_first/-drop_last accept either length and
    # trim per run -- the alternative is making the two flags mutually unusable.
    if trim is not None and getattr(trim, "active", False) and run_lengths_tr is not None:
        from fastfuncstuff.design.trim import trim_run_series

        if len(values) != sum(run_lengths_tr):
            blocks = []
            off = 0
            for n_trimmed in run_lengths_tr:
                n_un = n_trimmed + trim.total
                blocks.append(trim_run_series(values[off : off + n_un], n_trimmed, trim, filepath))
                off += n_un
            if off != len(values):
                raise ValueError(
                    f"Censor file {filepath} has {len(values)} rows; expected "
                    f"{sum(run_lengths_tr)} (trimmed) or {off} (untrimmed)."
                )
            values = np.concatenate(blocks)

    if n_expected is not None and len(values) != n_expected:
        raise ValueError(
            f"Censor file {filepath} has {len(values)} rows but the data/design "
            f"has {n_expected} timepoints. The censor file must have one row per "
            f"concatenated TR."
        )

    return np.nonzero(values > 0.5)[0].tolist()


def get_censored_mask(design_info: dict) -> np.ndarray:
    """
    Get boolean mask indicating which timepoints were censored

    Uses the GoodList attribute to determine which TRs were kept vs. censored.

    Parameters
    ----------
    design_info : dict
        Design matrix info from read_afni_design_matrix()

    Returns
    -------
    censored_mask : np.ndarray of bool, shape (n_timepoints,)
        True for censored timepoints, False for uncensored (good) timepoints

    Notes
    -----
    AFNI's GoodList contains indices of timepoints that were NOT censored.
    This is used by 3dREMLfit to properly handle temporal autocorrelation
    when some timepoints have been removed due to motion or other artifacts.

    Examples
    --------
    >>> design = read_afni_design_matrix('X.xmat.1D')
    >>> censored = get_censored_mask(design)
    >>> n_censored = censored.sum()
    >>> print(f"Censored {n_censored} of {len(censored)} timepoints")

    >>> # Extract only uncensored data
    >>> data_uncensored = data[~censored]
    >>> design_uncensored = design['matrix'][~censored]
    """
    good_list = design_info.get("good_list")
    n_timepoints = design_info.get("n_timepoints")

    if good_list is None:
        raise ValueError("Design matrix does not have GoodList information")

    if n_timepoints is None:
        raise ValueError("Design matrix does not have n_timepoints information")

    # Create mask: True = censored, False = good
    censored_mask = np.ones(n_timepoints, dtype=bool)
    censored_mask[good_list] = False

    return censored_mask


def select_uncensored_timepoints(
    design_info: dict,
    data: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Select only uncensored timepoints from design matrix and/or data

    Parameters
    ----------
    design_info : dict
        Design matrix info from read_afni_design_matrix()
    data : np.ndarray, optional
        fMRI data array with time as first dimension
        If provided, will also filter data to uncensored timepoints

    Returns
    -------
    design_uncensored : np.ndarray
        Design matrix with only uncensored timepoints
    data_uncensored : np.ndarray (only if data provided)
        Data array with only uncensored timepoints

    Examples
    --------
    >>> design = read_afni_design_matrix('X.xmat.1D')
    >>> # Filter design matrix only
    >>> X_uncensored = select_uncensored_timepoints(design)
    >>>
    >>> # Filter both design and data
    >>> X_uncensored, Y_uncensored = select_uncensored_timepoints(design, fmri_data)
    """
    good_list = design_info.get("good_list")

    if good_list is None:
        raise ValueError("Design matrix does not have GoodList information")

    matrix = design_info["matrix"]
    design_uncensored = matrix[good_list, :]

    if data is not None:
        data_uncensored = data[good_list]
        return design_uncensored, data_uncensored

    return design_uncensored


def replace_afni_extension(filepath: str, new_extension: str = ".nii.gz") -> str:
    """
    Replace any AFNI or NIfTI extension with a new extension.

    Preserves periods in base filename (e.g., "stats.blur.2mm" stays intact).
    By default outputs .nii.gz format (we only write NIfTI now).

    Parameters
    ----------
    filepath : str
        Input file path
    new_extension : str, default=".nii.gz"
        New extension to add (should start with ".")

    Returns
    -------
    str
        Filepath with new extension

    Examples
    --------
    >>> replace_afni_extension("stats", ".nii.gz")
    'stats.nii.gz'
    >>> replace_afni_extension("stats.nii", ".nii.gz")
    'stats.nii.gz'
    >>> replace_afni_extension("stats+orig.HEAD", ".nii.gz")
    'stats.nii.gz'
    >>> replace_afni_extension("stats.blur.2mm", ".nii.gz")
    'stats.blur.2mm.nii.gz'
    >>> replace_afni_extension("stats.nii.zst", ".nii.gz")
    'stats.nii.gz'
    """
    # Define known extensions (order matters - check longest first!)
    EXTENSIONS = [
        "+orig.BRIK.gz",
        "+tlrc.BRIK.gz",  # AFNI compressed
        "+orig.BRIK",
        "+tlrc.BRIK",  # AFNI uncompressed
        "+orig.HEAD",
        "+tlrc.HEAD",  # AFNI headers
        ".nii.zst",  # NIfTI zstandard compressed
        ".nii.gz",  # NIfTI gzip compressed
        ".nii",  # NIfTI uncompressed
    ]

    # Strip any existing extension
    for ext in EXTENSIONS:
        if filepath.endswith(ext):
            filepath = filepath[: -len(ext)]
            break

    # Add new extension
    return filepath + new_extension


def get_tr_from_file(filepath: str | Path) -> float:
    """
    Extract TR (repetition time) from NIfTI header.

    Parameters
    ----------
    filepath : str or Path
        Path to NIfTI file

    Returns
    -------
    float
        TR in seconds, or 1.0 if not found

    Examples
    --------
    >>> tr = get_tr_from_file("func.nii.gz")
    >>> print(f"TR = {tr}s")
    """
    try:
        # pixdim lives in the header: decoding a multi-GB series to read it was a
        # full extra decompression on every ffs_reml run.
        clean = str(filepath).split("[")[0].lower()
        if clean.endswith((".nii", ".nii.gz", ".nii.zst")):
            tr = header_tr(read_nifti_header(filepath))
        else:
            tr = header_tr(load_nifti(filepath))
        if tr is None:
            print(f"WARNING: TR not found in {filepath} header, using 1.0")
            return 1.0
        return float(tr)
    except Exception as e:
        print(f"WARNING: Could not read TR from {filepath}: {e}")
        print("Using TR=1.0 as fallback")
        return 1.0


def load_fmri_data(
    fmri_file: str | Path,
    mask_file: str | Path,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    Load fMRI data and mask to 2D array format (timepoints × voxels)

    Parameters
    ----------
    fmri_file : str or Path
        Path to 4D fMRI file (supports .nii, .nii.gz, .nii.zst)
    mask_file : str or Path
        Path to 3D mask file (values > 0 define brain voxels, supports .nii, .nii.gz, .nii.zst)
    dtype : np.dtype, default=np.float32
        Data type for output array

    Returns
    -------
    data : np.ndarray, shape (n_timepoints, n_voxels)
        fMRI data in 2D format

    Examples
    --------
    >>> data = load_fmri_data('func.nii.gz', 'mask.nii.gz')
    >>> print(f"Shape: {data.shape}")  # (n_timepoints, n_voxels)
    """
    # Read at the output precision, never get_fdata()'s float64 default: that is
    # twice the whole 4-D file again before a single voxel is masked. nibabel
    # applies the scl_slope/inter scaling in float64 either way and only then casts,
    # so a float32 read is bit-identical to the old float64-then-cast route.
    read_dtype = np.float64 if np.dtype(dtype) == np.float64 else np.float32
    fmri_img = load_nifti(fmri_file)
    fmri_data = fmri_img.get_fdata(dtype=read_dtype)

    if fmri_data.ndim != 4:
        raise ValueError(f"fMRI data must be 4D, got {fmri_data.ndim}D")

    # Load mask
    mask_img = load_nifti(mask_file)
    mask_data = mask_img.get_fdata()

    if mask_data.ndim != 3:
        raise ValueError(f"Mask must be 3D, got {mask_data.ndim}D")

    # Check spatial dimensions match
    if fmri_data.shape[:3] != mask_data.shape:
        raise ValueError(
            f"Spatial dimensions mismatch: fMRI {fmri_data.shape[:3]} vs mask {mask_data.shape}"
        )

    # Gather the in-mask voxels straight out of the file layout, a block of
    # volumes at a time: (t, voxels in file order) is a free view of nibabel's
    # F-ordered array, so each block is one take over the mask instead of a
    # per-timepoint boolean index (the loader's _voxel_major_masked_numpy, but
    # landing time-major as this function's callers expect).
    n_timepoints = fmri_data.shape[3]
    file_idx = _file_order_index((mask_data > 0).reshape(-1), fmri_data.shape[:3])
    by_time = fmri_data.T.reshape(n_timepoints, -1)
    data = np.empty((n_timepoints, file_idx.size), dtype=dtype)
    n_cpu, _ = resolve_cpu_threads()
    n_threads = max(1, min(_MAX_INNER_THREADS, n_cpu))
    n_blocks = max(1, min(n_timepoints, 4 * n_threads))
    bounds = np.linspace(0, n_timepoints, n_blocks + 1).astype(int)

    def _gather(k: int) -> None:
        lo, hi = bounds[k], bounds[k + 1]
        data[lo:hi] = np.take(by_time[lo:hi], file_idx, axis=1)

    if n_threads <= 1:
        for k in range(n_blocks):
            _gather(k)
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            list(pool.map(_gather, range(n_blocks)))
    return data


def compress_nifti(
    uncompressed_path: str | Path,
    output_path: str | Path | None = None,
    *,
    remove_original: bool = True,
) -> Path:
    """Compress an uncompressed .nii file to .nii.gz (pigz) or .nii.zst (zstd).

    The target format is determined by the extension of *output_path*.
    If *output_path* is None, the extension of *uncompressed_path* is used
    (which must be .nii.gz or .nii.zst).

    Parameters
    ----------
    uncompressed_path : str or Path
        Path to the uncompressed .nii file on disk.
    output_path : str or Path, optional
        Desired compressed output path.  Must end with ``.nii.gz`` or
        ``.nii.zst``.  When *None*, compression format is inferred from
        *uncompressed_path* (e.g. if it already ends with ``.nii.gz``
        nibabel wrote it uncompressed inside a .gz name – we recompress).
    remove_original : bool
        Delete *uncompressed_path* after successful compression (default True).

    Returns
    -------
    Path
        Final path of the compressed file.
    """
    src = Path(uncompressed_path)
    if not src.exists():
        raise FileNotFoundError(f"compress_nifti: source not found: {src}")

    if output_path is not None:
        dst = Path(output_path)
    else:
        dst = src  # in-place: same name, compress based on extension

    dst_str = str(dst)

    if dst_str.endswith(".nii.zst"):
        return _compress_zst(src, dst, remove_original)
    elif dst_str.endswith(".nii.gz"):
        return _compress_gz(src, dst, remove_original)
    else:
        raise ValueError(
            f"compress_nifti: output_path must end with .nii.gz or .nii.zst, got '{dst}'"
        )


def _gzip_level() -> int:
    """Deflate level for ``.nii.gz`` writes.

    Level 1 is nibabel's own default (``Opener.default_compresslevel``), which is
    what this function's no-pigz fallback path produces and therefore what the
    toolbox writes when pigz is missing.  It is also the right trade for fMRI
    volumes.  Measured on a 334 MB EPI, pigz on six cores:

        level 6   4.56 s   164.3 MB   (gzip's default)
        level 3   1.67 s   169.4 MB
        level 1   1.09 s   178.9 MB

    Nine percent of disk buys back four fifths of the time, on every 4-D output
    every tool writes.  ``FFS_GZIP_LEVEL`` overrides it for an archival run.
    """
    raw = os.environ.get("FFS_GZIP_LEVEL", "").strip()
    if raw:
        try:
            return min(9, max(1, int(raw)))
        except ValueError:
            pass
    return 1


#: ISA-L's own default. Its levels only run 0-3: 1 and 2 are about the same in speed and
#: size, 0 barely compresses (97% of original on raw BOLD), and 3 can be half the speed.
_ISAL_LEVEL = 2


def _isal_gzip_writer(dst: Path):
    """An ISA-L ``.gz`` stream on ``dst``, or None when pigz or zlib should do it instead.

    The output is ordinary gzip, about the same size as ``pigz -1``, written a median
    3.8x as fast across 11 real files on six cores. Absent when ``isal`` is not installed.
    An explicit ``FFS_GZIP_LEVEL`` also declines it: that scale runs to 9 for archival
    runs, which ISA-L has no level to honour.
    """
    if os.environ.get("FFS_GZIP_LEVEL", "").strip():
        return None
    try:
        from isal import igzip_threaded  # only present if installed
    except ImportError:
        return None
    n_threads = max(1, resolve_cpu_threads()[0])
    # threads=1 would still hand the work to a background thread; 0 is the plain writer.
    return igzip_threaded.open(
        dst, "wb", compresslevel=_ISAL_LEVEL, threads=n_threads if n_threads > 1 else 0
    )


def _zstd_level() -> int:
    """Compression level for ``.nii.zst`` writes.

    Level 1, not zstd's default of 3, because on fMRI data the extra work finds almost
    nothing. Across 11 real files from 33 MB to 7.9 GB on six cores, -1 against -3 wrote
    a median 1.75x as fast (3.9x on a raw magnitude run), read a median 1.13x as fast,
    and cost at most 5% in size (see ``scripts/bench_nifti_compression.py``).
    ``FFS_ZSTD_LEVEL`` overrides it for an archival run.
    """
    raw = os.environ.get("FFS_ZSTD_LEVEL", "").strip()
    if raw:
        try:
            return min(19, max(1, int(raw)))
        except ValueError:
            pass
    return 1


def _compress_gz(src: Path, dst: Path, remove_original: bool) -> Path:
    """Compress *src* (.nii) → *dst* (.nii.gz) with ISA-L, else pigz, else zlib."""
    writer = _isal_gzip_writer(dst)
    if writer is not None:
        with open(src, "rb") as f_in, writer as f_out:
            shutil.copyfileobj(f_in, f_out, 1 << 20)
        if remove_original and src != dst:
            src.unlink()
        return dst

    level = _gzip_level()
    pigz = shutil.which("pigz")
    if pigz:
        n_cpu, _ = resolve_cpu_threads()
        # -c to a redirected fd rather than pigz's in-place rename: it writes
        # straight to the requested name and leaves *src* for us to remove, so
        # remove_original means what it says.
        with open(dst, "wb") as out:
            subprocess.run(
                [pigz, "-c", f"-{level}", "-p", str(max(1, n_cpu)), str(src)],
                check=True,
                stdout=out,
                stderr=subprocess.PIPE,
            )
        if remove_original and src != dst:
            src.unlink()
        return dst

    # Fallback: Python gzip (single-threaded)
    import gzip

    with open(src, "rb") as f_in, gzip.open(dst, "wb", compresslevel=level) as f_out:
        shutil.copyfileobj(f_in, f_out)
    if remove_original and src != dst:
        src.unlink()
    return dst


def _compress_zst(src: Path, dst: Path, remove_original: bool) -> Path:
    """Compress *src* (.nii) → *dst* (.nii.zst) using available CPU cores."""
    zstd = shutil.which("zstd")
    if zstd is None:
        raise RuntimeError(
            "zstd is not installed or not in PATH.  "
            "Install zstd to write .nii.zst files (e.g. apt install zstd)."
        )
    n_cpu, _ = resolve_cpu_threads()
    n_threads = max(1, n_cpu)
    level = f"-{_zstd_level()}"
    pzstd = shutil.which("pzstd")
    if pzstd is not None and n_threads > 1:
        # Independent frames enable parallel reads later. The stream remains
        # decodable by every conforming zstd decoder, including our fallback.
        cmd = [pzstd, "-q", level, "-p", str(n_threads), "-f"]
        if remove_original:
            cmd.append("--rm")
        cmd.extend([str(src), "-o", str(dst)])
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            return dst
        except (subprocess.CalledProcessError, FileNotFoundError):
            if not src.exists():
                raise

    cmd = [zstd, level, f"-T{n_threads}", "-f"]
    if remove_original:
        cmd.append("--rm")
    cmd.extend([str(src), "-o", str(dst)])
    subprocess.run(cmd, check=True, capture_output=True)
    return dst


# NIfTI datatype codes used by AFNI's NIfTI_nums consistency string
_NP_DTYPE_TO_NIFTI_CODE: dict[str, int] = {
    "float32": 16,
    "float64": 64,
    "int16": 4,
    "int32": 8,
    "uint8": 2,
    "int8": 256,
    "uint16": 512,
}


def _generate_afni_idcode() -> str:
    """Generate an AFNI-style unique ID: AFN_<22 base64 chars>."""
    import base64
    import os

    raw = base64.b64encode(os.urandom(16)).decode("ascii")
    # AFNI IDs use a URL-safe-ish alphabet; replace +/ with safe chars
    raw = raw.replace("+", "x").replace("/", "X").rstrip("=")
    return f"AFN_{raw[:22]}"


_HISTORY_COMMANDLINE_OVERRIDE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ffs_history_commandline", default=None
)


@contextlib.contextmanager
def history_commandline(commandline: str):
    """Record ``commandline`` instead of ``sys.argv`` in history written inside.

    For in-process batch runs: every output of a ``-batch`` job would otherwise
    carry the outer ``ffs_x -batch manifest.txt`` line, which says nothing about
    how that particular file was made.
    """
    token = _HISTORY_COMMANDLINE_OVERRIDE.set(commandline)
    try:
        yield
    finally:
        _HISTORY_COMMANDLINE_OVERRIDE.reset(token)


def _history_commandline() -> str:
    """The exact ffs_* CLI invocation, joined like AFNI's ``tross_commandline``.

    ``argv[0]`` is reduced to its basename so the entry reads ``ffs_reml …``
    rather than the full console-script path (``.../bin/ffs_reml``); the actual
    arguments are preserved verbatim, with tokens containing
    whitespace/control/high-bit chars single-quoted (offending chars blanked).
    """
    import os
    import sys

    override = _HISTORY_COMMANDLINE_OVERRIDE.get()
    if override is not None:
        return override

    argv = list(sys.argv)
    if argv:
        argv[0] = os.path.basename(argv[0])
    parts: list[str] = []
    for i, tok in enumerate(argv):
        if i > 0 and (tok == "" or any(ord(c) < 32 or ord(c) > 126 or c == " " for c in tok)):
            cleaned = "".join(" " if (ord(c) < 32 or ord(c) > 127 or c == " ") else c for c in tok)
            parts.append(f"'{cleaned}'")
        else:
            parts.append(tok)
    return " ".join(parts)


def _history_prefix() -> str:
    """``user@host: Www Mmm DD HH:MM:SS YYYY`` — the bracketed prefix AFNI's
    ``tross_Append_History`` puts before each command line."""
    import getpass
    import socket
    import time

    try:
        user = getpass.getuser()
    except Exception:
        user = "nobody"
    host = socket.gethostname() or "localhost"
    return f"{user}@{host}: {time.ctime()}"


def _append_history_note(header: Any) -> None:
    """Append this command to the dataset's ``HISTORY_NOTE`` (AFNI provenance).

    In-script equivalent of AFNI's ``tross_Append_History`` (afni/src/thd_notes.c):
    a ``[user@host: ctime] <commandline>`` line, newline-separated from prior
    history and stored newline-escaped (``\\n``) inside the AFNI NIfTI extension
    (ecode=4). Runs on every :func:`save_nifti`, creating the AFNI extension and
    the ``HISTORY_NOTE`` attribute when the input had none — so plain-NIfTI
    outputs gain the same provenance trail AFNI tools write.
    """
    import nibabel as nib

    try:
        extensions = header.extensions
    except AttributeError:
        return

    entry = f"[{_history_prefix()}] {_history_commandline()}"

    afni_idx = None
    for i, ext in enumerate(extensions):
        if ext.get_code() == _NIFTI_ECODE_AFNI:
            afni_idx = i
            break

    if afni_idx is None:
        # No AFNI extension yet — create a minimal one carrying just the note.
        set_afni_atr(header, "HISTORY_NOTE", entry, ni_type="String")
        return

    xml = extensions[afni_idx].content.decode("utf-8", errors="replace")
    m = re.search(
        r'(atr_name="HISTORY_NOTE"\s*>\s*\n)\s*"([^"]*)"',
        xml,
        re.DOTALL,
    )
    if m:
        # AFNI separates history entries with a real newline, stored as the NIML
        # entity &#x0a;; the entry itself is NIML-escaped so any quotes/newlines
        # in it stay well-formed (matches how 3drefit rewrites HISTORY_NOTE).
        new_history = m.group(2) + "&#x0a;" + _niml_escape_string(entry)
        xml = xml[: m.start(2)] + new_history + xml[m.end(2) :]
        extensions[afni_idx] = nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, xml.encode("utf-8"))
    else:
        set_afni_atr(header, "HISTORY_NOTE", entry, ni_type="String")


# AFNI's space_name -> generic_space table (from AFNI_atlas_spaces.niml, the
# file AFNI itself reads). Only the *generic* space decides the NIfTI xform
# code, so every flavour of MNI collapses to "MNI" and every flavour of
# Talairach to "TLRC". A name that isn't listed is a template AFNI doesn't know,
# which space_to_nifti_code maps to TEMPLATE_OTHER.
_AFNI_GENERIC_SPACE: dict[str, str] = {
    "ORIG": "ORIG",
    "ACPC": "ACPC",
    "TT_N27": "TLRC",
    "TT_avg": "TLRC",
    "TLRC": "TLRC",
    "MNI_152": "MNI",
    "MNI": "MNI",
    "MNI_ANAT": "MNI_ANAT",
    "MNIa": "MNI_ANAT",
    "MNI_SPM2": "MNI",
    "MNI_FSL": "MNI",
    "MNI_OTHER": "MNI",
    "HaskinsPeds": "HaskinsPeds",
    "MNI_2009c_asym": "MNI",
    "MNI_N27": "MNI",
}


def space_to_nifti_code(space: str | None) -> int:
    """AFNI template-space name -> NIfTI sform/qform code.

    Port of ``thd_niftiwrite.c:space_to_NIFTI_code``: ORIG/ACPC -> 1
    (scanner-anat), TLRC -> 3, MNI -> 4, any other named template -> 5
    (TEMPLATE_OTHER). MNI_ANAT is deliberately 5 there, not 2 or 4.
    """
    if not space:
        return _NIFTI_XFORM_SCANNER_ANAT
    generic = _AFNI_GENERIC_SPACE.get(space, space)
    if generic == "TLRC":
        return _NIFTI_XFORM_TALAIRACH
    if generic == "MNI":
        return _NIFTI_XFORM_MNI_152
    if generic in ("ORIG", "ACPC"):
        return _NIFTI_XFORM_SCANNER_ANAT
    return _NIFTI_XFORM_TEMPLATE_OTHER


def nifti_code_to_space(code: int) -> str | None:
    """NIfTI sform/qform code -> AFNI space name, or None when ambiguous.

    Port of ``thd_niftiread.c:NIFTI_code_to_space``. Code 5 says "some
    template" without saying which, so it gets no name back.
    """
    if code == _NIFTI_XFORM_TALAIRACH:
        return "TLRC"
    if code == _NIFTI_XFORM_MNI_152:
        return "MNI"
    return None


def get_afni_space_info(header: Any) -> dict[str, str | int]:
    """Extract AFNI view code and template space from a NIfTI header.

    Returns a dict with:
        - ``view``: 0 (orig), 1 (acpc), or 2 (tlrc)
        - ``space``: e.g. "ORIG", "MNI_2009c_asym", "TLRC"

    If the header has no AFNI extension, returns ``{"view": 0, "space": "ORIG"}``.
    """
    import re

    result: dict[str, str | int] = {"view": 0, "space": "ORIG"}

    try:
        extensions = header.extensions
    except AttributeError:
        return result

    for ext in extensions:
        if ext.get_code() == _NIFTI_ECODE_AFNI:
            xml = ext.content.decode("utf-8", errors="replace")

            # SCENE_DATA — first value is the view code
            m = re.search(
                r'atr_name="SCENE_DATA"\s*>\s*\n\s*(\d+)',
                xml,
            )
            if m:
                result["view"] = int(m.group(1))

            # TEMPLATE_SPACE
            m = re.search(
                r'atr_name="TEMPLATE_SPACE"\s*>\s*\n\s*"([^"]*)"',
                xml,
            )
            if m:
                result["space"] = m.group(1)

            break

    return result


def set_afni_space_info(
    header: Any,
    view: int,
    space: str,
) -> None:
    """Set AFNI view code and template space in a NIfTI header's extension.

    Args:
        header: nibabel NIfTI header
        view: 0 (orig), 1 (acpc), or 2 (tlrc)
        space: Template space string, e.g. "ORIG", "MNI_2009c_asym"

    TEMPLATE_SPACE is *created* when the extension doesn't carry one (a header
    built from scratch has no space attribute at all, and a regex replace on a
    missing attribute is a silent no-op). SCENE_DATA's view slot is only
    rewritten where it already exists: for a NIfTI file AFNI takes the view from
    the s/qform code, and inventing the rest of SCENE_DATA would also invent a
    dataset type this function has no way to know.
    """
    import re

    try:
        import nibabel as nib

        extensions = header.extensions
    except AttributeError:
        return

    for i, ext in enumerate(extensions):
        if ext.get_code() == _NIFTI_ECODE_AFNI:
            xml = ext.content.decode("utf-8", errors="replace")

            # Update SCENE_DATA — replace first integer
            xml = re.sub(
                r'(atr_name="SCENE_DATA"\s*>\s*\n\s*)\d+',
                rf"\g<1>{view}",
                xml,
            )

            # Update TEMPLATE_SPACE
            xml, n_space = re.subn(
                r'(atr_name="TEMPLATE_SPACE"\s*>\s*\n\s*)"[^"]*"',
                rf'\1"{space}"',
                xml,
            )

            new_ext = nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, xml.encode("utf-8"))
            extensions[i] = new_ext
            if not n_space:
                set_afni_atr(header, "TEMPLATE_SPACE", space, ni_type="String")
            return

    # No AFNI extension yet — set_afni_atr makes a minimal one.
    set_afni_atr(header, "TEMPLATE_SPACE", space, ni_type="String")


def _resolve_space_codes(header: Any) -> tuple[int, int]:
    """Reconcile the NIfTI s/qform codes with the AFNI extension's space.

    For a NIfTI dataset AFNI reads the +orig/+tlrc VIEW from the s/qform code
    (``thd_niftiread.c:NIFTI_code_to_view``), never from the extension; the
    extension's TEMPLATE_SPACE only *names* the space, and is consulted for the
    view solely when the code is 2. So the two halves of ``3drefit -space MNI
    -view tlrc`` live in different places, and a file that inherits one without
    the other is half-converted: an extension saying MNI_2009c_asym over a code
    saying scanner-anat loads as +orig, and AFNI then refuses to combine it with
    a genuine +tlrc dataset. Bug of record: -do_mni output warped correctly into
    MNI but every stage10/stage12 file came back +orig.

    Whichever half claims a template space wins, and the other is written to
    match. Returns ``(sform_code, qform_code)``, always equal — AFNI writes them
    that way too (thd_niftiwrite.c), for FSL's benefit.
    """
    if header is None:
        return _NIFTI_XFORM_SCANNER_ANAT, _NIFTI_XFORM_SCANNER_ANAT

    code = int(header["sform_code"]) or int(header["qform_code"])

    space = str(get_afni_space_info(header).get("space") or "")
    ext_code = space_to_nifti_code(space)

    if ext_code > _NIFTI_XFORM_ALIGNED_ANAT:
        # The extension names a template. It is the more specific of the two
        # (MNI_2009c_asym vs "code 4"), so it sets the code.
        code = ext_code
    elif code > _NIFTI_XFORM_ALIGNED_ANAT:
        # The code says template but the extension never said which — a bucket
        # built on a fresh header, or one whose attributes were dropped. Name it.
        named = nifti_code_to_space(code)
        if named is not None:
            set_afni_space_info(header, view=2, space=named)

    code = code or _NIFTI_XFORM_SCANNER_ANAT
    return code, code


def set_afni_func_type(header: Any, func_code: int = 11) -> None:
    """Set AFNI SCENE_DATA[1] (func type) and TYPESTRING in a NIfTI AFNI extension.

    Call this after inheriting a header from an EPI source when the output is a
    stats/parameter bucket — the EPI source has epan/3DIM_HEAD_ANAT, but GLM
    outputs should be fbuc/3DIM_HEAD_FUNC.

    Parameters
    ----------
    header : nibabel NIfTI header with an AFNI extension (ecode=4)
    func_code : int
        11 = FUNC_BUCK_TYPE (fbuc) — stat buckets (Rbuck, Rvar, etc.)
         2 = ANAT_EPI_TYPE  (epan) — EPI timeseries (restore if needed)
    """
    import re

    type_str = "3DIM_HEAD_FUNC" if func_code >= 10 else "3DIM_HEAD_ANAT"

    try:
        import nibabel as nib

        extensions = header.extensions
    except AttributeError:
        return

    for i, ext in enumerate(extensions):
        if ext.get_code() == _NIFTI_ECODE_AFNI:
            xml = ext.content.decode("utf-8", errors="replace")

            # Update SCENE_DATA[1] (second integer, one per line in NIfTI XML)
            xml = re.sub(
                r'(atr_name="SCENE_DATA"[^>]*>\s*\n\s*\d+\s*\n\s*)\d+',
                rf"\g<1>{func_code}",
                xml,
            )

            # Update TYPESTRING
            xml = re.sub(
                r'(atr_name="TYPESTRING"\s*>\s*\n\s*)"[^"]*"',
                rf'\1"{type_str}"',
                xml,
            )

            extensions[i] = nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, xml.encode("utf-8"))
            break


def _update_afni_extension(
    header: Any,
    data_shape: tuple[int, ...],
    data_dtype: np.dtype,
) -> None:
    """Update the AFNI NIfTI extension (ecode=4) in a header, if present.

    Updates:
        - self_idcode / IDCODE_STRING → new unique ID
        - IDCODE_DATE → current timestamp
        - NIfTI_nums → matches actual data shape/dtype
        - HISTORY_NOTE → appends fastfuncstuff provenance
        - BRICK_STATS / BRICK_STATSYM / BRICK_LABS → trimmed if volume count changed
        - ORIGIN / DELTA / IJK_TO_DICOM[_REAL] / … → dropped, so the sform we
          write is the only geometry (the extension's copy describes the input
          grid, which a crop or regrid has already invalidated)
    """
    import re
    from datetime import datetime

    try:
        extensions = header.extensions
    except AttributeError:
        return

    # Find AFNI extension
    afni_idx = None
    afni_xml = None
    for i, ext in enumerate(extensions):
        if ext.get_code() == _NIFTI_ECODE_AFNI:
            afni_idx = i
            afni_xml = ext.content.decode("utf-8", errors="replace")
            break

    if afni_idx is None or afni_xml is None:
        return  # No AFNI extension to update

    new_id = _generate_afni_idcode()
    now_str = datetime.now().strftime("%a %b %d %H:%M:%S %Y")

    # Build NIfTI_nums: "nx,ny,nz,nt,nu,datatype"
    nx = data_shape[0] if len(data_shape) >= 1 else 1
    ny = data_shape[1] if len(data_shape) >= 2 else 1
    nz = data_shape[2] if len(data_shape) >= 3 else 1
    nt = data_shape[3] if len(data_shape) >= 4 else 1
    nu = data_shape[4] if len(data_shape) >= 5 else 1
    dtype_code = _NP_DTYPE_TO_NIFTI_CODE.get(str(data_dtype), 16)
    new_nums = f"{nx},{ny},{nz},{nt},{nu},{dtype_code}"

    # --- Update self_idcode in the group header ---
    afni_xml = re.sub(
        r'self_idcode="[^"]*"',
        f'self_idcode="{new_id}"',
        afni_xml,
    )

    # --- Update NIfTI_nums ---
    afni_xml = re.sub(
        r'NIfTI_nums="[^"]*"',
        f'NIfTI_nums="{new_nums}"',
        afni_xml,
    )

    # --- Update IDCODE_STRING ---
    afni_xml = re.sub(
        r'(atr_name="IDCODE_STRING"\s*>\s*\n)\s*"[^"]*"',
        rf'\1 "{new_id}"',
        afni_xml,
    )

    # --- Update IDCODE_DATE ---
    afni_xml = re.sub(
        r'(atr_name="IDCODE_DATE"\s*>\s*\n)\s*"[^"]*"',
        rf'\1 "{now_str}"',
        afni_xml,
    )

    # HISTORY_NOTE is handled separately by _append_history_note, which runs
    # unconditionally (even for plain-NIfTI inputs with no AFNI extension) so
    # every ffs_* output carries provenance the way native AFNI tools do.

    # --- Update DATASET_RANK[1] (sub-brick count) ---
    # DATASET_RANK is stored as 8 ints: [3, n_sub_briks, 0, 0, 0, 0, 0, 0].
    # Index 1 must match nt (the new volume count); mismatches cause AFNI's
    # "NBL does not match nim" error when 3drefit tries to relabel a bucket
    # whose header was copied from a shorter time-series file.
    n_bricks = nt if nt > 1 else nu
    afni_xml = re.sub(
        r'(atr_name="DATASET_RANK"[^>]*>\s*\n\s*\d+\s+)(\d+)',
        rf"\g<1>{n_bricks}",
        afni_xml,
    )

    # --- Update TAXIS_NUMS[0] (number of time steps / sub-bricks) ---
    # TAXIS_NUMS[0] is the field AFNI's nifti_image_write_engine uses to validate
    # brick count during write ("NBL == TAXIS_NUMS[0]").  When the header is
    # copied from an fMRI run file this will be the run length (e.g. 268); it
    # must be updated to the new brick count or the write fails with
    # "NBL does not match nim".  The remaining TAXIS_NUMS fields (nt_type,
    # datum type, offsets) are left unchanged.
    afni_xml = re.sub(
        r'(atr_name="TAXIS_NUMS"[^>]*>\s*\n\s*)(\d+)',
        rf"\g<1>{n_bricks}",
        afni_xml,
    )

    # --- Trim per-brick attributes when volume count changed ---
    # BRICK_STATS/STATSYM/LABS/TYPES all have one entry per sub-brick and are
    # stale after a volume-count change.  Remove them; AFNI/3drefit regenerates
    # them from -substatpar / -relabel_all.
    for atr_name in (
        "BRICK_STATS",
        "BRICK_STATSYM",
        "BRICK_LABS",
        "BRICK_TYPES",
        "BRICK_FLOAT_FACS",
    ):
        afni_xml = re.sub(
            rf'<AFNI_atr\s[^>]*atr_name="{atr_name}"[^>]*>.*?</AFNI_atr>\s*',
            "",
            afni_xml,
            flags=re.DOTALL,
        )

    # --- Drop the geometry attributes ---
    # These describe the *input* grid and we have no guarantee the output shares
    # it (autobox crops, resample regrids, warps land on a master).  Since we
    # update NIfTI_nums, AFNI considers the extension consistent and applies
    # them over the sform -- so a stale IJK_TO_DICOM_REAL silently moves the
    # dataset by the crop offset on any oblique-aware operation (3dWarp
    # -deoblique, alignment, the GUI).  Bug of record: ffs_util_autobox output
    # deobliqued ~37 mm away from its own input.
    #
    # Removing them rather than rewriting them: with no geometry in the
    # extension AFNI derives all of it from the sform we just wrote, which is
    # by construction the grid the data is on -- exactly what a plain-NIfTI
    # input (no extension at all) already does correctly.
    for atr_name in (
        "ORIGIN",
        "DELTA",
        "ORIENT_SPECIFIC",
        "IJK_TO_DICOM",
        "IJK_TO_DICOM_REAL",
        "DATASET_DIMENSIONS",
    ):
        afni_xml = re.sub(
            rf'<AFNI_atr\s[^>]*atr_name="{atr_name}"[^>]*>.*?</AFNI_atr>\s*',
            "",
            afni_xml,
            flags=re.DOTALL,
        )

    # Write back the updated extension
    import nibabel as nib

    new_ext = nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, afni_xml.encode("utf-8"))
    extensions[afni_idx] = new_ext


def mark_slice_time_corrected(header: Any, tzero: float) -> None:
    """Record, as ``3dTshift`` does, that every slice now sits at ``tzero``.

    Per-slice offsets are dropped and the time origin becomes ``tzero``:
    NIfTI ``toffset`` plus a cleared ``slice_code``/``slice_duration``, and in
    the AFNI extension ``TAXIS_FLOATS[0]`` (ttorg) = ``tzero``,
    ``TAXIS_NUMS[1]`` (nsl) = 0, no ``TAXIS_OFFSETS``.  AFNI maps ``toffset``
    and ttorg onto each other, so both 3dinfo and a downstream GLM can read
    the within-TR sample time back off the file.
    """
    header["toffset"] = float(tzero)
    header["slice_code"] = 0
    header["slice_duration"] = 0.0
    header["slice_start"] = 0
    header["slice_end"] = 0
    try:
        extensions = header.extensions
    except AttributeError:
        return
    for i, ext in enumerate(extensions):
        if ext.get_code() != _NIFTI_ECODE_AFNI:
            continue
        xml = ext.get_content().decode("utf-8", errors="replace")
        xml = re.sub(
            r'<AFNI_atr\s[^>]*atr_name="TAXIS_OFFSETS"[^>]*>.*?</AFNI_atr>\s*',
            "",
            xml,
            flags=re.DOTALL,
        )
        xml = re.sub(r'(atr_name="TAXIS_NUMS"[^>]*>\s*\S+\s+)(\S+)', r"\g<1>0", xml, count=1)
        xml = re.sub(
            r'(atr_name="TAXIS_FLOATS"[^>]*>\s*)(\S+)', rf"\g<1>{float(tzero):g}", xml, count=1
        )
        import nibabel as nib

        extensions[i] = nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, xml.encode("utf-8"))


def _set_afni_brick_labels(header: Any, labels: list[str]) -> None:
    """Set per-sub-brick labels (BRICK_LABS) so AFNI viewers show them.

    NIfTI has no native sub-brick labels; AFNI stores them in its NIfTI
    extension (ecode=4) as a ``~``-separated ``BRICK_LABS`` attribute. This
    injects/replaces that attribute, reusing an existing AFNI extension when the
    input had one, or creating a minimal one (matching what AFNI itself writes)
    for a plain NIfTI input. Call *after* :func:`_update_afni_extension`, which
    strips any stale BRICK_LABS first.
    """
    import re

    import nibabel as nib

    try:
        extensions = header.extensions
    except AttributeError:
        return

    labs = "~".join(labels)
    atr = (
        "<AFNI_atr\n"
        '  ni_type="String"\n'
        '  ni_dimen="1"\n'
        '  atr_name="BRICK_LABS" >\n'
        f' "{labs}"\n'
        "</AFNI_atr>\n"
    )

    afni_idx = None
    for i, ext in enumerate(extensions):
        if ext.get_code() == _NIFTI_ECODE_AFNI:
            afni_idx = i
            break

    if afni_idx is not None:
        xml = extensions[afni_idx].content.decode("utf-8", errors="replace")
        xml = re.sub(
            r'<AFNI_atr\s[^>]*atr_name="BRICK_LABS"[^>]*>.*?</AFNI_atr>\s*',
            "",
            xml,
            flags=re.DOTALL,
        )
        if "</AFNI_attributes>" in xml:
            xml = xml.replace("</AFNI_attributes>", atr + "</AFNI_attributes>", 1)
        else:
            xml = xml + atr
        extensions[afni_idx] = nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, xml.encode("utf-8"))
    else:
        idc = _generate_afni_idcode()
        payload = (
            "<?xml version='1.0' ?>\n"
            "<AFNI_attributes\n"
            f'  self_idcode="{idc}"\n'
            '  ni_form="ni_group" >\n'
            f"{atr}"
            "</AFNI_attributes>\n\x00"
        )
        extensions.append(nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, payload.encode("utf-8")))


# AFNI FUNC_*_TYPE codes for the statistical sub-brick prefixes accepted by
# ``3drefit -substatpar`` (afni/src/afni.h). Only the codes we can round-trip
# via _statsym_for (t/F/z) are exercised today; the rest are here so a caller
# passing e.g. "fict" gets the right BRICK_STATAUX code rather than a silent
# fallback.
_FUNC_TYPE_CODES: dict[str, int] = {
    "fico": 2,  # correlation coeff (3 params: dof, nfit, nort)
    "fitt": 3,  # Student t (1 param: dof)
    "fift": 4,  # F ratio (2 params: numdof, dendof)
    "fizt": 5,  # standard normal z (0 params)
    "fict": 6,  # chi-squared (1 param: dof)
    "fibt": 7,  # incomplete beta (2 params: a, b)
    "fibn": 8,  # binomial (2 params: ntrial, prob)
    "figt": 9,  # gamma (2 params: shape, scale)
    "fipt": 10,  # Poisson (1 param: mean)
}


def stat_type_to_stataux(
    stat_type: str,
    params: tuple[float, ...] | list[float],
) -> tuple[int, tuple[float, ...]]:
    """Map an AFNI stat prefix (``"fitt"``/``"fift"``/``"fizt"``/…) to the
    ``(code, params)`` pair :func:`save_nifti`'s ``brick_stataux`` expects.

    This is the in-script equivalent of ``3drefit -substatpar <idx> <type> …``:
    callers that used to hold a string type (e.g. ``"fitt"``) and a DOF can now
    build the ``brick_stataux`` dict directly instead of shelling out.
    """
    key = stat_type.lower().lstrip("-")
    try:
        code = _FUNC_TYPE_CODES[key]
    except KeyError as err:
        raise ValueError(
            f"unknown AFNI stat type {stat_type!r}; expected one of {sorted(_FUNC_TYPE_CODES)}"
        ) from err
    return code, tuple(float(p) for p in params)


def stataux_to_stat_type(code: int) -> str | None:
    """``3 -> "fitt"``. The inverse of :func:`stat_type_to_stataux`'s first half.

    Readers get ``(code, params)`` out of ``BRICK_STATAUX`` and need the string
    prefix to hand to anything that converts a statistic to a p-value.
    ``None`` for a code this build does not name.
    """
    for name, value in _FUNC_TYPE_CODES.items():
        if value == code:
            return name
    return None


def _statsym_for(code: int, params: tuple[float, ...]) -> str:
    """Symbolic AFNI stat label for one sub-brick (``Correl(a,b,c)`` / ``Ttest(dof)``
    / ``Ftest(n,d)`` / ``Zscore()``). ``"none"`` for non-stat sub-bricks. Uses the
    distribution names + ``dist(p,…)`` form from AFNI's ``NI_stat_encode``
    (niml_stat.c); integer-valued params render without a trailing ``.0``."""
    if code == 2 and len(params) == 3:  # fico
        return f"Correl({int(params[0])},{int(params[1])},{int(params[2])})"
    if code == 3 and len(params) == 1:  # fitt
        return f"Ttest({int(params[0])})"
    if code == 4 and len(params) == 2:  # fift
        return f"Ftest({int(params[0])},{int(params[1])})"
    if code == 5:  # fizt
        return "Zscore()"
    if code == 6 and len(params) == 1:  # fict
        return f"Chisq({int(params[0])})"
    return "none"


def _set_afni_brick_stataux(
    header: Any,
    stataux: dict[int, tuple[int, tuple[float, ...]]],
    n_sub: int,
) -> None:
    """Tag sub-bricks as statistics (``BRICK_STATAUX`` + ``BRICK_STATSYM``) so AFNI
    can threshold them and compute FDR. ``stataux`` maps ``sub_brick_index ->
    (afni_stat_code, params)`` (e.g. ``{1: (3, (dof,))}`` for a t-stat). Mirrors
    :func:`_set_afni_brick_labels`: reuses an existing AFNI extension or creates a
    minimal one, replacing any stale STATAUX/STATSYM."""
    import re

    import nibabel as nib

    try:
        extensions = header.extensions
    except AttributeError:
        return

    stataux_floats: list[float] = []
    for idx in sorted(stataux):
        code, params = stataux[idx]
        stataux_floats.extend([float(idx), float(code), float(len(params))])
        stataux_floats.extend(float(p) for p in params)
    syms = ";".join(_statsym_for(*stataux[i]) if i in stataux else "none" for i in range(n_sub))
    aux_body = " " + "\n ".join(f"{v:g}" for v in stataux_floats)
    atr = (
        "<AFNI_atr\n"
        '  ni_type="float"\n'
        f'  ni_dimen="{len(stataux_floats)}"\n'
        '  atr_name="BRICK_STATAUX" >\n'
        f"{aux_body}\n"
        "</AFNI_atr>\n"
        "<AFNI_atr\n"
        '  ni_type="String"\n'
        '  ni_dimen="1"\n'
        '  atr_name="BRICK_STATSYM" >\n'
        f' "{syms}"\n'
        "</AFNI_atr>\n"
    )

    afni_idx = None
    for i, ext in enumerate(extensions):
        if ext.get_code() == _NIFTI_ECODE_AFNI:
            afni_idx = i
            break
    if afni_idx is not None:
        xml = extensions[afni_idx].content.decode("utf-8", errors="replace")
        for name in ("BRICK_STATAUX", "BRICK_STATSYM"):
            xml = re.sub(
                rf'<AFNI_atr\s[^>]*atr_name="{name}"[^>]*>.*?</AFNI_atr>\s*',
                "",
                xml,
                flags=re.DOTALL,
            )
        if "</AFNI_attributes>" in xml:
            xml = xml.replace("</AFNI_attributes>", atr + "</AFNI_attributes>", 1)
        else:
            xml = xml + atr
        extensions[afni_idx] = nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, xml.encode("utf-8"))
    else:
        idc = _generate_afni_idcode()
        payload = (
            "<?xml version='1.0' ?>\n"
            "<AFNI_attributes\n"
            f'  self_idcode="{idc}"\n'
            '  ni_form="ni_group" >\n'
            f"{atr}"
            "</AFNI_attributes>\n\x00"
        )
        extensions.append(nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, payload.encode("utf-8")))


def _niml_escape_string(cn: str) -> str:
    """Escape a string the way AFNI's ``NI_quotize_string`` does for storage in a
    NIML/XML String attribute inside the NIfTI extension: XML entities for
    ``& < > " '`` and hex refs for CR/LF (afni/src/niml/niml_util.c). This is
    the encoding AFNI itself writes to ``.nii`` extensions — matching it means
    multi-line/quoted values (ClustSim NIML tables, history lines) round-trip
    through AFNI's reader intact. Returns the inner text only; the caller adds
    the surrounding quotes."""
    escapes = {
        "&": "&amp;",  # must map '&' too, but per-char switch avoids double-encode
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&apos;",
        "\r": "&#x0d;",
        "\n": "&#x0a;",
    }
    return "".join(escapes.get(ch, ch) for ch in cn)


def copy_afni_history(source_header: Any, dest_header: Any) -> None:
    """Give ``dest_header`` the ``HISTORY_NOTE`` of ``source_header`` (or none).

    In-script ``tross_Copy_History``: a resampler that takes its AFNI extension
    from the grid master must still carry the history of the data it resampled,
    which is what 3dNwarpApply does. The element moves verbatim, so its NIML
    escaping is never decoded and re-encoded.
    """
    import nibabel as nib

    def _afni_xml(header: Any) -> tuple[int | None, str]:
        for i, ext in enumerate(getattr(header, "extensions", None) or []):
            if ext.get_code() == _NIFTI_ECODE_AFNI:
                return i, ext.content.decode("utf-8", errors="replace")
        return None, ""

    dest_idx, dest_xml = _afni_xml(dest_header)
    if dest_idx is None:
        return
    pattern = r'<AFNI_atr\s[^>]*atr_name="HISTORY_NOTE"[^>]*>.*?</AFNI_atr>\s*'
    m = re.search(pattern, _afni_xml(source_header)[1], flags=re.DOTALL)
    xml = re.sub(pattern, "", dest_xml, flags=re.DOTALL)
    if m:
        if "</AFNI_attributes>" in xml:
            xml = xml.replace("</AFNI_attributes>", m.group(0) + "</AFNI_attributes>", 1)
        else:
            xml = xml + m.group(0)
    dest_header.extensions[dest_idx] = nib.nifti1.Nifti1Extension(
        _NIFTI_ECODE_AFNI, xml.encode("utf-8")
    )


def set_afni_atr(
    header: Any,
    name: str,
    value: str,
    ni_type: str = "String",
) -> None:
    """Inject/replace an arbitrary AFNI attribute in the NIfTI extension (ecode=4).

    In-script equivalent of ``3drefit -atrstring <name> '<value>'``. Used for
    attributes with no dedicated helper — e.g. the ``AFNI_CLUSTSIM_*`` cluster
    tables that ClustSim injects. ``ni_type="String"`` wraps the value in quotes
    (AFNI's string form); pass ``ni_type="float"``/``"int"`` for numeric bodies,
    where *value* is the already-formatted whitespace-separated body.

    Reuses an existing AFNI extension or creates a minimal one, mirroring
    :func:`_set_afni_brick_labels`.
    """
    import nibabel as nib

    try:
        extensions = header.extensions
    except AttributeError:
        return

    if ni_type == "String":
        body = f' "{_niml_escape_string(value)}"\n'
        ni_dimen = "1"
    else:
        body = f" {value}\n"
        ni_dimen = str(len(value.split()))
    atr = (
        "<AFNI_atr\n"
        f'  ni_type="{ni_type}"\n'
        f'  ni_dimen="{ni_dimen}"\n'
        f'  atr_name="{name}" >\n'
        f"{body}"
        "</AFNI_atr>\n"
    )

    afni_idx = None
    for i, ext in enumerate(extensions):
        if ext.get_code() == _NIFTI_ECODE_AFNI:
            afni_idx = i
            break

    if afni_idx is not None:
        xml = extensions[afni_idx].content.decode("utf-8", errors="replace")
        xml = re.sub(
            rf'<AFNI_atr\s[^>]*atr_name="{re.escape(name)}"[^>]*>.*?</AFNI_atr>\s*',
            "",
            xml,
            flags=re.DOTALL,
        )
        if "</AFNI_attributes>" in xml:
            xml = xml.replace("</AFNI_attributes>", atr + "</AFNI_attributes>", 1)
        else:
            xml = xml + atr
        extensions[afni_idx] = nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, xml.encode("utf-8"))
    else:
        idc = _generate_afni_idcode()
        payload = (
            "<?xml version='1.0' ?>\n"
            "<AFNI_attributes\n"
            f'  self_idcode="{idc}"\n'
            '  ni_form="ni_group" >\n'
            f"{atr}"
            "</AFNI_attributes>\n\x00"
        )
        extensions.append(nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, payload.encode("utf-8")))


def iter_afni_atrs(header: Any) -> list[tuple[str, str]]:
    """``[(atr_name, raw <AFNI_atr> block)]`` from a NIfTI's AFNI extension.

    The raw block is returned verbatim so it can be re-emitted without knowing
    its type or re-escaping its body.
    """
    try:
        extensions = header.extensions or []
    except AttributeError:
        return []
    for ext in extensions:
        if ext.get_code() != _NIFTI_ECODE_AFNI:
            continue
        xml = ext.content.decode("utf-8", errors="replace")
        out = []
        for m in re.finditer(r"<AFNI_atr\s[^>]*>.*?</AFNI_atr>", xml, flags=re.DOTALL):
            block = m.group(0)
            nm = re.search(r'atr_name="([^"]*)"', block)
            if nm:
                out.append((nm.group(1), block))
        return out
    return []


def carry_afni_atrs(src_header: Any, dst_header: Any, skip: set[str]) -> list[str]:
    """Copy AFNI attributes from one header to another, except those in *skip*.

    For tools that rebuild a stats bucket: they own the sub-brick metadata they
    recompute (BRICK_LABS and friends), but everything else in the extension --
    the ``AFNI_CLUSTSIM_*`` cluster tables above all -- belongs to the dataset,
    not to the rewrite, and silently dropping it is how a cluster-corrected
    bucket stops being cluster-corrected. Returns the names carried over.
    """
    import nibabel as nib

    blocks = [(n, b) for n, b in iter_afni_atrs(src_header) if n not in skip]
    if not blocks:
        return []
    try:
        extensions = dst_header.extensions
    except AttributeError:
        return []
    for i, ext in enumerate(extensions):
        if ext.get_code() != _NIFTI_ECODE_AFNI:
            continue
        xml = ext.content.decode("utf-8", errors="replace")
        add = "".join(b if b.endswith("\n") else b + "\n" for _n, b in blocks)
        if "</AFNI_attributes>" in xml:
            xml = xml.replace("</AFNI_attributes>", add + "</AFNI_attributes>", 1)
        else:
            xml += add
        extensions[i] = nib.nifti1.Nifti1Extension(_NIFTI_ECODE_AFNI, xml.encode("utf-8"))
        return [n for n, _b in blocks]
    return []


class _ChunkedFileWriter(io.IOBase):
    """Wrap a binary file so each ``write`` is split into <=1 GiB pieces.

    Some Python builds / filesystems reject a single ``write()`` larger than 2 GiB with
    ``OSError(EINVAL)``. nibabel writes a NIfTI one array-slice at a time, and a slice of
    a 5-D per-frame warp ``(nx·ny·nz·T·3)`` can exceed 2 GiB (e.g. 160·160·114·225·4 ≈
    2.6 GiB), which crashes the save. Chunking sidesteps it. Subclasses ``io.IOBase`` so
    nibabel accepts it as a real file object, delegating seek/tell to the wrapped file
    (it seeks between the header and voxel data within the one file).
    """

    _CHUNK = 1 << 30  # 1 GiB, comfortably under the 2 GiB single-write limit

    def __init__(self, fobj):
        super().__init__()
        self._f = fobj

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def write(self, b) -> int:
        mv = memoryview(b).cast("B")
        for i in range(0, len(mv), self._CHUNK):
            self._f.write(mv[i : i + self._CHUNK])
        return len(mv)

    def read(self, size: int = -1):
        return self._f.read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._f.seek(offset, whence)

    def tell(self) -> int:
        return self._f.tell()

    def flush(self) -> None:
        try:
            self._f.flush()
        except (ValueError, OSError):
            pass


def _to_file_order(data: np.ndarray, n_threads: int | None = None) -> np.ndarray:
    """Return *data* in F (file) order, reordering with threads if needed.

    NIfTI is written x-fastest, so a C-order array — which is what unflattening
    a ``(n_voxels, t)`` result to 4D gives you — forces nibabel into the same
    single-threaded strided pass that dominates loading. Measured on a 0.69 GB
    array: 5.96 s to write C-order vs 0.51 s once it is F-contiguous. Doing the
    reorder ourselves, in parallel, buys most of that back.

    Falls through unchanged when the array is already F-order or when the extra
    copy would not comfortably fit in RAM (nibabel's own path writes in slabs,
    so it is slow but never blows up).
    """
    if data.ndim < 2 or data.flags["F_CONTIGUOUS"]:
        return data

    from fastfuncstuff.memory import get_available_memory

    if data.nbytes > get_available_memory(torch.device("cpu")):
        return data

    out = np.empty(data.shape, dtype=data.dtype, order="F")
    fill_layout(out, data, n_threads=n_threads)
    return out


def fill_layout(
    dst: np.ndarray,
    src: np.ndarray,
    *,
    scale: float | None = None,
    clip_min: float | None = None,
    n_threads: int | None = None,
) -> None:
    """``dst[...] = max(scale * src, clip_min)`` across threads, whatever the two layouts.

    The transposing copy :func:`_to_file_order` does, made available to callers that
    would otherwise scale or clip into a C-order temporary first and then pay for the
    reorder on top: building the result straight into an F-order ``dst`` is one copy,
    not two.
    """
    if n_threads is None:
        n_cpu, _ = resolve_cpu_threads()
        n_threads = min(8, max(1, n_cpu))

    def _fill(d: np.ndarray, s: np.ndarray) -> None:
        if scale is None and clip_min is None:
            np.copyto(d, s)
            return
        if scale is not None:
            np.multiply(s, scale, out=d, casting="unsafe")
            s = d
        if clip_min is not None:
            np.maximum(s, clip_min, out=d, casting="unsafe")

    if n_threads <= 1 or src.ndim < 1:
        _fill(dst, src)
        return
    # Any single axis gives the workers disjoint blocks in both layouts; the
    # longest one keeps them all busy.
    axis = int(np.argmax(src.shape))
    bounds = np.linspace(0, src.shape[axis], n_threads + 1).astype(int)

    def _copy_block(k: int) -> None:
        sl = [slice(None)] * src.ndim
        sl[axis] = slice(int(bounds[k]), int(bounds[k + 1]))
        _fill(dst[tuple(sl)], src[tuple(sl)])

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        list(pool.map(_copy_block, range(n_threads)))


class _StreamWriter(_ChunkedFileWriter):
    """A write-only, forward-only sink for nibabel: a compressor's stdin or a gzip stream.

    nibabel asks to seek to the start and then to the voxel offset. Seeking to where we
    already are succeeds; anything else raises ``OSError``, and nibabel's ``seek_tell``
    answers that by writing zeros up to the offset, which is what a seek would have left
    in the file.
    """

    def __init__(self, fobj):
        super().__init__(fobj)
        self._pos = 0

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def write(self, b) -> int:
        mv = memoryview(b).cast("B")
        done = 0
        while done < len(mv):
            # A raw pipe may take less than it was given, and returns the count.
            n = self._f.write(mv[done : done + self._CHUNK])
            done += len(mv[done : done + self._CHUNK]) if n is None else n
        self._pos += done
        return done

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0 and offset == self._pos:
            return self._pos
        raise OSError("forward-only stream")

    def tell(self) -> int:
        return self._pos


def _file_order_blocks(data: np.ndarray, block_bytes: int = 256 * 2**20):
    """``data``'s voxels in file (x-fastest) order, as 1-D blocks of about ``block_bytes``.

    Reordering a C-order volume whole held a second copy of it through every write; a
    block at a time costs the same work, and the compressor starts on the first block
    while the next is being turned.
    """
    if data.flags["F_CONTIGUOUS"]:
        yield data.ravel(order="F")
        return
    # Walk in from the slowest axis until one step along it fits in a block.
    axis = data.ndim - 1
    step = data.nbytes // max(1, data.shape[axis])
    while axis > 0 and step > block_bytes:
        axis -= 1
        step //= max(1, data.shape[axis])
    n = max(1, block_bytes // max(1, step))
    for slower in np.ndindex(*data.shape[:axis:-1]):  # slowest axis outermost
        part = data[(..., *slower[::-1])]
        for lo in range(0, part.shape[axis], n):
            src = part[..., lo : lo + n]
            out = np.empty(src.shape, dtype=data.dtype, order="F")
            fill_layout(out, src)
            yield out.ravel(order="F")


def _write_nifti_without_copying(img, fileobj) -> bool:
    """Write ``img`` as nibabel would, but hand it the voxels' own memory. False if unsafe.

    nibabel writes each slice along the last axis with ``slice.tobytes()``. For a
    (160, 160, 114, 100, 3) warp that is three 1.2 GB allocations and copies, and 2.1 s of
    a 4.4 s write, to produce bytes the array already holds in that order. An array in
    another order is turned a block at a time (:func:`_file_order_blocks`). Only one
    stored as its own dtype with no scaling qualifies; anything else returns False before
    touching ``fileobj``, and nibabel writes it. The header still comes from nibabel, and
    ``TestZeroCopyWrites`` holds the output to ``nib.save``'s bytes.
    """
    from nibabel.arraywriters import get_slope_inter, make_array_writer
    from nibabel.volumeutils import seek_tell

    data = img.dataobj
    # An alias such as dtype="compat" only becomes a real dtype inside nibabel's writer.
    if (
        getattr(img, "_dtype_alias", None) is not None
        or not isinstance(data, np.ndarray)
        or data.ndim < 1
        or data.dtype.kind not in "fiu"
        or data.dtype != img.get_data_dtype()
    ):
        return False
    img.update_header()
    hdr = img.header.copy()
    # The same two fields, the same way, that nibabel's to_file_map decides this from.
    slope = hdr["scl_slope"].item() if hdr.has_data_slope else np.nan
    inter = hdr["scl_inter"].item() if hdr.has_data_intercept else np.nan
    if not np.all(np.isnan((slope, inter))):
        return False
    writer = make_array_writer(
        data, hdr.get_data_dtype(), hdr.has_data_slope, hdr.has_data_intercept
    )
    slope, inter = get_slope_inter(writer)
    if slope != 1 or inter != 0:
        return False
    hdr.set_slope_inter(slope, inter)
    hdr.write_to(fileobj)
    seek_tell(fileobj, hdr.get_data_offset(), write0=True)
    # One-dimensional blocks: memoryview can only cast a view contiguous in C order.
    for block in _file_order_blocks(data):
        fileobj.write(block)
    return True


def _in_file_order(img):
    """``img`` holding its voxels in file order, for the writes nibabel does itself: from
    any other layout it makes one single-threaded strided pass."""
    data = img.dataobj
    if not isinstance(data, np.ndarray) or data.flags["F_CONTIGUOUS"]:
        return img
    return type(img)(_to_file_order(data), img.affine, header=img.header)


def _write_image_to_stream(img, sink, name: str) -> None:
    """Write a NIfTI to the forward-only ``sink``, with nibabel in charge of the header."""
    from nibabel.fileholders import FileHolder

    wrapped = _StreamWriter(sink)
    if not _write_nifti_without_copying(img, wrapped):
        img = _in_file_order(img)
        img.to_file_map({k: FileHolder(filename=name, fileobj=wrapped) for k in img.file_map})


def _stream_image_through(img, cmd: list[str], dst: Path) -> None:
    """Run ``img`` through a compressor reading stdin, with its stdout going to ``dst``."""
    with open(dst, "wb") as out, tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=out, stderr=err, bufsize=0)
        stdin = proc.stdin
        assert stdin is not None
        _grow_pipe(stdin)
        pipe_broke = False
        try:
            _write_image_to_stream(img, stdin, str(dst))
        except BrokenPipeError:
            pipe_broke = True
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            with contextlib.suppress(BrokenPipeError):
                stdin.close()
        returncode = proc.wait()
        if returncode != 0 or pipe_broke:
            err.seek(0)
            raise subprocess.CalledProcessError(returncode, cmd, stderr=err.read())


def _stream_zst(img, dst: Path) -> None:
    """Compress straight into ``dst.nii.zst``, with no uncompressed copy on the way.

    pzstd's independent frames are what make the file readable in parallel, so it goes
    first. The array is still in memory if it dies, so stock zstd can simply start over.
    """
    zstd = shutil.which("zstd")
    if zstd is None:
        raise RuntimeError(
            "zstd is not installed or not in PATH.  "
            "Install zstd to write .nii.zst files (e.g. apt install zstd)."
        )
    n_threads = max(1, resolve_cpu_threads()[0])
    level = f"-{_zstd_level()}"
    pzstd = shutil.which("pzstd")
    if pzstd is not None and n_threads > 1:
        with contextlib.suppress(subprocess.CalledProcessError, FileNotFoundError):
            _stream_image_through(img, [pzstd, "-q", level, "-p", str(n_threads), "-c"], dst)
            return
    try:
        _stream_image_through(img, [zstd, "-q", level, f"-T{n_threads}", "-c"], dst)
    except BaseException:
        # Half a dataset under the final name would read as a corrupt result later.
        dst.unlink(missing_ok=True)
        raise


def _stream_gz_through_isal(img, writer, dst: Path) -> None:
    try:
        with writer as gz:
            _write_image_to_stream(img, gz, str(dst))
    except BaseException:
        dst.unlink(missing_ok=True)
        raise


def _stream_gz_through_pigz(img, pigz: str, dst: Path) -> None:
    n_threads = max(1, resolve_cpu_threads()[0])
    try:
        _stream_image_through(img, [pigz, "-c", f"-{_gzip_level()}", "-p", str(n_threads)], dst)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise


def _nib_save_chunked(img, path: str) -> None:
    """``nib.save`` for an uncompressed ``.nii`` that survives >2 GiB single writes."""
    from nibabel.fileholders import FileHolder

    with open(path, "w+b") as raw:
        wrapped = _ChunkedFileWriter(raw)
        if not _write_nifti_without_copying(img, wrapped):
            img = _in_file_order(img)
            img.to_file_map({k: FileHolder(filename=path, fileobj=wrapped) for k in img.file_map})


@functools.lru_cache(maxsize=8)
def _reference_geometry_cached(path: str, mtime_ns: int, size: int):
    """Affine + header of a reference image, keyed on its on-disk identity.

    Only the geometry is retained -- never the data array -- so an entry
    costs a few KB regardless of how big the reference file is.

    A ``.nii.zst`` reference is read header-only (with its extensions): the
    full decode cost 3.4 s on a 4.4 GB run against 7 ms, and a tool writing
    per-run outputs references every run once. ``.nii`` / ``.nii.gz`` are
    already lazy under nibabel. The three fields reset below are the ones
    nibabel resets once it has read a file's data, so the header matches what
    ``load_nifti(path).header`` would hand back.
    """
    if path.endswith(".nii.zst") and "[" not in path:
        from fastfuncstuff.io.dsetinfo import _read_nifti_header_with_ext

        header = _read_nifti_header_with_ext(Path(path))
        header["vox_offset"] = 0
        header["scl_slope"] = np.nan
        header["scl_inter"] = np.nan
        return header.get_best_affine(), header
    ref_img = load_nifti(path)
    return ref_img.affine, ref_img.header.copy()


def _reference_geometry(reference_img: str | Path) -> tuple[np.ndarray, Any]:
    """Affine + header from ``reference_img``, reading each file at most once.

    ``save_nifti`` is called once per output map, and every call used to
    re-read ``reference_img`` in full just to copy its affine and header.
    The near-universal caller pattern is ``reference_img=args.input[0]`` --
    a compressed 4-D input -- so a tool writing N maps paid N full
    decompressions of the same file.  Measured on a 1 GB ``.nii.zst``:
    1.80 s per call, i.e. 54 s of a 158 s ``ffs_fitbasis`` run spent
    re-reading one file 30 times, against 0.026 s for the write itself.

    Keyed on (resolved path, mtime_ns, size) so a reference rewritten
    mid-run is re-read rather than served stale.  Callers mutate what they
    get back (``set_data_shape``, extensions, brick labels), so both pieces
    are copied out of the cache on every call.
    """
    try:
        p = Path(reference_img)
        st = p.stat()
        affine, header = _reference_geometry_cached(str(p.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        # Unstattable (exotic path, race, permissions) -- fall back to the
        # uncached read rather than failing a write that used to work.
        ref_img = load_nifti(reference_img)
        return ref_img.affine, ref_img.header.copy()
    return affine.copy(), header.copy()


def save_nifti(
    data: np.ndarray,
    output_path: str | Path,
    reference_img: str | Path | None = None,
    affine: np.ndarray | None = None,
    tr: float | None = None,
    header: Any = None,
    brick_labels: list[str] | None = None,
    brick_stataux: dict[int, tuple[int, tuple[float, ...]]] | None = None,
    anonymize: bool = False,
):
    """Save data as a NIfTI file with efficient compression.

    Compression is chosen automatically from the *output_path* extension:

    * ``.nii``     — uncompressed (nibabel direct write)
    * ``.nii.gz``  — gzip via **pigz** (multicore) with gzip fallback
    * ``.nii.zst`` — zstandard via **zstd -T0** (multicore, fastest)

    Parameters
    ----------
    data : np.ndarray
        Data to save (3D or 4D array).
    output_path : str or Path
        Output file path (extension determines compression).
    reference_img : str or Path, optional
        Reference NIfTI file to copy affine/header from.
    affine : np.ndarray, optional
        4×4 affine transformation matrix.
        If None and no *reference_img*, uses identity.
    tr : float, optional
        Repetition time in seconds (for 4D data).
    header : nibabel header, optional
        NIfTI header to copy (preserves TR, xyzt_units, etc.).
        Overridden by *reference_img* if both are given.
    anonymize : bool
        Drop every header extension (the AFNI one carries the input's history,
        i.e. paths and user names) and blank descrip/aux_file/db_name, and write
        no history note -- AFNI's ``@djunct_anonymize``. For defaced outputs.
    """
    try:
        import nibabel as nib
    except ImportError as err:
        raise ImportError(
            "nibabel is required to save NIfTI files. Install with: pip install nibabel"
        ) from err

    # A PairedHeader exists only once its module is loaded, so this never pulls
    # torch into the torch-free save path.
    paired = sys.modules.get("fastfuncstuff.io.paired")
    if paired is not None and isinstance(header, paired.PairedHeader):
        header.save(
            data, output_path, tr=tr, brick_labels=brick_labels, brick_stataux=brick_stataux
        )
        return

    if str(output_path).lower().endswith(".gii"):
        # Surface output: GIfTI, carrying the input's mesh fingerprint and geometry
        # from the header (see io/gifti.py). There is no affine to keep.
        from fastfuncstuff.io.gifti import save_nifti_data_as_gifti

        if reference_img is not None:
            _, header = _reference_geometry(reference_img)
        save_nifti_data_as_gifti(output_path, data, header, brick_labels, brick_stataux, tr)
        return

    # A caller who nominated a reference file has said which dataset's geometry
    # governs; anything else may be writing a map it computed rather than a
    # dataset it read, and so may have no space to carry across. See
    # _SPACE_BY_GRID.
    inherit_space = reference_img is None

    # Get affine and header info
    if reference_img is not None:
        affine, header = _reference_geometry(reference_img)
    elif header is not None:
        header = header.copy()
        if affine is None:
            affine = np.eye(4)
    elif affine is None:
        affine = np.eye(4)
        header = nib.Nifti1Header()
    else:
        header = nib.Nifti1Header()

    # Sync header dims to actual data shape (handles sub-brick selection,
    # partial loads, or any processing that changed the volume count)
    if header is not None:
        if max(data.shape) > 32767 and not isinstance(header, nib.Nifti2Header):
            # NIfTI-1 dims stop at 32,767 (a surface's (V, 1, 1) is past it); nibabel
            # would otherwise apply its "large vector Freesurfer hack".
            header = nib.Nifti2Header.from_header(header)
        header.set_data_shape(data.shape)
        # Sync on-disk dtype to the data. A header copied from a short/int input
        # otherwise forces nibabel to quantize our float32 results to int16 on
        # write (precision loss), and leaves the AFNI extension's NIfTI_nums
        # datatype mismatched -- which makes AFNI warn that the file's
        # "dimensions altered since AFNI extension was added".
        header.set_data_dtype(data.dtype)

    if anonymize:
        if hasattr(header, "extensions"):
            header.extensions.clear()
        for key in ("descrip", "aux_file", "db_name"):
            if key in header:
                header[key] = b""
    else:
        # Update AFNI NIfTI extension if present (ecode=4):
        #   - new IDCODE so AFNI treats this as a distinct dataset
        #   - NIfTI_nums consistency string matching actual data
        #   - IDCODE_DATE with current timestamp
        #   - HISTORY_NOTE appended with our command
        _update_afni_extension(header, data.shape, data.dtype)

        # Provenance: append this command to HISTORY_NOTE (creates the AFNI
        # extension when the input had none), matching AFNI's tross_Append_History.
        _append_history_note(header)

    # Per-sub-brick labels for AFNI viewers (NIfTI has no native equivalent).
    if brick_labels is not None:
        _set_afni_brick_labels(header, brick_labels)

    # Per-sub-brick stat tagging so AFNI can threshold + FDR the sub-bricks.
    if brick_stataux is not None:
        n_sub = int(np.prod(data.shape[3:]))
        _set_afni_brick_stataux(header, brick_stataux, n_sub)

    # Nothing said what space this map is in, but something read its grid. The
    # header the caller passed counts as "nothing" when it is one it built
    # itself: a fabricated header names no template, and neither does one
    # inherited from a native-space dataset that the output no longer lives in.
    if inherit_space and not anonymize and not _names_a_template(header):
        space = _inherited_grid_space(affine)
        if space is not None:
            set_afni_space_info(header, view=2, space=space)

    # Carry the input's space across — and keep its two halves consistent. The
    # NIfTI xform code and the extension's TEMPLATE_SPACE each carry part of
    # AFNI's "-space MNI -view tlrc" pair, and a header we invented claims
    # neither. See _resolve_space_codes.
    scode, qcode = _resolve_space_codes(header)

    # Create NIfTI image (NIfTI-2 when the header is: see the dims check above)
    cls = nib.Nifti2Image if isinstance(header, nib.Nifti2Header) else nib.Nifti1Image
    writer = _deferred
    if writer is not None:
        # Everything above read process state (the history note, space codes) and
        # had to happen now; the reorder and the encode can happen while the caller
        # computes. See deferred_writes for the ownership contract.
        writer.submit(
            _pending_key(output_path),
            int(data.nbytes),
            lambda: _finish_nifti_write(
                cls, data, affine, header, scode, qcode, tr, output_path, quiet=True
            ),
        )
        return
    _finish_nifti_write(cls, data, affine, header, scode, qcode, tr, output_path)


def _finish_nifti_write(cls, data, affine, header, scode, qcode, tr, output_path, *, quiet=False):
    """Build the image from a prepared header and write it: save_nifti's second half."""
    import nibabel as nib

    img = cls(data, affine, header=header)

    # Write BOTH forms from the affine we were handed. nibabel only touches the
    # s/qform when the affine differs from the header's best affine -- and when
    # it does, it writes sform_code=2 with qform_code=0, leaving the file with no
    # qform at all. Any reader that follows the NIfTI precedence rule (qform
    # first) then falls back to pixdim-only geometry: no orientation, no origin,
    # so the dataset displays rotated and offset from its own input. Bug of
    # record: ffs_util_autobox of an anat came out sideways in the viewer while
    # 3dinfo (an sform reader) showed it correctly placed.
    img.set_sform(affine, code=scode)
    img.set_qform(affine, code=qcode)

    # Set TR if provided
    if tr is not None:
        img.header.set_xyzt_units(xyz="mm", t="sec")
        img.header["pixdim"][4] = tr

    out = Path(output_path)
    out_str = str(out)

    # Imported here, not at module scope: cli_utils pulls in the CLI help stack, and
    # the header-read path in this module is kept torch- and CLI-free on purpose.
    from fastfuncstuff.cli_utils import spinner

    def _do_write() -> None:
        # Straight into the compressor. On a 3.5 GB warp the uncompressed temp file this
        # replaced was about half of the whole write, and a full extra write to disk.
        is_gz = out_str.endswith(".nii.gz")
        isal_writer = _isal_gzip_writer(out) if is_gz else None
        pigz = shutil.which("pigz") if is_gz else None
        if out_str.endswith(".nii.zst"):
            _stream_zst(img, out)
        elif isal_writer is not None:
            _stream_gz_through_isal(img, isal_writer, out)
        elif pigz:
            _stream_gz_through_pigz(img, pigz, out)
        elif out_str.endswith(".nii"):
            # Uncompressed direct write — same >2 GiB single-write hazard as the temp.
            _nib_save_chunked(img, out_str)
        else:
            # .nii.gz with neither ISA-L nor pigz: nibabel's gzip stream chunks internally.
            nib.save(_in_file_order(img), str(out))

    # Big writes can otherwise look wedged. This goes through the SAME spinner every
    # other write in the toolbox uses, so one run does not print three flavours of "I
    # saved a file" -- a two-line Writing/Wrote pair here and a one-line spinner from
    # the callers that wrap their own saves. CLI spinner contexts suppress it entirely
    # and provide their own live status + timing.
    _nbytes = int(data.nbytes)
    if _nbytes >= _BIG_WRITE_BYTES and not quiet and not io_progress_suppressed():
        with spinner(f"Writing {out.name} ({_nbytes / 1e9:.2f} GB)"):
            _do_write()
    else:
        _do_write()
