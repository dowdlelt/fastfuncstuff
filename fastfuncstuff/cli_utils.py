"""
Shared utility functions for CLI tools.

This module contains common utilities used across multiple CLI tools to avoid
code duplication. Functions include argument parsing, CV strategy parsing,
data loading, and output formatting.
"""

from __future__ import annotations

import argparse
import contextlib
import glob as glob_module
import itertools
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

# Re-exported: cli_help is the torch-free home for these, but cli_utils was the
# original import site for the formatter and is the natural one for suggest().
from fastfuncstuff._io_progress import suppress_io_progress
from fastfuncstuff.cli_help import (  # noqa: F401
    FfsArgumentParser,
    FfsHelpFormatter,
    ScannableHelpFormatter,
    add_device_arg,
    canonical_option_strings,
    option_string_value,
    suggest,
)
from fastfuncstuff.design.polort import (  # noqa: F401 — re-exported, the CLIs' import site
    auto_polort,
    auto_polort_per_run,
    max_polort,
    n_polort_columns,
    polort_column_labels,
    polort_per_run,
    polort_summary,
    resolve_polort,
)
from fastfuncstuff.design.trim import TrimSpec, TrimTimingReport, shift_onsets_for_trim
from fastfuncstuff.units import Length, length_arg

# GIfTI counts: surface data go through the same writers (io/gifti.py), and the
# .func/.shape qualifier stays with the extension so siblings keep it.
_NIFTI_EXTENSIONS = (".nii.zst", ".nii.gz", ".nii", ".func.gii", ".shape.gii", ".gii")


@contextlib.contextmanager
def spinner(
    message: str,
    stream=None,
    interval: float = 0.1,
    *,
    enabled: bool = True,
    leave: bool = True,
) -> Generator[None]:
    """Show a braille spinner next to ``message`` while the ``with`` block runs.

    For opaque single-shot work a progress bar can't measure — reading one big
    run off disk, a slow decompress — where the only honest signal is "still
    going". Animates on a background thread so the wrapped call is unblocked, and
    only when ``stream`` is a real terminal. On exit the line is rewritten as
    ``message done (1.2s)`` and left in place, so the transcript keeps a record of
    every step and its cost; pass ``leave=False`` to clear it instead (for callers
    whose own result line is the completion notice).

    Non-interactive output gets no ``\\r`` spam: just the single final
    ``message ... done (1.2s)`` line once the block finishes.

    Parameters
    ----------
    enabled : bool
        When false, run the block with no output at all (quiet/verbosity gates).
    """
    if not enabled:
        yield
        return

    stream = stream or sys.stderr
    tty = getattr(stream, "isatty", lambda: False)()
    t0 = time.perf_counter()

    if not tty:
        try:
            with suppress_io_progress():
                yield
        finally:
            if leave:
                stream.write(f"{message} ... done ({time.perf_counter() - t0:.1f}s)\n")
                stream.flush()
        return

    stop = threading.Event()

    def _spin() -> None:
        for ch in itertools.cycle("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"):
            if stop.is_set():
                break
            stream.write(f"\r{ch} {message}")
            stream.flush()
            time.sleep(interval)

    thread = threading.Thread(target=_spin, daemon=True)
    thread.start()
    try:
        with suppress_io_progress():
            yield
    finally:
        stop.set()
        thread.join()
        stream.write("\r\033[K")  # carriage return + clear-to-end-of-line
        if leave:
            stream.write(f"✔ {message} done ({time.perf_counter() - t0:.1f}s)\n")
        stream.flush()


@dataclass
class PrefixInfo:
    """Parsed prefix with NIfTI extension separated from the stem.

    Attributes
    ----------
    stem : str
        Prefix with any NIfTI extension stripped.  Safe for use as a
        directory name or as a base for constructing output paths.
    nifti_ext : str
        NIfTI extension to use for volume outputs (e.g. ``".nii.gz"``).
        Defaults to ``".nii.gz"`` when no extension was specified.
    """

    stem: str
    nifti_ext: str

    def with_suffix(self, descriptor: str) -> str:
        """Build an output path: ``{stem}_{descriptor}{nifti_ext}``.

        Parameters
        ----------
        descriptor : str
            File descriptor (e.g. ``"r2"``, ``"betas"``).
        """
        return f"{self.stem}_{descriptor}{self.nifti_ext}"

    def as_file(self) -> str:
        """Return ``{stem}{nifti_ext}`` — the prefix used as a single output file."""
        return f"{self.stem}{self.nifti_ext}"


def has_imaging_ext(path: str | Path) -> bool:
    """True when ``path`` already names an output format (NIfTI or GIfTI)."""
    return str(path).endswith(_NIFTI_EXTENSIONS)


_ENTITY_EXTENSIONS = (*_NIFTI_EXTENSIONS, ".aff12.1D", ".1D", ".json")


def entity_stem(stem: str, *, echo: int | None = None, phase: bool = False) -> str:
    """``stem`` + BIDS-style entities: ``run`` -> ``run.echo-2.part-phase``.

    Every multi-echo / phase-aware tool names its per-echo and phase files through
    this (or :func:`entity_path`), so a pipeline reads one convention end to end:
    ``<stem>.echo-N[.part-phase]`` before any ``_suffix`` and the extension. A single
    echo passes ``echo=None`` and stays unlabeled; magnitude is never labeled.
    """
    return stem + (f".echo-{echo}" if echo is not None else "") + (".part-phase" if phase else "")


def entity_path(path: str, *, echo: int | None = None, phase: bool = False) -> str:
    """:func:`entity_stem` applied before ``path``'s extension (NIfTI, GIfTI, .1D,
    .aff12.1D, .json): ``out.nii.zst`` -> ``out.echo-2.part-phase.nii.zst``."""
    path = str(path)
    for ext in _ENTITY_EXTENSIONS:
        if path.endswith(ext):
            return entity_stem(path[: -len(ext)], echo=echo, phase=phase) + ext
    return entity_stem(path, echo=echo, phase=phase)


def parse_prefix(prefix: str, default_ext: str = ".nii.gz") -> PrefixInfo:
    """Parse a CLI ``-prefix`` value into a stem and NIfTI extension.

    The user can signal the desired output compression via the prefix
    extension::

        -prefix out           →  stem="out",       ext=".nii.gz"  (default)
        -prefix out.nii.gz    →  stem="out",       ext=".nii.gz"
        -prefix out.nii       →  stem="out",       ext=".nii"
        -prefix out.nii.zst   →  stem="out",       ext=".nii.zst"
        -prefix dir/sub01     →  stem="dir/sub01", ext=".nii.gz"

    Parameters
    ----------
    prefix : str
        Raw ``-prefix`` value from argparse.
    default_ext : str
        Extension to use when the prefix has none (default ``".nii.gz"``).

    Returns
    -------
    PrefixInfo
    """
    for ext in _NIFTI_EXTENSIONS:
        if prefix.endswith(ext):
            return PrefixInfo(stem=prefix[: -len(ext)], nifti_ext=ext)
    return PrefixInfo(stem=prefix, nifti_ext=default_ext)


#: Prefix extensions that name a volume file, and so cannot hold a surface result.
VOLUME_PREFIX_EXTS = (".nii", ".nii.gz", ".nii.zst")


def domain_prefix(
    prefix: str,
    *,
    surface: bool,
    surface_ext: str = ".func.gii",
    volume_ext: str = ".nii.gz",
    what: str = "this fit",
) -> PrefixInfo:
    """A ``-prefix`` for the domain being fit, refusing one that names the other.

    Vertices can only be written per-vertex: a NIfTI prefix on a surface fit
    produces a (V, 1, 1) volume that nothing displays on the mesh and no surface
    tool downstream accepts, and a GIfTI prefix on a volume fit is the same
    mistake the other way. Both are refused rather than overridden, because an
    extension the user typed is a choice -- but a prefix with no extension at all
    gets the right default without comment.

    One home for the rule because every tool that takes either domain needs it and
    needs it to agree: ffs_pyrf, ffs_denoise and ffs_varpart all route here.
    ``surface_ext`` differs between them (``.func.gii`` for a series or a
    multi-column bucket, ``.shape.gii`` for single maps), which is the only part
    that is a tool's own business.

    Raises
    ------
    ValueError
        The prefix names the other domain. Callers map this onto their own
        reporting (``parser.error``, ``SystemExit``).
    """
    info = parse_prefix(prefix, default_ext=surface_ext if surface else volume_ext)
    if surface and prefix.endswith(VOLUME_PREFIX_EXTS):
        raise ValueError(
            f"-prefix {prefix} names a NIfTI file, but {what} is on a surface: "
            f"give a {surface_ext} prefix, or none and one is used"
        )
    if not surface and info.nifti_ext.endswith(".gii"):
        raise ValueError(
            f"-prefix {prefix} names a GIfTI file, but {what} is on a volume: "
            f"give a {volume_ext} prefix, or none and one is used"
        )
    return info


def output_file(path: str, default_ext: str = ".nii.gz") -> PrefixInfo:
    """An output flag's file: the extension named on it (NIfTI or GIfTI) is kept, and
    an AFNI one (``+orig.HEAD``) or none becomes ``default_ext``. ``.as_file()`` is
    the path; ``.with_suffix("partialR2")`` a sibling in the same format, so a
    surface bucket's derived maps stay GIfTI (``s.func.gii`` -> ``s_partialR2.func.gii``).
    """
    path = str(path)
    if not has_imaging_ext(path):
        from fastfuncstuff.io.afni import replace_afni_extension

        path = replace_afni_extension(path, default_ext)
    return parse_prefix(path, default_ext)


def input_nifti_ext(path: str, fallback: str = ".nii.gz") -> str:
    """The NIfTI extension of an input file, for an output to inherit.

    Pass it as ``parse_prefix(..., default_ext=input_nifti_ext(args.input[0]))`` so
    a bare ``-prefix`` writes the format the data came in: ``.nii.zst`` in gives
    ``.nii.zst`` out instead of a pigz pass over gigabytes. An extension on the
    prefix still wins. Selector suffixes (``run.nii.zst[0..9]``) are ignored.
    """
    clean = str(path).split("[", 1)[0]
    for ext in (".nii.zst", ".nii.gz", ".nii"):
        if clean.endswith(ext):
            return ext
    return fallback


def clean_condition_labels(raw_labels: list[str]) -> list[str]:
    """Strip common prefix and suffix from condition labels.

    Onset filenames like ``onsets.localizer.times.faces`` share the prefix
    ``onsets.localizer.times.`` — stripping it yields just ``faces``.
    Works on dot-, underscore-, or hyphen-separated names.

    Examples
    --------
    >>> clean_condition_labels(["onsets.localizer.times.faces",
    ...     "onsets.localizer.times.bodies", "onsets.localizer.times.scenes"])
    ['faces', 'bodies', 'scenes']
    """
    import os

    if len(raw_labels) <= 1:
        return raw_labels

    # Find longest common prefix (character-level), trim to last separator
    prefix = os.path.commonprefix(raw_labels)
    for sep in (".", "_", "-"):
        idx = prefix.rfind(sep)
        if idx >= 0:
            prefix = prefix[: idx + 1]
            break
    else:
        prefix = ""

    # Find longest common suffix (character-level), trim to first separator
    reversed_labels = [lab[::-1] for lab in raw_labels]
    suffix_rev = os.path.commonprefix(reversed_labels)
    suffix = suffix_rev[::-1]
    if suffix:
        for sep in (".", "_", "-"):
            idx = suffix.find(sep)
            if idx >= 0:
                suffix = suffix[idx:]
                break
        else:
            suffix = ""

    # Strip prefix and suffix
    cleaned = []
    for lab in raw_labels:
        s = lab
        if prefix:
            s = s[len(prefix) :]
        if suffix:
            s = s[: -len(suffix)]
        cleaned.append(s if s else lab)

    return cleaned


def parse_input_files(input_arg: str | list[str]) -> list[str]:
    """
    Parse input files from command line arguments.

    Supports multiple input formats for backwards compatibility:
    - Single file: "/path/to/file.nii.gz"
    - Multiple files (list): ["/path/run1.nii.gz", "/path/run2.nii.gz"]
    - Multiple files (string): "/path/run1.nii.gz /path/run2.nii.gz"
    - Glob patterns: ["run*.nii.gz"] or "run*.nii.gz"

    Parameters
    ----------
    input_arg : str or list of str
        Input file argument from argparse nargs='+'

    Returns
    -------
    list of str
        Expanded and validated list of file paths

    Notes
    -----
    - Glob patterns are expanded and sorted for consistent ordering
    - Non-glob patterns are passed through as-is
    - Exits with error if any file doesn't exist
    """
    # Handle both list (from nargs='+') and string (old behavior)
    if isinstance(input_arg, str):
        # Old behavior: space-separated string in quotes
        input_arg = input_arg.strip().strip('"').strip("'")
        input_list = input_arg.split()
    else:
        # New behavior: list from nargs='+'
        input_list = input_arg

    # Expand globs and collect files
    files = []
    for pattern in input_list:
        # Try glob expansion
        matches = glob_module.glob(pattern)
        if matches:
            # Sort for consistent ordering
            files.extend(sorted(matches))
        else:
            # Not a glob pattern, use as-is
            files.append(pattern)

    # Validate files exist (strip AFNI sub-brick selectors before checking)
    from fastfuncstuff.io.afni import parse_subbrick_selector

    for f in files:
        clean_path, _ = parse_subbrick_selector(f)
        if not Path(clean_path).exists():
            print(f"ERROR: Input file not found: {f}")
            sys.exit(1)

    return files


def parse_cv_strategy(cv_str: str) -> int | float:
    """
    Parse cross-validation strategy string into int or float.

    Supported formats:
    - 'loro' or 'loo' or '1' → Leave-one-run-out (returns 1)
    - Float in (0, 1) → Split fraction (e.g., '0.5' for 50% train)
    - Int > 1 → Leave-N-out (e.g., '2' for leave-two-out)

    Parameters
    ----------
    cv_str : str
        CV strategy string from command line

    Returns
    -------
    int or float
        Parsed CV strategy:
        - 1 for leave-one-run-out
        - float in (0, 1) for split fraction
        - int > 1 for leave-N-out

    Notes
    -----
    Exits with error if the string cannot be parsed.
    """
    cv_str = cv_str.lower().strip()

    if cv_str in ["loro", "loo"]:
        return 1  # Leave-one-run-out

    try:
        # Try parsing as float first
        val = float(cv_str)
        if val == int(val) and val > 1:
            return int(val)  # Leave-N-out
        elif 0 < val < 1:
            return val  # Split fraction
        elif val == 1:
            return 1  # LORO
        else:
            print(f"ERROR: Invalid cv_strategy value: {cv_str}")
            print("  Must be 'loro', int > 0, or float in (0, 1)")
            sys.exit(1)
    except ValueError:
        print(f"ERROR: Could not parse cv_strategy: {cv_str}")
        sys.exit(1)


CLI_RULE_WIDTH = 70


def print_cli_section(title: str, *, leading_blank: bool = True) -> None:
    """Print a consistently spaced section heading for interactive CLI output."""
    if leading_blank:
        print()
    print(title)
    print("-" * CLI_RULE_WIDTH)


def print_cli_subsection(title: str) -> None:
    """A ``===== TITLE =====`` band for a stage inside the Outputs block.

    The Outputs block grew several multi-line stages -- task coupling, PC maps, warp
    rejection, de-tasking -- and a run of bullets with no separation reads as one
    undifferentiated wall. This is deliberately louder than
    :func:`print_cli_section`'s underline so a stage boundary is findable when
    scrolling back through a long log.
    """
    print()
    # A title too long to centre gets its own rule rather than a bare line with no
    # banner at all -- these headings run to a full sentence and silently losing the
    # rule is exactly when the output is hardest to scan.
    if len(title) + 6 > CLI_RULE_WIDTH:
        print("=" * CLI_RULE_WIDTH)
        print(title)
        print("=" * CLI_RULE_WIDTH)
        return
    pad = CLI_RULE_WIDTH - len(title) - 2
    left = pad // 2
    print(f"{'=' * left} {title} {'=' * (pad - left)}", flush=True)


def print_cli_footer(tool_name: str, *, elapsed_seconds: float | None = None) -> None:
    """Print a standard completion block with an optional elapsed time."""
    print()
    print("=" * CLI_RULE_WIDTH)
    print(f"{tool_name} complete")
    if elapsed_seconds is not None:
        print(f"Elapsed: {elapsed_seconds:.1f}s")
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * CLI_RULE_WIDTH)


def print_cli_header(tool_name: str, subtitle: str = "") -> None:
    """
    Print standardized CLI header with timestamp.

    Parameters
    ----------
    tool_name : str
        Name of the CLI tool (e.g., "3dDenoisefast")
    subtitle : str, optional
        Additional subtitle text to display
    """
    print("=" * CLI_RULE_WIDTH)
    print(tool_name)
    if subtitle:
        print(subtitle)
    print("=" * CLI_RULE_WIDTH)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()


def estimate_device_strategy(
    n_voxels: int,
    n_timepoints_total: int,
    device: torch.device,
    force_cpu: bool = False,
    gpu_threshold_gb: float = 4.0,
    working_copies: float = 0.0,
) -> bool:
    """
    Estimate whether to keep data on CPU based on dataset size and GPU memory.

    This is a convenience wrapper that delegates to memory.estimate_keep_on_cpu.
    The memory module contains the canonical implementation.

    Parameters
    ----------
    n_voxels : int
        Number of voxels (after masking, if applicable)
    n_timepoints_total : int
        Total number of timepoints across all runs
    device : torch.device
        Target compute device
    force_cpu : bool, default=False
        Force CPU storage regardless of data size
    gpu_threshold_gb : float, default=4.0
        Size threshold in GB for GPU memory
    working_copies : float, default=0.0
        Extra full-size copies of the dataset the caller holds beside it (see
        :func:`~fastfuncstuff.memory.estimate_keep_on_cpu`).

    Returns
    -------
    keep_on_cpu : bool
        True if data should be kept on CPU, False if direct GPU loading is safe
    """
    from fastfuncstuff.memory import estimate_keep_on_cpu

    return estimate_keep_on_cpu(
        n_voxels=n_voxels,
        n_timepoints_total=n_timepoints_total,
        device=device,
        force_cpu=force_cpu,
        data_threshold_gb=gpu_threshold_gb,
        working_copies=working_copies,
    )


@dataclass
class LoadResult:
    """Result from load_and_preprocess_runs()"""

    data: torch.Tensor  # (n_voxels, n_timepoints) fMRI data
    run_starts: list[int]  # Starting timepoint for each run
    affine: np.ndarray  # Affine matrix for NIfTI files
    volume_shape: tuple  # Shape of 3D volume
    voxel_sizes: tuple  # Voxel dimensions in mm
    tr: float  # Repetition time in seconds
    mask: np.ndarray | None  # Brain mask (original 3D)
    mask_flat: np.ndarray | None  # Flattened mask (1D bool)
    n_voxels: int  # Number of voxels
    n_timepoints: int  # Total timepoints
    n_runs: int  # Number of runs
    keep_on_cpu: bool  # Whether data is stored on CPU
    scale_info: dict | None  # Scaling info if do_scale was True
    violations_mask: torch.Tensor | None = None  # Scaling violations if do_scale
    nifti_header: object | None = None  # NIfTI header (preserves AFNI extension/space info)


def load_and_preprocess_runs(
    input_files: list[str],
    tr: float | None = None,
    mask_file: str | None = None,
    mask_array: np.ndarray | None = None,
    blur_fwhm: float | None = None,
    do_scale: bool = False,
    device: torch.device | None = None,
    force_cpu: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
    load_threads: int | None = None,
    drop_first: int = 0,
    drop_last: int = 0,
    working_copies: float = 0.0,
) -> LoadResult:
    """
    Load and preprocess fMRI data from multiple runs.

    This is a unified data loading pipeline that handles:
    - Metadata extraction (affine, volume_shape, voxel_sizes, TR)
    - Optional Gaussian blur (applied per-run before concatenation)
    - Optional masking
    - Optional scaling to percent signal change
    - Automatic device strategy (CPU vs GPU) based on data size

    Parameters
    ----------
    input_files : list of str
        List of input NIfTI file paths
    tr : float, optional
        Repetition time in seconds. If None, attempts to read from first file header.
    mask_file : str, optional
        Path to brain mask NIfTI file
    mask_array : np.ndarray, optional
        Already-computed mask (3D volume or flat boolean), used instead of
        *mask_file*. For callers that load more voxels than they will analyse --
        a union of a fit mask and a noise-pool mask, say -- and so cannot name
        the loaded region with a single file.
    blur_fwhm : float, optional
        FWHM of Gaussian blur in mm. If None, no blur applied.
    do_scale : bool, default=False
        Whether to scale data to percent signal change
    device : torch.device, default=torch.device("cpu")
        Target compute device
    force_cpu : bool, default=False
        Force data to stay on CPU regardless of size
    dry_run : bool, default=False
        If True, load only first run and generate synthetic data for remaining runs.
        Much faster for testing pipelines. Results will be nonsensical but useful for
        verifying code logic and performance.
    verbose : bool, default=True
        Print progress information
    load_threads : int, optional
        Runs to decode concurrently (``-load_threads``). Default: auto from
        CPU count and free RAM; 1 disables threading.
    drop_first, drop_last : int, default=0
        TRs dropped from each end of every run (``-drop_first``/``-drop_last``).
        Applied during the load, so ``run_starts``, ``n_timepoints`` and the
        percent-signal run means all describe the retained window. Event timing
        must be shifted to match -- pass the same :class:`~fastfuncstuff.design.trim.TrimSpec`
        to :func:`parse_timing_spec`.
    working_copies : float, default=0.0
        Extra full-size copies of the loaded matrix the caller will hold beside
        it, as a multiple of the data size. Raises the bar the data has to clear
        to be loaded onto the GPU at all, so a tool whose next step needs the
        dataset over again lands on the CPU instead of OOMing one line later.

    Returns
    -------
    LoadResult
        Dataclass containing:
        - data: torch.Tensor (n_voxels, n_timepoints) preprocessed data
        - run_starts: list[int] starting timepoint for each run
        - affine: np.ndarray affine matrix
        - volume_shape: tuple 3D volume dimensions
        - voxel_sizes: tuple voxel dimensions in mm
        - tr: float repetition time
        - mask: np.ndarray or None original 3D mask
        - mask_flat: np.ndarray or None flattened 1D boolean mask
        - n_voxels: int number of voxels
        - n_timepoints: int total timepoints
        - n_runs: int number of runs
        - keep_on_cpu: bool whether data is on CPU
        - scale_info: dict or None scaling information if do_scale
        - violations_mask: torch.Tensor or None scaling violations if do_scale

    Notes
    -----
    - Blur is applied per-run before concatenation for memory efficiency
    - Scaling is applied after concatenation for proper percent signal calculation
    - Device strategy is automatically determined based on data size vs GPU memory
    """
    import torch

    if device is None:
        device = torch.device("cpu")
    try:
        from fastfuncstuff.io.afni import (
            _peek_run_length,
            load_afni_mask,
            load_and_concatenate_runs,
            load_nifti,
            load_nifti_header_only,
        )
        from fastfuncstuff.utils import gaussian_blur_3d, scale_to_percent_signal
    except ImportError as e:
        print(f"ERROR: Could not import required modules: {e}")
        sys.exit(1)

    if verbose:
        print("\n" + "=" * 70)
        print("📂 Loading fMRI Data")
        print("=" * 70)

    # Metadata from the first run (keep header for AFNI space/view info). Header
    # only: load_and_concatenate_runs decodes this run for real, and a full
    # load_nifti of a .nii.zst here would decode it twice.
    first_img = load_nifti_header_only(input_files[0])
    affine = np.array(first_img.affine) if hasattr(first_img, "affine") else np.eye(4)
    nifti_header = first_img.header.copy() if hasattr(first_img, "header") else None
    volume_shape = tuple(first_img.shape[:3]) if hasattr(first_img, "shape") else (0, 0, 0)

    # A one-dimensional surface can share a vertex count with an unrelated mesh.
    # Never treat it as an ordinary grid without checking every input's identity.
    from fastfuncstuff.io.gifti import gifti_header, is_gifti, surface_meta

    surface_input = is_gifti(str(input_files[0]).split("[")[0])
    if any(is_gifti(str(path).split("[")[0]) != surface_input for path in input_files):
        raise ValueError(
            "Runs must all be GIfTI surfaces or all be volumes; fit each domain separately"
        )
    if surface_input:
        fingerprint = (surface_meta(first_img.header) or {}).get("mesh_fingerprint")
        if not fingerprint:
            raise ValueError("Surface input needs mesh_fingerprint metadata")

        # Headers, not load_nifti: a .gii has no lazy header, so loading one decodes
        # all of it -- six whole runs re-read here only to compare two fields.
        def same_mesh(path) -> bool:
            header = gifti_header(str(path).split("[")[0])
            return (header.n_vertices, 1, 1) == volume_shape and header.meta.get(
                "mesh_fingerprint"
            ) == fingerprint

        for path in input_files[1:]:
            if not same_mesh(path):
                raise ValueError(f"Surface run {path} does not match the first run's mesh")
        if mask_file:
            if not is_gifti(str(mask_file).split("[")[0]):
                raise ValueError("A surface input needs a GIfTI mask on the same mesh")
            if not same_mesh(mask_file):
                raise ValueError("Surface mask does not match the input mesh")
        if mask_array is not None:
            raise ValueError("Surface mask arrays have no mesh identity; pass a GIfTI mask file")

    # Get voxel sizes and TR from header (using get_zooms() which reads pixdim correctly)
    zooms = first_img.header.get_zooms()
    voxel_sizes = tuple(float(z) for z in zooms[:3])  # First 3 are spatial dimensions in mm

    # Get TR
    if tr is None:
        from fastfuncstuff.io.headers import header_tr

        tr = header_tr(first_img)
        if tr is None:
            print("ERROR: Could not determine TR from header. Please specify with -tr")
            sys.exit(1)

    if verbose:
        print(f"  Volume shape: {volume_shape}")
        print(f"  Voxel sizes: {tuple(f'{v:.3f}' for v in voxel_sizes)} mm")
        print(f"  TR: {tr} s")
        print(f"  Runs: {len(input_files)}")

    # Load mask if provided
    mask = None
    mask_flat = None
    if mask_array is not None:
        mask_flat = np.asarray(mask_array).reshape(-1).astype(bool)
        mask = mask_flat.reshape(volume_shape)
        if verbose:
            print(f"  Mask: supplied array ({mask_flat.sum():,} voxels)")
    elif mask_file:
        mask = load_afni_mask(mask_file)
        mask_flat = mask.flatten().astype(bool)
        if verbose:
            print(f"  Mask: {mask_file} ({mask.sum():,} voxels)")

    # Determine number of voxels for memory estimation
    n_voxels = mask_flat.sum() if mask_flat is not None else int(np.prod(volume_shape))

    # ======================================================================
    # DRY RUN MODE: Skip loading data, just read header and generate synthetic
    # ======================================================================
    if dry_run:
        from fastfuncstuff.utils import generate_synthetic_runs

        if verbose:
            print("\n" + "=" * 70)
            print("🎭 DRY RUN MODE - Fast Pipeline Testing")
            print("=" * 70)
            print("  Reading header only, generating synthetic data...")

        run_length = first_img.shape[3] if len(first_img.shape) > 3 else first_img.shape[0]
        # Synthesise the trimmed length, so a dry run exercises the same shapes
        # (and the same design alignment) the real run would see.
        run_length = max(1, run_length - drop_first - drop_last)

        if verbose:
            print(f"  Run length: {run_length} TRs")
            print(f"  Generating {len(input_files)} runs of synthetic data...")

        # Generate synthetic data for ALL runs (including first one)
        # No need to load any real data - just use the shape info
        data = generate_synthetic_runs(
            first_run_data=None,  # No real data needed
            n_runs_total=len(input_files),
            run_length=run_length,
            n_voxels=n_voxels,
            verbose=verbose,
        )

        # Build run_starts
        run_starts = list(range(0, len(input_files) * run_length, run_length))

        # Always keep on CPU for dry run (fastest)
        keep_on_cpu = True

        # Scale if requested (apply to synthetic data too)
        scale_info = None
        violations_mask = None
        if do_scale:
            if verbose:
                print("\n  Scaling to percent signal change...")
            data, violations_mask, scale_info = scale_to_percent_signal(
                data=data,
                run_starts=run_starts,
                max_scale=200.0,
                verbose=verbose,
            )

        # Create result
        result = LoadResult(
            data=data,
            run_starts=run_starts,
            affine=affine,
            volume_shape=volume_shape,
            voxel_sizes=voxel_sizes,
            tr=tr,
            mask=mask,
            mask_flat=mask_flat,
            n_voxels=n_voxels,
            n_timepoints=data.shape[1],
            n_runs=len(input_files),
            keep_on_cpu=keep_on_cpu,
            scale_info=scale_info,
            violations_mask=violations_mask,
            nifti_header=nifti_header,
        )

        if verbose:
            print(f"\n  Data shape: {data.shape} (n_voxels × n_timepoints)")
            print("  Device: CPU (dry run)")
            print("  ⚠️  Results are from synthetic data - for testing only!")
            print("=" * 70 + "\n")

        return result

    # Estimate total timepoints. Header-only peek: this number only feeds the
    # CPU-vs-GPU device decision below, and the runs are about to be decoded for
    # real by load_and_concatenate_runs. Fully decoding each run here just to read
    # its 4th dimension doubled startup on multi-run datasets, and for .nii.zst it
    # meant a whole extra decompress-to-disk pass per run.
    total_timepoints = 0
    for f in input_files:
        n_tp = _peek_run_length(f)
        if n_tp is None:
            img = load_nifti(f)
            n_tp = img.shape[3] if len(img.shape) > 3 else 1
        total_timepoints += max(0, n_tp - drop_first - drop_last)

    # Determine device strategy
    keep_on_cpu = estimate_device_strategy(
        n_voxels=n_voxels,
        n_timepoints_total=total_timepoints,
        device=device,
        force_cpu=force_cpu,
        working_copies=working_copies,
    )

    if verbose and keep_on_cpu:
        data_size_gb = (n_voxels * total_timepoints * 4) / (1024**3)
        print(f"  ⚠️  Large dataset ({data_size_gb:.2f} GB)")
        print("     Loading to CPU and processing in GPU chunks")

    # Blur is per-run work, so it rides along inside the shared loader rather
    # than justifying a second, slower load path: the old fork here decoded
    # serially, did the slow volume-major reshape, and then torch.cat'd a list
    # of runs (~2x peak). The loader threads the decode, fills one preallocated
    # buffer, and hands the callback each run while it is the only copy alive.
    per_run_fn = None
    if blur_fwhm is not None:
        if surface_input:
            if not mask_file:
                raise ValueError("Surface -do_blur needs a GIfTI -mask (the cortex and coverage)")
            from fastfuncstuff.io.gifti import data_geometry
            from fastfuncstuff.surface.smooth import HeatSmoother

            vertices, faces = data_geometry(
                str(input_files[0]).split("[")[0], surface_meta(first_img.header), volume_shape[0]
            )
            smoother = HeatSmoother(vertices, faces, blur_fwhm, mask=mask_flat)
            if verbose:
                print(f"\n  Applying surface heat blur (FWHM = {blur_fwhm} mm)...")

            def per_run_fn(run_data, _run_idx):
                return torch.from_numpy(smoother(run_data.cpu().numpy())).to(run_data.device)
        else:
            if verbose:
                print(f"\n  Applying Gaussian blur (FWHM = {blur_fwhm} mm)...")

            def per_run_fn(run_data, _run_idx):
                # The loader hands us (n_voxels, n_tps) before any mask.
                n_tps = run_data.shape[1]
                blurred = gaussian_blur_3d(
                    run_data.cpu().numpy().reshape(*volume_shape, n_tps),
                    fwhm_mm=blur_fwhm,
                    voxel_sizes=voxel_sizes,
                    device=device,
                    verbose=False,
                )
                return torch.from_numpy(blurred.reshape(-1, n_tps)).to(run_data.device)

    data, run_starts = load_and_concatenate_runs(
        [Path(f) for f in input_files],
        device=device,
        keep_on_cpu=keep_on_cpu,
        mask_flat=mask_flat,
        load_threads=load_threads,
        per_run_fn=per_run_fn,
        drop_first=drop_first,
        drop_last=drop_last,
    )

    if verbose and (drop_first or drop_last):
        print(
            f"  Dropped {TrimSpec(drop_first, drop_last).describe()} from each of "
            f"{len(input_files)} run(s) → {data.shape[1]} timepoints retained"
        )

    # Remove duplicate last run_start
    if len(run_starts) > len(input_files):
        run_starts = run_starts[: len(input_files)]

    # Scale to percent signal change if requested
    scale_info = None
    violations_mask = None

    if do_scale:
        if verbose:
            print("\n  Scaling to percent signal change...")

        data, violations_mask, scale_info = scale_to_percent_signal(
            data=data,
            run_starts=run_starts,
            max_scale=200.0,
            verbose=verbose,
        )

        # scale_to_percent_signal already printed the counts; n_violations is a
        # TIMEPOINT total, so repeating it as a voxel count said 745,171 voxels of
        # 595,917. The voxel count it meant is n_voxels_with_violations.

    # Create result
    result = LoadResult(
        data=data,
        run_starts=run_starts,
        affine=affine,
        volume_shape=volume_shape,
        voxel_sizes=voxel_sizes,
        tr=tr,
        mask=mask,
        mask_flat=mask_flat,
        n_voxels=n_voxels,
        n_timepoints=data.shape[1],
        n_runs=len(input_files),
        keep_on_cpu=keep_on_cpu,
        scale_info=scale_info,
        violations_mask=violations_mask,
        nifti_header=nifti_header,
    )

    if verbose:
        print(f"\n  Data shape: {data.shape} (n_voxels × n_timepoints)")
        print(f"  Device: {'CPU' if keep_on_cpu else str(device)}")
        print("=" * 70 + "\n")

    return result


def restrict_voxels(
    data: torch.Tensor,
    keep: torch.Tensor,
    volume_shape: tuple,
    mask_flat: np.ndarray | None,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, int]:
    """
    Drop voxels from a (n_voxels, n_timepoints) matrix and update its masks.

    *keep* is a boolean tensor over the CURRENT rows of *data* (i.e. already
    within *mask_flat* if one is active).  The returned ``mask``/``mask_flat``
    are full-volume, so every downstream unmask-and-save keeps working and the
    dropped voxels come back as zeros in the output volumes.

    Returns ``(data, mask, mask_flat, n_voxels)``.
    """
    import torch

    keep_np = keep.detach().cpu().numpy().astype(bool)
    n_full = int(np.prod(volume_shape))

    new_flat = np.zeros(n_full, dtype=bool)
    if mask_flat is not None:
        new_flat[np.flatnonzero(mask_flat)[keep_np]] = True
    else:
        new_flat[keep_np] = True

    new_mask = new_flat.reshape(volume_shape)
    if bool(keep_np.all()):
        # Nothing to drop. The gather below would copy the whole matrix, and
        # need its size over again in free memory, to hand back an identical
        # tensor -- on a full-volume load that is several GiB for no change.
        return data, new_mask, new_flat, int(new_flat.sum())

    # A boolean gather is out-of-place, so the source and the result are both
    # resident at the peak; there is no in-place way to shrink a tensor and
    # actually release the tail. Give the caching allocator's free blocks back
    # to the driver first -- they are usually fragmented too small to serve one
    # (n_keep, n_timepoints) request, and a run that dies here tends to miss by
    # less than that slack (bug-of-record: 1.44 GiB stranded in the cache, a
    # 2.84 GiB request, 2.85 GiB reported free).
    if data.is_cuda:
        from fastfuncstuff.memory import get_available_memory

        needed = int(keep_np.sum()) * data[0].numel() * data.element_size()
        if needed > get_available_memory(data.device, safety_factor=0.9):
            # No room for both: the result stays on the host, as for a series that never
            # fitted, and callers stream it.
            data = data.cpu()

    data = data[torch.as_tensor(keep_np, device=data.device)]
    return data, new_mask, new_flat, int(new_flat.sum())


def find_constant_voxels(
    data: torch.Tensor,
    run_starts: list[int],
    tol: float = 1e-6,
) -> torch.Tensor:
    """
    Boolean mask (True = usable) of voxels with real variance in EVERY run.

    Voxels that are flat in any run — out-of-FoV background, the empty corners
    left by an oblique rotation, dead slices — cannot be fit or cross-validated.
    Worse, they score R²=1: SS_res and SS_tot are both 0, and the 1e-10 floor on
    SS_tot turns ``1 - 0/0`` into a perfect fit. Drop them, don't model them.
    """
    import torch

    n_voxels, n_timepoints = data.shape
    valid = torch.ones(n_voxels, dtype=torch.bool, device=data.device)
    for run_idx in range(len(run_starts)):
        start_tp = run_starts[run_idx]
        end_tp = run_starts[run_idx + 1] if run_idx + 1 < len(run_starts) else n_timepoints
        valid &= data[:, start_tp:end_tp].std(dim=1) > tol
    return valid


def compute_automask_from_data(
    data: torch.Tensor,
    run_starts: list[int],
    volume_shape: tuple,
    mask_flat: np.ndarray | None = None,
    dilate_extra: int = 2,
    verbose: bool = True,
) -> np.ndarray:
    """
    AFNI-style automask (full-volume flat bool) from the mean of the first run.

    The mean is taken over run 1 only — enough signal to find the brain, and it
    avoids materialising the whole timeseries mean for long concatenations.
    """
    import torch

    from fastfuncstuff.processing.mask import automask as _automask

    end_tp = run_starts[1] if len(run_starts) > 1 else data.shape[1]
    mean_1d = data[:, :end_tp].mean(dim=1).cpu()

    if mask_flat is not None:
        mean_full = torch.zeros(int(np.prod(volume_shape)), dtype=mean_1d.dtype)
        mean_full[torch.from_numpy(mask_flat)] = mean_1d
        mean_3d = mean_full.reshape(volume_shape)
    else:
        mean_3d = mean_1d.reshape(volume_shape)

    auto_mask_3d = _automask(mean_3d, dilate_extra=dilate_extra, verbose=verbose)
    auto_flat = auto_mask_3d.numpy().flatten().astype(bool)
    if mask_flat is not None:
        auto_flat = auto_flat & mask_flat
    return auto_flat


def apply_automask(
    data: torch.Tensor,
    run_starts: list[int],
    volume_shape: tuple,
    mask_flat: np.ndarray | None,
    dilate_extra: int = 2,
    verbose: bool = True,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, int]:
    """
    Compute an automask and restrict *data* to it.

    Returns ``(data, mask, mask_flat, n_voxels)`` like :func:`restrict_voxels`.
    """
    import torch

    auto_flat = compute_automask_from_data(
        data, run_starts, volume_shape, mask_flat, dilate_extra, verbose
    )
    if verbose:
        n_full = int(np.prod(volume_shape))
        print(
            f"  Automask: {auto_flat.sum():,} / {n_full:,} voxels "
            f"({100 * auto_flat.sum() / n_full:.1f}%)"
        )

    # auto_flat is full-volume; convert to a keep-mask over the current rows.
    keep_full = torch.from_numpy(auto_flat)
    keep = keep_full[torch.from_numpy(mask_flat)] if mask_flat is not None else keep_full
    return restrict_voxels(data, keep, volume_shape, mask_flat)


def hrf_index_path(prefix: str, surface: bool) -> str:
    """``ffs_hrfopt``'s index map for *prefix* in one domain: GIfTI or NIfTI."""
    pfx = parse_prefix(prefix)
    if surface:
        ext = pfx.nifti_ext if pfx.nifti_ext.endswith(".gii") else ".shape.gii"
    else:
        ext = ".nii.gz" if pfx.nifti_ext.endswith(".gii") else pfx.nifti_ext
    return f"{pfx.stem}_hrf_index{ext}"


def hrf_library_path(prefix: str) -> Path:
    """``ffs_hrfopt``'s saved library for *prefix*."""
    return Path(f"{parse_prefix(prefix).stem}_hrf_library.pt")


def is_pair_library(prefix: str) -> bool:
    """Whether *prefix*'s saved library is an ffs_hrftdv early/late pair set
    (``(E, 2, n_t)``). A missing sidecar is not one; the loader reports it."""
    import torch

    sidecar = hrf_library_path(prefix)
    if not sidecar.exists():
        return False
    saved = torch.load(sidecar, weights_only=False, map_location="cpu")
    return saved["hrf_library"].ndim == 3


def _resample_hrf_curves(curves: torch.Tensor, src_dt: float, dst_dt: float) -> torch.Tensor:
    """(n, n_t) curves sampled every ``src_dt`` -> the same span every ``dst_dt``.

    Linear interpolation, applied once, straight from the stored samples.
    """
    import torch

    src = curves.detach().cpu().double().numpy()
    t_src = np.arange(src.shape[1]) * float(src_dt)
    n_dst = int(round((src.shape[1] - 1) * float(src_dt) / float(dst_dt))) + 1
    t_dst = np.arange(n_dst) * float(dst_dt)
    out = np.stack([np.interp(t_dst, t_src, row) for row in src])
    return torch.from_numpy(out).to(curves.dtype)


def load_hrfopt_library(
    prefix: str,
    hrf_indices: torch.Tensor,
    *,
    microtime_dt: float,
    device: torch.device | None = None,
    library_path: str | None = None,
    model_durations: list[float] | None = None,
    verbose: bool = True,
    resample: bool = False,
    pairs: bool = False,
) -> tuple[torch.Tensor, list[float] | None]:
    """The library the ``-hrfopt_prefix`` indices were chosen from, plus model durations.

    ffs_hrfopt saves the curves it picked from beside its index map, so the
    library is never a thing to guess: the indices mean nothing except against
    it.  Guessing the stock 20-curve library instead -- which is what every
    consumer but ffs_reml used to do -- is wrong twice over.  With a bigger
    library (``-hrf_library``, PIGHS, a multi-group ffs_librarian set) it dies
    with ``IndexError: index 20 is out of bounds``; with a same-sized but
    different one it silently fits every voxel with the wrong shape.

    It also carries ``duration_convolved``, which decides whether the design's
    onsets are boxcars or impulses -- getting that wrong is silent either way
    (see :func:`resolve_hrf_library_spec`), so the fact is inherited rather
    than asked for.  ``model_durations`` comes back zeroed in that case, and
    unchanged (``None`` stays ``None``) otherwise.

    An explicit ``library_path`` (``-hrf_library`` / ``-hrf_library_raw``)
    wins, for the case where the saved file is gone; its size is still checked
    against the indices.  Without either, it is a refusal, not a fallback.

    ``resample=True`` (for a consumer whose grid is fixed elsewhere, e.g.
    ffs_fitbasis's ``-flobs-dt``) resamples a sidecar stored at another step
    onto ``microtime_dt`` once, instead of refusing; curves already on that step
    are returned untouched.

    Voxels still carrying ``-1`` (no assignment) are set **in place** in
    ``hrf_indices`` to the library curve closest to the canonical HRF (see
    :func:`assign_unassigned_hrf`).

    An ``ffs_hrftdv`` library holds an early/late *pair* per entry,
    ``(E, 2, n_t)``, fit as two columns per condition.  Only a caller that
    builds those designs passes ``pairs=True``; anyone else would fit the pair
    as one curve, so the library is refused rather than flattened.
    """
    import torch

    from fastfuncstuff.design.hrf import get_hrf_library

    sidecar = hrf_library_path(prefix)
    n_needed = int(hrf_indices.max().item()) + 1 if hrf_indices.numel() else 0
    saved_meta: dict = {}

    if library_path is None and sidecar.exists():
        with spinner(f"Loading {sidecar.name}"):
            saved = torch.load(sidecar, weights_only=False, map_location="cpu")
        hrf_library = saved["hrf_library"].to(device)
        if verbose:
            print(f"  Loaded HRF library from {sidecar}: {tuple(hrf_library.shape)}")
        if hrf_library.ndim == 3 and not pairs:
            sys.exit(
                f"ERROR: {sidecar.name} holds early/late HRF pairs (ffs_hrftdv), fit as "
                f"two columns per condition.\n       Only ffs_reml -hrf_opt builds that "
                f"design; this tool would fit each pair as a single curve."
            )
        if resample and hrf_library.ndim == 3:
            sys.exit(f"ERROR: {sidecar.name} holds HRF pairs, which cannot be resampled here.")
        # The curves are bare samples: their spacing lives only in the metadata.
        # Convolved at another -microtime_dt they stretch or shrink in time, and
        # every voxel gets a shape ffs_hrfopt never chose -- silently.
        saved_meta = saved.get("metadata") or {}
        saved_dt = saved_meta.get("microtime_dt")
        dt_differs = saved_dt is not None and abs(float(saved_dt) - float(microtime_dt)) > 1e-9
        if resample and saved_dt is None:
            sys.exit(
                f"ERROR: {sidecar.name} does not record the step its curves were sampled "
                f"at, so they cannot be put on a {microtime_dt} s grid.\n       Re-run "
                f"ffs_hrfopt, or name the library explicitly."
            )
        if resample and dt_differs:
            hrf_library = _resample_hrf_curves(
                hrf_library.cpu(), float(saved_dt), float(microtime_dt)
            ).to(device)
            if verbose:
                print(f"  Resampled HRF library from {saved_dt} s to {microtime_dt} s")
        elif dt_differs:
            sys.exit(
                f"ERROR: {sidecar.name} was sampled at -microtime_dt {saved_dt}, but this "
                f"run uses {microtime_dt}.\n       The curves would be stretched in time; "
                f"pass -microtime_dt {saved_dt}."
            )
        if saved.get("duration_convolved") and model_durations is not None:
            model_durations = [0.0] * len(model_durations)
            if verbose:
                print(
                    "  Library is duration-convolved: building the design's onsets as "
                    "IMPULSES\n  (the duration is already inside the curves, not applied here)"
                )
    else:
        if library_path is None:
            # Guessing the stock library here fits a same-sized different one
            # silently, and its duration_convolved flag is unknowable.
            sys.exit(
                f"ERROR: {sidecar} not found. The HRF indices from -hrfopt_prefix "
                f"{prefix} mean nothing without the library they were chosen from;\n"
                f"       re-run ffs_hrfopt, or pass that library with -hrf_library."
            )
        hrf_library = get_hrf_library(
            mode="library",
            stim_duration=0.0,
            microtime_dt=microtime_dt,
            library_path=library_path,
            device=device,
        )
        if verbose:
            print(f"  Loaded custom HRF library from {library_path}")
            print(f"  Using HRF library with {len(hrf_library)} HRFs")

    assign_unassigned_hrf(
        hrf_indices,
        # A pair is ranked by its early curve when picking the fallback entry.
        hrf_library[:, 0] if hrf_library.ndim == 3 else hrf_library,
        microtime_dt,
        canonical_mode=str(saved_meta.get("canonical_mode") or "spmg1"),
        verbose=verbose,
    )

    if n_needed > len(hrf_library):
        sys.exit(
            f"ERROR: the HRF indices from -hrfopt_prefix {prefix} reach index "
            f"{n_needed - 1}, but the library in hand has only {len(hrf_library)} "
            f"curves.\n       They were selected from a different library; point "
            f"-hrf_library at the one ffs_hrfopt used, or re-run ffs_hrfopt so "
            f"{sidecar.name} sits beside the index map."
        )
    return hrf_library, model_durations


def assign_unassigned_hrf(
    hrf_indices: torch.Tensor | np.ndarray,
    hrf_library: torch.Tensor | np.ndarray,
    microtime_dt: float,
    *,
    canonical_mode: str = "spmg1",
    verbose: bool = True,
) -> int | None:
    """Give voxels with no HRF assignment (index < 0) a curve, **in place**.

    ffs_hrfopt leaves voxels outside its mask unassigned (0 on disk, -1 once
    0-based), and -1 indexes the LAST curve -- arbitrary, and in the stock
    library the slowest.  They take the library curve closest to the canonical
    HRF instead (:func:`closest_to_canonical_index`): the assumption a
    voxel-agnostic analysis would have made.  Returns the index used, or None
    when every voxel was assigned.
    """
    from fastfuncstuff.design.hrf_selection import closest_to_canonical_index

    unassigned = hrf_indices < 0
    n_unassigned = int(unassigned.sum())
    if n_unassigned == 0:
        return None
    fallback = closest_to_canonical_index(hrf_library, microtime_dt, canonical_mode)
    hrf_indices[unassigned] = fallback
    if verbose:
        print(
            f"  {n_unassigned:,} voxel(s) have no ffs_hrfopt assignment (outside its "
            f"mask): using the curve closest to canonical {canonical_mode.upper()} "
            f"(index {fallback})"
        )
    return fallback


def load_hrf_index_for_input(prefix: str, header, mask: np.ndarray | None = None) -> torch.Tensor:
    """Per-location HRF indices from an ``ffs_hrfopt`` prefix, in the input's domain.

    *header* is the analysed data's header: a surface input reads
    ``<stem>_hrf_index.shape.gii`` (and refuses another mesh's map), a volume
    ``<stem>_hrf_index<ext>``, and paired input (a ``PairedHeader``) both,
    concatenated in data order. Running ffs_hrfopt once per domain with the same
    prefix leaves exactly that pair on disk.  Unassigned voxels come back as -1;
    :func:`load_hrfopt_library` gives them a curve once the library is known.
    """
    import torch

    from fastfuncstuff.glm.ridge import load_hrf_indices
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.gifti import surface_meta

    paired = sys.modules.get("fastfuncstuff.io.paired")
    if paired is not None and isinstance(header, paired.PairedHeader):
        flat = None if mask is None else np.asarray(mask).reshape(-1)
        parts = (
            (header.volume_header, slice(0, header.n_volume)),
            (header.surface_header, slice(header.n_volume, None)),
        )
        return torch.cat(
            [
                load_hrf_index_for_input(prefix, part, None if flat is None else flat[span])
                for part, span in parts
            ]
        )

    expected = surface_meta(header)
    path = hrf_index_path(prefix, expected is not None)
    if not Path(path).exists():
        raise FileNotFoundError(
            f"HRF index file not found: {path} (from ffs_hrfopt -prefix {prefix})"
        )
    if expected is not None:
        found = surface_meta(load_nifti(path).header) or {}
        if found.get("mesh_fingerprint") != expected.get("mesh_fingerprint"):
            raise ValueError(f"{path} is on a different mesh than the input data")
    return load_hrf_indices(path, mask=mask)


def save_volume_nifti(
    data_flat: torch.Tensor | np.ndarray,
    filename: str,
    volume_shape: tuple,
    affine: np.ndarray,
    mask_flat: np.ndarray | None = None,
    header: object | None = None,
):
    """
    Reshape flat data to 3D volume and save as NIfTI file.

    Parameters
    ----------
    data_flat : torch.Tensor or np.ndarray
        Flat data (n_voxels,) to reshape to 3D
    filename : str
        Output NIfTI filename
    volume_shape : tuple
        Shape of 3D volume (x, y, z)
    affine : np.ndarray
        Affine matrix for NIfTI file
    mask_flat : np.ndarray, optional
        Flattened brain mask. If provided, unmasks data before saving.
    header : nibabel header, optional
        NIfTI header to preserve (AFNI space/view info, etc.).
    """
    import torch

    from fastfuncstuff.io.afni import save_nifti

    # Convert to numpy if tensor
    if torch.is_tensor(data_flat):
        data_np = data_flat.cpu().numpy()
    else:
        data_np = data_flat

    # Unmask if needed
    if mask_flat is not None:
        full_data = np.zeros(mask_flat.size, dtype=data_np.dtype)
        full_data[mask_flat] = data_np
        data_3d = full_data.reshape(volume_shape)
    else:
        data_3d = data_np.reshape(volume_shape)

    save_nifti(data_3d, output_path=filename, affine=affine, header=header)


def save_r2_ceiling_stack(
    layers: Sequence[tuple[torch.Tensor | np.ndarray | None, str]],
    filename: str,
    volume_shape: tuple,
    affine: np.ndarray,
    mask_flat: np.ndarray | None = None,
    header: object | None = None,
) -> str:
    """Save an R2 map together with the ceiling that interprets it, as one stack.

    A held-out R2 of 0.08 means nothing on its own -- it is excellent where the
    reproducible signal tops out at 0.09 and poor where the ceiling is 0.4 -- so
    the ceiling and the ``explainable_R2`` ratio belong in the same file as the
    map they qualify, as labelled sub-briks. Loose sibling files invite two
    mistakes this prevents: reading an R2 without its ceiling, and dividing one
    R2 by another R2's ceiling. The second is the dangerous one, because the
    result looks perfectly plausible.

    ``layers`` is ordered ``[(r2, label), (ceiling, ...), (explainable, ...)]``;
    entries whose map is ``None`` are dropped, so a run without a ceiling writes
    a plain 3-D map rather than a one-volume stack. **The caller is responsible
    for passing the R2 the ceiling was actually built from** -- for several tools
    that is not the map with the most obvious filename.

    Used by ffs_denoise, ffs_ridge, ffs_hrfopt, ffs_reml and ffs_z_denoisatorial so
    the family's outputs can be read the same way and compared to each other.
    """
    import torch

    from fastfuncstuff.io.afni import save_nifti

    volumes: list[np.ndarray] = []
    labels: list[str] = []
    for values, label in layers:
        if values is None:
            continue
        flat = values.detach().cpu().numpy() if torch.is_tensor(values) else np.asarray(values)
        flat = flat.astype(np.float32, copy=False)
        if mask_flat is not None:
            full = np.zeros(mask_flat.size, dtype=np.float32)
            full[mask_flat] = flat
            flat = full
        volumes.append(flat.reshape(volume_shape))
        labels.append(label)

    if not volumes:
        raise ValueError("save_r2_ceiling_stack needs at least one non-None map")

    stacked = np.stack(volumes, axis=-1) if len(volumes) > 1 else volumes[0]
    save_nifti(
        stacked,
        output_path=filename,
        affine=affine,
        header=header,
        brick_labels=labels if len(labels) > 1 else None,
    )
    return filename


def save_4d_nifti(
    data_flat: torch.Tensor | np.ndarray,
    filename: str,
    volume_shape: tuple,
    affine: np.ndarray,
    mask_flat: np.ndarray | None = None,
    header: object | None = None,
    brick_labels: list[str] | None = None,
):
    """
    Reshape (n_voxels, n_volumes) flat data to 4D and save as NIfTI file.

    Parameters
    ----------
    data_flat : torch.Tensor or np.ndarray
        Flat data (n_voxels, n_volumes) to reshape to 4D
    filename : str
        Output NIfTI filename
    volume_shape : tuple
        Shape of 3D volume (x, y, z)
    affine : np.ndarray
        Affine matrix for NIfTI file
    mask_flat : np.ndarray, optional
        Flattened brain mask. If provided, unmasks data before saving.
    header : nibabel header, optional
        NIfTI header to preserve (AFNI space/view info, etc.).
    brick_labels : list of str, optional
        Per-volume labels. Worth passing whenever the fourth axis is not time --
        an unlabelled stack of parameter maps is unreadable in a viewer.
    """
    import torch

    from fastfuncstuff.io.afni import save_nifti

    # Convert to numpy if tensor
    if torch.is_tensor(data_flat):
        data_np = data_flat.cpu().numpy()
    else:
        data_np = data_flat

    n_vols = data_np.shape[1]

    # Unmask if needed
    if mask_flat is not None:
        full_data = np.zeros((mask_flat.size, n_vols), dtype=data_np.dtype)
        full_data[mask_flat, :] = data_np
        data_4d = full_data.reshape((*volume_shape, n_vols))
    else:
        data_4d = data_np.reshape((*volume_shape, n_vols))

    if brick_labels is not None and len(brick_labels) != n_vols:
        raise ValueError(f"brick_labels has {len(brick_labels)} entries for {n_vols} volumes")

    save_nifti(
        data_4d,
        output_path=filename,
        affine=affine,
        header=header,
        brick_labels=brick_labels,
    )


# ============================================================================
# Design-Building Utilities
# ============================================================================


@dataclass
class DesignResult:
    """Result from build_design_from_onsets() or related design building functions."""

    task_design: torch.Tensor | None  # (n_timepoints, n_conditions) or None for per-HRF
    nuisance_per_run: list[torch.Tensor]  # Per-run nuisance blocks
    polort: int | list[int]
    condition_labels: list[str]
    n_timepoints: int
    n_runs: int
    task_indices: list[int] | None = None  # Indices of task regressors
    nuisance_indices: list[int] | None = None  # Indices of nuisance regressors
    ortvec_labels: list[str] | None = None  # Labels for ortvec regressors


# ---------------------------------------------------------------------------
# Nuisance harmonisation: NuisanceBlock + factories + assembler.
#
# Three CLI input modes funnel into the same internal representation
# (a list[NuisanceBlock]). Downstream consumers see one structure.
# ---------------------------------------------------------------------------

# Per-run transforms a nuisance block may declare. Adding one here (plus a
# branch in apply_nuisance_transform) makes it available to every input mode
# and to design.toml's `transform =` field at once.
NUISANCE_TRANSFORMS = ("none", "deriv", "deriv_back", "deriv_fwd", "spikes")
# Transforms whose output width is not the input's: the block's width must be
# measured after transforming, not from the file.
_WIDTH_CHANGING_TRANSFORMS = ("spikes",)


def apply_nuisance_transform(arr: np.ndarray, transform: str) -> np.ndarray:
    """Apply a per-run transform to ONE run's regressor block.

    Derivatives follow ``1d_tool.py`` exactly (afni_util.derivative), including
    the length: the output has as many rows as the input, with the edge row the
    difference cannot reach set to zero.

    - ``deriv`` / ``deriv_back`` — backward difference (``1d_tool.py
      -derivative`` / ``-backward_diff``, the afni_proc.py default):
      ``d[t] = v[t] - v[t-1]``, ``d[0] = 0``.
    - ``deriv_fwd`` — forward difference (``-forward_diff``):
      ``d[t] = v[t+1] - v[t]``, ``d[-1] = 0``. Same regressor shifted one TR;
      which one you want depends on where you think the artefact sits relative
      to the motion.

    Per run is not an optimisation: differencing across a run boundary turns the
    between-run offset into a spike in a regressor that then eats real signal.

    - ``spikes`` — a censor keep mask (one 0/1 column, 0 = censor, as ffs_moco
      ``-censor`` writes) becomes one one-hot column per censored TR
      (``1d_tool.py -write_censor_spikes``). For OLS this is exactly dropping
      those rows; prefer ffs_reml ``-censor`` for an ARMA noise model. A run with
      nothing censored comes out with zero columns.
    """
    if transform in (None, "", "none"):
        return arr
    if transform == "spikes":
        from fastfuncstuff.processing.censor import censor_to_spikes

        a = np.asarray(arr)
        a = a.reshape(len(a), -1)
        if a.shape[1] != 1 or not np.isin(a, (0, 1)).all():
            raise ValueError(
                "the spikes transform takes a censor keep mask: one column of 0 (censor) "
                f"and 1 (keep), got shape {a.shape}"
            )
        return censor_to_spikes(a[:, 0])
    a = np.asarray(arr, dtype=np.float64)
    out = np.zeros_like(a)
    if transform in ("deriv", "deriv_back"):
        out[1:] = a[1:] - a[:-1]
    elif transform == "deriv_fwd":
        out[:-1] = a[1:] - a[:-1]
    else:
        raise ValueError(f"unknown nuisance transform {transform!r} (known: {NUISANCE_TRANSFORMS})")
    return out


def split_label_transform(label: str) -> tuple[str, str]:
    """Split an ortvec LABEL into ``(label, transform)``.

    ``motion:deriv`` → ``("motion", "deriv")``; a bare label → transform "none".
    One modifier syntax for all four ``-ortvec*`` flags beats four parallel
    flag families, and it round-trips to design.toml's `transform =` field.
    """
    if ":" not in label:
        return label, "none"
    base, _, tf = label.rpartition(":")
    if tf not in NUISANCE_TRANSFORMS:
        raise ValueError(
            f"unknown transform {tf!r} in ortvec label {label!r} "
            f"(known: {', '.join(NUISANCE_TRANSFORMS)})"
        )
    return base, tf


@dataclass
class NuisanceBlock:
    """A labelled set of nuisance regressors with explicit per-run mapping.

    ``per_run[i]`` is either an ``(n_timepoints_i, n_cols_block)`` array of
    regressor values for run ``i`` (any dtype; coerced to float32 on use)
    or ``None`` meaning "this block contributes nothing to run ``i``"
    (zero columns get padded in at assembly time).

    Runs with fewer columns than the block's widest run are zero-padded
    on the right during ``get_run``. This is what makes variable-PC-count-
    per-run paths (e.g. after Kay-style PC selection) representable
    without forcing the user to pre-pad.

    Note: data is stored raw. Per-run demeaning happens at assembly,
    not here, so the original input remains inspectable.
    """

    label: str
    per_run: list[np.ndarray | None]
    column_names: list[str] | None = None
    # Provenance: filename that fed each run (None where the block is empty).
    source: list[str | None] = field(default_factory=list)
    # True → per-run regressors that must be expanded BLOCK-DIAGONALLY (each run
    # gets its own columns, zero outside that run), like the polynomials — this is
    # the -ortvec_run / -ortvec_glob case (distinct per-run files). False → a single
    # full-length regressor SHARED across runs (AFNI -ortvec semantics).
    block_diagonal: bool = False
    # Per-run transform applied in get_run (see apply_nuisance_transform). Stored
    # rather than baked in so per_run stays the file's raw content, inspectable.
    transform: str = "none"

    def __post_init__(self):
        # A spike lives in one run. Shared (-ortvec) semantics would merge run 1's
        # first spike and run 2's first spike into ONE regressor with two ones --
        # censoring neither TR.
        if self.transform == "spikes":
            self.block_diagonal = True
        if not self.source:
            self.source = [None] * len(self.per_run)
        elif len(self.source) != len(self.per_run):
            raise ValueError(
                f"NuisanceBlock {self.label!r}: source has "
                f"{len(self.source)} entries but per_run has {len(self.per_run)}"
            )

    @property
    def n_columns(self) -> int:
        """Max columns across runs — the assembled block's width."""
        if self.transform in _WIDTH_CHANGING_TRANSFORMS:
            widths = (self.transformed_run(i) for i in range(len(self.per_run)))
            return max((m.shape[1] for m in widths if m is not None), default=0)
        return max((m.shape[1] for m in self.per_run if m is not None), default=0)

    def transformed_run(self, run_idx: int) -> np.ndarray | None:
        """Run ``run_idx`` with the block's transform applied, unpadded (None if empty).

        The one place the transform is applied: the block-diagonal assembly
        once read ``per_run`` directly and silently fitted the raw columns of
        an ``-ortvec_run FILE:deriv`` block.
        """
        m = self.per_run[run_idx]
        if m is None:
            return None
        return apply_nuisance_transform(m, self.transform).astype(np.float32, copy=False)

    def get_run(self, run_idx: int, run_length: int) -> np.ndarray:
        """Return ``(run_length, n_columns)`` for ``run_idx``, zero-padded.

        Empty runs (per_run[run_idx] is None) → all zeros.
        Short-column runs → right-padded with zero columns.
        """
        ncols = self.n_columns
        m = self.per_run[run_idx]
        if m is None:
            return np.zeros((run_length, ncols), dtype=np.float32)
        if m.shape[0] != run_length:
            raise ValueError(
                f"NuisanceBlock {self.label!r}: run {run_idx} has "
                f"{m.shape[0]} rows, design expects {run_length}"
            )
        # Transform before padding: the zero columns of a short run must stay
        # zero, and the derivative is defined on this run's rows alone.
        m = self.transformed_run(run_idx)
        assert m is not None
        if m.shape[1] < ncols:
            pad = np.zeros((run_length, ncols - m.shape[1]), dtype=np.float32)
            return np.hstack([m, pad])
        return m

    def get_column_names(self) -> list[str]:
        ncols = self.n_columns
        if self.column_names is not None and len(self.column_names) == ncols:
            return list(self.column_names)
        return [f"{self.label}_{i:02d}" for i in range(ncols)]


@dataclass
class NuisanceAssembly:
    """Result of assembling polort + nuisance blocks (+ optional noise PCs)
    into per-run nuisance design matrices.

    Attributes
    ----------
    per_run : list[torch.Tensor]
        One tensor per run, shape ``(run_length_i, n_total_cols_i)``.
    per_run_column_names : list[list[str]]
        Names for each column of each run's matrix. Lengths match
        ``per_run[i].shape[1]``.
    blocks : list[NuisanceBlock]
        The blocks consumed (after factory-time loading), for downstream
        provenance / sidecar emission.
    """

    per_run: list[torch.Tensor]
    per_run_column_names: list[list[str]]
    blocks: list[NuisanceBlock]


# Regex priority list for `-ortvec_glob` filename → run-index inference.
# Try most-specific (BIDS) first; fall through to broad / trailing-number
# heuristics. Each must yield an all-files-matched, unique, in-bounds
# assignment to succeed. If none does, the caller gets a list of what
# was tried so it can pick a different input mode.
_RUN_INDEX_PATTERNS = (
    (r"_run-(\d+)_", "BIDS _run-N_"),
    (r"_run-(\d+)\b", "BIDS _run-N"),
    (r"_run(\d+)_", "_runN_"),
    (r"_run(\d+)\b", "_runN"),
    (r"[._]run[-_]?(\d+)", "broad .run-N / _run_N"),
    # AFNI-style short run token: `.r001_`, `_r6.`, etc. X may be zero-padded.
    # Requires a . or _ before the `r` so it doesn't fire inside ordinary words.
    (r"[._]r(\d+)_", "rN_ (e.g. .r001_)"),
    (r"[._]r(\d+)\b", "rN (e.g. _r06)"),
    (r"(\d+)\.[^.]+$", "trailing N before extension"),
    (r"(\d+)\D*$", "trailing N"),
)


def _infer_run_indices_from_filenames(
    names: list[str],
    n_runs: int,
    allow_sequential_fallback: bool = False,
) -> list[int]:
    """Try patterns in priority order; return 0-indexed run for each name.

    A pattern succeeds when it (a) matches every name, (b) yields unique
    run numbers, and (c) all numbers fall in ``[1, n_runs]``. The first
    success wins.

    Token patterns come first because they stay correct even when the files
    would sort in the wrong order (``r1, r10, r2``). Only if every pattern
    fails do we consider the count: when ``allow_sequential_fallback`` is set
    and the number of files exactly equals ``n_runs``, the caller-sorted list
    is trusted 1:1 (file *i* → run *i*). This is what lets un-tokenised but
    complete file sets work without any BIDS-style naming. If neither route
    resolves, raise ``ValueError`` listing what each pattern tried.
    """
    failures: list[str] = []
    for pat, desc in _RUN_INDEX_PATTERNS:
        matches = [re.search(pat, n, re.IGNORECASE) for n in names]
        if not all(matches):
            unmatched = [n for n, m in zip(names, matches, strict=False) if not m]
            failures.append(f"{desc}: did not match {unmatched[:3]}")
            continue
        nums = [int(m.group(1)) for m in matches if m is not None]
        dup_counts = Counter(nums)
        dups = [n for n, c in dup_counts.items() if c > 1]
        if dups:
            failures.append(f"{desc}: duplicate run numbers {sorted(dups)}")
            continue
        if any(n < 1 or n > n_runs for n in nums):
            failures.append(f"{desc}: out-of-range run numbers {sorted(nums)} for n_runs={n_runs}")
            continue
        return [n - 1 for n in nums]

    # No run token parsed. If the glob is already complete (one file per run),
    # sorted order is unambiguous — assign sequentially rather than erroring.
    if allow_sequential_fallback and len(names) == n_runs:
        return list(range(n_runs))

    raise ValueError(
        "Could not infer per-run indices from filenames. Patterns tried:\n  "
        + "\n  ".join(failures)
        + f"\n  Files: {names}\n"
        + (
            f"  Sequential fallback not used: {len(names)} files vs {n_runs} runs "
            "(counts must match to assign by sorted order).\n"
            if allow_sequential_fallback
            else ""
        )
        + "Use -ortvec_run FILE LABEL RUN to assign explicitly, or rename "
        "files to a BIDS-style _run-NN_ pattern."
    )


def _slice_full_length_per_run(
    arr: np.ndarray,
    run_starts: list[int],
    n_timepoints: int,
) -> list[np.ndarray]:
    n_runs = len(run_starts)
    out = []
    for i in range(n_runs):
        end = run_starts[i + 1] if i < n_runs - 1 else n_timepoints
        out.append(arr[run_starts[i] : end])
    return out


def run_lengths_from_starts(run_starts: list[int], n_timepoints: int) -> list[int]:
    """Per-run TR counts implied by ``run_starts`` and the concatenated length.

    Re-exported from :mod:`fastfuncstuff.design.matrices` so CLI and library
    code cannot drift apart on how runs are split.
    """
    from fastfuncstuff.design.matrices import run_lengths_from_starts as _impl

    return _impl(run_starts, n_timepoints)


def make_nuisance_block_from_full_length(
    path: str | Path,
    label: str,
    run_starts: list[int],
    n_timepoints: int,
    transform: str = "none",
    trim: TrimSpec | None = None,
) -> NuisanceBlock:
    """Mode 1: one file with rows for *all* runs concatenated (pre-padded).

    Under ``-drop_first``/``-drop_last`` the file may be either already trimmed
    (matching the loaded data) or at the original acquired length, in which case
    each run's block is trimmed here. Regressors like motion parameters are
    produced from the untrimmed run, so demanding a pre-trimmed file would make
    the flag unusable with the files people actually have.
    """
    from fastfuncstuff.design.hrf_selection import load_nuisance_file
    from fastfuncstuff.design.trim import trim_run_series

    arr = load_nuisance_file(path)
    trimmed_lengths = run_lengths_from_starts(run_starts, n_timepoints)

    if trim is not None and trim.active and arr.shape[0] != n_timepoints:
        # Walk the file on its own (untrimmed) run grid and trim each block.
        untrimmed = [n + trim.total for n in trimmed_lengths]
        if arr.shape[0] != sum(untrimmed):
            raise ValueError(
                f"{path}: has {arr.shape[0]} rows, but the design has {n_timepoints} "
                f"timepoints after dropping {trim.describe()} per run "
                f"(an untrimmed file would have {sum(untrimmed)} rows)."
            )
        blocks = []
        off = 0
        for i, n_un in enumerate(untrimmed):
            blocks.append(trim_run_series(arr[off : off + n_un], trimmed_lengths[i], trim, path))
            off += n_un
        per_run = blocks
        return NuisanceBlock(
            label=label,
            per_run=per_run,
            source=[str(path)] * len(run_starts),
            transform=transform,
        )

    if arr.shape[0] != n_timepoints:
        raise ValueError(
            f"{path}: has {arr.shape[0]} rows, design has {n_timepoints} total timepoints"
        )
    per_run = _slice_full_length_per_run(arr, run_starts, n_timepoints)
    return NuisanceBlock(
        label=label,
        per_run=per_run,
        source=[str(path)] * len(run_starts),
        transform=transform,
    )


def make_nuisance_block_from_per_run_file(
    path: str | Path,
    label: str,
    run_idx_1based: int,
    run_starts: list[int],
    n_timepoints: int,
    transform: str = "none",
    trim: TrimSpec | None = None,
) -> NuisanceBlock:
    """Mode 2: one file that covers exactly one run; other runs get zeros.

    Accepts a trimmed or an untrimmed file (see
    :func:`make_nuisance_block_from_full_length`).
    """
    from fastfuncstuff.design.hrf_selection import load_nuisance_file
    from fastfuncstuff.design.trim import trim_run_series

    n_runs = len(run_starts)
    run_idx = run_idx_1based - 1
    if not (0 <= run_idx < n_runs):
        raise ValueError(f"run index {run_idx_1based} out of range [1, {n_runs}] for {path}")
    expected = (run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints) - run_starts[
        run_idx
    ]
    arr = load_nuisance_file(path)
    if trim is not None and trim.active:
        arr = trim_run_series(arr, expected, trim, path)
    elif arr.shape[0] != expected:
        raise ValueError(
            f"{path}: has {arr.shape[0]} rows, run {run_idx_1based} has {expected} timepoints"
        )
    per_run: list[np.ndarray | None] = [None] * n_runs
    per_run[run_idx] = arr
    source: list[str | None] = [None] * n_runs
    source[run_idx] = str(path)
    return NuisanceBlock(
        label=label, per_run=per_run, source=source, block_diagonal=True, transform=transform
    )


def make_nuisance_block_from_glob(
    pattern: str,
    label: str,
    run_starts: list[int],
    n_timepoints: int,
    transform: str = "none",
    trim: TrimSpec | None = None,
) -> NuisanceBlock:
    """Mode 3: glob matches N files; infer per-file run index from filename.

    Runs absent from the glob are zero-padded into the block. Each matched file
    may be trimmed or untrimmed (see :func:`make_nuisance_block_from_full_length`).
    """
    from fastfuncstuff.design.hrf_selection import load_nuisance_file
    from fastfuncstuff.design.trim import trim_run_series

    # glob reads [0..7] as a character class, so a pattern carrying a 1D column
    # selector would match nothing. Split it off, glob the bare pattern, and
    # re-attach it to each match for load_nuisance_file to act on.
    from fastfuncstuff.io.headers import split_1d_selector_suffix

    glob_pattern, selector = split_1d_selector_suffix(pattern)
    matched = sorted(Path(p) for p in glob_module.glob(glob_pattern))
    if not matched:
        raise ValueError(f"-ortvec_glob {pattern!r}: matched no files")

    n_runs = len(run_starts)
    run_indices_0 = _infer_run_indices_from_filenames(
        [p.name for p in matched],
        n_runs=n_runs,
        allow_sequential_fallback=True,
    )

    per_run: list[np.ndarray | None] = [None] * n_runs
    source: list[str | None] = [None] * n_runs
    for path, run_idx in zip(matched, run_indices_0, strict=False):
        expected = (run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints) - run_starts[
            run_idx
        ]
        arr = load_nuisance_file(f"{path}{selector}")
        if trim is not None and trim.active:
            arr = trim_run_series(arr, expected, trim, path)
        elif arr.shape[0] != expected:
            raise ValueError(
                f"{path}: has {arr.shape[0]} rows, run {run_idx + 1} has {expected} timepoints"
            )
        per_run[run_idx] = arr
        # Provenance keeps the selector: "which columns" is part of what was used.
        source[run_idx] = f"{path}{selector}"

    return NuisanceBlock(
        label=label, per_run=per_run, source=source, block_diagonal=True, transform=transform
    )


def glt_from_contrast_files(
    paths: list[str],
    stim_labels: list[str],
    stim_bots: list[int],
    stim_tops: list[int],
    n_columns: int,
    extra_labels: list[str] | None = None,
) -> tuple[list[str], list[np.ndarray]]:
    """Resolve ``[[contrasts]]`` TOML fragments into full-width GLT rows.

    ``stim_labels[i]`` owns design columns ``stim_bots[i]..stim_tops[i]``, so a
    contrast names conditions and the weight spreads over their basis columns
    exactly as ``-gltsym`` does. Each matrix is ``(1, n_columns)``: the fit only
    computes t-tests, so a list-valued ``sym`` (an F-test) is refused here
    rather than failing deep inside the GLS loop.
    """
    from fastfuncstuff.design.builder import glt_rows_to_matrix
    from fastfuncstuff.design.spec import check_contrasts, parse_contrasts_text, resolve_contrast

    contrasts = []
    for path in paths:
        contrasts.extend(parse_contrasts_text(Path(path).read_text(), str(path)))
    problems = check_contrasts(contrasts, stim_labels, extra_labels)
    if problems:
        raise ValueError("-contrasts: " + "; ".join(problems))
    stim_ranges = {
        label: (int(bot), int(top))
        for label, bot, top in zip(stim_labels, stim_bots, stim_tops, strict=False)
    }
    column_labels = [""] * n_columns
    labels, matrices = [], []
    for c in contrasts:
        rows = resolve_contrast(c, stim_labels, extra_labels)
        if len(rows) > 1:
            raise ValueError(
                f"-contrasts: '{c.label}' has several rows (an F-test); ffs_reml computes "
                "t-test contrasts only. Split it into one contrast per row."
            )
        labels.append(c.label)
        matrices.append(glt_rows_to_matrix(rows, column_labels, stim_ranges))
    return labels, matrices


def _round_places(value: str) -> int:
    try:
        places = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{value!r}: -round_onsets takes whole decimal places, like -round_durations "
            "(1 = tenths). To snap onsets to TR boundaries use -round_onsets_tr [THRESHOLD]."
        ) from None
    if places < 0:
        raise argparse.ArgumentTypeError("-round_onsets PLACES must be 0 or more")
    return places


def add_round_onsets_arguments(parser_or_group, hyphen: bool = False) -> None:
    """Register ``-round_onsets PLACES`` and ``-round_onsets_tr [THRESHOLD]``.

    Two different operations get two different flags. ``-round_onsets`` was once
    the TR snap here but meant decimal places in the design TOML, ``-round_durations``
    and autoproc, so ``-round_onsets 1`` silently floored every onset to its TR start.
    Pair with :func:`apply_onset_rounding`. ``hyphen`` picks the spelling shown in help.
    """
    sep = "-" if hyphen else "_"
    parser_or_group.add_argument(
        f"-round{sep}onsets",
        dest="round_onsets",
        type=_round_places,
        default=None,
        metavar="PLACES",
        help="Round onsets to PLACES decimal places (1 = tenths), like -round_durations "
        "and the TOML's round_onset. Not a TR snap: see -round_onsets_tr.",
    )
    parser_or_group.add_argument(
        f"-round{sep}onsets{sep}tr",
        dest="round_onsets_tr",
        nargs="?",
        const=0.7,
        type=float,
        default=None,
        metavar="THRESHOLD",
        help="Snap onsets to TR boundaries. An onset THRESHOLD or more of the way through a "
        "TR rounds up, otherwise down (default 0.7, biased to floor; 0.5 = nearest TR). "
        "Moves events by up to a TR, so it is for TR-locked designs and FIR.",
    )


def apply_onset_rounding(
    args, all_onsets, tr: float, microtime_offset: float = 0.0, verbose: bool = True
):
    """Apply ``-round_onsets`` (decimals) then ``-round_onsets_tr`` (TR snap)."""
    from fastfuncstuff.design.builder import round_onsets, round_onsets_places

    if getattr(args, "round_onsets", None) is not None:
        all_onsets = round_onsets_places(all_onsets, args.round_onsets)
        if verbose:
            print(f"\nOnsets rounded to {args.round_onsets} decimal place(s)")
    threshold = getattr(args, "round_onsets_tr", None)
    if threshold is not None:
        all_onsets = round_onsets(
            all_onsets, tr, threshold=threshold, microtime_offset=microtime_offset
        )
        if verbose:
            where = (
                f" (sample times, {microtime_offset:g} s into each TR)" if microtime_offset else ""
            )
            print(f"\nOnsets snapped to TR boundaries{where} (threshold={threshold:.2f})")
    return all_onsets


def _ortvec_value(flag: str, example: str):
    """Reject a value that is really the next flag, i.e. a missing positional.

    argparse hands the following flag to a multi-value option when an argument is
    left out (`-ortvec_glob PATTERN -round_durations 1` -> LABEL='-round_durations'),
    then reports the flag's value as "unrecognized arguments: 1".
    """

    def check(value: str) -> str:
        if value.startswith("-"):
            raise argparse.ArgumentTypeError(
                f"{value!r} starts with '-', so it is a flag, not a value for {flag}. "
                f"{flag} takes all of its arguments: {flag} {example}. "
                "You probably left one out."
            )
        return value

    return check


def add_ortvec_arguments(parser_or_group, include_legacy: bool = True, prefix: str = "") -> None:
    """Register `-ortvec`, `-ortvec_run`, `-ortvec_glob`, `-ortvec_concat` on a parser/group.

    All four are repeatable. The CLI then funnels them through
    `collect_nuisance_blocks(args, ...)` to get a `list[NuisanceBlock]`.
    Any per-CLI guard in front of that call must test all four flags
    (a subset guard silently drops the omitted mode).

    `prefix` registers a second, independent family (e.g. `prefix="test_"` gives
    `-test_ortvec` …) so one CLI can carry nuisance for two different datasets.
    Pass the same prefix to `collect_nuisance_blocks`.

    Every LABEL accepts a `:transform` modifier (see NUISANCE_TRANSFORMS), so
    the same file can enter twice — once raw, once differenced — without a
    parallel flag family per transform.
    """
    full_note = (
        "\nLABEL may carry a transform modifier: LABEL:deriv (per-run backward "
        "difference, as 1d_tool.py -derivative), LABEL:deriv_fwd (forward "
        "difference), LABEL:deriv_back (explicit synonym of :deriv), LABEL:spikes "
        "(a censor keep mask from ffs_moco -censor, expanded to one 1-at-the-TR "
        "column per censored TR; ffs_reml should prefer -censor)."
        "\nFILE may carry AFNI 1D selectors: [cols] and {rows}, the same way round as"
        " AFNI reads them for a .1D file. Quote them so the shell does not expand the"
        " brackets.\n"
        "  'pcs.1D[0..8]'    first 9 columns -- e.g. run with 9 noise PCs\n"
        "  'pcs.1D[0,2,5]'   those three columns\n"
        "  'pcs.1D[0..$(2)]' every 2nd column\n"
        "  'pcs.1D{10..$}'   drop the first 10 ROWS\n"
        "Reading a PC-count curve and then rerunning at a chosen count is what this is"
        " for: ffs_denoise writes all components to {prefix}_runNN_PCs.txt, and"
        " '...PCs.txt[0..8]' feeds back exactly the first 9."
    )
    # argparse would derive these dests itself, but the prefixed family relies
    # on them matching what collect_nuisance_blocks(prefix=...) looks up.
    p = prefix
    dash = prefix.replace("_", "-")
    # The modifier/selector note is spelled out once, on the first flag registered;
    # repeating it on every sibling tripled the help without adding anything.
    first = f"-{p}ortvec" if include_legacy else f"-{p}ortvec_run"
    notes = iter([full_note])

    def note() -> str:
        return next(notes, f"\nLABEL modifiers and FILE selectors: as {first}.")

    if include_legacy:
        parser_or_group.add_argument(
            f"-{p}ortvec",
            dest=f"{p}ortvec",
            action="append",
            nargs=2,
            type=_ortvec_value(f"-{p}ortvec", "motion.1D motion"),
            metavar=("FILE", "LABEL"),
            help=(
                "Full-length nuisance regressors (pre-concatenated across all runs). "
                f"Repeatable: -{p}ortvec motion.1D motion -{p}ortvec physio.1D physio" + note()
            ),
        )
    parser_or_group.add_argument(
        f"-{p}ortvec_run",
        f"-{dash}ortvec-run",
        dest=f"{p}ortvec_run",
        action="append",
        nargs=3,
        type=_ortvec_value(f"-{p}ortvec_run", "motion_r1.1D motion 1"),
        metavar=("FILE", "LABEL", "RUN"),
        help=(
            "Per-run nuisance regressors; RUN is 1-based run index. Other runs are zero-padded. "
            f"Repeatable: -{p}ortvec_run motion_r1.1D motion 1 "
            f"-{p}ortvec_run motion_r2.1D motion 2" + note()
        ),
    )
    parser_or_group.add_argument(
        f"-{p}ortvec_glob",
        f"-{dash}ortvec-glob",
        dest=f"{p}ortvec_glob",
        action="append",
        nargs=2,
        type=_ortvec_value(f"-{p}ortvec_glob", "'motion_run-*.1D' motion"),
        metavar=("PATTERN", "LABEL"),
        help=(
            "Glob matching per-run nuisance files; run index inferred from filename "
            "(BIDS-style `_run-N_` preferred). Missing runs zero-padded. "
            f"Repeatable: -{p}ortvec_glob 'motion_run-*.1D' motion" + note()
        ),
    )
    parser_or_group.add_argument(
        f"-{p}ortvec_concat",
        f"-{dash}ortvec-concat",
        dest=f"{p}ortvec_concat",
        action="append",
        nargs=2,
        type=_ortvec_value(f"-{p}ortvec_concat", "'mot_demean.r0*.1D' motion"),
        metavar=("PATTERN", "LABEL"),
        help=(
            "Glob matching N already-full-length per-run files (e.g. AFNI "
            "mot_demean.r0N.1D — each spans every run with zeros outside its own). "
            f"Expanded into N -{p}ortvec entries labelled LABEL01, LABEL02, … "
            "(width auto-padded from n_runs). Repeatable: "
            f"-{p}ortvec_concat 'mot_demean.r0*.1D' motion"
        ),
    )


def add_noise_comps_arguments(parser_or_group) -> None:
    """Register the repeatable ``-noise_comps MAP N_COMPS ERODE`` flag.

    Pair with :func:`collect_noise_comp_blocks`, which turns each use into a per-run
    NuisanceBlock that rides the same path as ``-ortvec``.
    """
    parser_or_group.add_argument(
        "-noise_comps",
        dest="noise_comps",
        action="append",
        nargs=3,
        metavar=("MAP", "N_COMPS", "ERODE"),
        help=(
            "Per-run noise components from the voxels of a tissue map (aCompCor-style). "
            "MAP is a probability map or mask (e.g. white matter, CSF); it is resampled onto "
            "the data grid if the grids differ, thresholded at 0.5, then eroded by ERODE "
            "voxels of the DATA grid (0 = no erosion). N_COMPS PCs are taken per run, after "
            "that run's polynomials and -ortvec regressors (e.g. motion) are projected out of "
            "the tissue voxels, so the components carry noise those do not already explain. "
            "The components enter as per-run nuisance, exactly like -ortvec_run. Computed from "
            "the unblurred, unscaled data. Repeatable: "
            "-noise_comps wm_prob.nii.gz 5 1 -noise_comps csf_prob.nii.gz 5 0"
        ),
    )


def collect_noise_comp_blocks(
    args,
    input_files: list,
    run_starts: list[int],
    nuisance_per_run: list[torch.Tensor],
    trim: TrimSpec | None = None,
    device: torch.device | None = None,
    verbose: bool = False,
) -> list[NuisanceBlock]:
    """One NuisanceBlock per ``-noise_comps`` use.

    ``nuisance_per_run`` is what gets projected out of the tissue voxels before each run's
    PCA: the run's polynomials and user nuisance blocks, NOT earlier -noise_comps blocks,
    so each map's components are defined independently of the flag order.
    """
    specs = getattr(args, "noise_comps", None) or []
    if not specs:
        return []
    from fastfuncstuff.denoise.tissue_comps import (
        reference_grid,
        tissue_mask_on_grid,
        tissue_noise_components,
    )

    ref_shape, ref_affine = reference_grid(input_files[0])
    blocks = []
    used_labels: set[str] = set()
    for map_path, n_str, erode_str in specs:
        try:
            n_comps, erode = int(n_str), int(erode_str)
        except ValueError:
            raise ValueError(
                f"-noise_comps {map_path} {n_str} {erode_str}: N_COMPS and ERODE must be integers"
            ) from None
        if n_comps < 1 or erode < 0:
            raise ValueError(f"-noise_comps {map_path}: need N_COMPS >= 1 and ERODE >= 0")
        mask, counts = tissue_mask_on_grid(
            map_path, ref_shape, ref_affine, erode=erode, device=device
        )
        stem = Path(map_path).name.split(".")[0]
        label = f"ncomp_{stem}"
        while label in used_labels:
            label += "_"
        used_labels.add(label)
        if verbose:
            how = "resampled to the data grid, " if counts["resampled"] else ""
            print(
                f"  -noise_comps {Path(map_path).name}: {how}{counts['above_threshold']:,} voxels > 0.5, "
                f"{counts['after_erode']:,} after {erode}-voxel erosion -> {n_comps} PCs/run"
            )
        pcs = tissue_noise_components(
            input_files,
            mask,
            n_comps,
            run_starts,
            nuisance_per_run,
            drop_first=trim.drop_first if trim is not None else 0,
            drop_last=trim.drop_last if trim is not None else 0,
            device=device,
        )
        blocks.append(NuisanceBlock(label=label, per_run=list(pcs)))
    return blocks


def roi_mask_on_data_rows(
    path: str,
    *,
    input_file,
    mask_flat: np.ndarray | None,
    n_voxels: int,
    flag: str,
    device: torch.device | None = None,
    verbose: bool = True,
) -> torch.Tensor:
    """A 3D ROI as a boolean row mask over the voxels an analysis is actually fitting.

    Resampled to the data's grid when it is on another one, so an ROI drawn on
    the anatomical works without a separate regrid step -- the same route
    ``-noise_comps`` maps take (``tissue_mask_on_grid``), and the same 0.5
    threshold, so a probability map behaves identically in both.

    ``mask_flat`` is the analysis's own voxel selection; the returned mask is in
    that domain, which is the only one the per-voxel tensors live in.
    """
    import torch

    from fastfuncstuff.denoise.tissue_comps import reference_grid, tissue_mask_on_grid

    if not Path(path).exists():
        sys.exit(f"ERROR: {flag} file not found: {path}")
    ref_shape, ref_affine = reference_grid(input_file)
    try:
        mask_xyz, counts = tissue_mask_on_grid(path, ref_shape, ref_affine, device=device)
    except ValueError as exc:
        sys.exit(f"ERROR: {flag} {path}: {exc}")
    flat = np.ascontiguousarray(mask_xyz).reshape(-1)
    if mask_flat is not None:
        flat = flat[np.asarray(mask_flat).reshape(-1).astype(bool)]
    if flat.size != n_voxels:
        sys.exit(
            f"ERROR: {flag} {path} covers {flat.size:,} of the analysed voxels, "
            f"but {n_voxels:,} are being fitted.\n"
            "       The ROI is not on this data's grid and could not be resampled onto it."
        )
    if verbose:
        how = "resampled to the data grid, " if counts["resampled"] else ""
        print(
            f"  {flag} {Path(path).name}: {how}{counts['above_threshold']:,} voxels > 0.5, "
            f"{int(flat.sum()):,} of them inside the analysed voxels"
        )
    return torch.from_numpy(flat)


def append_nuisance_blocks_to_design_info(design_info: dict, blocks: list[NuisanceBlock]) -> int:
    """Append per-run (block-diagonal) nuisance columns to a loaded xmat ``design_info``.

    For the ``-matrix`` / ``-spec`` path, whose design is read from disk rather than built
    from blocks. Each block run gets its own columns, zero outside that run, the same layout
    ``-ortvec_run`` produces. Returns the number of columns added.
    """
    X = np.asarray(design_info["matrix"])
    T = X.shape[0]
    bounds = list(design_info["run_starts"]) + [T]
    new_cols, new_labels = [], []
    for block in blocks:
        for r in range(len(bounds) - 1):
            s, e = bounds[r], bounds[r + 1]
            m = block.get_run(r, e - s)
            for c in range(m.shape[1]):
                col = np.zeros(T, dtype=X.dtype)
                col[s:e] = m[:, c]
                new_cols.append(col)
                new_labels.append(f"{block.label}_r{r + 1}[{c}]")
    if not new_cols:
        return 0
    n0 = X.shape[1]
    X = np.concatenate([X, np.stack(new_cols, 1)], axis=1)
    design_info["matrix"] = X
    if "design_matrix" in design_info:
        design_info["design_matrix"] = X
    design_info["n_regressors"] = X.shape[1]
    if design_info.get("column_labels") is not None:
        design_info["column_labels"] = list(design_info["column_labels"]) + new_labels
    if design_info.get("column_groups") is not None:
        design_info["column_groups"] = list(design_info["column_groups"]) + [0] * len(new_cols)
    if design_info.get("nuisance_indices") is not None:
        design_info["nuisance_indices"] = list(design_info["nuisance_indices"]) + list(
            range(n0, X.shape[1])
        )
    return len(new_cols)


def xmat_nuisance_per_run(
    design_info: dict, device: torch.device | None = None
) -> list[torch.Tensor]:
    """Each run's own nuisance columns from a loaded xmat: the non-stimulus columns that are
    nonzero inside the run (its polynomials and whatever -ortvec the spec compiled in)."""
    import torch

    X = np.asarray(design_info["matrix"])
    T = X.shape[0]
    stim = set()
    for b, t in zip(
        design_info.get("stim_bots") or [], design_info.get("stim_tops") or [], strict=True
    ):
        stim.update(range(int(b), int(t) + 1))
    bounds = list(design_info["run_starts"]) + [T]
    out = []
    for s, e in zip(bounds[:-1], bounds[1:], strict=True):
        cols = [c for c in range(X.shape[1]) if c not in stim and np.any(X[s:e, c] != 0)]
        out.append(torch.as_tensor(X[s:e][:, cols], dtype=torch.float32, device=device))
    return out


def expand_ortvec_concat(
    pattern: str,
    label: str,
    n_runs: int,
) -> list[tuple[Path, str]]:
    """Expand a ``-ortvec_concat PATTERN LABEL`` invocation into a list of
    ``(file, suffixed_label)`` pairs, ordered by inferred run index.

    Each matched file is expected to be already full-length (the AFNI
    ``mot_demean.r0N.1D`` shape), so the caller should treat the result as
    a sequence of ``-ortvec`` (mode 1) entries. Labels are zero-padded to
    the width of ``n_runs``: ``motion01``, ``motion02``, ….
    """
    from fastfuncstuff.io.headers import split_1d_selector_suffix

    glob_pattern, selector = split_1d_selector_suffix(pattern)
    matched = sorted(Path(p) for p in glob_module.glob(glob_pattern))
    if not matched:
        raise ValueError(f"-ortvec_concat {pattern!r}: matched no files")
    run_indices_1 = [
        i + 1
        for i in _infer_run_indices_from_filenames(
            [p.name for p in matched],
            n_runs=n_runs,
        )
    ]
    width = max(2, len(str(n_runs)))
    return sorted(
        (
            (Path(f"{path}{selector}"), f"{label}{idx:0{width}d}")
            for path, idx in zip(matched, run_indices_1, strict=True)
        ),
        key=lambda t: t[1],
    )


def collect_nuisance_blocks(
    args,
    run_starts: list[int],
    n_timepoints: int,
    verbose: bool = False,
    prefix: str = "",
    trim: TrimSpec | None = None,
) -> list[NuisanceBlock]:
    """Translate argparse Namespace fields into a list of NuisanceBlock.

    Recognises ``args.ortvec``, ``args.ortvec_run``, ``args.ortvec_glob``,
    ``args.ortvec_concat`` — any combination, all repeatable, all optional.
    Designed to plug into any CLI that called ``add_ortvec_arguments`` on
    its parser.

    ``prefix`` must match the one given to ``add_ortvec_arguments``; it selects
    the prefixed flag family (``-test_ortvec`` …) instead of the plain one, and
    ``run_starts``/``n_timepoints`` then describe that family's dataset.

    ``trim`` lets each file be supplied either already trimmed or at its
    original acquired length; without it, an untrimmed motion file against
    ``-drop_first`` data is a hard row-count error.
    """
    p = prefix
    blocks: list[NuisanceBlock] = []
    for path, raw_label in getattr(args, f"{p}ortvec", None) or []:
        label, tf = split_label_transform(raw_label)
        blocks.append(
            make_nuisance_block_from_full_length(
                path,
                label,
                run_starts,
                n_timepoints,
                transform=tf,
                trim=trim,
            )
        )
        if verbose:
            print(f"  -{p}ortvec: {path} (label={label}, transform={tf})")
    for path, raw_label, run_str in getattr(args, f"{p}ortvec_run", None) or []:
        label, tf = split_label_transform(raw_label)
        try:
            run_idx = int(run_str)
        except ValueError:
            print(f"ERROR: -{p}ortvec_run RUN must be a 1-based integer, got {run_str!r}")
            sys.exit(1)
        blocks.append(
            make_nuisance_block_from_per_run_file(
                path,
                label,
                run_idx,
                run_starts,
                n_timepoints,
                transform=tf,
                trim=trim,
            )
        )
        if verbose:
            print(f"  -{p}ortvec_run: {path} (label={label}, run={run_idx}, transform={tf})")
    for pattern, raw_label in getattr(args, f"{p}ortvec_glob", None) or []:
        label, tf = split_label_transform(raw_label)
        # An unquoted PATTERN is expanded by the shell before argparse sees it.
        # With 3+ matches argparse rejects the leftovers, but with exactly 2 the
        # call parses cleanly and the LABEL silently becomes the second
        # filename -- the glob then matches one run and every other run is
        # zero-padded, i.e. a plausible-looking fit with the nuisance missing
        # from most of the data. A label that names an existing file is the
        # tell; a real label never does.
        if Path(raw_label).exists():
            # Best-effort reconstruction of what the user meant to type: put the
            # wildcard back where the run number is.
            suggestion = re.sub(r"(?<=run[-_])\d+", "*", pattern) or pattern
            raise ValueError(
                f"-{p}ortvec_glob LABEL {raw_label!r} is an existing file, which means the "
                f"shell expanded PATTERN before argparse saw it. Quote the pattern, e.g. "
                f"-{p}ortvec_glob '{suggestion}' <label>"
            )
        block = make_nuisance_block_from_glob(
            pattern,
            label,
            run_starts,
            n_timepoints,
            transform=tf,
            trim=trim,
        )
        blocks.append(block)
        if verbose:
            matched = [s for s in block.source if s]
            print(
                f"  -{p}ortvec_glob: {pattern} (label={label}, transform={tf})"
                f" → {len(matched)} run(s) assigned"
            )
    # -ortvec_concat: glob over already-full-length per-run files; each becomes
    # its own full-length NuisanceBlock with an auto-suffixed label. Equivalent
    # to writing N -ortvec calls.
    for pattern, raw_label in getattr(args, f"{p}ortvec_concat", None) or []:
        label, tf = split_label_transform(raw_label)
        n_runs = len(run_starts)
        for path, suffixed_label in expand_ortvec_concat(pattern, label, n_runs):
            blocks.append(
                make_nuisance_block_from_full_length(
                    path,
                    suffixed_label,
                    run_starts,
                    n_timepoints,
                    transform=tf,
                    trim=trim,
                )
            )
            if verbose:
                print(f"  -{p}ortvec_concat: {path} (label={suffixed_label})")
    return blocks


def append_nuisance_blocks(
    nuisance_per_run: list[torch.Tensor],
    blocks: list[NuisanceBlock],
    run_starts: list[int],
    n_timepoints: int,
) -> list[torch.Tensor]:
    """Concatenate NuisanceBlock columns onto per-run nuisance, then pad to width.

    Blocks are demeaned per run before they join the polynomials, which already
    span the constant. Runs end up with a uniform column count because
    ``compute_qr_projectors`` drops the all-zero padding anyway, and the
    block-diagonal builders downstream assume a rectangular stack.
    """
    import torch

    n_runs = len(run_starts)
    for run_idx in range(n_runs):
        start_tp = run_starts[run_idx]
        end_tp = run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints
        run_length = end_tp - start_tp
        for block in blocks:
            if block.n_columns == 0:
                continue
            m = block.get_run(run_idx, run_length).copy()
            col_mean = m.mean(axis=0, keepdims=True)
            if np.max(np.abs(col_mean)) > 1e-4:
                m = m - col_mean
            columns = torch.from_numpy(m).to(
                device=nuisance_per_run[run_idx].device,
                dtype=nuisance_per_run[run_idx].dtype,
            )
            nuisance_per_run[run_idx] = torch.cat([nuisance_per_run[run_idx], columns], dim=1)

    max_cols = max(n.shape[1] for n in nuisance_per_run)
    for run_idx in range(n_runs):
        n_cols = nuisance_per_run[run_idx].shape[1]
        if n_cols < max_cols:
            padding = torch.zeros(
                (nuisance_per_run[run_idx].shape[0], max_cols - n_cols),
                device=nuisance_per_run[run_idx].device,
                dtype=nuisance_per_run[run_idx].dtype,
            )
            nuisance_per_run[run_idx] = torch.cat([nuisance_per_run[run_idx], padding], dim=1)
    return nuisance_per_run


def assemble_per_run_nuisance(
    blocks: list[NuisanceBlock],
    run_starts: list[int],
    n_timepoints: int,
    polort: int | Sequence[int],
    device: torch.device,
    noise_pcs: list[torch.Tensor] | None = None,
    verbose: bool = False,
) -> NuisanceAssembly:
    """Combine polynomials + nuisance blocks + optional noise PCs per run.

    Each block is demeaned per-run before concatenation: if any column's
    per-run mean exceeds 1e-4 in absolute value the column is centred
    (in-memory; the original NuisanceBlock is untouched). This prevents
    a non-zero-mean ortvec column from fighting the polort intercept and
    making the design rank-degenerate.
    """
    import torch

    from fastfuncstuff.glm.core import construct_polynomial_matrix

    n_runs = len(run_starts)
    per_run_t: list[torch.Tensor] = []
    per_run_names: list[list[str]] = []

    degrees = polort_per_run(polort, n_runs)
    # Polynomials first (block-diagonal: each run's own columns).
    for run_idx in range(n_runs):
        end = run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints
        run_length = end - run_starts[run_idx]
        run_polort = degrees[run_idx]
        if run_polort >= 0:
            poly = construct_polynomial_matrix(run_length, run_polort, device=device)
            names = [f"r{run_idx + 1:02d}_poly{p}" for p in range(run_polort + 1)]
        else:
            poly = torch.zeros((run_length, 0), device=device)
            names = []
        per_run_t.append(poly)
        per_run_names.append(names)

    # Nuisance blocks.
    for block in blocks:
        ncols = block.n_columns
        if ncols == 0:
            continue
        block_demeaned_any_run = False
        block_col_names = block.get_column_names()
        for run_idx in range(n_runs):
            end = run_starts[run_idx + 1] if run_idx < n_runs - 1 else n_timepoints
            run_length = end - run_starts[run_idx]
            # The downstream block diagonal already pads each run. Adding
            # other runs' columns here creates all-zero regressors in every fold.
            m = (
                block.transformed_run(run_idx)
                if block.block_diagonal
                else block.get_run(run_idx, run_length)
            )
            if m is None or m.shape[1] == 0:
                continue
            if len(m) != run_length:
                raise ValueError(
                    f"{block.label} run {run_idx + 1}: expected {run_length} rows, got {len(m)}"
                )
            col_mean = m.mean(axis=0, keepdims=True)
            if np.max(np.abs(col_mean)) > 1e-4:
                block_demeaned_any_run = True
                m = m - col_mean
            m_t = torch.from_numpy(m).to(device=device, dtype=per_run_t[run_idx].dtype)
            per_run_t[run_idx] = torch.cat([per_run_t[run_idx], m_t], dim=1)
            per_run_names[run_idx].extend(block_col_names[: m.shape[1]])
        if block_demeaned_any_run and verbose:
            print(
                f"  Demeaned nuisance block {block.label!r} per-run (was not zero-mean as supplied)"
            )

    # Optional already-loaded per-run noise PCs (legacy path, e.g. ffs_denoise).
    if noise_pcs is not None:
        for run_idx, pcs in enumerate(noise_pcs):
            if pcs is None or pcs.shape[1] == 0:
                continue
            pcs = pcs.to(device=device, dtype=per_run_t[run_idx].dtype)
            per_run_t[run_idx] = torch.cat([per_run_t[run_idx], pcs], dim=1)
            per_run_names[run_idx].extend(f"noisepc_{c:02d}" for c in range(pcs.shape[1]))

    if verbose:
        for run_idx, m in enumerate(per_run_t):
            print(f"  Run {run_idx + 1}: nuisance shape = {tuple(m.shape)}")

    return NuisanceAssembly(
        per_run=per_run_t,
        per_run_column_names=per_run_names,
        blocks=list(blocks),
    )


def build_nuisance_per_run(
    run_starts: list[int],
    n_timepoints: int,
    polort: int | Sequence[int],
    device: torch.device,
    ortvec_files: list[tuple[str, str]] | None = None,
    ortvec_data: torch.Tensor | None = None,
    noise_pcs: list[torch.Tensor] | None = None,
    blocks: list[NuisanceBlock] | None = None,
    verbose: bool = False,
) -> list[torch.Tensor]:
    """
    Build per-run nuisance regressors (polynomials + ortvec + noise PCs).

    This is a unified function that builds block-diagonal nuisance matrices
    for cross-validation. Each run gets its own set of nuisance regressors,
    which are zero-padded so they don't affect other runs.

    Parameters
    ----------
    run_starts : list of int
        Starting timepoint for each run
    n_timepoints : int
        Total number of timepoints (all runs concatenated)
    polort : int or sequence of int
        Polynomial order for drift modeling (use -1 for no polynomials): one
        degree for every run, or one per run (see ``resolve_polort``)
    device : torch.device
        Device to create tensors on
    ortvec_files : list of tuple, optional
        List of (filepath, label) tuples for nuisance regressor files
        Either ortvec_files or ortvec_data should be provided, not both
    ortvec_data : torch.Tensor, optional
        Pre-loaded nuisance data (n_timepoints, n_ortvec)
        Either ortvec_files or ortvec_data should be provided, not both
    noise_pcs : list of torch.Tensor, optional
        Per-run noise PCs to add as nuisance regressors
        Each element is (n_timepoints_run, n_pcs)

    Returns
    -------
    list of torch.Tensor
        Per-run nuisance matrices. Each run has its own nuisance regressors,
        potentially with different numbers of columns (polort can vary by run).

    Notes
    -----
    Nuisance regressors are RUN-SPECIFIC (each run has its own drift).
    Different runs can have different # of columns based on duration.
    For cross-validation, these should be zero-padded to max columns.

    Examples
    --------
    >>> nuisance_per_run = build_nuisance_per_run(
    ...     run_starts=[0, 200, 400],
    ...     n_timepoints=600,
    ...     polort=2,
    ...     device=torch.device("cuda"),
    ... )

    Internal: this is now a thin shim over ``assemble_per_run_nuisance``,
    which is the canonical entry point taking ``list[NuisanceBlock]``
    directly. Existing callers passing ``ortvec_files`` / ``ortvec_data``
    keep working unchanged; the conversion is silent.
    """
    # Funnel legacy inputs into NuisanceBlocks; pre-built blocks pass through.
    import torch

    all_blocks: list[NuisanceBlock] = list(blocks) if blocks else []
    if ortvec_files is not None:
        for filepath, label in ortvec_files:
            all_blocks.append(
                make_nuisance_block_from_full_length(
                    filepath,
                    label,
                    run_starts,
                    n_timepoints,
                )
            )
            if verbose:
                print(f"  Loaded ortvec: {filepath} (label={label})")
    if ortvec_data is not None:
        # Pre-loaded tensor: slice + wrap as a single block called "ortvec".
        arr = (
            ortvec_data.detach().cpu().numpy()
            if isinstance(ortvec_data, torch.Tensor)
            else np.asarray(ortvec_data)
        )
        if arr.shape[0] != n_timepoints:
            print(f"ERROR: ortvec_data has {arr.shape[0]} rows, expected {n_timepoints}")
            sys.exit(1)
        all_blocks.append(
            NuisanceBlock(
                label="ortvec",
                per_run=_slice_full_length_per_run(arr, run_starts, n_timepoints),
                source=[None] * len(run_starts),
            )
        )

    assembly = assemble_per_run_nuisance(
        blocks=all_blocks,
        run_starts=run_starts,
        n_timepoints=n_timepoints,
        polort=polort,
        device=device,
        noise_pcs=noise_pcs,
        verbose=verbose,
    )
    return assembly.per_run


def build_nuisance_block_diag(
    run_starts: list[int],
    n_timepoints: int,
    polort: int | Sequence[int],
    device: torch.device,
    ortvec_files: list[tuple[str, str]] | None = None,
    blocks: list[NuisanceBlock] | None = None,
    verbose: bool = False,
) -> torch.Tensor:
    """
    Build a single block-diagonal nuisance matrix (for REML and other uses).

    This creates a block-diagonal matrix where each run has its own polynomial
    regressors, and any ortvec files are concatenated globally (not per-run).
    This is the format needed by REML and other full-design operations.

    Parameters
    ----------
    run_starts : list of int
        Starting timepoint for each run
    n_timepoints : int
        Total number of timepoints (all runs concatenated)
    polort : int or sequence of int
        Polynomial order for drift modeling (use -1 for no polynomials): one
        degree for every run, or one per run (see ``resolve_polort``)
    device : torch.device
        Device to create tensors on
    ortvec_files : list of tuple, optional
        List of (filepath, label) tuples for nuisance regressor files
    verbose : bool
        Print progress messages

    Returns
    -------
    torch.Tensor
        Block-diagonal nuisance matrix (n_timepoints, total_nuisance_columns)
        Format: [Poly_run1  0         0        | Ortvec]
                [0         Poly_run2  0        | Ortvec]
                [0         0         Poly_run3 | Ortvec]

    Notes
    -----
    Unlike build_nuisance_per_run() which returns per-run matrices for CV,
    this returns a single matrix with block-diagonal structure.

    Ortrovec regressors are concatenated GLOBALLY (affecting all runs),
    not per-run like in build_nuisance_per_run().

    Examples
    --------
    >>> nuisance = build_nuisance_block_diag(
    ...     run_starts=[0, 200, 400],
    ...     n_timepoints=600,
    ...     polort=2,
    ...     device=torch.device("cuda"),
    ... )

    Ortvec handling depends on the block's ``block_diagonal`` flag:
      * ``block_diagonal=False`` (full-length ``-ortvec``, AFNI semantics) —
        SHARED across runs: the block's vertical concatenation is appended on
        the right as one set of columns, globally demeaned.
      * ``block_diagonal=True`` (``-ortvec_run`` / ``-ortvec_glob``, distinct
        per-run files) — each populated run gets its OWN columns (zero outside
        that run), per-run demeaned. So 6 runs × 3 PCs → 18 block-diagonal
        columns, not 3 shared ones.
    """
    import torch

    from fastfuncstuff.glm.core import construct_polynomial_matrix

    n_runs = len(run_starts)
    run_lengths = [
        run_starts[i + 1] - run_starts[i] if i < n_runs - 1 else n_timepoints - run_starts[i]
        for i in range(n_runs)
    ]

    # Polynomial block-diag (one degree per run; the blocks may differ in width).
    poly_blocks = []
    for run_len, run_polort in zip(run_lengths, polort_per_run(polort, n_runs), strict=True):
        if run_polort >= 0:
            poly_blocks.append(construct_polynomial_matrix(run_len, run_polort, device))
        else:
            poly_blocks.append(torch.zeros((run_len, 0), device=device))
    nuisance_design = torch.block_diag(*poly_blocks)

    # Merge legacy ortvec_files into blocks.
    all_blocks: list[NuisanceBlock] = list(blocks) if blocks else []
    if ortvec_files:
        if verbose:
            print(f"  Loading {len(ortvec_files)} ortvec file(s)...")
        for filepath, label in ortvec_files:
            all_blocks.append(
                make_nuisance_block_from_full_length(
                    filepath,
                    label,
                    run_starts,
                    n_timepoints,
                )
            )

    if not all_blocks:
        if verbose:
            print(f"  Nuisance design shape: {nuisance_design.shape}")
        return nuisance_design

    for block in all_blocks:
        ncols = block.n_columns
        if ncols == 0:
            continue

        if block.block_diagonal:
            # Per-run regressors (-ortvec_run / -ortvec_glob): each populated run
            # gets its OWN ncols columns, zero outside that run — block-diagonal,
            # like the polynomials. So 6 runs × 3 PCs -> 18 columns, not 3 shared.
            # Demean each run's block independently (per-run, so it doesn't fight
            # that run's polort intercept).
            col_groups: list[np.ndarray] = []
            demeaned = False
            for i in range(n_runs):
                m = block.transformed_run(i)
                # A spike block for a run with nothing censored has zero columns.
                if m is None or m.shape[1] == 0:
                    continue
                m = m.copy()
                col_mean = m.mean(axis=0, keepdims=True)
                if np.max(np.abs(col_mean)) > 1e-4:
                    m = m - col_mean
                    demeaned = True
                full = np.zeros((n_timepoints, m.shape[1]), dtype=np.float32)
                full[run_starts[i] : run_starts[i] + run_lengths[i]] = m
                col_groups.append(full)
            if not col_groups:
                continue
            stacked = np.concatenate(col_groups, axis=1)
            ortvec_tensor = torch.from_numpy(stacked).to(device=device, dtype=nuisance_design.dtype)
            nuisance_design = torch.cat([nuisance_design, ortvec_tensor], dim=1)
            if verbose:
                if demeaned:
                    print(f"    Demeaned ortvec {block.label!r} per-run (was not zero-mean)")
                print(
                    f"    {block.label}: {ortvec_tensor.shape[1]} regressor(s) "
                    f"(block-diagonal, {len(col_groups)} run(s) × {ncols})"
                )
            continue

        # Shared full-length regressor (AFNI -ortvec): stack per-run matrices into
        # one set of columns spanning all runs. Missing runs come out as zeros.
        full = np.vstack([block.get_run(i, run_lengths[i]) for i in range(n_runs)]).astype(
            np.float32
        )
        col_mean = full.mean(axis=0, keepdims=True)
        if np.max(np.abs(col_mean)) > 1e-4:
            full = full - col_mean
            if verbose:
                print(f"    Demeaned ortvec {block.label!r} (was not zero-mean)")
        ortvec_tensor = torch.from_numpy(full).to(
            device=device,
            dtype=nuisance_design.dtype,
        )
        nuisance_design = torch.cat([nuisance_design, ortvec_tensor], dim=1)
        if verbose:
            print(f"    {block.label}: {ortvec_tensor.shape[1]} regressor(s)")

    if verbose:
        print(f"  Nuisance design shape: {nuisance_design.shape}")

    return nuisance_design


def compute_run_lengths(
    run_starts: list[int],
    n_timepoints: int,
) -> list[int]:
    """
    Compute run lengths from run_starts.

    Parameters
    ----------
    run_starts : list of int
        Starting timepoint for each run
    n_timepoints : int
        Total number of timepoints

    Returns
    -------
    list of int
        Length of each run in timepoints
    """
    n_runs = len(run_starts)
    run_lengths = []

    for i in range(n_runs):
        if i < n_runs - 1:
            run_lengths.append(run_starts[i + 1] - run_starts[i])
        else:
            run_lengths.append(n_timepoints - run_starts[i])

    return run_lengths


def get_average_run_duration(
    run_lengths: list[int],
    tr: float,
) -> float:
    """
    Get average run duration in seconds.

    Parameters
    ----------
    run_lengths : list of int
        Length of each run in timepoints
    tr : float
        Repetition time in seconds

    Returns
    -------
    float
        Average run duration in seconds
    """
    avg_run_len = sum(run_lengths) / len(run_lengths)
    return avg_run_len * tr


def add_verbose_arg(parser_or_group, default: int = 1, dest: str = "verb"):
    """Register canonical verbosity flags on a parser or argument group.

    Canonical flag is ``-verb {0,1,2}`` (integer). ``-verbose`` and ``-quiet``
    are silent aliases that set the same dest — ``-verbose`` to 2, ``-quiet``
    to 0. All three are grouped under a "Verbosity" heading in --help so the
    aliases look intentional rather than accidental.

    Parameters
    ----------
    parser_or_group : argparse.ArgumentParser or argparse._ArgumentGroup
        Where to add the flags. Pass a parser to create a new "Verbosity"
        group; pass an existing group to add flags to it directly.
    default : int, default=1
        Default verbosity level when none of the flags are given.
    dest : str, default="verb"
        Destination attribute name on the parsed args. Leave as "verb"
        unless a tool needs a different name for backwards compatibility.

    Examples
    --------
    >>> parser = argparse.ArgumentParser()
    >>> add_verbose_arg(parser)
    >>> args = parser.parse_args(["-verbose"])
    >>> args.verb
    2
    """
    import argparse

    if isinstance(parser_or_group, argparse.ArgumentParser):
        group = parser_or_group.add_argument_group("Verbosity")
    else:
        group = parser_or_group

    group.add_argument(
        "-verb",
        type=int,
        choices=[0, 1, 2],
        default=default,
        metavar="LEVEL",
        dest=dest,
        help=f"Verbosity: 0=silent, 1=normal, 2=debug (default: {default}).",
    )
    group.add_argument(
        "-verbose",
        dest=dest,
        action="store_const",
        const=2,
        help="Alias for -verb 2.",
    )
    group.add_argument(
        "-quiet",
        dest=dest,
        action="store_const",
        const=0,
        help="Alias for -verb 0.",
    )


def add_trim_args(parser_or_group) -> None:
    """Register ``-drop_first`` / ``-drop_last`` on a parser or argument group.

    ``-skip_first``/``-skip_last`` are accepted as aliases because ``ffs_moco``
    established that spelling for the same operation on a single series.

    Every tool that fits a model to timing must resolve these through
    :func:`trim_spec_from_args` and hand the result to both the loader and
    :func:`parse_timing_spec`; the timing shift is not optional.
    """
    parser_or_group.add_argument(
        "-drop_first",
        "-drop-first",
        "-skip_first",
        "-skip-first",
        dest="drop_first",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Drop the first N TRs of every run (steady-state volumes, say). "
            "Event timing is shifted back by N*TR automatically, and the shift "
            "is reported. An event that began before the retained window but is "
            "still ongoing at its start is kept, with a truncated response."
        ),
    )
    parser_or_group.add_argument(
        "-drop_last",
        "-drop-last",
        "-skip_last",
        "-skip-last",
        dest="drop_last",
        type=int,
        default=0,
        metavar="N",
        help=(
            "Drop the last N TRs of every run. Needs no timing shift (the run's "
            "time origin does not move), but events left past the new run end "
            "are dropped and reported."
        ),
    )


def trim_spec_from_args(args, tr: float | None = None) -> TrimSpec:
    """Build a :class:`TrimSpec` from parsed ``-drop_first``/``-drop_last`` args.

    *tr* is usually unknown until the data is loaded, hence
    :meth:`TrimSpec.with_tr` -- but the spec is needed *before* the load to size
    the buffers, so it is built TR-less first and completed afterwards.
    """
    return TrimSpec(
        drop_first=int(getattr(args, "drop_first", 0) or 0),
        drop_last=int(getattr(args, "drop_last", 0) or 0),
        tr=tr,
        onset_offset=tuple(float(v) for v in (getattr(args, "onset_offset", None) or ())),
    )


def add_onset_offset_arg(parser_or_group) -> None:
    """Register ``-onset_offset``: seconds already cut from the start of each run.

    Opt-in per tool rather than part of :func:`add_trim_args`: a tool that
    registered it but built its design without :func:`apply_trim_to_timing`
    would ignore it silently, which is the very misalignment it exists to fix.
    """
    parser_or_group.add_argument(
        "-onset_offset",
        "-onset-offset",
        dest="onset_offset",
        type=float,
        nargs="+",
        default=None,
        metavar="SEC",
        help=(
            "Seconds removed from the start of the data BEFORE it reached this "
            "tool, with event onsets still timed to the untrimmed start. "
            "Positive = that much was deleted, and every onset moves back by it. "
            "One value for every run, or one per -input run. Adds to -drop_first. "
            "For ffs_moco -vaso outputs this is the sidecar's StartTimeOffset."
        ),
    )


def add_load_threads_arg(parser_or_group) -> None:
    """Register ``-load_threads`` on a parser or argument group.

    Decoding runs is thread-parallel (zstd, nibabel and the copy out of the
    file's volume-major layout all release the GIL), worth ~3-4x on multi-run
    loads. The default adapts to CPU count and free RAM; this is the escape
    hatch for a shared machine or a memory-tight host.
    """
    parser_or_group.add_argument(
        "-load_threads",
        "-load-threads",
        dest="load_threads",
        type=int,
        default=None,
        metavar="N",
        help="Runs to decode concurrently when loading (default: auto from CPU "
        "count and free RAM; 1 disables threading). Also settable via "
        "FFS_LOAD_THREADS.",
    )


def add_microtime_offset_arg(parser_or_group) -> None:
    """Register ``-microtime_offset``; resolve with :func:`resolve_microtime_offset`."""
    parser_or_group.add_argument(
        "-microtime_offset",
        type=float,
        default=None,
        metavar="SEC",
        help="Within-TR time (s) each volume was sampled at, i.e. the -tzero the data "
        "were slice-time corrected to. Every model (convolved, FIR, TENT) is sampled "
        "there, and -round_onsets snaps onto it. Default: read from the input header "
        "(ffs_slicetime and 3dTshift record it as the time origin); 0 when the header "
        "has none or still lists per-slice times. 0 = start of the volume "
        "(ffs_slicetime -tzero 0, what autoproc uses).",
    )


def resolve_microtime_offset(
    explicit: float | None,
    input_files: list[str],
    tr: float,
    verbose: bool = True,
) -> float:
    """The within-TR sample time (s) a design should use.

    An explicit value wins.  Otherwise every input header is asked for its
    uniform sample time (:func:`fastfuncstuff.io.dsetinfo.sample_time_offset`):
    runs that disagree are refused, since one design offset cannot serve both;
    a header with per-slice times (not slice-time corrected) gives 0, the
    first-slice convention every design used before this existed.
    """
    from fastfuncstuff.io.dsetinfo import read_info, sample_time_offset

    if explicit is not None:
        offset, source = float(explicit), "-microtime_offset"
    else:
        found = {}
        for path in input_files:
            try:
                found[path] = sample_time_offset(read_info(path))
            except Exception:  # an unreadable header is the loader's error to report
                found[path] = None
        uniform = {round(v, 6) for v in found.values() if v is not None}
        if len(uniform) > 1:
            listing = ", ".join(f"{Path(p).name}={v:g}s" for p, v in found.items())
            raise ValueError(
                f"input runs record different sample times ({listing}); pass "
                "-microtime_offset to choose one, or slice-time correct them alike"
            )
        offset, source = (uniform.pop() if uniform else 0.0), "input header"
    if not 0.0 <= offset < tr:
        raise ValueError(f"-microtime_offset must be in [0, TR={tr}) s, got {offset}")
    if verbose and (offset or explicit is not None):
        print(f"  Microtime offset: volumes sampled {offset:g} s into each TR ({source})")
    return offset


def add_outlier_censor_args(parser_or_group) -> None:
    """``-censor_outliers [F]`` / ``-skip_first_outliers N`` / ``-outlier_polort P``.

    One spelling for ffs_moco and ffs_util_outcount.
    """
    from fastfuncstuff.processing import censor as C

    parser_or_group.add_argument(
        "-censor_outliers",
        nargs="?",
        const=C.DEFAULT_OUTLIER_LIMIT,
        type=float,
        default=None,
        metavar="F",
        help="Censor TRs whose outlier fraction is strictly greater than F "
        f"(afni_proc -regress_censor_outliers). Bare flag = {C.DEFAULT_OUTLIER_LIMIT}.",
    )
    parser_or_group.add_argument(
        "-skip_first_outliers",
        type=int,
        default=0,
        metavar="N",
        help="Never outlier-censor the first N TRs of each run (afni_proc "
        "-regress_skip_first_outliers) -- for leading volumes dropped another way.",
    )
    parser_or_group.add_argument(
        "-outlier_polort",
        type=int,
        default=None,
        metavar="P",
        help="Legendre detrend order for outlier counting (default per run: "
        "1 + floor(TR*nt/150), afni_proc's and 3dDeconvolve's rule).",
    )


def add_ribbon_sampling_args(group, tool: str = "the fit") -> None:
    """``-fs_subj`` and friends: sample ``-input`` volumes onto a subject's ribbon.

    The flags a voxel tool needs to fit the cortical ribbon instead of the volume.
    Spellings follow ``ffs_nwarp -surf*``, which does the same sampling with a real
    warp chain, so a user moving between the two reads one vocabulary.
    """
    group.add_argument(
        "-fs_subj",
        "-surf_sample",
        dest="fs_subj",
        metavar="SUBJ",
        default=None,
        help=(
            "FreeSurfer subject (a path, or a name in $SUBJECTS_DIR): sample the -input "
            f"volumes onto its cortical ribbon and run {tool} on the vertices instead of "
            "the voxels. Both hemispheres are fit as one dataset and every output is "
            "split into .lh / .rh GIfTI files. -input must already be in register with "
            "the subject's anatomy (the chain is the identity); for data still in EPI "
            "space, sample it with ffs_nwarp -surf and pass the .func.gii as -input"
        ),
    )
    group.add_argument(
        "-surf_master",
        metavar="DSET",
        default=None,
        help="The anatomy the surfaces were built on, and the space -input is assumed "
        "to be in. Default: the subject's own SUMA/brain.nii.gz or mri/brain.mgz.",
    )
    group.add_argument(
        "-surf_mesh",
        default="native",
        help="Target mesh: 'native' (the subject's own vertices) or a template folder "
        "such as onavg-ico64, which every subject then shares.",
    )
    group.add_argument(
        "-surf_hemi",
        nargs="+",
        default=["lh", "rh"],
        choices=["lh", "rh"],
        help="Hemispheres to sample and fit.",
    )
    group.add_argument(
        "-surf_depths",
        nargs="+",
        type=float,
        default=None,
        metavar="FRAC",
        help="Equivolume depths to average, 0 = white and 1 = pial. Default: the five "
        "equivolume bin centres, i.e. the ribbon mean.",
    )
    group.add_argument(
        "-surf_sample_mode",
        choices=["footprint", "point"],
        default="footprint",
        help="footprint reads the vertex's own patch of cortex (the EPI voxel face); "
        "point reads one interpolated value per vertex and depth.",
    )
    group.add_argument(
        "-surf_dir",
        metavar="DIR",
        default=None,
        help="Where the sampled runs, geometry and mask go. Default: {prefix}_surf.",
    )
    group.add_argument(
        "-surf_resample",
        action="store_true",
        help="Sample again even when {prefix}_surf already holds these runs sampled the "
        "same way (subject, mesh, depths, mode). Sampling is minutes per run.",
    )
    group.add_argument(
        "-surf_keep_runs",
        action="store_true",
        help="Also keep each run's per-hemisphere time series, not only the merged one "
        "the fit reads (doubles the sampled data on disk).",
    )


def sample_input_to_ribbon(args, parser, input_files: list[str], stem: str, device=None):
    """Run ``-fs_subj`` sampling, returning the sample (or None when it is off).

    The caller then fits ``sample.runs`` in place of its volumes and, when it has no
    mask of its own, ``sample.mask`` (cortex and full coverage in every run).
    """
    if not getattr(args, "fs_subj", None):
        return None

    from fastfuncstuff.io.gifti import is_gifti
    from fastfuncstuff.processing.ribbon_sample import sample_runs_to_ribbon
    from fastfuncstuff.processing.surface_projection import DEFAULT_DEPTHS

    if any(is_gifti(str(path).split("[")[0]) for path in input_files):
        parser.error("-fs_subj samples volumes; -input is already surface data")
    if args.surf_depths is not None and not all(0 <= f <= 1 for f in args.surf_depths):
        parser.error("-surf_depths are fractions of the ribbon, 0 (white) to 1 (pial)")
    try:
        return sample_runs_to_ribbon(
            [str(path) for path in input_files],
            args.fs_subj,
            out_dir=args.surf_dir or f"{stem}_surf",
            master_path=args.surf_master,
            mesh=args.surf_mesh,
            hemis=tuple(args.surf_hemi),
            fractions=tuple(args.surf_depths) if args.surf_depths else DEFAULT_DEPTHS,
            sample=args.surf_sample_mode,
            keep_hemi_runs=args.surf_keep_runs,
            reuse=not args.surf_resample,
            verb=getattr(args, "verb", 1),
            device=device,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(f"-fs_subj: {error}")


def add_hemi_pairing_args(group, tool: str = "the fit") -> None:
    """``-hemi_pair``: fit both hemispheres of GIfTI ``-input`` as one dataset.

    The companion to :func:`add_ribbon_sampling_args` for data that is already on
    a surface: ffs_nwarp -surf writes one file per hemisphere, and a tool that
    takes them one at a time fits each hemisphere twice over -- two super-grids,
    two HRF selections, two noise pools -- for no gain, because nothing crosses
    the midline anyway.
    """
    group.add_argument(
        "-hemi_pair",
        "-hemi-pair",
        choices=["auto", "off"],
        default="auto",
        help=(
            f"auto: when -input names one hemisphere (...lh.func.gii), find its partner "
            f"beside it and run {tool} on both as one dataset, splitting every output back "
            "into .lh / .rh files -- the same thing -fs_subj does from volumes. Listing "
            "both hemispheres in -input is grouped the same way. off: fit exactly what was "
            "given, one hemisphere at a time"
        ),
    )
    group.add_argument(
        "-hemi_dir",
        "-hemi-dir",
        metavar="DIR",
        default=None,
        help="Where the merged runs go, kept for reuse by the next fit of the same runs."
        " Default: {prefix}_hemi, removed once the outputs are written (the merged"
        " runs are as large as the inputs).",
    )


def pair_hemisphere_inputs(args, parser, input_files: list[str], stem: str, mask=None):
    """Run ``-hemi_pair`` grouping, returning the sample (or None when it is off).

    Mirrors :func:`sample_input_to_ribbon` exactly, including the return type, so
    a tool supports both routes onto a surface with one branch: whichever returns
    a sample, its ``runs`` are the fit's input and its ``mask`` the fit's mask.
    """
    from fastfuncstuff.io.gifti import is_gifti
    from fastfuncstuff.processing.ribbon_sample import (
        group_hemisphere_files,
        merge_hemisphere_runs,
    )

    if getattr(args, "hemi_pair", "auto") == "off" or getattr(args, "fs_subj", None):
        return None
    paths = [str(path) for path in input_files]
    if not paths or not all(is_gifti(path.split("[")[0]) for path in paths):
        return None
    if any("[" in path for path in paths):
        # The merge reads whole files; a selector would be silently dropped.
        return None
    try:
        grouped = group_hemisphere_files(paths)
    except FileNotFoundError as error:
        parser.error(f"-hemi_pair: {error}")
    if grouped is None:
        return None
    runs, hemis = grouped
    masks = None
    if mask:
        # A mask naming a hemisphere is paired like the runs. One that does not is
        # passed through untouched -- it may already be on the merged mesh -- and
        # the loader's own size and fingerprint checks catch it if it is neither.
        found = group_hemisphere_files([str(mask)])
        if found is not None:
            if found[1] != hemis:
                parser.error(f"-mask covers {'+'.join(found[1])} but -input is {'+'.join(hemis)}")
            masks = found[0][0]
    try:
        return merge_hemisphere_runs(
            runs,
            hemis,
            out_dir=getattr(args, "hemi_dir", None) or f"{stem}_hemi",
            mask=masks,
            verb=getattr(args, "verb", 1),
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(f"-hemi_pair: {error}")


def remove_hemi_merge(sample, verbose: bool = True) -> None:
    """Delete the merged dataset :func:`pair_hemisphere_inputs` wrote by default.

    The merged runs are a copy of the inputs: a whole-cortex fit left 2.3 GB per
    prefix, and a validation sweep filled a disk with them. Only the files the
    merge wrote are removed, and the folder only if that empties it.
    """
    files = [Path(run) for run in sample.runs]
    files += [path.with_suffix(".dat") for path in files]
    files += [Path(p) for p in (sample.mask, sample.geometry) if p]
    for path in files:
        path.unlink(missing_ok=True)
    folder = Path(sample.runs[0]).parent if sample.runs else None
    if folder is not None and folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
    if verbose and folder is not None:
        print(f"  removed the merged runs in {folder.name}/ (-hemi_dir keeps them)")


def split_ribbon_outputs(stem: str, verbose: bool = True) -> list[str]:
    """Split every ``{stem}*`` GIfTI result on a merged mesh into .lh / .rh files.

    A post-pass over what the tool wrote, rather than a hook in each writer: the
    merged file says in its own metadata where the hemispheres are, so any output
    that landed on that mesh can be split without the tool knowing it exists.
    """
    import nibabel as nib

    from fastfuncstuff.processing.ribbon_sample import MERGED_HEMIS_KEY, split_merged_surface

    written = []
    for path in sorted(Path(stem).parent.glob(f"{Path(stem).name}*.gii")):
        image = nib.load(str(path))
        if not isinstance(image, nib.gifti.GiftiImage) or MERGED_HEMIS_KEY not in image.meta:
            continue
        parts = split_merged_surface(path)
        path.unlink()
        written += parts
        if verbose:
            print(f"  split {path.name} -> {', '.join(Path(p).name for p in parts)}")
    return written


def add_paired_surface_args(group) -> None:
    """``-surface_input`` / ``-surface_mask``: fit GIfTI runs jointly with ``-input`` volumes."""
    group.add_argument(
        "-surface_input",
        nargs="+",
        metavar="GII",
        help="Surface (GIfTI) runs paired by position with the -input volume runs and fit"
        " jointly with them. Every map is written twice: <name>_volume and <name>_surface.",
    )
    group.add_argument(
        "-surface_mask",
        metavar="GII",
        help="Vertex mask on the -surface_input mesh (-mask covers the volume runs).",
    )


def validate_paired_surface_args(parser, args, n_runs: int) -> None:
    """Checks shared by every tool registered with ``add_paired_surface_args``."""
    if args.surface_mask and not args.surface_input:
        parser.error("-surface_mask needs -surface_input")
    if args.surface_input and len(args.surface_input) != n_runs:
        parser.error("-surface_input needs one surface run for each -input volume run")
    if args.surface_input and getattr(args, "dry_run", False):
        parser.error("paired -surface_input does not support -dry_run")


def resolve_microtime_dt(tr: float, requested_dt: float, verbose: bool = True) -> float:
    """Snap a requested microtime step onto a grid that divides ``tr`` exactly.

    ``-microtime_dt`` goes through here, the way ``-device`` goes through
    :func:`setup_device`. A nominal 0.1 s step is not commensurate with most
    real TRs: TR=1.75 gives ``round(17.5) = 18`` bins, an effective 1.8 s TR,
    and stimulus columns slide ~3.5 s early by TR 60. The snapped step divides
    any TR exactly -- 3.542 s becomes 35 bins of 0.101200 s -- so the decimal
    value is cosmetic and exact TR boundaries are what we keep.
    """
    from fastfuncstuff.design.matrices import commensurate_microtime_dt

    dt = commensurate_microtime_dt(tr, requested_dt)
    if verbose and abs(dt - requested_dt) > 1e-9:
        print(
            f"  Microtime: dt {requested_dt}s -> {dt:.6f}s "
            f"({round(tr / dt)} bins/TR) to divide TR={tr}s exactly"
        )
    return dt


def setup_device(
    device_spec: str | None,
    *,
    tf32: bool = False,
    float64_only: str | None = None,
) -> torch.device:
    """Resolve ``-device`` and configure the torch backends in one step.

    The one-call form exists because the two halves were drifting apart: a tool
    that parsed the device by hand also tended to drop the ``cpu,N`` thread
    override on the floor. Registration tools pass ``tf32=REGISTRATION_TF32``.

    ``float64_only`` names a tool whose core is float64 throughout, with no float32
    variant worth having. On MPS it runs on the CPU with a one-time notice instead
    of refusing, so ``-device mps`` means "Metal where it helps" for a whole
    pipeline rather than failing at the first such stage.
    """
    from .utils import configure_torch_backends, linalg_device, warn_mps_cpu_fallback

    device, cpu_threads_override, _cuda_device_id = parse_device_arg(device_spec)
    if float64_only is not None and linalg_device(device) != device:
        warn_mps_cpu_fallback(float64_only)
        device = linalg_device(device)
    configure_torch_backends(device, n_threads=cpu_threads_override, tf32=tf32)
    return device


def parse_device_arg(
    device_spec: str | None,
) -> tuple[torch.device, int | None, int | None]:
    """
    Parse device argument specification.

    Handles device specification in the format:
    - None or "auto": Auto-detect best available device
    - "cpu": Use CPU
    - "cuda": Use auto-selected CUDA device
    - "cpu,N": Use CPU with N threads (returns N in cpu_threads_override)
    - "cuda,N": Use specific CUDA device N (returns N in cuda_device_id)

    Parameters
    ----------
    device_spec : str or None
        Device specification string

    Returns
    -------
    device : torch.device
        PyTorch device object
    cpu_threads_override : int or None
        Number of CPU threads if specified (for 'cpu,N' format)
    cuda_device_id : int or None
        CUDA device ID if specified (for 'cuda,N' format)

    Examples
    --------
    >>> device, threads, cuda_id = parse_device_arg("cpu")
    >>> device, threads, cuda_id = parse_device_arg("cpu,8")  # threads=8
    >>> device, threads, cuda_id = parse_device_arg("cuda,0")  # cuda:0
    >>> device, threads, cuda_id = parse_device_arg(None)  # auto

    Notes
    -----
    This is the canonical device parser used by all CLI tools.
    """
    import torch

    if not device_spec or device_spec.lower() == "auto":
        from .utils import get_device

        return get_device(), None, None

    # Parse device specification: "cpu", "cuda", "cpu,12", "cuda,0"
    parts = device_spec.split(",")
    device_type = parts[0].strip().lower()
    cpu_threads_override = None
    cuda_device_id = None

    if len(parts) > 1:
        # User specified threads or device ID
        try:
            device_param = int(parts[1].strip())
            if device_type == "cpu":
                cpu_threads_override = device_param
            elif device_type == "cuda":
                cuda_device_id = device_param
        except ValueError as err:
            raise ValueError(
                f"Invalid device specification: {device_spec}. "
                "Expected format: 'cpu', 'cuda', 'cpu,N', 'cuda,N', or 'mps'"
            ) from err

    # Create device
    if device_type == "cpu":
        device = torch.device("cpu")
    elif device_type == "cuda":
        if cuda_device_id is not None:
            device = torch.device(f"cuda:{cuda_device_id}")
        else:
            device = torch.device("cuda")
    elif device_type == "mps":
        from .utils import MPS_DEVICE

        device = MPS_DEVICE
    else:
        raise ValueError(f"Unknown device type: {device_type}. Use 'cpu', 'cuda', or 'mps'.")

    return device, cpu_threads_override, cuda_device_id


@dataclass
class TimingSpec:
    """Event timing parsed from either BIDS ``*_events.tsv`` or AFNI timing files.

    ``all_onsets[condition_idx][run_idx]`` is an ndarray of onset times in
    seconds — the shape every design builder in the repo expects, regardless of
    which input format the user supplied.
    """

    all_onsets: list[list[np.ndarray]]
    durations: list[float]
    condition_labels: list[str]
    from_events: bool
    onset_files: list[str] | None = None
    durations_given: bool = True
    """False when ``-onsets`` was used without ``-durations`` and the caller
    allowed it (see ``allow_missing_durations``); ``durations`` is then all
    zeros and must not be read as a stimulus length."""

    @property
    def n_conditions(self) -> int:
        return len(self.condition_labels)


def pool_timing(timing: TimingSpec, label: str = "all") -> tuple[TimingSpec, str | None]:
    """Every condition's events as ONE condition: the average event response.

    Onsets merge (sorted) run by run.  Durations that differ across conditions
    cannot all be kept, so the longest wins -- it sets the response window --
    and the returned note says so; ``None`` when nothing was lost.
    """
    import dataclasses

    n_runs = len(timing.all_onsets[0]) if timing.all_onsets else 0
    merged = [
        np.sort(np.concatenate([np.asarray(c[r], dtype=np.float64) for c in timing.all_onsets]))
        for r in range(n_runs)
    ]
    durations = sorted(set(float(d) for d in timing.durations))
    note = None
    if timing.durations_given and len(durations) > 1:
        note = (
            f"pooled conditions have durations {durations} s; the pooled condition "
            f"uses the longest ({durations[-1]:g} s)"
        )
    pooled = dataclasses.replace(
        timing,
        all_onsets=[merged],
        durations=[durations[-1] if durations else 0.0],
        condition_labels=[label],
    )
    return pooled, note


def add_event_filter_arguments(parser_or_group) -> None:
    """Register ``-event_filter_in`` / ``-event_filter_out COLUMN VALUE [VALUE ...]``."""
    for action, verb in (("in", "keep only"), ("out", "drop")):
        parser_or_group.add_argument(
            f"-event_filter_{action}",
            action="append",
            nargs="+",
            default=None,
            metavar="COLUMN VALUE",
            help=(
                f"{verb} -events rows whose COLUMN (any TSV column) equals one of the "
                "VALUEs, before conditions are collected. Repeatable; filters AND "
                "together, so `-event_filter_out hemifield right -event_filter_out "
                "vertical_field upper` keeps left-lower rows. Values match as text, "
                "or numerically (2 matches 2.0)."
            ),
        )


def add_bids_events_args(group, *, events_help: str, required: bool = False) -> None:
    """Register ``-events`` and every flag that shapes how the TSVs are read.

    One registration for every tool that takes BIDS events, so ``-event_cols``
    and the row filters cannot exist in one CLI and be missing from the next.
    ``events_help`` stays per tool: what the events are *for*, and how files
    pair with runs, genuinely differ. Pair with :func:`check_bids_event_args`
    and :func:`bids_event_kwargs`.
    """
    group.add_argument(
        "-events",
        nargs="+",
        default=None,
        required=required,
        metavar="TSV",
        help=events_help,
    )
    group.add_argument(
        "-event_ignore",
        nargs="+",
        default=None,
        metavar="LABEL",
        help="trial_type values to exclude (e.g. -event_ignore fixation null). "
        "Only valid with -events.",
    )
    group.add_argument(
        "-event_cols",
        nargs=3,
        default=None,
        metavar=("ONSET_COL", "DURATION_COL", "TRIAL_TYPE_COL"),
        help="Columns read as onset, duration and trial_type, in that order "
        "(default: onset duration trial_type), e.g. -event_cols onset duration "
        "stim_type. Only valid with -events.",
    )
    group.add_argument(
        "-event_prefix",
        default=None,
        metavar="ENTITY",
        help="Prefix every trial_type with the value of this BIDS entity in its own "
        "file's name, so runs of different tasks keep their conditions apart: "
        "-event_prefix task makes 'hi' in ..._task-gender_run-1_events.tsv "
        "'gender_hi'. Applied after -event_ignore, which names the files' own "
        "labels. Only valid with -events.",
    )
    add_event_filter_arguments(group)


def check_bids_event_args(args, *, has_events: bool | None = None) -> None:
    """Exit if an events-shaping flag was given without events to shape.

    ``has_events`` overrides ``bool(args.events)`` for tools with a second
    events source (e.g. ``-test_events``).
    """
    import sys

    if has_events is None:
        has_events = bool(getattr(args, "events", None))
    if not has_events:
        for flag in (
            "event_ignore", "event_cols", "event_prefix", "event_filter_in", "event_filter_out",
        ):  # fmt: skip
            if getattr(args, flag, None):
                print(f"ERROR: -{flag} requires -events")
                sys.exit(1)
    try:
        resolve_event_filters(args)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)


def bids_event_kwargs(args) -> dict:
    """``event_ignore`` / ``event_cols`` / ``event_filters`` from parsed args.

    Every reader of the same TSVs (``parse_timing_spec``, ``parse_bids_events``,
    ``write_single_trial_event_table``) must get all three, or a trial table
    stops lining up with the betas it describes.
    """
    cols = getattr(args, "event_cols", None)
    return {
        "event_ignore": getattr(args, "event_ignore", None),
        "event_cols": tuple(cols) if cols else None,
        "event_filters": resolve_event_filters(args),
        "event_prefix": getattr(args, "event_prefix", None),
    }


def resolve_event_filters(args) -> list:
    """``[EventFilter]`` from ``-event_filter_in`` / ``-event_filter_out``, in/out order."""
    from fastfuncstuff.design.bids_events import EventFilter

    out = []
    for action in ("in", "out"):
        for entry in getattr(args, f"event_filter_{action}", None) or []:
            if len(entry) < 2:
                raise ValueError(
                    f"-event_filter_{action} needs a COLUMN and at least one VALUE "
                    f"(got {' '.join(entry)})"
                )
            out.append(EventFilter(column=entry[0], values=list(entry[1:]), action=action))
    return out


def parse_timing_spec(
    *,
    events: list[str] | None,
    onsets: list[str] | None,
    durations_arg: list[str] | str | None,
    n_runs: int,
    event_ignore: list[str] | None = None,
    event_cols: tuple[str, str, str] | None = None,
    round_durations: int | None = None,
    input_files: list[str] | None = None,
    verbose: bool = True,
    event_filters: list | None = None,
    trim: TrimSpec | None = None,
    run_lengths_tr: list[int] | None = None,
    allow_missing_durations: bool = False,
    event_prefix: str | None = None,
) -> TimingSpec:
    """Parse the timing spec of an ``ffs_*`` GLM tool into a common structure.

    Single source of truth for both timing paths: BIDS ``-events`` TSVs (with
    the one-file-broadcast-across-runs convention) and AFNI ``-onsets`` timing
    files (one file per condition, one line per run). Every caller used to
    hand-roll this, which is how ``-events`` broadcasting ended up supported in
    some tools and not others.

    Exactly one of *events* / *onsets* must be non-empty. Raises ``ValueError``
    (or ``FileNotFoundError``) with a user-facing message on any problem; the
    CLI is responsible for printing it and exiting.

    When *trim* is given (and carries a TR), every onset is shifted back by
    ``trim.shift_sec`` so the timing describes the *retained* window rather than
    the file on disk -- see :mod:`fastfuncstuff.design.trim`. This is the single
    place that shift happens, so no CLI can wire ``-drop_first`` into its loader
    and forget the timing. *run_lengths_tr* (post-trim, per run) lets events
    stranded past the new run end be dropped as well; without it only the
    start-of-run side is checked.
    """
    from fastfuncstuff.design.bids_events import check_events_pairing, parse_bids_events
    from fastfuncstuff.design.builder import parse_afni_timing_file, parse_durations

    if bool(events) == bool(onsets):
        raise ValueError("Specify exactly one of -onsets/-durations or -events")

    if events:
        # One TSV per run, or a single shared TSV broadcast to every run
        # (a valid BIDS pattern when all runs share the same stimulus timing).
        if len(events) not in (1, n_runs):
            raise ValueError(
                f"-events requires one TSV per run or a single shared TSV: "
                f"got {len(events)} events files but {n_runs} input datasets."
            )

        # Events pair with -input by position. When both sides carry sub/ses/task/run
        # entities, verify the pairing rather than trusting it: a mispaired timing file
        # produces a plausible-looking design that is simply wrong about which run is
        # which, and nothing downstream necessarily notices. The pairing is printed in
        # pairing order either way -- this listing used to be sorted independently of
        # the parse, which made a mispairing look like a display quirk.
        check_events_pairing(input_files, events, n_runs=n_runs, verbose=verbose)

        all_onsets, durations, condition_labels = parse_bids_events(
            event_files=events,
            event_ignore=event_ignore,
            event_cols=event_cols,
            event_prefix=event_prefix,
            round_durations=round_durations,
            n_runs=n_runs,
            event_filters=event_filters,
        )
        if event_filters and verbose:
            for f in event_filters:
                print(f"  Event filter: {f.describe()}")
        spec = TimingSpec(
            all_onsets=all_onsets,
            durations=durations,
            condition_labels=condition_labels,
            from_events=True,
        )
    else:
        assert onsets is not None
        missing = [f for f in onsets if not Path(f).exists()]
        if missing:
            raise FileNotFoundError(f"Onset file not found: {missing[0]}")

        condition_labels = clean_condition_labels([Path(f).stem for f in onsets])
        # ffs_deconvolve can size its HRF window from -window/-duration instead,
        # so it is the one caller allowed to omit -durations entirely; every
        # other tool guards on it before calling and gets the hard error.
        durations_given = bool(durations_arg)
        if not durations_given:
            if not allow_missing_durations:
                raise ValueError("-durations is required with -onsets")
            durations = [0.0] * len(onsets)
        else:
            durations = parse_durations(durations_arg, len(onsets), condition_labels)
            if round_durations is not None:
                durations = [round(d, round_durations) for d in durations]

        all_onsets = []
        for onset_file in onsets:
            onsets_by_run = parse_afni_timing_file(onset_file)
            if len(onsets_by_run) != n_runs:
                raise ValueError(
                    f"Onset file {onset_file} has {len(onsets_by_run)} runs, "
                    f"but {n_runs} input runs were given."
                )
            all_onsets.append(onsets_by_run)

        spec = TimingSpec(
            all_onsets=all_onsets,
            durations=durations,
            condition_labels=condition_labels,
            from_events=False,
            onset_files=list(onsets),
            durations_given=durations_given,
        )

    # Shift AFTER parsing, so both timing formats get it and the numbers printed
    # below are the ones the design is actually built from.
    if trim is not None:
        apply_trim_to_timing(spec, trim, run_lengths_tr, n_runs=n_runs, verbose=verbose)

    if verbose:
        print(f"  Conditions: {spec.n_conditions} ({', '.join(spec.condition_labels)})")
        for cidx, label in enumerate(spec.condition_labels):
            n_events = sum(len(spec.all_onsets[cidx][r]) for r in range(n_runs))
            dur_note = f" (duration={spec.durations[cidx]:.3f}s)" if spec.durations_given else ""
            print(f"    {label}: {n_events} events across {n_runs} runs{dur_note}")

    return spec


def apply_trim_to_timing(
    spec: TimingSpec,
    trim: TrimSpec,
    run_lengths_tr: list[int] | None = None,
    n_runs: int | None = None,
    verbose: bool = True,
) -> TrimTimingReport | None:
    """Shift a :class:`TimingSpec` in place to match ``-drop_first`` trimmed data.

    Separate from :func:`parse_timing_spec` because most CLIs parse their timing
    before loading any data -- they need the condition list to validate other
    flags -- and so do not know the TR or the run lengths until later. Those
    call this once the load is done; CLIs that already know the TR up front get
    it for free by passing ``trim=`` to :func:`parse_timing_spec`.

    Returns the report (``None`` when the spec is inactive or TR-less), having
    already printed it when *verbose*.
    """
    # An upstream -onset_offset needs no TR; dropped TRs do (N * TR seconds).
    if not trim.shifts_timing or (trim.drop_first and trim.tr is None):
        return None

    n_runs = n_runs if n_runs is not None else len(spec.all_onsets[0]) if spec.all_onsets else 0
    if len(trim.onset_offset) > 1 and len(trim.onset_offset) != n_runs:
        raise ValueError(
            f"-onset_offset takes one value for every run or one per run: got "
            f"{len(trim.onset_offset)} values for {n_runs} runs"
        )
    if run_lengths_tr is not None and trim.tr is not None:
        run_lengths_sec = [n * trim.tr for n in run_lengths_tr]
    else:
        # Without run lengths only the start-of-run side can be checked; late
        # events are left for the caller's own late-event guard.
        run_lengths_sec = [float("inf")] * n_runs
    if len(run_lengths_sec) == 1 and n_runs > 1:
        run_lengths_sec = run_lengths_sec * n_runs

    spec.all_onsets, report = shift_onsets_for_trim(
        spec.all_onsets,
        spec.durations,
        spec.condition_labels,
        run_lengths_sec,
        trim,
    )
    if verbose:
        for line in report.lines():
            print(line)
    return report


def fir_lag_times(
    model: str, bot: float, top: float, tr: float, n_knots: int | None = None
) -> np.ndarray:
    """Times (s) of each design column of a FIR / TENT / TENTZERO condition.

    FIR lags sit on the TR grid from 0 up to (not including) ``top``.  TENT
    knots span ``[bot, top]`` inclusive — ``n_knots`` of them, or one per TR
    when unset; TENTZERO keeps only the interior knots (its edges are pinned
    to zero).  The single place these counts are derived, so the design
    builder, the labels and the beta slicing cannot disagree.
    """
    name = model.upper()
    if name == "FIR":
        return np.arange(max(1, int(np.ceil((top - bot) / tr - 1e-9)))) * tr
    if n_knots is None:
        n_knots = max(2, int(round((top - bot) / tr)) + 1)
    knots = np.linspace(bot, top, int(n_knots))
    if name == "TENTZERO":
        if n_knots < 3:
            raise ValueError(f"TENTzero needs at least 3 knots, got {n_knots}")
        return knots[1:-1]
    return knots


def parse_hrf_model_args(
    hrf_model_arg: str,
    canonical_arg: str | None,
    durations: list[float],
    condition_labels: list[str],
    tr: float,
    fir_window_s: float | None = None,
) -> dict:
    """
    Parse HRF model arguments and expand labels for FIR.

    Handles backwards compatibility with -canonical flag and creates
    expanded condition labels for FIR/TENT models.

    Parameters
    ----------
    hrf_model_arg : str
        HRF model string from -hrf_model argument
    canonical_arg : str | None
        Deprecated -canonical argument (for backwards compatibility)
    durations : list[float]
        Durations for each condition (used to determine FIR window)
    condition_labels : list[str]
        Condition labels
    tr : float
        Repetition time in seconds
    fir_window_s : float or None, optional
        Explicit FIR/TENT window length in seconds (``-fir_duration`` /
        ``-tent_duration``).  Overrides the window derived from the stimulus
        durations.  Ignored for canonical models.

    Returns
    -------
    dict
        Dictionary with:
        - hrf_model_name : str
        - hrf_params : dict
        - is_fir_model : bool
        - fir_bot : float (if FIR)
        - fir_top : float (if FIR)
        - n_basis : int (if FIR)
        - condition_labels_full : list[str]

    Raises
    ------
    ValueError
        If HRF model string is invalid
    SystemExit
        If HRF model is invalid (prints error and exits)
    """
    from fastfuncstuff.design.builder import parse_hrf_model

    # Handle backwards compatibility with -canonical
    if canonical_arg is not None:
        print("  WARNING: -canonical is deprecated, use -hrf_model instead")
        hrf_model_str = canonical_arg
    else:
        hrf_model_str = hrf_model_arg

    # Parse HRF model string
    # Support both simple names (spmg1, glmsingle) and AFNI format (SPMG1(5), TENT(0,15,6))
    if "(" in hrf_model_str:
        # AFNI format with parameters: SPMG1(5), TENT(0,15,6)
        try:
            hrf_model_name, hrf_params = parse_hrf_model(hrf_model_str)
        except ValueError as e:
            print(f"ERROR: Invalid HRF model '{hrf_model_str}': {e}")
            import sys

            sys.exit(1)
    else:
        # Simple model name: spmg1, spmg2, spmg3, glmsingle
        hrf_model_name = hrf_model_str.upper()
        hrf_params = {}  # No parameters, will use durations from -durations flag

    # Determine if FIR/TENT or canonical with derivatives
    is_fir_model = hrf_model_name in ("FIR", "TENT", "TENTZERO")
    is_spm_deriv = hrf_model_name in ("SPMG2", "SPMG3")  # SPM with derivatives

    lag_times = None
    if is_fir_model:
        # For FIR/TENT, determine window from durations or params
        window_source = "durations"
        if "bot" in hrf_params and "top" in hrf_params:
            # Explicit window specified (e.g., TENT(0,15,6))
            fir_bot = hrf_params["bot"]
            fir_top = hrf_params["top"]
            window_source = f"{hrf_model_str}"
            n_knots = hrf_params["n_basis"] if "n_basis" in hrf_params else None
        elif fir_window_s is not None:
            fir_bot = 0.0
            fir_top = float(fir_window_s)
            n_knots = None
            window_source = "-fir_duration"
        else:
            # The response to a D-second block does not end at D seconds — the
            # HRF keeps rising for ~5 s and decays for ~20 s after that. Taking
            # the window as max(durations) (the old behaviour) truncated the
            # entire post-stimulus response. Estimate it instead: convolve the
            # canonical HRF with the boxcar and find where it returns to
            # baseline. See design/hrf.py:estimate_hrf_window.
            from fastfuncstuff.design.hrf import estimate_hrf_window

            fir_bot = 0.0
            fir_top = max(1, estimate_hrf_window(max(durations), tr)) * tr
            n_knots = None
            window_source = "estimated from durations"

        # n_basis is the number of design COLUMNS per condition, which every
        # consumer (labels, stim_bots, betas) indexes by.  FIR has one lag per
        # TR; TENT has one knot per TR plus the closing edge unless the spec
        # names the knot count; TENTZERO drops its two edge knots.
        lag_times = fir_lag_times(hrf_model_name, fir_bot, fir_top, tr, n_knots)
        n_basis = len(lag_times)

        print(
            f"  HRF model: {hrf_model_name} (window: {fir_bot:.1f}-{fir_top:.1f}s, "
            f"{n_basis} basis functions; window {window_source})"
        )

        # Expand condition labels for FIR: cond1_t0.0s, cond1_t1.5s, ..., cond2_t0.0s, ...
        fir_condition_labels = []
        for cond_label in condition_labels:
            for lag_time in lag_times:
                fir_condition_labels.append(f"{cond_label}_t{lag_time:.1f}s")
        condition_labels_full = fir_condition_labels
    elif is_spm_deriv:
        # SPMG2/SPMG3: Canonical HRF with derivatives
        # Each condition gets multiple basis functions
        if hrf_model_name == "SPMG2":
            n_basis = 2  # Canonical + temporal derivative
            basis_suffixes = ["_canonical", "_timederiv"]
            print(
                f"  HRF model: {hrf_model_name} (canonical + temporal derivative, 2 basis functions per condition)"
            )
        elif hrf_model_name == "SPMG3":
            n_basis = 3  # Canonical + temporal + dispersion derivatives
            basis_suffixes = ["_canonical", "_timederiv", "_dispderiv"]
            print(
                f"  HRF model: {hrf_model_name} (canonical + time + dispersion derivatives, 3 basis functions per condition)"
            )

        # Expand condition labels: cond1_canonical, cond1_timederiv, ..., cond2_canonical, ...
        deriv_condition_labels = []
        for cond_label in condition_labels:
            for suffix in basis_suffixes:
                deriv_condition_labels.append(f"{cond_label}{suffix}")
        condition_labels_full = deriv_condition_labels

        fir_bot = None
        fir_top = None
    else:
        # Simple canonical: spmg1, glmsingle
        print(f"  HRF model: {hrf_model_name} (canonical)")
        # Canonical: condition labels stay as-is
        condition_labels_full = condition_labels
        fir_bot = None
        fir_top = None
        n_basis = 1  # Single basis function per condition

    return {
        "hrf_model_name": hrf_model_name,
        "hrf_params": hrf_params,
        "is_fir_model": is_fir_model,
        "is_spm_deriv": is_spm_deriv,
        "fir_bot": fir_bot,
        "fir_top": fir_top,
        "n_basis": n_basis,
        "condition_labels_full": condition_labels_full,
        "lag_times": lag_times,
    }


def validate_hrf_compatibility(
    is_fir_model: bool,
    single_trial: bool = False,
    hrf_opt: str | None = None,
) -> None:
    """
    Validate HRF model compatibility with other options.

    FIR/TENT models are incompatible with:
    - Single-trial refitting (FIR already provides time-resolved estimates)
    - Per-voxel HRF optimization (FIR uses data-driven basis functions)

    Parameters
    ----------
    is_fir_model : bool
        Whether using FIR/TENT model
    single_trial : bool, optional
        Whether single-trial refitting is enabled
    hrf_opt : str | None, optional
        Per-voxel HRF optimization mode

    Raises
    ------
    SystemExit
        If incompatible options are detected (prints error and exits)
    """
    import sys

    if is_fir_model:
        if single_trial:
            print("ERROR: FIR/TENT models are incompatible with -single_trial")
            print(
                "  FIR already provides time-resolved estimates; single-trial refitting is redundant"
            )
            sys.exit(1)
        if hrf_opt:
            print("ERROR: FIR/TENT models are incompatible with -hrf_opt (per-voxel HRFs)")
            print("  FIR/TENT use data-driven basis functions, not assumed HRF shapes")
            sys.exit(1)


# Minimum fraction of trials that must be predictable from other runs before
# beta-space (single-trial) cross-validation is trustworthy.  Below this, the
# criterion is scoring mostly-undefined predictions.
CV_DESIGN_MIN_PREDICTABLE_FRACTION = 0.5


@dataclass
class TrialRepeatSummary:
    """How repeatable the event design is, from the caller's ``[cond][run]`` onsets.

    Beta-space cross-validation predicts a held-out trial from the *other runs'*
    trials of the same condition.  A trial whose condition never appears in
    another run has no such target, so its score is undefined no matter how good
    the denoising is.  ``predictable_fraction`` is the share of trials that do
    have one.
    """

    n_trials: int
    n_runs: int
    trials_per_condition: list[int]
    runs_per_condition: list[int]
    n_predictable_trials: int

    @property
    def predictable_fraction(self) -> float:
        return self.n_predictable_trials / self.n_trials if self.n_trials else 0.0

    @property
    def n_repeated_conditions(self) -> int:
        return sum(1 for r in self.runs_per_condition if r >= 2)

    @property
    def n_conditions(self) -> int:
        return len(self.trials_per_condition)

    def describe(self) -> str:
        return (
            f"{self.n_trials} trials, {self.n_conditions} conditions, "
            f"{self.n_repeated_conditions} of them appearing in >=2 runs "
            f"({100 * self.predictable_fraction:.0f}% of trials predictable across runs)"
        )


def summarize_trial_repeats(
    onsets_by_condition: list[list[np.ndarray]],
) -> TrialRepeatSummary:
    """Count cross-run repeats in ``all_onsets[condition][run]`` onset lists.

    Parameters
    ----------
    onsets_by_condition : list of list of np.ndarray
        ``[condition][run] -> onset times``, i.e. :class:`TimingSpec.all_onsets`.
    """
    trials_per_condition: list[int] = []
    runs_per_condition: list[int] = []
    n_predictable = 0

    n_runs = max((len(per_run) for per_run in onsets_by_condition), default=0)

    for per_run in onsets_by_condition:
        counts = [len(np.atleast_1d(np.asarray(onsets))) for onsets in per_run]
        n_cond_trials = int(sum(counts))
        n_cond_runs = int(sum(1 for c in counts if c > 0))
        trials_per_condition.append(n_cond_trials)
        runs_per_condition.append(n_cond_runs)
        if n_cond_runs >= 2:
            n_predictable += n_cond_trials

    return TrialRepeatSummary(
        n_trials=int(sum(trials_per_condition)),
        n_runs=n_runs,
        trials_per_condition=trials_per_condition,
        runs_per_condition=runs_per_condition,
        n_predictable_trials=n_predictable,
    )


def add_cv_blur_arg(group, *, stage_note: str = "") -> None:
    """Add ``-cv_blur``: blur applied only to the parameter-selection stage.

    Distinct from ``-do_blur``, which blurs the whole pipeline including the
    final fit and the saved betas.
    """
    group.add_argument(
        "-cv_blur",
        "-cv-blur",
        dest="cv_blur",
        type=float,
        default=None,
        metavar="FWHM",
        help="Gaussian FWHM in mm applied ONLY to the parameter-selection stage; "
        "the final model is fit on the unblurred data. In thermal-noise-dominated "
        "data the structure the search needs is buried, so noise components come "
        "out mixed with thermal junk and HRF fits are unstable — a few mm of blur "
        "lets the search see the structure without smoothing the output. "
        "Everything the selection touches is blurred consistently (noise pool, "
        "component extraction, and scoring). Contrast -do_blur, which blurs the "
        "whole pipeline including the saved betas. " + stage_note,
    )


def blur_masked_data(
    data: torch.Tensor,
    *,
    fwhm_mm: float,
    volume_shape: tuple,
    voxel_sizes: tuple,
    mask_flat: np.ndarray | torch.Tensor | None,
    run_starts: list[int],
    device: torch.device | None = None,
    verbose: bool = True,
) -> torch.Tensor:
    """Blur a masked ``(n_voxels, n_timepoints)`` timeseries back through its volume.

    The data has already been reduced to in-mask voxels, so blurring means
    scattering to the volume, convolving, and gathering back. The convolution is
    **normalized** (divided by the identically-blurred mask), because
    ``gaussian_blur_3d`` zero-pads: without it, every voxel near the mask edge or
    the FOV boundary gets pulled toward zero, which looks exactly like signal
    dropout to whatever criterion is reading the result.

    Returns a new tensor on the same device and dtype as ``data``; the input is
    untouched, since the caller still needs it for the final fit.
    """
    import torch

    n_voxels, n_timepoints = data.shape
    n_vol_voxels = int(np.prod(volume_shape))

    if mask_flat is None:
        if n_voxels != n_vol_voxels:
            raise ValueError(
                f"cannot blur: {n_voxels} data voxels do not fill the "
                f"{volume_shape} volume and no mask was supplied to place them"
            )
        mask_idx = None
    else:
        mask_np = mask_flat.cpu().numpy() if torch.is_tensor(mask_flat) else np.asarray(mask_flat)
        mask_np = mask_np.astype(bool).reshape(-1)
        if int(mask_np.sum()) != n_voxels:
            raise ValueError(
                f"cannot blur: mask selects {int(mask_np.sum())} voxels but data has {n_voxels}"
            )
        mask_idx = np.flatnonzero(mask_np)

    if verbose:
        print(f"  Blurring selection-stage data (FWHM = {fwhm_mm} mm)...")

    from fastfuncstuff.memory import get_available_memory
    from fastfuncstuff.utils import blur_volume, gaussian_kernels_1d

    # Scatter, blur and gather all on the device, in time blocks: the old round trip
    # through host volumes per run was 1.3 s of a 417k-voxel x 300 blur on CUDA.
    # Space only, so run boundaries need no special handling.
    dev = device if device is not None else data.device
    fwhm_to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    kernels = gaussian_kernels_1d([fwhm_mm * fwhm_to_sigma / v for v in voxel_sizes])
    kernels = [k if k is None else k.to(dev) for k in kernels]
    idx = None if mask_idx is None else torch.as_tensor(mask_idx, device=dev)

    # Normalizer: the mask itself, blurred with the same kernel.  Computed once.
    weight = torch.zeros(n_vol_voxels, dtype=torch.float32, device=dev)
    if idx is None:
        weight.fill_(1.0)
    else:
        weight[idx] = 1.0
    weight = blur_volume(weight.view(*volume_shape, 1), kernels).reshape(n_vol_voxels, 1)
    # Below this the normalizer is all edge and the quotient is noise amplification.
    weight = torch.where(weight > 1e-3, weight, torch.inf)
    if idx is not None:
        weight = weight[idx]

    out = torch.empty_like(data)
    # The grid block, the blur's two ping-pong copies, the gathered result.
    per_t = 4 * n_vol_voxels * 4
    chunk = max(1, min(n_timepoints, int(get_available_memory(dev) // per_t)))
    for t0 in range(0, n_timepoints, chunk):
        t1 = min(n_timepoints, t0 + chunk)
        cols = data[:, t0:t1].detach().to(device=dev, dtype=torch.float32)
        if idx is None:
            grid = cols.clone()
        else:
            grid = torch.zeros((n_vol_voxels, t1 - t0), dtype=torch.float32, device=dev)
            grid[idx] = cols
        del cols
        blurred = blur_volume(grid.view(*volume_shape, t1 - t0), kernels)
        del grid
        blurred = blurred.reshape(n_vol_voxels, t1 - t0)
        if idx is not None:
            blurred = blurred[idx]
        out[:, t0:t1] = (blurred / weight).to(device=data.device, dtype=data.dtype)
        del blurred

    return out


def add_single_trial_args(group, *, emit_help: str) -> None:
    """Add the harmonized ``-single_trials`` / ``-cv_design`` pair.

    The two flags are orthogonal on purpose: ``-single_trials`` controls the
    *output* (per-trial betas), ``-cv_design`` controls which design the tool's
    hyperparameter search is scored against.  Keeping them separate is what lets
    a design with no repeated conditions still produce single-trial betas — the
    parameter is learned where the data has leverage, then applied per trial.
    """
    group.add_argument(
        "-single_trials",
        "-single-trials",
        dest="single_trials",
        action="store_true",
        help=emit_help,
    )
    group.add_argument(
        "-cv_design",
        "-cv-design",
        dest="cv_design",
        choices=["auto", "condition", "single"],
        default="auto",
        help="Design used to score the cross-validated parameter search. "
        "'single' = beta-space CV (held-out trial betas vs. same-condition "
        "training-run betas; needs repeated conditions across runs). "
        "'condition' = timeseries CV on the condition-level design (works with "
        "no repeats at all). 'auto' (default) = 'single' when -single_trials is "
        "set and the events support it, otherwise 'condition'. Selection and "
        "output are independent: -single_trials -cv_design condition learns the "
        "parameter from condition structure and still writes per-trial betas.",
    )


def add_cv_strategy_arg(group, *, dest: str = "cv_strategy", default: str = "loro") -> None:
    """The one spelling of ``-cv_strategy``, so four tools cannot drift apart.

    Every tool accepted this flag already but with slightly different help and
    only some with the dashed alias, which is precisely the sort of drift that
    makes the CV surface feel like five tools instead of one.
    """
    group.add_argument(
        "-cv_strategy",
        "-cv-strategy",
        dest=dest,
        default=default,
        help="Cross-validation strategy: 'loro' or '1' for leave-one-run-out "
        "(default), '0.5' for split-halves, any float in (0,1) for that training "
        "fraction, any int > 1 for leave-N-out.",
    )


def add_cv_metric_arg(
    group,
    *,
    dest: str = "cv_metric",
    default: str = "cod",
    choices: Sequence[str] = ("cod", "corr", "corr2", "sse"),
) -> None:
    """``-cv_metric`` with ``-metric`` kept as an alias.

    ffs_denoise called it ``-cv_metric`` while ffs_ridge and ffs_hrfopt called
    it ``-metric``. Both spellings now work everywhere; ``-cv_metric`` is the
    one documented, since a bare ``-metric`` reads like it might control the
    reported statistic rather than the cross-validation's scoring rule.

    ``dest`` stays whatever each tool already used: renaming it would churn
    every internal reference for no user-visible gain.
    """
    group.add_argument(
        "-cv_metric",
        "-cv-metric",
        "-metric",
        dest=dest,
        choices=list(choices),
        default=default,
        help="Scoring rule for the cross-validated search: 'cod' (coefficient of "
        "determination), 'corr' (Pearson r), 'corr2' (r squared), 'sse' (sum of "
        "squared errors, GLMsingle-compatible, lower is better). Only 'cod' is on "
        "the variance-fraction scale a noise ceiling uses, so -noise_ceiling "
        "writes an explainable-R2 map only under 'cod'.",
    )


def add_noise_ceiling_args(group, *, stage_note: str = "") -> None:
    """Add ``-noise_ceiling``: the R2 ceiling and the explainable-R2 map.

    Deliberately one flag rather than a family. The estimator is not really the
    user's choice -- it is dictated by which space the cross-validation scored
    in, and picking the wrong one produces a ratio of two incommensurate
    numbers -- so ``auto`` follows ``-cv_design`` and the explicit values exist
    only to force a cross-check.
    """
    group.add_argument(
        "-noise_ceiling",
        "-noise-ceiling",
        dest="noise_ceiling",
        nargs="?",
        const="auto",
        default="off",
        choices=["off", "auto", "loro", "df", "ncsnr", "repeat"],
        help="Estimate the per-voxel ceiling on the cross-validated R2 and save it alongside an"
        " explainable-R2 map: xval_r2 / ceiling, the fraction of the ACHIEVABLE variance the"
        " model captured. NaN where the ceiling is too near zero for the fraction to mean"
        " anything.\n"
        "  auto    the value used when the flag is given bare. Follows -cv_design: 'ncsnr' for"
        " beta-space CV, 'loro' for condition-level timeseries CV, falling back to 'df' when"
        " there are too few runs to split. Never picks 'repeat'.\n"
        "  loro    split each fold's training runs in two and take the covariance of their two"
        " predictions of the held-out run. Same units, same timepoints as the R2 it bounds."
        " Wants 4+ runs.\n"
        "  df      correct the in-sample fit for degrees of freedom. Needs no repeats of any"
        " kind, and is the fallback when nothing else applies.\n"
        "  ncsnr   the NSD/GLMsingle beta-space ceiling. Needs CONDITIONS that repeat across"
        " runs, not repeated runs.\n"
        "  repeat  for whole RUNS that repeat -- identical stimulus timing, as in a block design"
        " or localiser replayed verbatim. Uses the run-to-run correlation directly.\n"
        "The first four bound what THIS DESIGN can predict, not what any model could, so a design"
        " missing a real condition gets a low ceiling and a flattering explainable R2. 'repeat'"
        " alone never fits the design and so bounds any model: far below 1 under 'repeat' but"
        " near 1 under 'loro' means the design is the limit, not the noise.\n" + stage_note,
    )


def resolve_cv_design(
    requested: str,
    single_trials: bool,
    repeats: TrialRepeatSummary,
    *,
    parameter: str,
    manual_hint: str,
    single_needs_repeats: bool = True,
    condition_needs_repeats: bool = True,
    verbose: bool = True,
) -> str:
    """Turn ``-cv_design {auto,condition,single}`` into 'condition' or 'single'.

    Both selection designs are cross-validated across runs *except* single-trial
    HRF selection, which is in-sample (all HRF candidates carry one beta per
    trial, so model complexity is equal and in-sample R² is a fair comparison).
    That is what ``single_needs_repeats`` encodes: with no cross-run condition
    overlap, condition-level CV is always undefined, but in-sample single-trial
    selection still works.

    Parameters
    ----------
    parameter : str
        What is being chosen ("PC count", "HRF"), for the printed rationale.
    manual_hint : str
        Tool-specific advice printed when no selection design is usable.
    single_needs_repeats : bool
        False when the tool's single-trial selection is in-sample rather than
        cross-validated.
    condition_needs_repeats : bool
        False when the tool's condition-level selection is in-sample (e.g.
        ``ffs_hrfopt -select full``), which needs no held-out run at all.

    Raises
    ------
    SystemExit
        If the requested design cannot be scored on this event structure, or if
        beta-space selection was requested without -single_trials.
    """
    import sys

    if requested == "single" and not single_trials:
        print("ERROR: -cv_design single requires -single_trials.")
        print("  Beta-space selection scores single-trial betas; without")
        print("  -single_trials there are none. Use -cv_design condition instead.")
        sys.exit(1)

    frac = repeats.predictable_fraction
    has_repeats = repeats.n_predictable_trials > 0
    # Condition-level CV predicts held-out runs from the others, so it needs the
    # same cross-run condition overlap that beta-space CV needs.  A design where
    # every condition is confined to one run cannot be cross-validated at all.
    viable_condition = has_repeats or not condition_needs_repeats
    viable_single = single_trials and (has_repeats or not single_needs_repeats)

    if verbose:
        print()
        print(f"Event repeat structure: {repeats.describe()}")

    def _no_cross_run_structure() -> None:
        print()
        print(f"ERROR: no condition appears in more than one run, so {parameter}")
        print("  selection cannot be cross-validated: a held-out run shares no")
        print("  condition with the runs it would be predicted from.")
        print(f"  {repeats.describe()}")
        print(f"  {manual_hint}")
        sys.exit(1)

    if requested == "condition":
        if not viable_condition:
            _no_cross_run_structure()
        resolved = "condition"
    elif requested == "single":
        if not viable_single:
            print()
            print("ERROR: -cv_design single needs conditions that repeat across runs.")
            print(f"  {repeats.describe()}")
            print("  Every trial's condition is confined to a single run, so a held-out")
            print("  trial has no same-condition training trial to be scored against.")
            if viable_condition:
                print("  Use -cv_design condition; -single_trials still writes per-trial betas.")
            else:
                print(f"  {manual_hint}")
            sys.exit(1)
        if single_needs_repeats and frac < CV_DESIGN_MIN_PREDICTABLE_FRACTION:
            print(
                f"  WARNING: only {100 * frac:.0f}% of trials are predictable across runs; "
                f"beta-space {parameter} selection rests on a thin subset."
            )
        resolved = "single"
    else:  # auto
        if viable_single and (frac >= CV_DESIGN_MIN_PREDICTABLE_FRACTION or not viable_condition):
            resolved = "single"
        elif viable_condition:
            resolved = "condition"
        elif viable_single:
            resolved = "single"
        else:
            _no_cross_run_structure()
            raise AssertionError("unreachable")  # _no_cross_run_structure exits

    if verbose:
        if resolved == "single":
            how = (
                "beta-space CV on single-trial betas"
                if single_needs_repeats
                else "in-sample R² on single-trial betas"
            )
            why = ""
            if requested == "auto" and not viable_condition:
                why = " — the only design with a usable criterion here"
            print(f"  {parameter} selection: {how} (-cv_design single){why}")
        else:
            why = ""
            if requested == "auto" and single_trials:
                why = (
                    f" — auto fell back: {100 * frac:.0f}% of trials predictable "
                    f"across runs, below {100 * CV_DESIGN_MIN_PREDICTABLE_FRACTION:.0f}%"
                )
            how = "timeseries CV" if condition_needs_repeats else "in-sample R²"
            print(f"  {parameter} selection: {how} on the condition-level design{why}")
            if single_trials:
                print("  Single-trial betas are still estimated and saved.")

    return resolved


def microtime_offset_bins(microtime_offset: float, tr: float, microtime_dt: float) -> int:
    """``microtime_offset`` (s) as the microtime bin a convolved HRF is sampled at.

    The microtime grid has to land on the offset, or the model is sampled
    somewhere the data were not; refuse rather than round silently.
    """
    if not 0.0 <= microtime_offset < tr:
        raise ValueError(f"microtime offset must be in [0, TR={tr}) s, got {microtime_offset}")
    bins = microtime_offset / microtime_dt
    if abs(bins - round(bins)) > 1e-6:
        raise ValueError(
            f"microtime offset {microtime_offset} s is not a multiple of the "
            f"{microtime_dt} s microtime step; choose a microtime step that divides it"
        )
    return int(round(bins))


def _fir_family_design(
    model: str,
    *,
    fir_bot: float | None,
    fir_top: float | None,
    n_basis: int | None,
    all_onsets: list,
    stim_durations: list[float],
    run_starts: list[int],
    n_timepoints: int,
    tr: float,
    microtime_offset: float,
    device: torch.device,
) -> torch.Tensor:
    """FIR / TENT / TENTZERO task block for the concatenated GLM timeline.

    Built run by run through the shared per-run builder (the one deconvolve
    and librarian use) and stacked, so a late event's lags never spill into
    the next run and each condition gets its own columns.  ``n_basis`` is the
    column count per condition (see :func:`fir_lag_times`).
    """
    import torch

    from fastfuncstuff.design.builder import build_per_run_task_designs
    from fastfuncstuff.design.matrices import run_lengths_from_starts

    if fir_bot is None or fir_top is None or n_basis is None:
        raise ValueError(f"{model} needs a window (bot, top) and a basis count")
    n_conditions = len(all_onsets)
    run_lengths = run_lengths_from_starts(run_starts, n_timepoints)
    if model == "FIR":
        basis = "FIR"
        window: float | list[tuple[float, float]] = n_basis * tr
        n_knots = None
    else:
        basis = "TENTzero" if model == "TENTZERO" else "TENT"
        window = [(float(fir_bot), float(fir_top))] * n_conditions
        n_knots = n_basis + 2 if basis == "TENTzero" else n_basis
    per_cond_per_run = [
        [np.asarray(o, dtype=np.float64) for o in cond_runs] for cond_runs in all_onsets
    ]
    result = build_per_run_task_designs(
        per_cond_per_run,
        run_lengths,
        tr,
        basis=basis,
        durations_per_condition=list(stim_durations),
        fir_window_s=window,
        tent_n_basis=n_knots,
        microtime_offset=microtime_offset,
        # The GLM-family tools model a FIR block's lags as shifted boxcars.
        fir_fill_durations=True,
        device=device,
    )
    if basis == "FIR":
        shifts = [
            abs(round((float(t) - microtime_offset) / tr) * tr + microtime_offset - float(t))
            for cond_runs in per_cond_per_run
            for run_onsets in cond_runs
            for t in run_onsets
        ]
        if shifts and max(shifts) > 1e-6:
            print(
                f"  FIR lags are whole TRs: onsets rounded to the TR grid "
                f"(largest shift {max(shifts):.3f}s of a {tr:.3f}s TR). "
                f"Use TENT/TENTZERO to keep sub-TR onset timing."
            )
    else:
        from fastfuncstuff.design.event_timing import assess_design, design_risk_message

        risk = assess_design(
            result.per_run,
            list(result.n_basis_per_condition),
            per_cond_per_run,
            run_lengths,
            tr,
            window_top=float(fir_top),
            microtime_offset=microtime_offset,
        )
        message = design_risk_message(risk, False, "ffs_deconvolve -tent_smooth")
        if message:
            print(message)
    return torch.cat(result.per_run, dim=0)


def build_task_design_from_args(
    hrf_model_name: str,
    is_fir_model: bool,
    fir_bot: float | None,
    fir_top: float | None,
    n_basis: int | None,
    all_onsets: list,
    stim_durations: list[float],
    n_conditions: int,
    n_timepoints: int,
    run_starts: list[int],
    tr: float,
    microtime_dt: float,
    device: torch.device,
    hrf_opt: str | None = None,
    hrf_library: torch.Tensor | None = None,
    hrf_indices: torch.Tensor | None = None,
    n_voxels: int | None = None,
    microtime_offset: float = 0.0,
) -> tuple[torch.Tensor | None, dict | None]:
    """
    Build task design matrix based on HRF model type.

    Handles three modes:
    1. FIR/TENT models: Use basis functions (no convolution)
    2. Canonical HRF: Convolve with assumed shape (spmg1 or glmsingle)
    3. Per-voxel HRF: Build designs_by_hrf dict for each unique HRF

    Parameters
    ----------
    hrf_model_name : str
        HRF model name (e.g., "FIR", "TENT", "spmg1", "glmsingle")
    is_fir_model : bool
        Whether using FIR/TENT model
    fir_bot : float | None
        FIR window bottom (seconds), required if is_fir_model
    fir_top : float | None
        FIR window top (seconds), required if is_fir_model
    n_basis : int | None
        Number of basis functions, required if is_fir_model
    all_onsets : list
        List of [condition][run] onset arrays
    n_conditions : int
        Number of conditions
    n_timepoints : int
        Total number of TR timepoints
    run_starts : list[int]
        Starting timepoint for each run
    tr : float
        Repetition time in seconds
    microtime_dt : float
        Microtime resolution in seconds
    device : torch.device
        Device for computation
    hrf_opt : str | None, optional
        Per-voxel HRF optimization mode (if enabled)
    hrf_library : torch.Tensor | None, optional
        HRF library for per-voxel HRFs (n_hrfs, hrf_length)
    hrf_indices : torch.Tensor | None, optional
        HRF indices per voxel (n_voxels,)
    n_voxels : int | None, optional
        Number of voxels (for reporting with per-voxel HRFs)
    microtime_offset : float, default 0.0
        Within-TR time (s) each volume was sampled at (the ``-tzero`` the data
        were slice-time corrected to).  Convolved models sample their microtime
        HRF at this offset; FIR/TENT place their lags against it.

    Returns
    -------
    task_design : torch.Tensor | None
        Task design matrix (n_timepoints, n_task_regressors) or None if per-voxel HRF
    designs_by_hrf : dict | None
        Dictionary mapping HRF index to design matrix, or None if single design

    Raises
    ------
    SystemExit
        If required parameters are missing or invalid
    """
    import sys

    import torch

    from fastfuncstuff.design.hrf import get_hrf_library, get_spmg1_hrf
    from fastfuncstuff.design.matrices import build_task_design

    microtime_onset = microtime_offset_bins(microtime_offset, tr, microtime_dt)

    def _event_design(hrf_bases: torch.Tensor) -> torch.Tensor:
        return build_task_design(
            hrf_bases,
            n_timepoints,
            run_starts,
            tr=tr,
            microtime_dt=microtime_dt,
            microtime_onset=microtime_onset,
            event_onsets=all_onsets,
            durations=stim_durations,
            device=device,
        )

    if hrf_opt:
        # Per-voxel HRF mode: build designs_by_hrf dict
        print(f"  Convolving design with {len(hrf_library)} HRFs from library...")

        # Find unique HRF indices
        unique_hrf_indices = torch.unique(hrf_indices).tolist()
        n_unique = len(unique_hrf_indices)
        if n_voxels:
            print(f"  Processing {n_unique} unique HRFs across {n_voxels:,} voxels")
        else:
            print(f"  Processing {n_unique} unique HRFs")

        # Build per-HRF design matrices
        designs_by_hrf = {}
        for hrf_idx_val in unique_hrf_indices:
            hrf_kernel = hrf_library[hrf_idx_val]
            design_for_hrf = _event_design(hrf_kernel)
            designs_by_hrf[hrf_idx_val] = design_for_hrf

        print(f"  Created {len(designs_by_hrf)} HRF-specific design matrices")
        print(f"  Task predictors: {n_conditions} conditions")
        return None, designs_by_hrf

    else:
        # Single HRF model for all voxels
        if is_fir_model:
            # FIR/TENT: Use basis functions (no convolution)
            print(
                f"  Building {hrf_model_name} design matrix ({n_basis} basis functions per condition)"
            )

            if hrf_model_name not in ("FIR", "TENT", "TENTZERO"):
                print(f"ERROR: Unknown FIR model: {hrf_model_name}")
                sys.exit(1)
            task_design = _fir_family_design(
                hrf_model_name,
                fir_bot=fir_bot,
                fir_top=fir_top,
                n_basis=n_basis,
                all_onsets=all_onsets,
                stim_durations=stim_durations,
                run_starts=run_starts,
                n_timepoints=n_timepoints,
                tr=tr,
                microtime_offset=microtime_offset,
                device=device,
            )

            print(
                f"  Design shape: {task_design.shape[0]} timepoints × {task_design.shape[1]} regressors"
            )
            print(f"    ({n_conditions} conditions × {n_basis} basis functions)")

        else:
            # Canonical HRF: Convolve with assumed shape (with optional derivatives)
            if hrf_model_name in ("SPMG2", "SPMG3"):
                # SPM canonical with derivatives
                print(f"  Using SPM canonical HRF with derivatives ({hrf_model_name})")
                from fastfuncstuff.design.hrf import get_spm_hrf_with_derivatives

                # Get HRF set (canonical + derivatives)
                # Shape: (n_basis, hrf_length) where n_basis = 2 for SPMG2, 3 for SPMG3
                hrf_set = get_spm_hrf_with_derivatives(
                    microtime_dt=microtime_dt,
                    hrf_duration=32.0,
                    n_basis=n_basis,
                    device=device,
                )

                task_design = _event_design(hrf_set)
                print(
                    f"  Design shape: {task_design.shape[0]} timepoints × {task_design.shape[1]} regressors"
                )
                print(f"    ({n_conditions} conditions × {n_basis} basis functions)")

            elif hrf_model_name == "SPMG1":
                print("  Using canonical SPMG1 HRF")
                hrf = get_spmg1_hrf(
                    microtime_dt=microtime_dt,
                    stim_duration=0.0,
                    hrf_duration=32.0,
                    normalize_peak=True,
                    device=device,
                )
                task_design = _event_design(hrf)
            elif hrf_model_name == "GLMSINGLE":
                print("  Using canonical GLMsingle HRF")
                hrf = get_hrf_library(
                    mode="glmsingle",
                    microtime_dt=microtime_dt,
                    stim_duration=0.0,
                    hrf_duration=32.0,
                    device=device,
                )
                task_design = _event_design(hrf)
            else:
                print(f"ERROR: Unknown canonical HRF: {hrf_model_name}")
                sys.exit(1)

        assert isinstance(task_design, torch.Tensor), "Expected Tensor for single HRF"
        return task_design, None


def preflight_check(
    input_files: list[str],
    onset_files: list[str] | None = None,
    ortvec_files: list[tuple[str, str]] | None = None,
    hrf_opt_prefix: str | None = None,
    denoise_prefix: str | None = None,
) -> None:
    """
    Run pre-flight input checks before slow data loading.

    Validates file existence and basic consistency (onset row counts, ortvec
    row counts) using only fast header reads and line counts. Collects ALL
    errors before exiting so users can fix everything in one pass.

    Parameters
    ----------
    input_files : list of str
        Resolved list of input NIfTI run files (already validated to exist).
    onset_files : list of str, optional
        AFNI timing files — one per condition. Each must have exactly n_runs rows.
    ortvec_files : list of (path, label) tuples, optional
        Nuisance regressor files. Each must exist and have exactly total_timepoints rows.
    hrf_opt_prefix : str, optional
        Prefix for HRFoptfast outputs. Checks the ``_hrf_index`` map in the inputs'
        domain exists (see ``hrf_index_path``).
    denoise_prefix : str, optional
        Prefix for 3dDenoisefast outputs. Checks `{prefix}_noise_pcs.xmat.1D` exists.
    """
    from fastfuncstuff.io.afni import nifti_shape

    errors: list[str] = []
    n_runs = len(input_files)

    # ------------------------------------------------------------------
    # 1. Onset files: each file must have exactly n_runs non-empty rows
    # ------------------------------------------------------------------
    if onset_files:
        for onset_file in onset_files:
            try:
                with open(onset_file) as fh:
                    rows = [
                        ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith("#")
                    ]
                if len(rows) != n_runs:
                    errors.append(
                        f"  Onset file '{onset_file}': {len(rows)} rows "
                        f"but {n_runs} runs were specified"
                    )
            except OSError as exc:
                errors.append(f"  Cannot read onset file '{onset_file}': {exc}")

    # ------------------------------------------------------------------
    # 2. HRFopt output file
    # ------------------------------------------------------------------
    if hrf_opt_prefix:
        from fastfuncstuff.io.gifti import is_gifti

        for surface in sorted({is_gifti(str(f).split("[")[0]) for f in input_files}):
            hrf_index_file = hrf_index_path(hrf_opt_prefix, surface)
            if not Path(hrf_index_file).exists():
                errors.append(f"  -hrf_opt file not found: {hrf_index_file}")

    # ------------------------------------------------------------------
    # 3. Denoise output file(s)
    # ------------------------------------------------------------------
    if denoise_prefix:
        # Check for per-run files first (e.g., prefix_run01_selected_PCs.txt)
        # If not found, check for Denoisefast format (prefix_noise_pcs.xmat.1D)
        per_run_files_exist = False
        per_run_missing = []

        for run_idx in range(1, n_runs + 1):
            run_file = Path(f"{denoise_prefix}_run{run_idx:02d}_selected_PCs.txt")
            if run_file.exists():
                per_run_files_exist = True
            else:
                per_run_missing.append(run_file.name)

        if per_run_files_exist:
            # At least one per-run file exists - warn about missing ones but don't error
            # (empty/missing files are allowed for per-run format)
            if per_run_missing:
                print("  Note: Some per-run denoise files not found (will use no regressors):")
                for name in per_run_missing[:3]:
                    print(f"    {name}")
                if len(per_run_missing) > 3:
                    print(f"    ... and {len(per_run_missing) - 3} more")
        else:
            # No per-run files found - check for Denoisefast format
            noise_pc_file = f"{denoise_prefix}_noise_pcs.xmat.1D"
            if not Path(noise_pc_file).exists():
                errors.append(
                    f"  -denoise files not found:\n"
                    f"    Neither per-run files ({denoise_prefix}_run01_selected_PCs.txt, etc.)\n"
                    f"    nor Denoisefast format ({noise_pc_file})"
                )

    # ------------------------------------------------------------------
    # 4. Ortvec files: must exist and have correct row count
    #    (requires reading NIfTI headers to get total_timepoints)
    # ------------------------------------------------------------------
    if ortvec_files:
        # Fast header-only reads to get total timepoints
        total_timepoints = 0
        header_ok = True
        for nii_file in input_files:
            try:
                # nifti_shape, not load_nifti(...).shape -- the comment above
                # already claimed "header-only", but load_nifti decompressed the
                # entire payload of every run just to reach dim 4.
                shape = nifti_shape(nii_file)
                total_timepoints += shape[3] if len(shape) >= 4 else 1
            except Exception as exc:
                errors.append(f"  Cannot read NIfTI header '{nii_file}': {exc}")
                header_ok = False

        if header_ok:
            for ortvec_file, label in ortvec_files:
                if not Path(ortvec_file).exists():
                    errors.append(f"  -ortvec file not found: {ortvec_file} (label={label})")
                    continue
                try:
                    with open(ortvec_file) as fh:
                        rows = [ln for ln in fh if ln.strip() and not ln.strip().startswith("#")]
                    if len(rows) != total_timepoints:
                        errors.append(
                            f"  -ortvec file '{ortvec_file}' (label={label}): "
                            f"{len(rows)} rows but expected {total_timepoints} "
                            f"(sum of all run lengths)"
                        )
                except OSError as exc:
                    errors.append(f"  Cannot read ortvec file '{ortvec_file}': {exc}")

    # ------------------------------------------------------------------
    # Report and exit
    # ------------------------------------------------------------------
    if errors:
        print()
        print("=" * 60)
        print("PRE-FLIGHT CHECK FAILED — fix these before re-running:")
        print("=" * 60)
        for err in errors:
            print(err)
        print()
        sys.exit(1)


# ---------------------------------------------------------------------------
# Shared batch runner
#
# ffs_moco, ffs_nwarp, ffs_allineate and ffs_formwarp all process many datasets
# per session, so one process per dataset pays the Python/CUDA/torch.compile
# startup for every run.
# A batch mode amortizes those fixed costs across many self-contained runs in a
# single process. The collection and loop mechanics are identical between tools;
# only the parse/validate/dispatch/expected-outputs callbacks differ, so they
# live here and each CLI supplies the callbacks.
# ---------------------------------------------------------------------------


def add_batch_args(
    group,
    *,
    tool: str,
    what: str,
    example: str,
    skip_note: str,
) -> None:
    """Register the canonical ``-batch`` / ``-batch_run`` / ``-batch_skip`` trio.

    Every batchable tool takes the same three flags with the same semantics; only
    the noun and the example differ, so the help text is generated here rather
    than re-typed per CLI.

    Parameters
    ----------
    group : argparse parser or argument group
        Where the flags land (normally the tool's Input/Output group).
    tool : str
        The command name, e.g. ``"ffs_allineate"``.
    what : str
        Plural noun for one unit of work, e.g. ``"affine alignments"``.
    example : str
        A representative argument string for one run (no leading tool name).
    skip_note : str
        Which flags ``-batch_skip`` derives a job's outputs from, e.g.
        ``"-prefix / -1Dmatrix_save"``.
    """
    group.add_argument(
        "-batch",
        default=None,
        metavar="FILE",
        help=f"Run many self-contained {what} in one process, amortizing "
        "Python/CUDA startup and torch.compile warmup. FILE is a manifest with "
        "one run per line; each line is exactly the arguments you would pass "
        f"after `{tool}` for that run (e.g. `{example}`). Blank lines and lines "
        "starting with # are ignored. The device is chosen once for the whole "
        "batch; a per-line -device is ignored. One failing run is reported and "
        "skipped without sinking the rest; the batch exits nonzero if any run "
        "failed.",
    )
    group.add_argument(
        "-batch_run",
        "-batch-run",
        dest="batch_run",
        action="append",
        metavar="ARGS",
        help="Inline alternative to -batch for self-contained scripts: one run "
        f'given as a single quoted argument string (e.g. -batch_run "{example}"), '
        f"exactly as you would type it after `{tool}`. Repeatable — pass it once "
        "per run. Same semantics as -batch (device chosen once, failures "
        "isolated); may be combined with -batch, in which case manifest-file "
        "runs come first.",
    )
    group.add_argument(
        "-batch_skip",
        "-batch-skip",
        dest="batch_skip",
        action="store_true",
        help="In a -batch / -batch_run run, skip any job whose requested outputs "
        f"all already exist on disk (checked from that job's {skip_note}). Lets "
        "you re-run a manifest and only pay for the jobs that still need work. A "
        "job missing any one of its outputs is run in full.",
    )
    group.add_argument(
        "-batch_jobs",
        default="1",
        metavar="N",
        type=_batch_jobs_spec,
        help="Runs of the batch at the same time, on the CPU only (a GPU batch always goes one "
        "by one). 1 (default): one by one, each with every thread. auto: as many as the "
        "cores, free RAM and this tool's thread scaling make worthwhile. N: that many, "
        "the cores split between them. NxT: N at a time with T threads each, e.g. 2x5.",
    )


def _batch_jobs_spec(text: str) -> str:
    from fastfuncstuff.batch_jobs import parse_jobs

    try:
        parse_jobs(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
    return text


def collect_batch_jobs(
    batch_file: str | None,
    batch_run: list[str] | None,
) -> list[tuple[str, str]]:
    """Gather ``(label, argv-string)`` runs from a ``-batch`` manifest and/or
    repeated ``-batch_run`` inline arguments.

    Each argv-string is exactly the arguments one would pass after the tool for
    that run. Manifest-file runs come first (so labels stay stable regardless of
    which source is used), then inline runs. Blank lines and ``#`` comments in
    the manifest are ignored. Exits(1) if a requested source yields nothing.
    """
    from fastfuncstuff.batch_jobs import Claims

    if (claims := Claims.from_env()) is not None:  # a -batch_jobs worker: the parent read them
        return claims.read_jobs()

    jobs: list[tuple[str, str]] = []

    if batch_file is not None:
        manifest = Path(batch_file)
        if not manifest.is_file():
            print(f"Error: -batch file not found: {batch_file}", file=sys.stderr)
            sys.exit(1)
        n_before = len(jobs)
        for lineno, raw in enumerate(manifest.read_text().splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            jobs.append((f"line {lineno}", line))
        if len(jobs) == n_before:
            print(f"Error: -batch file has no runs: {batch_file}", file=sys.stderr)
            sys.exit(1)

    for i, raw in enumerate(batch_run or [], 1):
        line = raw.strip()
        if not line:
            print(f"Error: -batch_run #{i} is empty.", file=sys.stderr)
            sys.exit(1)
        jobs.append((f"run {i}", line))

    return jobs


# Outer settings that describe the BATCH rather than a run, so a run must not
# inherit them: -batch/-batch_run would trip the no-nesting guard on every line,
# and -batch_skip/-device are decided once for the whole batch by the runner.
_BATCH_ONLY_ARGS = frozenset({"batch", "batch_run", "batch_skip", "batch_jobs", "device"})


def _run_defaults(defaults) -> argparse.Namespace | None:
    """A fresh copy of the outer args to seed one run's parse with.

    Fresh per run because argparse writes into the namespace it is given, so a
    shared one would leak the first run's settings into the second.
    """
    if defaults is None:
        return None
    return argparse.Namespace(
        **{k: v for k, v in vars(defaults).items() if k not in _BATCH_ONLY_ARGS}
    )


def run_batch_jobs(
    *,
    tool: str,
    jobs: list[tuple[str, str]],
    device: torch.device,
    parse_line,
    dispatch,
    validate=None,
    is_nested=None,
    expected_outputs=None,
    skip_existing: bool = False,
    verb: int = 1,
    defaults=None,
) -> None:
    """Run every collected batch job in this one process, isolating failures.

    The wins over a shell loop are all fixed costs: the Python interpreter, the
    torch/CUDA import, the CUDA context, and — the big one — torch.compile's
    kernel warmup are paid once and reused across runs. The per-file work is
    unchanged. Runs stay isolated: one failure is reported and skipped, and the
    batch exits nonzero if any run failed.

    Parameters
    ----------
    tool : str
        Tool name for messages (e.g. ``"ffs_moco"``).
    jobs : list of (label, argv-string)
        From :func:`collect_batch_jobs`.
    device : torch.device
        Chosen once for the whole batch; reused by every run.
    parse_line : callable(str) -> Namespace
        Parse one argv-string into args (typically ``lambda s: parse_args(shlex.split(s))``).
    dispatch : callable(Namespace, torch.device) -> None
        Execute one run.
    validate : callable(Namespace) -> None, optional
        Extra per-run validation; raise/``SystemExit`` on a bad request.
    is_nested : callable(Namespace) -> bool, optional
        True when a run line itself re-requests ``-batch`` (rejected to avoid
        nesting).
    expected_outputs : callable(Namespace) -> list[str], optional
        Concrete output paths the run would write; required for ``skip_existing``.
    skip_existing : bool
        When True, a run whose ``expected_outputs`` all already exist is skipped.
    defaults : Namespace, optional
        The outer command's own args. Every setting on it becomes the DEFAULT for
        each run, which the run's own line overrides flag by flag.

        Bug of record: without this, a flag outside -batch was silently dropped.
        `ffs_optiwarp -force lk -batch runs.txt` ran demons -- the default -- on
        every pair, and nothing said so; the same held for every batchable tool
        and every flag. Shared settings are exactly what one wants to state once,
        and a manifest is already per-run, so "outer = default, line = override"
        is the only reading that does not make a whole run wrong in silence.
    """
    import os

    import torch
    from tqdm import tqdm

    from fastfuncstuff.batch_jobs import Claims, plan_batch, run_side_by_side
    from fastfuncstuff.io.afni import _history_commandline, deferred_writes, history_commandline

    outer_commandline = _history_commandline()
    claims = Claims.from_env()
    failures: list[tuple[str, str]] = []
    skipped = 0
    t0 = time.time()

    spec = getattr(defaults, "batch_jobs", "1")
    if claims is None and device.type == "cpu" and len(jobs) > 1 and spec != "1":
        requested = parse_device_arg(getattr(defaults, "device", None))[1]
        engine = getattr(defaults, "engine", "ffs")
        timed_as = tool if engine == "ffs" else engine
        plan = plan_batch(timed_as, [line for _, line in jobs], spec, requested)
        if plan.jobs > 1:
            if verb >= 1:
                print(f"{tool} batch: {len(jobs)} runs on the CPU, {plan}")
            results = run_side_by_side(tool, jobs, parse_line, plan, verb)
            for (label, _), res in zip(jobs, results, strict=True):
                status, detail = res or ("fail", "its worker stopped (out of memory?)")
                skipped += status == "skip"
                if status == "fail":
                    failures.append((label, detail))
            _batch_summary(tool, len(jobs), skipped, failures, time.time() - t0, verb)
            return

    if verb >= 1 and claims is None:
        print(f"{tool} batch: {len(jobs)} runs on device={device}")

    desc = f"{tool.removeprefix('ffs_')} batch"
    bar = tqdm(jobs, desc=desc, unit="run", leave=True, disable=len(jobs) == 1)
    # One run's outputs encode and write on a background thread while the next
    # run computes: each write used to leave the GPU idle (ffs -audit idle put
    # ~8 s of a 5-run locomoco batch there). Runs are independent, and a run's
    # own read of a file still being written waits for it.
    writes = contextlib.ExitStack()
    drain = writes.enter_context(deferred_writes()) if len(jobs) > 1 else None
    for i, (label, line) in enumerate(bar):
        if claims is not None and not claims.take(i):
            continue
        status, detail = "ok", ""
        try:
            run_args = parse_line(line, _run_defaults(defaults))
            if is_nested is not None and is_nested(run_args):
                raise ValueError("-batch/-batch_run cannot be nested inside a run")
            if validate is not None:
                validate(run_args)
            if skip_existing and expected_outputs is not None:
                outs = expected_outputs(run_args)
                if outs and all(os.path.exists(p) for p in outs):
                    skipped += 1
                    status = "skip"
                    if verb >= 1:
                        tqdm.write(f"[{label}] skip: all {len(outs)} output(s) exist")
                    continue
            # The outer line stays in the entry because its flags are this run's
            # defaults, so the run line alone would not reproduce the file.
            with history_commandline(f"{tool} {line}  [batch: {outer_commandline}]"):
                dispatch(run_args, device)
        except KeyboardInterrupt:
            writes.close()  # finish what was written; never leave the writer installed
            raise
        except (Exception, SystemExit) as exc:
            # A bad run must not sink the batch. The underlying error has usually
            # already gone to stderr; record the run so the summary is actionable.
            reason = str(exc) if str(exc) not in ("", "1") else exc.__class__.__name__
            failures.append((label, reason))
            status, detail = "fail", reason
            tqdm.write(f"[{label}] FAILED ({reason}): {line}")
        finally:
            if claims is not None:
                # On disk before it counts as done: this worker may be killed on its next run
                if drain is not None:
                    for path, exc in drain():
                        status, detail = "fail", f"write failed: {os.path.basename(path)}: {exc}"
                claims.finish(i, status, detail)
            # Don't let this run's peak strand VRAM for the next one — the memory
            # module sizes chunks off *free* VRAM, so stale caches shrink them.
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if drain is not None:
        for path, exc in drain():
            failures.append((os.path.basename(path), f"write failed: {exc}"))
    writes.close()
    if claims is None:  # a worker's parent reports for all of them
        _batch_summary(tool, len(jobs), skipped, failures, time.time() - t0, verb)


def _batch_summary(
    tool: str, n: int, skipped: int, failures: list[tuple[str, str]], seconds: float, verb: int
) -> None:
    """The closing lines of a batch; exits 1 when any run failed."""
    if verb >= 1:
        ok = n - len(failures) - skipped
        tail = f", {skipped} skipped" if skipped else ""
        print(f"{tool} batch done: {ok}/{n} succeeded{tail} in {seconds:.2f}s")
    if failures:
        print(f"Error: {len(failures)} batch run(s) failed:", file=sys.stderr)
        for label, reason in failures:
            print(f"  {label}: {reason}", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Data coverage / brain masking, shared by the registration CLIs
# ---------------------------------------------------------------------------


def add_coverage_args(parser, automask_help: str | None = None) -> None:
    """Register the shared ``-automask*`` / data-coverage flags on a registration CLI.

    ffs_formwarp, ffs_optiwarp and ffs_qwarp all face the same problem -- a source
    resampled onto the base grid carries an empty wedge where its FoV was clipped, and
    a metric that can see that wedge's edge will warp real tissue into it -- so they
    share one set of flags and one meaning for each.
    """
    g = parser.add_argument_group("Masking / data coverage")
    g.add_argument(
        "-automask",
        action="store_true",
        help=automask_help
        or "Restrict the metric to the automask of BOTH images (unioned; see "
        "-automask_intersect). Independent of the data-coverage restriction below.",
    )
    g.add_argument(
        "-automask_base", "-automask-base", action="store_true", help="Automask the base only."
    )
    g.add_argument(
        "-automask_source",
        "-automask-source",
        action="store_true",
        help="Automask the source only.",
    )
    g.add_argument(
        "-automask_intersect",
        "-automask-intersect",
        action="store_true",
        help="Intersect the two automasks instead of unioning them. Stricter, but one "
        "image's automask failure (common where a FoV fades in over several slices) "
        "then vetoes the other image's good data.",
    )
    g.add_argument(
        "-automask_margin",
        type=length_arg("mm"),
        default=Length(4.0, "mm"),
        metavar="LENGTH",
        help="How far past the brain edge the automask reaches: 4mm, 3vox, or a plain "
        "number in mm. A mask that stops at the edge hides the dark gap between a brain "
        "and a larger target, so nothing pulls the edge outward. 0 stops at the edge, as "
        "before 2026-12-22.",
    )
    g.add_argument(
        "-nocoverage",
        "-no_coverage",
        "-no-coverage",
        action="store_true",
        help="Do not treat non-finite/zero voxels as missing data. By default each "
        "image's empty region is excluded from the metric AND filled from the other "
        "image, so a clipped FoV presents no artificial edge for the warp to chase. "
        "Use this when a zero background is a REAL edge you want registered -- a "
        "skull-stripped anatomical, say -- rather than data loss. An image that looks "
        "skull-stripped already gets this automatically (see -force_coverage).",
    )
    g.add_argument(
        "-force_coverage",
        "-force-coverage",
        action="store_true",
        help="Keep coverage handling on an image whose zero background looks like a "
        "masked brain (under 40%% of the grid and under 75%% of its own bounding box). "
        "By default such an image's background counts as a real edge, because "
        "cross-filling it erases the brain boundary: on stripped T1 -> MNI it lost up "
        "to 10 cortical labels per subject and folded the warp.",
    )
    g.add_argument(
        "-void_guard",
        "-void-guard",
        type=float,
        default=1.0,
        help="Strength (0..1) of the no-data-boundary guard: near a coverage boundary, "
        "remove this fraction of the update that points along the boundary's normal "
        "(i.e. into the void), leaving both tangential directions free. This is the "
        "general form of -noZdis for a void that happens to lie below the brain: it "
        "blocks only the direction that reaches into missing data, so an in-plane "
        "shift along that same edge still happens. 0 disables.",
    )
    g.add_argument(
        "-coverage_erode",
        "-coverage-erode",
        type=int,
        default=1,
        help="Voxels to peel off the data-coverage boundary (default 1), removing the "
        "partial-value ramp resampling leaves at a clipped FoV edge. 0 keeps the raw "
        "nonzero region. The peel also trims the volume's own outer faces, so keep it "
        "small.",
    )


def sanitize_volume(vol: torch.Tensor, label: str, verb: int) -> torch.Tensor:
    """Replace non-finite voxels with 0, loudly. Edits *vol* in place and returns it.

    Must happen before anything else touches the volume. ``automask``'s clip level
    comes out NaN on a NaN-bearing image and it returns an *empty* mask; ``!= 0`` is
    True for NaN so a coverage test passes the whole void through as valid data; and
    NaN survives every smoothing kernel, so one bad slab makes a whole metric NaN. A
    NaN rim is common in the wild -- anything that divides by the data turns the
    exact-zero background into NaN, leaving a volume with an empty slab and not one
    zero in it -- and every one of those failures is silent.
    """
    # In place and chunked: counting with isfinite and then replacing with an
    # out-of-place nan_to_num cost three full-width copies of the volume, which
    # on a 4D series is the dominant resident object.
    from fastfuncstuff.utils import zero_non_finite_

    n_bad = zero_non_finite_(vol)
    if n_bad and verb >= 1:
        print(
            f"WARNING: {label} has {n_bad:,} non-finite voxels "
            f"({100.0 * n_bad / vol.numel():.1f}%) -- treating as no-data (0)"
        )
    return vol


def image_support(
    vol: torch.Tensor,
    args,
    device: torch.device,
    want_automask: bool,
    label: str,
    verb: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """One image's ``(brain, cover)`` masks: where is the object, where is the data.

    Two different questions with two different jobs. ``cover`` (finite and nonzero) is
    both excluded from the metric and cross-filled, because a missing-data boundary is
    an artificial cliff that must not exist as far as the metric is concerned.
    ``brain`` only ever damps the metric -- an automask boundary is real anatomy, and
    filling across it would splice one image's skull into the other's.
    """
    from fastfuncstuff.processing.mask import automask, data_coverage_mask, looks_skull_stripped

    v = vol.float().to(device)
    brain = None
    if want_automask:
        brain = automask(v, dilate_extra=1, device=device)
        if verb >= 1:
            print(f"Automask ({label}): {100.0 * brain.float().mean().item():.1f}% of voxels")
    cover = None
    if not args.nocoverage:
        cover = data_coverage_mask(v, erode=args.coverage_erode, device=device)
        if verb >= 1:
            frac = 100.0 * cover.float().mean().item()
            if frac < 99.95:
                print(f"Coverage ({label}): {frac:.1f}% of voxels hold data")
        if looks_skull_stripped(cover):
            # A stripped brain's zero background is anatomy, not missing data, and the
            # coverage machinery treats it as missing: cross-fill paints the other
            # image's intensities over it and the void guard blocks motion across it.
            # Warning about it was not enough -- the benchmark, autoproc and the preset
            # tuner all ran with it on (wiki: ffs warp label loss to MNI).
            if getattr(args, "force_coverage", False):
                if verb >= 0:
                    print(
                        f"  ⚠️  WARNING: the {label}'s zero background looks like a masked "
                        "brain; keeping coverage handling as -force_coverage asked."
                    )
            else:
                cover = None
                if verb >= 1:
                    print(
                        f"  the {label} looks skull-stripped: its zero background is "
                        "treated as a real edge, not missing data (-force_coverage to "
                        "override)"
                    )
    return brain, cover


def frame_coverage(vol: torch.Tensor, args, device: torch.device) -> torch.Tensor | None:
    """Per-frame coverage for timeseries mode, under :func:`image_support`'s rules."""
    from fastfuncstuff.processing.mask import data_coverage_mask, looks_skull_stripped

    if args.nocoverage:
        return None
    cover = data_coverage_mask(vol.float().to(device), erode=args.coverage_erode, device=device)
    if looks_skull_stripped(cover) and not getattr(args, "force_coverage", False):
        return None
    return cover


def combine_brain_masks(
    base_brain: torch.Tensor | None,
    src_brain: torch.Tensor | None,
    intersect: bool = False,
) -> torch.Tensor | None:
    """Union (default) the two brain masks, or intersect them if asked.

    Union is the default because automask fails asymmetrically: on a partially covered
    slice (a FoV that fades in over several slices rather than cutting cleanly) the
    clip-level test and the peel erosion reject real tissue, and intersecting lets one
    image's failure veto the other's perfectly good data. Measured on a 9.4T pair whose
    source coverage ramps in over ~10 slices, intersecting deleted 40% of the evaluable
    voxels in that band and bought nothing (edge-band correlation 0.9067 intersected vs
    0.9094 unioned). Data coverage is the constraint to trust; a brain mask is a soft
    preference, so let either image vouch for a voxel.
    """
    if base_brain is None or src_brain is None:
        return base_brain if src_brain is None else src_brain
    return base_brain & src_brain if intersect else base_brain | src_brain


def warp_support(
    args: argparse.Namespace,
    base: torch.Tensor,
    source: torch.Tensor,
    weight: torch.Tensor | None,
    device: torch.device,
    voxdims: Sequence[float] | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """``(weight, mask, base_cover, source_cover)`` as ffs_optiwarp and ffs_formwarp
    hand them to their engines, from their shared automask/coverage flags.

    The brain masks damp the metric; the coverage masks pass through so the engine can
    cross-fill as well as exclude. The source's automask is taken on the temporal mean of
    a 4-D source, not per frame: the brain moves far too little between frames to matter
    and automask is the expensive part. Data coverage IS per frame (each tool's
    ``_run_timeseries``). ``voxdims`` is the grid's (dx, dy, dz) in mm, for
    ``-automask_margin``. Shared so an in-process fit (``synth.adapters``) is the CLI's."""
    from fastfuncstuff.processing.mask import grow_mask

    base_brain, base_cover = image_support(
        base, args, device, args.automask or args.automask_base, "base", args.verb
    )
    src_ref = source.mean(dim=0) if source.ndim == 4 else source
    src_brain, src_cover = image_support(
        src_ref, args, device, args.automask or args.automask_source, "source", args.verb
    )
    brain = combine_brain_masks(base_brain, src_brain, args.automask_intersect)
    mask = None
    if brain is not None:
        brain = grow_mask(brain, args.automask_margin, voxdims)
        if weight is not None:
            weight = weight * brain.float()
        else:
            mask = brain.float()
    return weight, mask, base_cover, src_cover


# ---------------------------------------------------------------------------
# Tuned presets (-type)
# ---------------------------------------------------------------------------


def add_recipe_arg(parser, backend: str) -> None:
    """Register ``-type RECIPE``, which applies settings a tuning run measured.

    The registration engines have a lot of knobs and no single right setting for
    all data, so the honest default is conservative and the *good* setting is
    whatever ``ffs_tunewarp`` found for data of that kind. This is how that finding
    reaches a user who is not going to run a search themselves.
    """
    from fastfuncstuff.processing.tunespec import RECIPES, describe_presets

    parser.add_argument(
        "-type",
        dest="recipe",
        choices=sorted(RECIPES),
        default=None,
        help="Apply the settings ffs_tunewarp measured for this kind of "
        "registration. Any flag you pass explicitly still wins, so -type sets a "
        "starting point rather than overriding you. Presets available here:\n"
        + describe_presets(backend),
    )


def apply_recipe_preset(
    args,
    backend: str,
    argv: list[str] | None = None,
    verb: int = 1,
    image: str | None = None,
) -> None:
    """Push a ``-type`` preset onto ``args``, without overriding explicit flags.

    Explicit-wins is the whole contract, and it cannot be decided by comparing a
    value against its default: a user who deliberately passes the default value
    would be silently overridden by the preset. So it is decided by whether the
    flag appears in argv, which is the only thing that actually distinguishes
    "asked for" from "not mentioned".

    ``image`` is any volume on the grid the tool is about to work on. A preset's
    smoothing and patch sizes are stored in millimetres precisely so that they
    transfer between resolutions, which means they have to be divided by THIS
    data's voxel size before they become flags. Without it the preset silently
    reverts to "the numbers as measured at 1 mm", which is the old behaviour and
    wrong for anything else.
    """
    import sys

    from fastfuncstuff.processing.tunespec import preset_config_for_cli, preset_for

    recipe = getattr(args, "recipe", None)
    if not recipe:
        return
    preset = preset_for(recipe, backend)
    if preset is None:
        if verb >= 1:
            print(
                f"-type {recipe}: no tuned preset exists for {backend} yet; "
                "using the built-in defaults.",
                file=sys.stderr,
            )
        return

    typed = {tok.lstrip("-").replace("-", "_") for tok in (sys.argv[1:] if argv is None else argv)}
    applied, skipped = {}, []
    for dest, value in preset_config_for_cli(recipe, backend, _preset_voxdims(image)).items():
        if dest in typed:
            skipped.append(dest)
            continue
        setattr(args, dest, value)
        applied[dest] = value

    if verb >= 1 and applied:
        shown = " ".join(f"-{k} {v}" for k, v in sorted(applied.items()))
        print(f"-type {recipe}: applied {shown}", file=sys.stderr)
        if skipped:
            print(
                f"  (kept your explicit {', '.join('-' + s for s in sorted(skipped))})",
                file=sys.stderr,
            )
        print(f"  measured on: {preset.provenance}", file=sys.stderr)
        if preset.caveat:
            print(f"  caveat: {preset.caveat}", file=sys.stderr)


def _preset_voxdims(image: str | None) -> tuple[float, float, float] | None:
    """This dataset's voxel size, read from the header alone, or None if unreadable.

    Never raises: a preset that cannot be scaled should fall back to its
    as-measured values with the rest of the run intact, not abort the tool over a
    convenience feature.
    """
    if not image:
        return None
    try:
        from fastfuncstuff.io.headers import parse_subbrick_selector, read_nifti_header

        clean, _ = parse_subbrick_selector(str(image))
        zooms = read_nifti_header(clean).get_zooms()[:3]
        return (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    except Exception:  # noqa: BLE001 - any header problem means "unknown"
        return None


# ---------------------------------------------------------------------------
# Reproducibility (-deterministic)
# ---------------------------------------------------------------------------

CUBLAS_DETERMINISM_ENV = "CUBLAS_WORKSPACE_CONFIG"
CUBLAS_DETERMINISM_VALUE = ":4096:8"


def add_deterministic_arg(parser) -> None:
    """Register ``-deterministic``: same input, same output, bit for bit."""
    parser.add_argument(
        "-deterministic",
        action="store_true",
        # NB: literal percent signs must be doubled -- argparse runs help text
        # through %-formatting, so a bare "40%" is read as a conversion and blows up
        # -help for the whole tool.
        help="Produce bit-identical output for identical input. OFF BY DEFAULT: "
        "repeated runs of the same command differ by ~0.4 voxels of displacement on "
        "average (p99 ~2.9), so a warp is not exactly reproducible, though "
        "similarity scores move only ~0.001 and rankings are unaffected. Speed is "
        "the priority here and determinism costs roughly 40%% of the runtime. This "
        "is not a random seed -- there is no RNG in the solver; the variation comes "
        "from cuBLAS picking GEMM strategies run to run.",
    )


def enable_determinism(verb: int = 1) -> None:
    """Make CUDA results reproducible, re-executing once if that is what it takes.

    Two things are required and only one of them can be set from inside a running
    process. ``torch.use_deterministic_algorithms`` can be switched on at any point,
    but cuBLAS reads ``CUBLAS_WORKSPACE_CONFIG`` when it initialises, so setting it
    after import does nothing. Measured on a 193^3 qwarp fit: the environment
    variable alone leaves runs differing by 9.6 voxels, the flag alone leaves them
    differing too (and warns), and only both together give bit-identical output.

    So if the variable is missing this re-executes the same command with it set. The
    alternative -- carrying on and reporting success -- would claim a reproducibility
    the run does not have, which is the failure mode this whole option exists to
    remove.
    """
    import os
    import sys

    import torch

    if os.environ.get(CUBLAS_DETERMINISM_ENV) != CUBLAS_DETERMINISM_VALUE:
        os.environ[CUBLAS_DETERMINISM_ENV] = CUBLAS_DETERMINISM_VALUE
        if verb >= 1:
            print(
                f"-deterministic: re-executing with {CUBLAS_DETERMINISM_ENV}="
                f"{CUBLAS_DETERMINISM_VALUE} (cuBLAS reads it at start-up, so it "
                "cannot be set from here).",
                file=sys.stderr,
                flush=True,
            )
        os.execv(sys.executable, [sys.executable, *sys.argv])

    torch.use_deterministic_algorithms(True, warn_only=True)
    if verb >= 1:
        print(
            "-deterministic: on. Expect roughly 40% more runtime.",
            file=sys.stderr,
            flush=True,
        )


# ---------------------------------------------------------------------------
# Custom HRF libraries: impulse-response vs duration-convolved
# ---------------------------------------------------------------------------


def add_hrf_library_args(
    group,
    *,
    dest_prefix: str = "hrf_library",
    impulse_note: str | None = None,
    raw_note: str | None = None,
) -> None:
    """Register ``-hrf-library`` / ``-hrf-library-raw`` on one argument group.

    ffs_librarian emits two library files that are indistinguishable by
    inspection -- ``{prefix}_hrflibrary.tsv`` holds impulse responses and
    ``{prefix}_hrfraw.tsv`` holds the response to an event of the duration it
    was measured at -- so which flag was used is the only record of which kind
    is in hand.  Registering both from one place keeps that distinction spelled
    the same way in every tool that can consume a library.

    One spelling each: ``FfsArgumentParser`` derives the ``-hrf_library_raw``
    twin at parse time, and a twin registered here would show up in ``-help``
    and in the completions, which are meant to offer one name per flag.

    Only for tools whose design is built from onsets.  ffs_pyrf deliberately
    has no ``-raw`` form: its stimulus is a per-TR aperture sequence with no
    event durations to double-count, so a duration-convolved library would be
    wrong there rather than merely unsupported.

    ``impulse_note`` / ``raw_note`` are appended to the shared text as their
    own paragraph.  The distinction between the two files is identical
    everywhere and belongs here; what a given tool then DOES with the library
    -- which flag loads it, what it is matched against -- differs per tool and
    would be lost if the help were shared wholesale.
    """
    flag = f"-{dest_prefix.replace('_', '-')}"

    impulse_help = (
        "Custom HRF library of IMPULSE RESPONSES, e.g.\n"
        "ffs_librarian's {prefix}_hrflibrary.tsv.  The stimulus\n"
        "duration is applied here, by building the design's\n"
        "onsets as boxcars."
    )
    raw_help = (
        "Custom HRF library that is already DURATION-CONVOLVED,\n"
        "e.g. ffs_librarian's {prefix}_hrfraw.tsv.  The design's\n"
        "onsets are built as IMPULSES instead, because the curve\n"
        "already carries the duration; convolving again would\n"
        "apply it twice.\n"
        "\n"
        "Use it when ffs_librarian warned that the impulse\n"
        "deconvolution was not identifiable for your design.\n"
        f"Mutually exclusive with {flag}."
    )
    if impulse_note:
        impulse_help += "\n\n" + impulse_note
    if raw_note:
        raw_help += "\n\n" + raw_note

    group.add_argument(
        flag,
        dest=dest_prefix,
        default=None,
        metavar="TSV",
        help=impulse_help,
    )
    group.add_argument(
        f"{flag}-raw",
        dest=f"{dest_prefix}_raw",
        default=None,
        metavar="TSV",
        help=raw_help,
    )


def resolve_hrf_library_spec(
    args,
    durations,
    *,
    dest_prefix: str = "hrf_library",
    verbose: bool = True,
) -> tuple[str | None, list[float], bool]:
    """Resolve the two library flags into (path, model_durations, is_raw).

    ``model_durations`` is what every part of the MODEL must use.  For a
    duration-convolved library it is all zeros: the curve already contains the
    boxcar, so the design has to be built from impulses.

    That has to reach EVERY site that builds the design, not just the one that
    looks most like "the onsets".  In ffs_hrfopt it did not, and the cost was
    silent: ``build_task_design`` prefers the event list over the onset matrix
    and re-applies ``stim_durations`` itself, so a design was built with the
    duration counted twice, looked like a perfectly ordinary regressor, and
    selected the library entry ranked 19th of 20 by fit to the voxels' own FIR
    curves for 98 of 100 sampled voxels.

    Nothing in a library TSV records which kind it is, so the sidecar
    ffs_librarian writes beside it is checked when present.
    """
    import json
    import re

    path = getattr(args, dest_prefix, None)
    raw_path = getattr(args, f"{dest_prefix}_raw", None)
    durations = list(durations) if durations is not None else []

    if raw_path is None:
        return path, durations, False
    if path:
        print(
            f"ERROR: -{dest_prefix.replace('_', '-')} and "
            f"-{dest_prefix.replace('_', '-')}-raw are mutually exclusive.\n"
            "       The first takes impulse responses ({prefix}_hrflibrary.tsv);\n"
            "       the second takes duration-convolved curves ({prefix}_hrfraw.tsv)."
        )
        sys.exit(1)

    p = Path(raw_path)
    if not p.exists():
        print(f"ERROR: library file not found: {p}")
        sys.exit(1)

    # The sidecar's `duration_convolved` describes the FINAL LIBRARY, not
    # _hrfraw.tsv: the raw reconstruction is duration-convolved by construction
    # and reads false there whenever a deconvolution ran, which is most of the
    # time.  So which file was passed decides, and the flag matters only for
    # the library file.
    meta_path = Path(re.sub(r"_(hrfraw|hrflibrary)\.tsv$", "_metadata.json", str(p)))
    meta = {}
    if meta_path.exists() and meta_path != p:
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            meta = {}

    if p.name.endswith("_hrflibrary.tsv") and meta.get("duration_convolved") is False:
        print(
            f"ERROR: {p.name} holds IMPULSE responses -- {meta_path.name} records\n"
            f"       duration_convolved=false.  Pass it with "
            f"-{dest_prefix.replace('_', '-')} instead; the -raw form would drop\n"
            "       the stimulus duration from the model entirely.\n"
            "       For the duration-convolved curves use the _hrfraw.tsv beside it."
        )
        sys.exit(1)

    groups = meta.get("groups") or []
    lib_duration = groups[0].get("median_duration_s") if len(groups) == 1 else None
    if lib_duration is not None and durations:
        want = float(np.median(np.asarray(durations, dtype=float)))
        if abs(want - float(lib_duration)) > 0.5:
            print(
                f"  ⚠️  WARNING: the library was built at {float(lib_duration):.2f}s events "
                f"but -durations gives {want:.2f}s.\n"
                "      A duration-convolved library only describes the duration it was "
                "measured at; these curves will not match your design."
            )

    if verbose:
        print("  Duration-convolved library: building the design's onsets as IMPULSES")
        print("  (the duration is already inside the library curves, not applied here)")
        if lib_duration is not None:
            print(f"  Library was measured at {float(lib_duration):.2f}s events")
    return raw_path, [0.0] * len(durations), True


def add_warp_movie_args(
    parser, overlay: bool = True, what: str = "warp", overlay_default: str = "none"
) -> None:
    """Register the shared ``-movie*`` flags: a movie of a fit as it is optimized.

    One flag set for every tool that can feed a
    :class:`~fastfuncstuff.viz.warp_movie.WarpMovieRecorder`, so a movie of qwarp and
    one of optiwarp are asked for, and look, the same way. ``overlay=False`` omits
    ``-movie_overlay`` for tools with no fixed image to outline (blipflip); ``what``
    names what develops, for a tool that fits something other than a warp, and
    ``overlay_default`` lets such a tool ask for a different default view of the base.
    """
    from fastfuncstuff.viz.encode import MOVIE_FORMATS

    g = parser.add_argument_group(f"{what.capitalize()} movie")
    g.add_argument(
        "-movie",
        metavar="PREFIX",
        default=None,
        help=f"Write a movie of the source as the {what} develops: one row of mid-brain "
        "slices, one frame every few iterations plus each stage's result (held on "
        "screen). Every frame is captioned with its stage, iteration and cost. "
        "PREFIX gets .mp4 or .gif appended unless it already ends in one.",
    )
    g.add_argument(
        "-movie_views",
        default="ax,sag,cor",
        metavar="LIST",
        help="Comma-separated panels, in order: any of ax, sag, cor.",
    )
    g.add_argument("-movie_fps", type=int, default=10, metavar="N", help="Movie frame rate.")
    g.add_argument(
        "-movie_size",
        type=int,
        default=256,
        metavar="PX",
        help="Pixel height of the tallest panel (all panels share one mm-per-pixel scale).",
    )
    g.add_argument(
        "-movie_format",
        choices=MOVIE_FORMATS,
        default=None,
        help="Container. Default: mp4 if ffmpeg is on PATH, else gif.",
    )
    cadence = g.add_mutually_exclusive_group()
    cadence.add_argument(
        "-movie_frames",
        type=int,
        default=150,
        metavar="N",
        help="Frame budget. Frames stay evenly spaced in iterations however early the "
        "stages stop; each stage's result is extra and always kept.",
    )
    cadence.add_argument(
        "-movie_every",
        type=int,
        default=None,
        metavar="N",
        help="Capture every N iterations instead of spreading -movie_frames (no cap).",
    )
    g.add_argument(
        "-movie_hold",
        type=float,
        default=0.5,
        metavar="SEC",
        help="Seconds each stage's result stays on screen.",
    )
    if overlay:
        from fastfuncstuff.viz.warp_movie import OVERLAYS

        g.add_argument(
            "-movie_overlay",
            choices=OVERLAYS,
            default=overlay_default,
            help="How the base is shown. edges: its thin edges (red to yellow by strength) "
            "over every frame, as in AFNI's @SSwarper QC images -- misalignment shows as "
            "tissue boundaries sliding against a fixed outline. base: the base itself as a "
            "still row above the moving one, which is what an affine start needs (edges say "
            "nothing while the source is still off the field of view). base+edges: both.",
        )
    g.add_argument(
        "-movie_slices",
        type=int,
        nargs=3,
        default=None,
        metavar=("R", "A", "S"),
        help="Cut positions as RAS-ordered voxel indices (the frame ffs_info -vis_slice "
        "uses). Default: the base's intensity centre of mass.",
    )


def resolve_movie_path(args) -> str | None:
    """Concrete path ``-movie`` will write, or None when no movie was asked for."""
    if getattr(args, "movie", None) is None:
        return None
    from fastfuncstuff.viz.encode import default_movie_format, movie_path

    return movie_path(args.movie, args.movie_format or default_movie_format())


def build_warp_movie_recorder(
    args,
    base: torch.Tensor | None,
    source: torch.Tensor | Sequence[torch.Tensor],
    affine: np.ndarray,
    device: torch.device,
    tool: str,
    mask: torch.Tensor | None = None,
    row_labels: Sequence[str] | None = None,
    own_grid: bool = False,
):
    """A :class:`WarpMovieRecorder` from the ``-movie*`` flags, or None if not asked.

    ``base`` sets the cut positions, the outlines and the base row; ``affine`` is its
    header affine. Every ``source`` (one movie row each) is on the base's grid too,
    unless ``own_grid`` says they stay on their own and every capture carries the matrix
    that reaches them (allineate). With no base the first source sets the cuts.
    """
    import torch

    if getattr(args, "movie", None) is None:
        return None
    from fastfuncstuff.viz.slices import build_slice_planes, center_of_mass_ras
    from fastfuncstuff.viz.warp_movie import WarpMovieRecorder

    sources = [source] if isinstance(source, torch.Tensor) else list(source)
    anchor = base if base is not None else sources[0]
    grid = tuple(anchor.shape)
    if own_grid and base is None:
        raise ValueError("own_grid needs a base to build the display planes on")
    center = args.movie_slices
    if center is None:
        weight = anchor if mask is None else anchor * (mask.to(anchor.device) > 0)
        center = center_of_mass_ras(weight.detach().cpu().numpy(), affine)
    planes = build_slice_planes(grid, affine, args.movie_views, center)  # type: ignore[arg-type]

    return WarpMovieRecorder(
        sources,
        planes,
        every=args.movie_every,
        max_frames=None if args.movie_every is not None else args.movie_frames,
        # Only the base's plane pixels are kept, so carrying it costs a few hundred
        # kilobytes and leaves every -movie_overlay choice open at render time.
        reference=base,
        tool=tool,
        row_labels=row_labels,
        own_grid=own_grid,
        device=device,
    )


def render_warp_movie(recorder, args, verb: int = 1) -> str | None:
    """Encode what ``recorder`` captured with the ``-movie*`` settings; print where."""
    if recorder is None:
        return None
    from fastfuncstuff.viz.encode import default_movie_format

    fmt = args.movie_format or default_movie_format()
    with spinner(f"Rendering movie ({recorder.n_frames} frames)"):
        path = recorder.render(
            args.movie,
            fps=args.movie_fps,
            size=args.movie_size,
            fmt=fmt,
            hold=args.movie_hold,
            overlay=getattr(args, "movie_overlay", "none"),
        )
    if verb >= 1 and path is not None:
        print(f"Saved movie: {path}")
    return path


def add_preallineate_args(group, tool: str) -> None:
    """Register ``-allineate`` / ``-allineate_opts`` on a nonlinear warp CLI.

    One flag set for qwarp, optiwarp and formwarp, so "affine first, then warp" is
    asked for the same way in each. :func:`run_with_preallineate` does the work.
    """
    group.add_argument(
        "-allineate",
        action="store_true",
        help="Affine-align the source to the base first (ffs_allineate, in-process), "
        "then warp: the same result as running ffs_allineate and then this tool on its "
        "output, in one step. Writes {warp prefix}_al.aff12.1D (the affine), {prefix}_al "
        "(affine only, on the base grid: the before-warp baseline) and the WARP, which "
        "lives in BASE space like any other base-grid warp, so the chain is the AFNI one: "
        "ffs_nwarp -nwarp 'WARP.nii al.aff12.1D' -master base. The main output is that "
        "chain applied to the ORIGINAL source (one interpolation). The warp is always "
        "saved. 3D source only.",
    )
    option_string_value(
        group.add_argument(
            "-allineate_opts",
            "-allineate-opts",
            default=None,
            metavar="'OPTS'",
            help="Extra ffs_allineate flags for the -allineate step, as one quoted "
            "string (e.g. '-cost lpc -rigid' for a cross-modal or same-subject pair). "
            f"Not -base/-source/-prefix/-1Dmatrix_save; {tool} sets those.",
        )
    )


def preallineate_outputs(image_stem: str, ext: str, warp_stem: str) -> tuple[str, str]:
    """``(matrix, affine-only image)`` paths an -allineate run writes beyond its own.

    The matrix belongs to the warp family (``-warp_prefix``), the image to ``-prefix``.
    """
    return f"{warp_stem}_al.aff12.1D", f"{image_stem}_al{ext}"


def run_with_preallineate(
    args: argparse.Namespace,
    device: torch.device,
    dispatch,
    *,
    image_stem: str,
    ext: str,
    warp_stem: str,
    warp_path: str,
    final_interp: str,
) -> int:
    """Run ``dispatch`` (a warp CLI's per-pair body) after an in-process ffs_allineate.

    Exactly the two-step workflow -- align, then warp the aligned image on the base
    grid -- so the WARP lives in base space and composes the AFNI way, 'WARP aff'.
    The one change: the main output is rebuilt from the ORIGINAL source through
    that chain, so the data is interpolated once rather than once per step.
    ``-matrix`` is deliberately not used: it solves on the source grid, a choice
    for pipelines that need a particular grid axis, and its warp composes the
    other way round.
    """
    import copy
    import shlex

    import torch

    from fastfuncstuff.cli.allineate import _dispatch_run as allineate_dispatch
    from fastfuncstuff.cli.allineate import parse_args as allineate_parse
    from fastfuncstuff.processing.io import load_image
    from fastfuncstuff.processing.nwarpforge import nwarpforge

    if args.matrix is not None:
        print("ERROR: -allineate computes the matrix; do not also pass -matrix.")
        return 1
    if getattr(args, "source", None) is None:
        print("ERROR: -allineate needs -source.")
        return 1
    # Checked before the affine search, not after it: a warp series has no single
    # source frame for the matrix, and qwarp would refuse it only once that ran.
    with spinner(f"Checking {Path(args.source).name}", enabled=args.verb >= 1):
        src, _ = load_image(args.source, device=torch.device("cpu"))
    if src.ndim != 3:
        print(f"ERROR: -allineate needs a 3D -source; {args.source} is {src.ndim}D.")
        return 1
    del src

    matrix_path, al_image = preallineate_outputs(image_stem, ext, warp_stem)
    al_argv = [
        *("-base", args.base, "-source", args.source),
        *("-prefix", al_image, "-1Dmatrix_save", matrix_path),
        *("-verb", str(args.verb)),
        *shlex.split(args.allineate_opts or ""),
    ]
    allineate_dispatch(allineate_parse(al_argv), device)

    run = copy.copy(args)
    run.allineate = False
    run.source = al_image
    # The one-interpolation output below is built from the warp on disk; the
    # flag differs per tool.
    run.save_warp = True
    run.no_save_warp = False
    rc = dispatch(run, device)
    if rc != 0:
        return rc

    out = f"{image_stem}{ext}"
    if args.verb >= 1:
        print(f"\nRebuilding {Path(out).name} from {Path(args.source).name} in one "
              f"interpolation: {Path(warp_path).name} + {Path(matrix_path).name}")  # fmt: skip
    nwarpforge(
        source_path=args.source,
        nwarp_specs=[warp_path, matrix_path],
        prefix=out,
        master_path=args.base,
        interp=final_interp,
        device=device,
        verb=args.verb,
        auto_pad=False,
        progress=lambda message: spinner(message, enabled=args.verb >= 1),
    )
    return 0


def find_afni_file(name: str) -> str | None:
    """A file AFNI ships; see :func:`fastfuncstuff.site_config.find_afni_file`."""
    from .site_config import find_afni_file as find

    return find(name)
