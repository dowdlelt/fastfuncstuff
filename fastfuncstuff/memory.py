"""
Unified memory management and chunking strategy for fastfuncstuff.

This module provides centralized functions for estimating memory requirements
and determining optimal chunk sizes for GPU-accelerated fMRI processing.

Key principles:
- Conservative memory estimation to avoid OOM errors
- Device-aware optimization (GPU vs CPU vs MPS)
- Per-operation memory models based on actual algorithm requirements
- Unified chunk size estimation across all modules
- User-configurable safety factors via MemoryConfig

Configuration
-------------
Memory behavior can be customized globally via MemoryConfig:

    from fastfuncstuff.memory import MemoryConfig, set_memory_config

    # Use 70% of available GPU memory (more aggressive)
    config = MemoryConfig(gpu_safety_factor=0.7)
    set_memory_config(config)

    # Or use 30% of available GPU memory (more conservative)
    config = MemoryConfig(gpu_safety_factor=0.3)
    set_memory_config(config)

The configuration applies to all chunk size calculations automatically.
"""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass
class MemoryConfig:
    """
    Global memory configuration for fastfuncstuff.

    This class centralizes all memory-related parameters that affect
    chunk size estimation and memory usage across the package.

    Attributes
    ----------
    gpu_safety_factor : float, default=0.5
        Fraction of available GPU memory to use (0 < factor <= 1).
        Lower values = more conservative (fewer OOM errors but smaller chunks).
        Higher values = more aggressive (larger chunks but OOM risk).
        Recommended: 0.3-0.5 for limited VRAM, 0.6-0.8 for abundant VRAM.

    cpu_safety_factor : float, default=0.75
        Fraction of system RAM to use for CPU processing.
        Aggressive by default (75%) since RAM is typically abundant (64-256GB+).
        Uses psutil to query actual available memory.

    min_chunk_size : int, default=1000
        Minimum chunk size (voxels). Prevents excessive overhead from tiny chunks.

    max_chunk_size_gpu : int, default=90000
        Maximum chunk size on GPU. Limits peak memory even if available.

    max_chunk_size_cpu : int, default=1000000
        Maximum chunk size on CPU (1M voxels). High since RAM is typically 64-256GB+.

    data_threshold_gb : float, default=4.0
        Dataset size threshold (GB) for deciding GPU vs CPU data storage.
        Datasets larger than this will use CPU storage with GPU streaming.

    arma_safety_factor : float, default=0.6
        Safety factor specifically for ARMA operations, which have higher
        peak memory due to Cholesky decomposition and matrix operations.

    double_precision_multiplier : float, default=2.0
        Memory multiplier when using float64 instead of float32.

    Examples
    --------
    Default configuration (balanced):
        >>> config = MemoryConfig()  # 50% GPU, 75% CPU memory usage

    Aggressive configuration (for high-VRAM GPUs):
        >>> config = MemoryConfig(gpu_safety_factor=0.7, max_chunk_size_gpu=150000)

    Conservative configuration (for limited VRAM):
        >>> config = MemoryConfig(gpu_safety_factor=0.3, min_chunk_size=500)
    """

    gpu_safety_factor: float = 0.5
    cpu_safety_factor: float = 0.75
    min_chunk_size: int = 1000
    max_chunk_size_gpu: int = 90000
    max_chunk_size_cpu: int = 1000000
    data_threshold_gb: float = 4.0
    arma_safety_factor: float = 0.6
    double_precision_multiplier: float = 2.0

    def __post_init__(self):
        if not 0 < self.gpu_safety_factor <= 1:
            raise ValueError(f"gpu_safety_factor must be in (0, 1], got {self.gpu_safety_factor}")
        if not 0 < self.cpu_safety_factor <= 1:
            raise ValueError(f"cpu_safety_factor must be in (0, 1], got {self.cpu_safety_factor}")
        if self.min_chunk_size < 100:
            raise ValueError(f"min_chunk_size must be >= 100, got {self.min_chunk_size}")


# Global configuration instance (singleton pattern)
_global_config: MemoryConfig | None = None


def get_memory_config() -> MemoryConfig:
    """
    Get the global memory configuration.

    Returns
    -------
    MemoryConfig
        The current global memory configuration. If not set, returns
        a default configuration, optionally initialized from environment
        variables.

    Notes
    -----
    Environment variables can override defaults:
    - FFS_GPU_SAFETY_FACTOR: Override gpu_safety_factor
    - FFS_MIN_CHUNK_SIZE: Override min_chunk_size
    - FFS_MAX_CHUNK_SIZE_GPU: Override max_chunk_size_gpu
    - FFS_DATA_THRESHOLD_GB: Override data_threshold_gb
    """
    global _global_config

    if _global_config is None:
        # Check environment variables
        env_overrides = {}
        if "FFS_GPU_SAFETY_FACTOR" in os.environ:
            env_overrides["gpu_safety_factor"] = float(os.environ["FFS_GPU_SAFETY_FACTOR"])
        if "FFS_CPU_SAFETY_FACTOR" in os.environ:
            env_overrides["cpu_safety_factor"] = float(os.environ["FFS_CPU_SAFETY_FACTOR"])
        if "FFS_MIN_CHUNK_SIZE" in os.environ:
            env_overrides["min_chunk_size"] = int(os.environ["FFS_MIN_CHUNK_SIZE"])
        if "FFS_MAX_CHUNK_SIZE_GPU" in os.environ:
            env_overrides["max_chunk_size_gpu"] = int(os.environ["FFS_MAX_CHUNK_SIZE_GPU"])
        if "FFS_MAX_CHUNK_SIZE_CPU" in os.environ:
            env_overrides["max_chunk_size_cpu"] = int(os.environ["FFS_MAX_CHUNK_SIZE_CPU"])
        if "FFS_DATA_THRESHOLD_GB" in os.environ:
            env_overrides["data_threshold_gb"] = float(os.environ["FFS_DATA_THRESHOLD_GB"])
        if "FFS_ARMA_SAFETY_FACTOR" in os.environ:
            env_overrides["arma_safety_factor"] = float(os.environ["FFS_ARMA_SAFETY_FACTOR"])

        _global_config = MemoryConfig(**env_overrides)

    return _global_config


def set_memory_config(config: MemoryConfig) -> None:
    """
    Set the global memory configuration.

    Parameters
    ----------
    config : MemoryConfig
        The configuration to use globally.

    Examples
    --------
    >>> config = MemoryConfig(gpu_safety_factor=0.7)
    >>> set_memory_config(config)
    >>> # All subsequent operations use 70% of available GPU memory
    """
    global _global_config
    _global_config = config


def reset_memory_config() -> None:
    """
    Reset the global memory configuration to defaults.

    This clears any custom configuration and environment variable overrides.
    """
    global _global_config
    _global_config = None


# Legacy constants (for backwards compatibility)
DEFAULT_MIN_CHUNK_SIZE = 1000
DEFAULT_MAX_CHUNK_SIZE_GPU = 90000
DEFAULT_MAX_CHUNK_SIZE_CPU = 350000
DEFAULT_GPU_MEMORY_SAFETY_FACTOR = 0.5
DEFAULT_CPU_MEMORY_THRESHOLD_GB = 4.0


def _reserved_and_allocated(device: torch.device) -> tuple[int, int]:
    """Current reserved and allocated bytes, in one allocator query.

    ``torch.cuda.memory_reserved`` and ``memory_allocated`` each build the whole
    statistics dict and flatten it to a list of ~100 (name, value) pairs just to
    read one number out: 79 us apiece against 14 us for the nested dict they are
    both derived from. :func:`get_available_memory` is called once per resample
    -- hundreds of times in a 4-D warp -- so the pair cost 173 us where 24 us
    buys the identical answer.
    """
    stats = torch.cuda.memory_stats_as_nested_dict(device=device)
    return (
        int(stats["reserved_bytes"]["all"]["current"]),
        int(stats["allocated_bytes"]["all"]["current"]),
    )


def empty_device_cache(device: torch.device | None) -> None:
    """Release cached-but-unallocated allocator blocks on CUDA or MPS."""
    if device is None:
        return
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def get_available_memory(
    device: torch.device,
    safety_factor: float | None = None,
    empty_cache: bool = True,
) -> int:
    """
    Get available memory on the specified device in bytes.

    Parameters
    ----------
    device : torch.device
        Target compute device
    safety_factor : float, optional
        Fraction of available memory to use (0 < safety_factor <= 1).
        If None, uses config defaults (0.5 for GPU/MPS, 0.75 for CPU).
    empty_cache : bool, default True
        Release the CUDA/MPS caching allocator's free blocks before measuring,
        so the driver sees them as free. This forces a device sync and churns
        the allocator, so hot paths that size a chunk on *every* call (e.g. the
        separable resampler) should pass ``False``; the figure stays correct
        either way, since cached-but-unallocated blocks are added back below.

    Returns
    -------
    int
        Available memory in bytes

    Notes
    -----
    - For CUDA: free memory as the *driver* reports it (so memory held by other
      processes on the card is excluded), plus this process's cached-but-
      unallocated blocks, times gpu_safety_factor (default 50%)
    - For MPS: minimum of Metal's working-set headroom (``recommended_max_memory``,
      capped by ``PYTORCH_MPS_HIGH_WATERMARK_RATIO`` and ``FFS_MAX_RAM_GB``, minus
      ``current_allocated_memory``) and host RAM headroom (``host_memory_available``
      plus cached-but-unallocated Metal blocks), times gpu_safety_factor (50%)
    - For CPU: host RAM from ``utils.host_memory_available`` (psutil, capped by
      a container memory limit and ``FFS_MAX_RAM_GB``), times cpu_safety_factor (75%)
    """
    config = get_memory_config()

    if device.type == "cuda":
        if safety_factor is None:
            safety_factor = config.gpu_safety_factor
        try:
            if empty_cache:
                torch.cuda.empty_cache()
            # ``total - reserved`` counts memory that OTHER processes hold as
            # ours to spend -- on a shared card that silently overstates free
            # VRAM by however much they use, and every chunk sized from it is
            # too big (bug-of-record: allineate's coarse search OOM'd at a
            # modelled-correct chunk because 1.5 GiB belonged to another job).
            # The driver's figure is the truth about other processes; our own
            # cached-but-unallocated blocks are excluded from it yet are
            # reusable, so add them back.
            driver_free, _total = torch.cuda.mem_get_info(device)
            reserved, allocated = _reserved_and_allocated(device)
            free = driver_free + max(0, reserved - allocated)
            return int(free * safety_factor)
        except Exception:
            return 2 * 1024**3
    elif device.type == "mps":
        from .utils import host_memory_available

        if safety_factor is None:
            safety_factor = config.gpu_safety_factor
        try:
            if empty_cache:
                torch.mps.empty_cache()
            rec_max = int(torch.mps.recommended_max_memory())
            allocated = int(torch.mps.current_allocated_memory())
            driver = int(torch.mps.driver_allocated_memory())
            mps_limit = rec_max
            wm = os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "").strip()
            if wm:
                try:
                    ratio = float(wm)
                    if 0.0 < ratio < 1.0:
                        mps_limit = int(rec_max * ratio)
                except ValueError:
                    pass
            cap_gb = os.environ.get("FFS_MAX_RAM_GB", "").strip()
            if cap_gb:
                try:
                    mps_limit = min(mps_limit, int(float(cap_gb) * 1024**3))
                except ValueError:
                    pass
            mps_free = max(0, mps_limit - allocated)
            host_free = host_memory_available() + max(0, driver - allocated)
            return int(min(mps_free, host_free) * safety_factor)
        except Exception:
            return int(host_memory_available() * safety_factor)
    else:
        from .utils import host_memory_available

        if safety_factor is None:
            safety_factor = config.cpu_safety_factor
        return int(host_memory_available() * safety_factor)


# --- host huge pages ---------------------------------------------------------
# numpy madvises every large array MADV_HUGEPAGE. Under a THP defrag mode that
# compacts synchronously for madvised memory (the kernel default, ``madvise``),
# each such page fault on a host whose RAM is full of fragmented page cache
# stalls in direct compaction that mostly fails. On a 251 GB box with ~210 GB of
# cache, one NORDIC run lost 10-17 s to it at 52-60% memory pressure, and
# systemd-oomd acts on pressure, not on free RAM: it killed the whole terminal.
# With numpy's madvise off the same run had zero stalls and no slowdown; on a
# host with free 2 MB blocks the huge pages are worth ~12%, so keep them there.
# See fmri_wiki "THP compaction stalls".
_THP_DIR = "/sys/kernel/mm/transparent_hugepage"
# Defrag modes in which a madvised fault compacts synchronously. ``defer`` and
# ``never`` hand compaction to kcompactd/kswapd, so there is nothing to avoid.
_THP_SYNC_DEFRAG = frozenset({"always", "madvise", "defer+madvise"})
HUGEPAGE_ORDER = 9  # 2 MB on 4 KB pages; the smallest block a THP fault can use
HUGEPAGE_FREE_FLOOR_BYTES = 16 * 1024**3
HUGEPAGE_FREE_FLOOR_FRACTION = 0.25  # of MemTotal, so a 32 GB laptop asks for 8 GB


def _read_thp_mode(name: str) -> str | None:
    """The bracketed choice in ``/sys/kernel/mm/transparent_hugepage/<name>``."""
    try:
        with open(f"{_THP_DIR}/{name}") as f:
            text = f.read()
    except OSError:
        return None
    start, end = text.find("["), text.find("]")
    return text[start + 1 : end] if 0 <= start < end else None


def parse_buddyinfo_free_bytes(
    text: str, min_order: int = HUGEPAGE_ORDER, page_size: int = 4096
) -> int:
    """Free bytes held in blocks of order ``>= min_order``, summed over every zone.

    This, not MemFree, is what a huge-page fault can be served from without
    compaction: MemFree counts 4 KB fragments that no 2 MB page fits into.
    """
    total = 0
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 5 or fields[2] != "zone":
            continue
        for order, count in enumerate(fields[4:]):
            if order >= min_order:
                total += int(count) * (page_size << order)
    return total


def _read_hugepage_free_bytes() -> int | None:
    try:
        with open("/proc/buddyinfo") as f:
            text = f.read()
    except OSError:
        return None
    return parse_buddyinfo_free_bytes(text, page_size=os.sysconf("SC_PAGE_SIZE"))


def decide_numpy_hugepage(
    *,
    enabled: str | None,
    defrag: str | None,
    hugepage_free: int | None,
    mem_total: int,
    planned_bytes: int = 0,
    ffs_setting: str = "auto",
    numpy_env_set: bool = False,
) -> tuple[bool | None, str]:
    """Whether to change numpy's huge-page madvise; ``None`` means leave it.

    Pure, so the policy is testable without the host's memory state.
    """
    setting = ffs_setting.strip().lower() or "auto"
    if setting in ("on", "1", "true", "yes"):
        return True, "FFS_NUMPY_HUGEPAGE=on"
    if setting in ("off", "0", "false", "no"):
        return False, "FFS_NUMPY_HUGEPAGE=off"
    if numpy_env_set:
        return None, "NUMPY_MADVISE_HUGEPAGE set by the user"
    if enabled is None or defrag is None or hugepage_free is None:
        return None, "no THP information (not Linux, or sysfs unreadable)"
    if enabled == "never":
        return None, "THP disabled"
    if defrag not in _THP_SYNC_DEFRAG:
        return None, f"defrag={defrag} never stalls a fault"
    need = max(
        planned_bytes, min(HUGEPAGE_FREE_FLOOR_BYTES, int(mem_total * HUGEPAGE_FREE_FLOOR_FRACTION))
    )
    if hugepage_free >= need:
        return None, f"{hugepage_free / 1024**3:.1f} GB free in 2 MB blocks"
    return False, (
        f"only {hugepage_free / 1024**3:.1f} GB of RAM is free in 2 MB blocks and THP defrag={defrag} "
        "would stall each large allocation compacting the rest"
    )


def configure_numpy_hugepages(planned_bytes: int = 0, verbose: bool = True) -> bool | None:
    """Turn numpy's MADV_HUGEPAGE off for this process when it would stall.

    Called once per CLI from ``configure_torch_backends``; tools that know their
    host footprint can call it again with ``planned_bytes``. Returns the value
    set, or ``None`` when numpy's setting was left alone.
    """
    from numpy._core import multiarray

    # Private API; a numpy without it has nothing to steer.
    _set_madvise_hugepage = getattr(multiarray, "_set_madvise_hugepage", None)
    if _set_madvise_hugepage is None:
        return None
    try:
        import psutil

        mem_total = psutil.virtual_memory().total
    except ImportError:
        mem_total = 0
    decision, reason = decide_numpy_hugepage(
        enabled=_read_thp_mode("enabled"),
        defrag=_read_thp_mode("defrag"),
        hugepage_free=_read_hugepage_free_bytes(),
        mem_total=mem_total,
        planned_bytes=planned_bytes,
        ffs_setting=os.environ.get("FFS_NUMPY_HUGEPAGE", "auto"),
        numpy_env_set="NUMPY_MADVISE_HUGEPAGE" in os.environ,
    )
    if decision is None:
        return None
    previous = _set_madvise_hugepage(decision)
    if verbose and previous and not decision:
        import sys

        print(
            f"numpy huge pages off for this run: {reason} (FFS_NUMPY_HUGEPAGE=on overrides)",
            file=sys.stderr,
        )
    return decision


def bytes_per_voxel_glm(
    n_timepoints: int,
    n_regressors: int,
) -> int:
    """
    Estimate memory per voxel for GLM fitting operations.

    Accounts for: data, design matrix, betas, residuals, predictions,
    and intermediate arrays.

    Parameters
    ----------
    n_timepoints : int
        Number of timepoints in design
    n_regressors : int
        Number of regressors in design matrix

    Returns
    -------
    int
        Bytes per voxel

    Notes
    -----
    Memory model: (5 * n_timepoints + n_regressors) * 4 bytes
    - Data: n_timepoints * 4 bytes
    - Betas: n_regressors * 4 bytes
    - Residuals: n_timepoints * 4 bytes
    - Predictions: n_timepoints * 4 bytes
    - Intermediates: n_timepoints * 4 bytes
    """
    return (5 * n_timepoints + n_regressors) * 4


def bytes_per_voxel_warp_gram(
    n_timepoints: int,
    n_pcs: int = 1,
) -> int:
    """
    Estimate memory per voxel for the streamed warp-field Gram / loadings passes.

    A "voxel" here is one column of the (T, S) warp matrix. Each chunk stages the
    float32 displacements, forms a mean-centred copy, and (on the loadings pass)
    writes an (n, n_pcs) float64 block.

    Parameters
    ----------
    n_timepoints : int
        Number of frames in the warp series.
    n_pcs : int, default=1
        Components retained; only the loadings pass allocates these.

    Returns
    -------
    int
        Bytes per voxel

    Notes
    -----
    Memory model: (3 * n_timepoints * 4) + (n_pcs * 8) bytes
    - Staged chunk: n_timepoints * 4
    - Centred copy: n_timepoints * 4
    - Headroom for the transfer/temporaries: n_timepoints * 4
    - Loadings block: n_pcs * 8 (float64, as the reconstruction consumes it)
    """
    return 3 * n_timepoints * 4 + n_pcs * 8


def bytes_per_voxel_xval(
    n_timepoints: int,
    n_regressors: int,
) -> int:
    """
    Estimate memory per voxel for cross-validation operations.

    Accounts for: GLM operations plus projection overhead and
    cross-validation intermediate arrays.

    Parameters
    ----------
    n_timepoints : int
        Number of timepoints in design
    n_regressors : int
        Number of regressors in design matrix

    Returns
    -------
    int
        Bytes per voxel

    Notes
    -----
    Memory model: (8 * n_timepoints + max(n_regressors, 10)) * 4 bytes
    - Includes GLM requirements (5 * n_timepoints + n_regressors)
    - Plus projection overhead: 3 * n_timepoints * 4 bytes
      * train_data_batch.T: n_timepoints * batch_voxels
      * Q_train.T @ train_data_batch.T: n_nuisance * batch_voxels (smaller)
      * Q_train @ (...): n_timepoints * batch_voxels (largest intermediate)
    - Plus cross-validation intermediates
    """
    # FIXED: Account for transpose intermediate matrix in projection
    # The operation (Q_train @ (Q_train.T @ train_data_batch.T)).T
    # creates an intermediate of size (n_timepoints, batch_voxels)
    # This requires 2 additional n_timepoints worth of memory per voxel
    return (8 * n_timepoints + max(n_regressors, 10)) * 4


def bytes_per_voxel_hrf_xval(
    n_timepoints: int,
    n_regressors: int,
    n_designs: int,
    n_runs: int = 1,
    n_splits: int = 1,
) -> int:
    """Conservative working memory for HRF-library cross-validation.

    Split-half CV keeps a prediction accumulator for every candidate, while
    LORO evaluates candidates sequentially. Planning for the larger split-half
    case makes both paths safe. The extra three time-series terms cover input
    data, residual/reduction temporaries, and output statistics.
    """
    prediction_bound = (n_designs * (n_timepoints + n_regressors) + 3 * n_timepoints) * 4
    # Split-half keeps float64 X'Y statistics for every run and fold, then
    # float32 fold/mean betas. This replaces the full-timeseries prediction
    # accumulator and matters when there are many runs or stimulus columns.
    sufficient_stats_bound = (
        12 * (n_runs + n_splits) * n_designs * n_regressors + 3 * n_timepoints * 4
    )
    return max(prediction_bound, sufficient_stats_bound)


def bytes_per_bin_vb_block_trace(n_cols: int, n_blocks: int, n_basis: int) -> int:
    """Float32-equivalent scratch for batched VB inverses and block contractions.

    Five dense matrices cover precision, Cholesky, guarded factors, solve RHS
    workspace and inverse; the selected diagonal blocks cover contraction scratch.
    The caller requests the float64 multiplier from the shared planner.
    """
    return (5 * n_cols * n_cols + n_blocks * n_basis * n_basis) * 4


def bytes_per_candidate_prf_grid(n_timepoints: int, n_pixels: int, n_voxels: int) -> int:
    """Transient float32 bytes per super-grid candidate.

    Covers Gaussian construction (three aperture buffers), retained runwise
    neural drives, convolution/projection/normalization scratch (eight temporal
    buffers including the drive), and voxel-by-candidate correlations. Persistent
    input/stimulus/HRF operator storage is excluded, as in other chunk models.
    """
    return (3 * n_pixels + 8 * n_timepoints + n_voxels) * 4


def bytes_per_voxel_prf(
    n_timepoints: int,
    n_pixels: int,
) -> int:
    """
    Estimate memory per voxel for CSS pRF Gauss-Newton refinement.

    Parameters
    ----------
    n_timepoints : int
        Total timepoints across all runs
    n_pixels : int
        Flattened stimulus aperture size (rows * columns)

    Returns
    -------
    int
        Bytes per voxel

    Notes
    -----
    Memory model: (6 * n_pixels + 30 * n_timepoints) * 4 bytes.

    The aperture term is a worst case. Refinement never forms a per-voxel
    Gaussian field: it contracts each run's distinct frames against separable
    row/column profiles (``design/prf.py:_separable_drives``), in frame blocks
    capped at one aperture per profile -- three profiles plus an einsum
    temporary on the derivative pass. A stimulus that repeats frames (bars,
    wedges, blanks) uses a fraction of that; one that never repeats reaches it. The
    temporal term covers the prediction, the four parameter derivatives, and the
    variable-projection Jacobian, again doubled for the line search.
    """
    return (6 * n_pixels + 30 * n_timepoints) * 4


def bytes_per_voxel_prf_type_gains(
    n_timepoints: int,
    n_pixels: int,
    n_types: int,
) -> int:
    """Per-voxel peak of the per-stimulus-type gain solve at a fixed pRF.

    The resident term is the ``(time, voxels, n_types)`` predictor block, alive
    twice because the nuisance projection is out of place, plus a third for the
    projected copy of the data and its own temporaries. The active-set
    enumeration itself works on ``(voxels, k, k)`` Gram matrices, which at
    ``n_types <= 6`` is 36 floats a voxel -- nothing beside the temporal term.

    The aperture term matches :func:`bytes_per_voxel_prf`: the separable drive
    is computed once for the tied model however many types there are, so the
    types multiply the convolution output, not the drive.
    """
    return (6 * n_pixels + (3 * n_types + 4) * n_timepoints + 2 * n_types * n_types) * 4


def bytes_per_voxel_prf_per_type(
    n_timepoints: int,
    n_pixels: int,
    n_types: int,
) -> int:
    """Per-voxel peak of the per-stimulus-type refinement (block coordinate descent).

    Each block step is an ordinary single-pRF refinement, so it carries
    :func:`bytes_per_voxel_prf` in full. Alongside it live the per-type
    predictions, the summed contribution of the other types, and the partial
    residual that block is fitted against -- three temporal blocks plus the
    per-type stack, doubled for the projection being out of place.
    """
    return bytes_per_voxel_prf(n_timepoints, n_pixels) + (2 * n_types + 4) * n_timepoints * 4


def prf_per_type_voxel_chunk(
    n_voxels: int,
    n_timepoints: int,
    n_pixels: int,
    n_types: int,
    device: torch.device,
) -> int:
    """Voxels per chunk for :func:`bytes_per_voxel_prf_per_type` passes."""
    avail = get_available_memory(device, empty_cache=False)
    chunk = avail // max(1, bytes_per_voxel_prf_per_type(n_timepoints, n_pixels, n_types))
    return int(max(1, min(n_voxels, chunk)))


def prf_type_gain_voxel_chunk(
    n_voxels: int,
    n_timepoints: int,
    n_pixels: int,
    n_types: int,
    device: torch.device,
) -> int:
    """Voxels per chunk for :func:`bytes_per_voxel_prf_type_gains` passes."""
    avail = get_available_memory(device, empty_cache=False)
    chunk = avail // max(1, bytes_per_voxel_prf_type_gains(n_timepoints, n_pixels, n_types))
    return int(max(1, min(n_voxels, chunk)))


def bytes_per_unit_laminar_dynamic(
    n_timepoints: int, n_depths: int, n_runs: int, n_strengths: int
) -> int:
    """Spectra, complex inverses per strength, batched K x K solves (float64 budget)."""
    nf = n_timepoints // 2 + 1
    return 16 * nf * (n_depths * n_depths * (14 + n_strengths) + 8 * n_depths * n_runs)


def bytes_per_unit_laminar_design_cv(
    n_timepoints: int, n_depths: int, n_runs: int, n_params: int
) -> int:
    """Per-run normal equations and whitened profiles for design leave-one-run-out (float64)."""
    return 8 * (
        n_runs * (n_params * n_params + n_params + 2 * n_timepoints * n_depths)
        + 4 * n_params * n_params
    )


def bytes_per_voxel_laminar_voxel_gain(n_timepoints: int, n_depths: int, n_lambdas: int) -> int:
    """Data, three regressors and their column profiles per voxel, all runs (float32)."""
    return 4 * n_timepoints * (6 + 3 * n_depths) + 8 * (4 * n_lambdas + 64)


def bytes_per_centre_connective_field(
    n_source: int, n_timepoints: int, n_sigmas: int, n_targets_chunk: int
) -> int:
    """
    Estimate memory per candidate centre of the connective-field grid search.

    A centre's distance row, its truncated Gaussian weights at every size (plus the
    exponent and mask temporaries), its pooled source series at every size (twice:
    standardising makes a copy), and its correlation with one chunk of targets.
    The source and target series are shared by every centre, so not counted here.
    """
    return 4 * (
        n_source * (1 + 3 * n_sigmas) + 2 * n_sigmas * n_timepoints + 2 * n_sigmas * n_targets_chunk
    )


def bytes_per_voxel_lag_bank(n_timepoints: int, n_cols: int, n_candidates: int) -> int:
    """
    Estimate memory per voxel for scoring a bank of shifted/stretched designs.

    Each voxel's projected series (T float32) meets every candidate's Q factor:
    ``Q^T y`` is ``n_candidates x n_cols`` and its squares the same again, then
    the per-candidate R² row and an argmax over it. The Q factors themselves are
    shared by every voxel, so they are not per-voxel cost.
    """
    return 4 * (2 * n_timepoints + 2 * n_candidates * n_cols + 2 * n_candidates)


def bytes_per_voxel_spectral(n_timepoints: int) -> int:
    """Per-voxel peak of a full-length FFT pass (ffs_dataviz features).

    The float32 input slice, its complex64 spectrum, the analytic-signal copy
    and a float32 power array: about 4 + 8 + 8 + 4 bytes per sample, with a
    1.5x allowance for cuFFT workspace.
    """
    return int(n_timepoints * (4 + 8 + 8 + 4) * 1.5)


def bytes_per_voxel_locomoco3d(n_axes: int, n_echoes: int) -> int:
    """Per-voxel, per-frame peak of one batched 3-D locomoco flow solve.

    Measured on CUDA at B=8-16 (ds004943, 148x148x16): ~58 B/voxel for one encode
    axis and ~121 for two, ~1-2 more per extra echo, with each echo's fixed and
    moving volumes (and their pyramids, x1.15) held outside the solve. Rounded up:
    64 per axis, 16 per echo for those inputs, 8 for the field and resample out.
    """
    return 64 * n_axes + 16 * n_echoes + 8


def bytes_per_slice_spikehunt(n_timepoints: int, ny: int, nx: int, window: int) -> int:
    """Per-slice peak of the spikehunt k-space scoring pass.

    Per k-sample: the float32 slab, its complex64 spectrum, about eight float32
    working arrays (log magnitude, running median, residual, |residual|, z, the
    padded and pooled blob), and the running-median sort, which holds the
    window's values plus int64 indices (12 bytes per window tap). 1.25x for
    cuFFT workspace and allocator slack.
    """
    per_sample = 4 + 8 + 8 * 4 + 12 * window
    return int(n_timepoints * ny * nx * per_sample * 1.25)


def bytes_per_voxel_cardiac_refine(n_timepoints: int) -> int:
    """Per-voxel peak of one streamed pass of ``physio.refine_cardiac``: the float32
    host row on the device, its accumulator-dtype copy (8 bytes) and, for the
    sum-of-squares pass, its square; 1.5x for allocator slack."""
    return int(n_timepoints * (4 + 8 + 8) * 1.5)


def bytes_per_volume_partition_fft(n_voxels: int) -> int:
    """Per-volume peak of ``physio_3d``'s hybrid-space pass: float32 magnitude and phase,
    the complex64 image, its FFT along the partition axis and the product with the
    reference (8 bytes each); 1.25x for cuFFT workspace."""
    return int(n_voxels * (4 + 4 + 8 + 8 + 8) * 1.25)


def partition_fft_volume_chunk(n_voxels: int, n_volumes: int, device: torch.device) -> int:
    """Volumes per chunk for :func:`bytes_per_volume_partition_fft` passes (the
    reference k-space, 8 bytes per voxel, stays resident)."""
    avail = get_available_memory(device, empty_cache=False) - 8 * n_voxels
    n = avail // max(1, bytes_per_volume_partition_fft(n_voxels))
    return int(max(1, min(n_volumes, n)))


def spectral_voxel_chunk(n_voxels: int, n_timepoints: int, device: torch.device) -> int:
    """Voxels per chunk for :func:`bytes_per_voxel_spectral` passes."""
    avail = get_available_memory(device, empty_cache=False)
    chunk = avail // max(1, bytes_per_voxel_spectral(n_timepoints))
    return int(max(1024, min(n_voxels, chunk)))


def dataviz_pixel_chunk(n_pixels: int, device: torch.device) -> int:
    """Agents per update or raster pass, allowing 128 bytes of scratch per agent."""
    available = get_available_memory(device, empty_cache=False)
    return max(1, min(n_pixels, int(available // 128)))


def bytes_per_voxel_synth_acquire(n_sub: int) -> int:
    """Peak of ``synth.acquire`` per target voxel: per sub-voxel sample, float32 voxel,
    world and parent coordinates plus the normalised grid (3 each), up to 6 more for a
    transform's temporaries, and the sample; 1.5x for grid_sample's workspace."""
    return int(n_sub * 4 * (3 * 4 + 6 + 1) * 1.5)


def synth_acquire_slice_chunk(
    voxels_per_slice: int, n_sub: int, n_slices: int, device: torch.device
) -> int:
    """Target slices per ``synth.acquire`` pass."""
    avail = get_available_memory(device, empty_cache=False)
    per = max(1, voxels_per_slice * bytes_per_voxel_synth_acquire(n_sub))
    return int(max(1, min(n_slices, avail // per)))


def bytes_per_volume_cluster_fom(n_voxels: int, n_fom: int = 1) -> int:
    """Per-volume peak of batched null clustering (``cluster_gpu``).

    Measured ~48 bytes per (volume x mask voxel) for the extent-only labelling
    (field, |field|, the volume->compact-id scratch, the ``[K, T]`` adjacency
    and labels; see ``clustsim._plan_batch``).  Each extra FOM power adds a
    float32 weight and a float32 per-label sum over the active set, ~8 bytes.
    """
    return int(n_voxels * (48 + 8 * max(0, n_fom - 1)))


def cluster_fom_batch(
    n_voxels: int, n_fom: int, device: torch.device, cap: int = 4096, source_bytes: int = 0
) -> int:
    """Volumes per batch for :func:`bytes_per_volume_cluster_fom` passes.

    ``source_bytes`` is what producing one null map costs on top -- for a
    permutation null that refits a model per map (MEMA) it dwarfs the
    clustering, and leaving it out OOM'd a MEMA ETAC run.
    """
    avail = get_available_memory(device, empty_cache=False)
    n = avail // max(1, bytes_per_volume_cluster_fom(n_voxels, n_fom) + int(source_bytes))
    return int(max(2, min(cap, n)))


def bytes_per_volume_tfce(n_voxels: int, n_neighbours: int) -> int:
    """Per-volume peak of a batched TFCE pass (``stats/tfce.py``).

    Unlike the cluster null, the lowest TFCE steps label about half the map, so the
    adjacency term dominates. Measured on CUDA at 226k voxels, 32 smooth null maps,
    with the top-down warm start (its root slots are int64): 70 bytes/voxel at NN1
    (K=6), 145 at NN3 (K=26) -- 50 + 4 K covers both.
    """
    return int(n_voxels * (50 + 4 * n_neighbours))


def tfce_batch(
    n_voxels: int, n_neighbours: int, device: torch.device, cap: int = 1024, source_bytes: int = 0
) -> int:
    """Null maps per batch for :func:`bytes_per_volume_tfce` passes."""
    avail = get_available_memory(device, empty_cache=False)
    n = avail // max(1, bytes_per_volume_tfce(n_voxels, n_neighbours) + int(source_bytes))
    return int(max(1, min(cap, n)))


def micare_voxel_chunk(
    n_voxels: int,
    n_echoes: int,
    n_timepoints: int,
    device: torch.device,
    *,
    n_components: int = 0,
    curvefit: bool = False,
) -> int:
    """Budget float32 echo tiles, their working copies and component projections.

    Include indexed input, log/weighted echo temporaries (LM has extra Jacobians),
    optcom and regression scratch. Pseudo-F needs several E x C arrays. Global
    component maps stay in host memory for streamed jobs.
    """
    t, e, c = n_timepoints, n_echoes, n_components
    echo_copies = 20 if curvefit else 5
    per_voxel = 4 * (echo_copies * e * t + 8 * t + (6 * e + 12) * c + 16 * e)
    budget = get_available_memory(device, empty_cache=False) - 4 * (4 * t * c + 2 * c * c)
    if budget < per_voxel:
        raise MemoryError("Insufficient memory for one MICARE voxel and the component design")
    return max(1, min(n_voxels, budget // per_voxel))


def mapca_fft_batch(shape: torch.Size, device: torch.device) -> int:
    """Bound padded float64 autocorrelation, spectra, log powers and FFT workspace."""
    from math import prod

    from scipy.fft import next_fast_len

    padded = prod(next_fast_len(2 * n - 1, real=True) for n in shape)
    batch = get_available_memory(device, empty_cache=False) // (8 * 8 * padded)
    if batch < 1:
        raise MemoryError("Insufficient memory for one padded MA-PCA entropy transform")
    return batch


def micare_decomposition_fits(n_voxels: int, n_timepoints: int, device: torch.device) -> bool:
    """Allow float64 PCA maps, whitening, a single ICA restart and dense Gram workspace."""
    return 8 * (8 * n_voxels * n_timepoints + 8 * n_timepoints**2) <= get_available_memory(
        device, empty_cache=False
    )


def mixture_voxel_chunk(n_voxels: int, n_maps: int, device: torch.device) -> int:
    """Bound float64 ICA E-step scratch while keeping all rows on one EM clock."""
    # The normaliser and three posteriors persist across tiles. Leave space
    # for the next M step and the previous iteration's views as well.
    per_column = max(1, n_maps) * 8
    # Those are certain, so they come off the whole of the free memory, not off the half
    # the scratch may use.
    free = get_available_memory(device, safety_factor=1.0, empty_cache=False)
    budget = (free - 10 * per_column * n_voxels) // 2
    # Never less than a small tile: a negative budget used to mean one voxel at a time, an
    # ICA that ran for hours instead of failing.
    budget = max(budget, 64 * 1024**2)
    return max(1, min(n_voxels, int(budget // (12 * per_column))))


def bytes_per_voxel_finite_scan(n_timepoints: int) -> int:
    """Per-voxel peak of a whole-timeseries validity scan (non-finite, all-zero).

    The trap here is ``torch.isfinite``, which for a float tensor is
    ``self.abs() != inf``: it allocates a **full float32 copy of its input**
    before the boolean it returns. Measured on a 6.29 GiB series, the call
    reserved 6.29 GiB more and then OOM'd asking for the 1.57 GiB result, while
    ``memory_allocated`` still read 6.29 GiB -- so the allocator's own figure
    hides it and only ``memory_reserved`` shows it. So: 4 bytes for the abs
    copy, 1 for the isfinite mask, 1 for the all-zero test's equality mask.
    """
    return 6 * n_timepoints


# One sequential sweep gains nothing from a chunk bigger than this, and on the
# CPU path the budget is RAM -- where the temporaries are a copy of the series
# charged against a host that is also holding it.
_FINITE_SCAN_MAX_WORKING_BYTES = 1024**3


def finite_scan_voxel_chunk(n_voxels: int, n_timepoints: int, device: torch.device) -> int:
    """Voxels per chunk for :func:`bytes_per_voxel_finite_scan` passes."""
    avail = min(get_available_memory(device, empty_cache=False), _FINITE_SCAN_MAX_WORKING_BYTES)
    chunk = avail // max(1, bytes_per_voxel_finite_scan(n_timepoints))
    return int(max(1024, min(n_voxels, chunk)))


def nonfinite_sweep_rows(
    n_rows: int, samples_per_row: int, element_size: int, device: torch.device
) -> int:
    """Rows per chunk for an in-place non-finite sweep over a leading axis.

    Same accounting as :func:`bytes_per_voxel_finite_scan`: ``torch.isfinite``
    allocates a full-width copy of its input (it is ``abs() != inf``) before the
    boolean, so a row costs its own bytes again plus one byte a sample. On a
    complex input the abs copies of the real and imaginary views come to the same
    total.
    """
    per_row = max(1, samples_per_row * (element_size + 1))
    avail = min(get_available_memory(device, empty_cache=False), _FINITE_SCAN_MAX_WORKING_BYTES)
    return int(max(1, min(n_rows, avail // per_row)))


def bytes_per_voxel_l1_detrend(n_timepoints: int, n_basis: int) -> int:
    """
    Estimate memory per voxel for the batched L1 detrend (outlier counting).

    The Frisch-Newton interior point keeps ~6 (T,) float64 state vectors per
    voxel (data, dual, slack, two multipliers, residual) and builds ~20 more per
    iteration for the predictor and corrector directions; 28 x T float64 covers
    both plus kthvalue's working copy for the median. The p x p normal
    equations are negligible next to that.
    """
    del n_basis  # (V, p, p) systems are tiny next to the (T, V) work arrays
    return 28 * n_timepoints * 8


def bytes_per_point_closest_triangle(n_candidates: int) -> int:
    """
    Estimate memory per query point for the candidate-face closest-point search.

    Per candidate: three gathered (3,) float32 vertices, the (3,) closest point,
    and ~12 float32 Voronoi scalars and masks, plus its int64 face index twice
    (the table and the gather). 40 x 4 bytes covers the float work with the
    temporaries torch.where leaves alive.
    """
    return n_candidates * (40 * 4 + 2 * 8 * 3)


def bytes_per_voxel_ridge(
    n_timepoints: int,
    n_regressors: int,
    n_fractions: int = 100,
) -> int:
    """
    Estimate memory per voxel for ridge regression operations.

    Accounts for: GLM operations plus multiple ridge fractions
    fitted simultaneously.

    Parameters
    ----------
    n_timepoints : int
        Number of timepoints in design
    n_regressors : int
        Number of regressors in design matrix
    n_fractions : int, default=100
        Number of ridge fractions to fit simultaneously

    Returns
    -------
    int
        Bytes per voxel

    Notes
    -----
    Memory model: bytes_per_voxel_glm() * n_fractions
    - Ridge regression fits all fractions simultaneously using SVD
    - Each fraction requires storing betas and predictions
    """
    base_memory = bytes_per_voxel_glm(n_timepoints, n_regressors)
    # Ridge fits all fractions simultaneously, but shares some intermediates
    # Estimate: base memory + fraction overhead
    return base_memory + (n_fractions * n_regressors * 4)


def bytes_per_voxel_denoise(
    n_timepoints: int,
    n_noise_pcs: int,
) -> int:
    """
    Estimate memory per voxel for denoising operations.

    Parameters
    ----------
    n_timepoints : int
        Number of timepoints
    n_noise_pcs : int
        Number of noise PCs being considered

    Returns
    -------
    int
        Bytes per voxel
    """
    # Data + PCs + projections + GLM intermediates
    return (6 * n_timepoints + n_noise_pcs) * 4


def bytes_per_voxel_cross_run_combos(
    n_timepoints_run: int,
    n_other_runs: int,
    n_combos: int,
    n_conditions: int,
) -> int:
    """Bytes per voxel for the batched cross-run combination scorer.

    The batched form never materialises a prediction timeseries -- residuals come
    from ``|y|^2 - 2*b'p + b'Gb`` in condition space -- so the pressure is the
    per-candidate beta stack, ``(n_combos, n_conditions)`` per voxel in float64,
    not anything of length ``n_timepoints``. What does scale with time is the
    projected data held for the target run and each held-out run.

    Parameters
    ----------
    n_timepoints_run : int
        Timepoints in one run.
    n_other_runs : int
        Runs scored against, i.e. ``n_runs - 1``.
    n_combos : int
        Candidate PC sets evaluated together. With ``-null_surrogates N`` this is
        ``k * N + 1``, which is what makes the batch worth planning for.
    n_conditions : int
        Task design columns.
    """
    # Projected data, held for every run at once so each is projected once.
    data = (n_other_runs + 1) * n_timepoints_run * 4
    # The three float64 (n_combos, n_conditions, chunk) tensors alive together:
    # the candidate moments, one held-out run's right-hand sides, and its betas.
    # Measured against torch.cuda.max_memory_allocated -- an earlier version of
    # this estimate omitted the right-hand-side stack and ran 2.8x under, which
    # is the kind of error that only shows up as an OOM on someone's big dataset.
    per_combo = 3 * n_combos * n_conditions * 8
    # Running sums, plus the solve's own workspace.
    scratch = n_combos * 8 + n_other_runs * n_conditions * 8 + n_combos * n_conditions * 8
    # One run promoted to float64 while it is projected.
    promote = 3 * n_timepoints_run * 8
    return data + per_combo + scratch + promote


def bytes_per_voxel_ica_varnorm(
    n_timepoints: int,
) -> int:
    """Bound cached and selected coefficients (rank <= T), residual and reconstruction."""
    return n_timepoints * 4 * 5 + 32


def bytes_per_voxel_paired_corr(n_timepoints: int, n_datasets: int) -> int:
    """Working memory per voxel for ``stats.paired_correlation``.

    Every dataset's unit-normalised (T,) row stays live until the pairs are formed;
    the one being prepared adds its raw copy, the detrend product and the division
    temporary.
    """
    return (n_datasets + 3) * n_timepoints * 4


def bytes_per_voxel_phasereg(n_timepoints: int, explore: bool = False) -> int:
    """Working memory per voxel for one chunk of ``phasereg.core.phase_regress``.

    Each chunk holds the raw magnitude and phase, their detrended and
    task-residual versions, the filtered phase, the phi FFT spectra and the
    corrected / macro outputs: about 16 float32 series live at the peak. 24 is
    allowed for the transients (temporal unwrap, transposed copies for the host
    transfer). The data-driven SGF search adds a candidate filter bank.
    """
    n_series = 24 + (8 if explore else 0)
    return n_timepoints * 4 * n_series


def bytes_per_voxel_magphase_design(n_echoes: int, n_nuisance: int) -> int:
    """Working memory per voxel for one chunk of the mag+phase weighted design build.

    ``locomoco_magphase._weighted_design``: weights, design column and their product
    (3 x E), the weighted nuisance block W·N (E x q), its Gram N'WN and a solve copy
    (2 x q x q), the right-hand side and coefficients (2 x q), and the result M·x (E).
    Doubled for the einsum/solve transients.
    """
    e, q = n_echoes, max(n_nuisance, 1)
    return 2 * 4 * (4 * e + e * q + 2 * q * q + 2 * q)


def bytes_per_voxel_arma_search(
    n_timepoints: int,
    n_regressors: int,
) -> int:
    """Memory per voxel for the REML grid-search inner loop.

    Used by ``estimate_arma11_per_voxel`` (and ``ffs_reml``'s search
    path) when scanning all (a, b) grid points against batched voxel
    timeseries.  Per voxel, per grid point we materialise a whitened
    Y row (n_timepoints float32), then a small Q'Y_w (n_regressors
    float32) for the Pythagorean RSS, plus per-voxel result/best-
    likelihood scratch.  The L_inv and Q matrices themselves are
    shared across voxels (per grid point) — they live in the
    precomputed grid, not in the per-voxel chunk.

    Memory model: ``(5 * n_timepoints + 2 * n_regressors + 4) * 4 bytes``
    - Y row on device                : n_timepoints * 4
    - conditioned search row         : n_timepoints * 4
    - hierarchical active subset     : n_timepoints * 4
    - Y_w transient (L_inv @ Y)      : n_timepoints * 4
    - resid-scratch (Q' Y_w etc.)    : n_timepoints * 4 (upper bound)
    - conditioning betas + Q'Y_w     : 2 * n_regressors * 4
    - best_params / best_likelihoods : 4 floats
    """
    return (5 * n_timepoints + 2 * n_regressors + 4) * 4


def arma_grid_bytes(
    n_pairs: int,
    n_timepoints: int,
    n_regressors: int,
    whitener_elements: int,
    *,
    n_designs: int = 2,
    itemsize: int = 4,
) -> int:
    """What a precomputed REML (a, b) grid holds for as long as the search runs.

    - the whiteners: ``whitener_elements``, all pairs together. Their size depends on the
      kind (3 T, T x band, or the square of the longest run), so the caller counts them:
      ``glm/arma.py:reml_grid_bytes``
    - per pair the design in ``n_designs`` forms, n_timepoints x n_regressors each:
      whitened, its orthonormal basis, and for the O(T) whiteners that basis whitened back
    - per pair two log determinants
    """
    per_pair = n_designs * n_timepoints * n_regressors + 2
    return int((whitener_elements + n_pairs * per_pair) * itemsize)


def arma_grid_fits(grid_bytes: int, device: torch.device) -> bool:
    """Whether a REML grid may be held whole: 40% of the free budget and 8 GiB at most.

    The rest is for the voxels. The answer may change speed only, never results."""
    return grid_bytes <= min(8 * 1024**3, int(get_available_memory(device) * 0.40))


def plan_arma_grid_batches(
    n_voxels: int,
    n_timepoints: int,
    n_regressors: int,
    bytes_per_pair: int,
    device: torch.device,
    itemsize: int = 4,
) -> tuple[int, int]:
    """``(pairs, voxels)`` to work on at once when a REML grid does not fit whole.

    The pairs are built in host memory, where the covariance, its factor and the inverse
    exist beside the result (4 x); the voxels sit on ``device``. Each gets 40% of its free
    budget. More than 20 pairs at once gains nothing.
    """
    per_voxel = bytes_per_voxel_arma_search(n_timepoints, n_regressors) * itemsize // 4
    host = get_available_memory(torch.device("cpu"))
    pairs = int(0.4 * host / max(1, 4 * bytes_per_pair))
    voxels = int(0.4 * get_available_memory(device) / per_voxel)
    return max(1, min(pairs, 20)), max(1, min(voxels, n_voxels))


def bytes_per_voxel_lss(
    n_timepoints: int,
    n_regressors_total: int,
    n_trials: int,
) -> int:
    """Memory per voxel for the batched Least-Squares-Separate solve.

    ``n_regressors_total`` is K_total per trial (trial K + rest-of-cond
    K + per-other-cond × K).  ``n_trials`` is the per-condition trial
    count being batched in the current solve.

    Per voxel during a chunk:
    - y_chunk slice, its bin's rows and their
      float64 copy's float32 source            : n_timepoints * 12
    - batched X.T @ y RHS (float64)            : n_trials * K_total * 8
    - batched β result (float64)               : n_trials * K_total * 8
    - transient (resid scratch, etc.)          : n_trials * K_total * 8
    """
    return n_timepoints * 12 + 3 * n_trials * n_regressors_total * 8


def bytes_per_voxel_arma(
    n_timepoints: int,
    n_regressors: int,
    max_lag: int = 10,
) -> int:
    """
    Estimate memory per voxel for ARMA-REML operations.

    ARMA has complex memory requirements due to:
    - Grid-based HRF fitting
    - ARMA prewhitening matrices (L_inv per grid point)
    - Per-voxel REML estimation

    This is a rough estimate; ARMA modules use their own specialized
    chunking logic that accounts for grid points, voxel batches, etc.

    Parameters
    ----------
    n_timepoints : int
        Number of timepoints
    n_regressors : int
        Number of regressors in design
    max_lag : int, default=10
        Maximum AR lag

    Returns
    -------
    int
        Bytes per voxel (rough estimate)

    Notes
    -----
    What the voxels share is planned apart: arma_grid_bytes, arma_grid_fits and
    plan_arma_grid_batches for the (a, b) grid, bytes_per_voxel_arma_search for its search.
    """
    # Prewhitened design: n_timepoints * n_regressors * 4
    # L_inv matrix: n_timepoints * n_timepoints * 4 (shared across voxels)
    # Per-voxel: betas, residuals, likelihood
    # This is just a rough estimate - actual ARMA uses grid-specific logic
    return (8 * n_timepoints + 2 * n_regressors + max_lag) * 4


def bytes_per_voxel_arma_dsort(
    n_timepoints: int,
    n_regressors: int,
    n_dsort: int,
) -> int:
    """Memory per voxel for the ``-dsort`` (ANATICOR) GLS pass.

    Unlike the shared-design GLS path, ``-dsort`` gives every voxel its own
    ``q`` extra columns, so the design (and its X'X / inverse) cannot be shared
    across the batch — each voxel carries its own extended-design workspace.
    This is the "near duplication" the per-voxel solve costs.

    Per voxel during a sub-batch (``p = n_regressors``, ``q = n_dsort``,
    ``p_ext = p + q``):
    - extended whitened design X_ext : n_timepoints * p_ext
    - X'X, Cholesky factor, inverse  : 3 * p_ext^2
    - Y rows and dsort columns, raw and whitened, with the prediction and
      residual in both spaces        : (7 + 2q) * n_timepoints

    Returned in float32 bytes; ``estimate_chunk_size`` scales for float64.
    """
    p_ext = n_regressors + n_dsort
    return (n_timepoints * p_ext + 3 * p_ext * p_ext + (7 + 2 * n_dsort) * n_timepoints) * 4


def bytes_per_voxel_arma_gls(
    n_timepoints: int,
    n_regressors: int,
    has_glts: bool = True,
) -> int:
    """Memory per voxel for one sub-batch of the shared-design ARMA GLS pass.

    The per-(a, b)-group matrices (whitener, X_w, (X_w'X_w)^-1) are already
    resident when this is planned, so they are not in the per-voxel figure;
    the driver-reported free memory has them excluded already.

    Per voxel, live together in ``fit_glm_arma11``'s sub-batch loop:
    - raw, whitened, predicted and residual rows in whitened and original
      space: 6 x n_timepoints
    - the float64 sum-of-squares accumulator's workspace: ~1 x n_timepoints
    - X'y and betas: 2 x n_regressors
    - with GLTs, the per-voxel beta covariance: n_regressors^2

    Scaled by 1/0.85 for the Cholesky/solve transients -- the margin the
    hand-rolled check this replaces applied on top of its 50% budget, after
    OOMs at later (a, b) groups once a large grid was resident.

    Returned in float32 bytes; ``estimate_chunk_size`` scales for float64.
    """
    elems = 7 * n_timepoints + 2 * n_regressors
    if has_glts:
        elems += n_regressors * n_regressors
    return int(elems * 4 / 0.85)


def bytes_per_voxel_ridge_cv(
    n_timepoints: int,
    n_regressors: int,
    n_fractions: int,
    folds_partition: bool = False,
) -> int:
    """Memory per voxel for one chunk of ``glm.ridge``'s cross-validated fit.

    What dominates depends on the folds. When the test sets split the series
    exactly once (leave-one-run-out, ``folds_partition``), each fold's error is
    summed as it is made and nothing is kept per fraction but that sum.
    Otherwise a whole held-out prediction timeseries *per fraction* waits for
    every fold to land in it, plus one for the data it is scored against.
    Common to both: the data's cleaned, fold and residual copies, and the
    rotated coefficients, which are formed one fraction at a time.
    """
    elems = 7 * n_timepoints + 8 * n_regressors + 2 * n_fractions
    if not folds_partition:
        elems += (n_fractions + 1) * n_timepoints
    return elems * 4


def bytes_per_row_slicetime(n_timepoints: int) -> int:
    """Memory per time series for ``processing.slicetime``'s shift chain.

    About sixteen float64 copies of a row are live at the peak of the
    detrend -> shift -> retrend chain: the float32 input and its float64
    promotion, the detrended pair, the zero-padded FFT buffer, the complex
    spectrum and its phase-rotated product, the inverse, and the retrend.

    Already in float64 bytes -- the chain promotes internally whatever the
    input dtype -- so plan with ``use_double=False``.
    """
    return 16 * 8 * max(1, n_timepoints)


_MOCO_RESAMPLE_NTAPS = {"wsinc5": 11, "heptic": 8, "quintic": 6, "cubic": 4, "linear": 1}


def _moco_per_volume(interp: str, twopass: bool, smoothed: bool = False) -> int:
    """Volume-sized buffers per batch lane, measured with FFS_DEBUG_VRAM on a
    160x160x114 run: heptic peaks at 4.8, Fourier (shear spectra plus the slice
    low-pass copies) at 10.6, and -twopass holds ~3 more (the coarse-blurred
    sources and their blur temporaries). At 5/9 with no twopass term, heptic
    -twopass ran 1.47x over and ran out of memory on a 130x130x85x391 run.
    ``smoothed`` (an estimation -blur or slice low-pass beyond what the Fourier
    figure already holds) keeps a smoothed copy plus its convolution temporaries:
    without it heptic -blur 1.5 -slice_lowpass 1 ran 1.10x over."""
    base = 11 if interp.startswith("fourier") else 5
    return base + (3 if twopass else 0) + (2 if smoothed else 0)


# Working memory of one CPU batch. "Whatever fits" on a 64 GB machine is the whole run,
# held two to five times over, and no faster: a core gains nothing from a longer queue.
CPU_BATCH_BYTES = 512 * 2**20
CPU_BATCH_ITEMS = 32  # enough for 16 threads to take two each


def cap_cpu_batch(n_items: int, item_bytes: float, device: torch.device) -> int:
    """``n_items``, or on the CPU no more than :data:`CPU_BATCH_BYTES` holds.

    At least :data:`CPU_BATCH_ITEMS`, for loops that share a batch out by item. Fixed, not a
    number per thread: a batch can move the last bit, and the core count must not.
    """
    if device.type != "cpu":
        return n_items
    fast = max(int(CPU_BATCH_BYTES // max(1, item_bytes)), CPU_BATCH_ITEMS)
    return max(1, min(n_items, fast))


def moco_resample_bytes(
    nz: int,
    ny: int,
    nx: int,
    batch: int,
    interp: str = "wsinc5",
    twopass: bool = False,
    smoothed: bool = False,
) -> int:
    """GPU bytes for one Pass-2 resampling batch of ``batch`` volumes.

    The one formula behind both :func:`compute_moco_resample_batch_size` and the
    VRAM debugger's prediction.  They used to carry separate models, so the
    debugger reported "under-predicted 2.6x" against a figure the planner never
    used.
    """
    ntaps = _MOCO_RESAMPLE_NTAPS.get(interp, 11)
    vol_bytes = nz * ny * nx * 4  # float32
    return (_moco_per_volume(interp, twopass, smoothed) * batch + 6 * ntaps) * vol_bytes


def compute_moco_resample_batch_size(
    nz: int,
    ny: int,
    nx: int,
    nt: int,
    device: torch.device,
    interp: str = "wsinc5",
    twopass: bool = False,
    smoothed: bool = False,
    whole_run: bool = False,
) -> int:
    """Compute batch size for Pass 2 motion-correction resampling.

    In the batched Pass 2 loop we preload B source volumes to the GPU,
    compute all B coordinate transforms in a single batched matmul, then
    loop through the B volumes calling the separable resampling kernel.

    Per-batch GPU memory:
      - B source volumes:   B * nz*ny*nx * 4 bytes
      - B output volumes:   B * nz*ny*nx * 4 bytes
      - B coord transforms (src_x, src_y, src_z):  B * 3 * nz*ny*nx * 4 bytes
      → per-volume cost: 5 * vol_bytes

    One-time kernel overhead (constant, independent of B):
      - z_results, y_results, x_vals, weights, index arrays: ~6*ntaps * vol_bytes

    Parameters
    ----------
    nz, ny, nx : int
        Spatial dimensions of one volume.
    nt : int
        Total number of timepoints (caps the batch size).
    device : torch.device
        Target compute device.
    interp : str
        Interpolation method; determines ntaps (wsinc5→11, heptic→8,
        quintic→6, cubic→4, linear→1).
    whole_run : bool
        As many volumes as memory holds, also on the CPU (see :func:`cap_cpu_batch`).

    Returns
    -------
    int
        Batch size (number of volumes per GPU batch), at least 1.
    """
    ntaps = _MOCO_RESAMPLE_NTAPS.get(interp, 11)

    vol_bytes = nz * ny * nx * 4  # float32
    per_vol_bytes = _moco_per_volume(interp, twopass, smoothed) * vol_bytes
    kernel_overhead_bytes = 6 * ntaps * vol_bytes

    available = get_available_memory(device)
    usable = available - kernel_overhead_bytes
    if usable <= 0:
        return 1

    batch_size = max(1, min(nt, usable // per_vol_bytes))
    return batch_size if whole_run else cap_cpu_batch(batch_size, per_vol_bytes, device)


# Points in flight needed to keep one streaming multiprocessor at its peak
# rate for these element-wise gather/reduce kernels. Hardware-relative on
# purpose: 30M points saturated a 70-SM RTX 5070 Ti (the size the coarse search
# used before it was sized from a memory model alone), and the figure that
# transfers to a bigger or smaller GPU is the per-SM one, not the total.
_SATURATING_POINTS_PER_SM = 430_000
# CPU has no SM count; a few hundred thousand points per core is where the
# per-element kernels stop being loop-overhead-bound.
_SATURATING_POINTS_PER_CORE = 300_000


def saturating_point_count(device: torch.device) -> int:
    """Points in one batched launch past which the device is already at peak.

    Sizing a batch purely by free memory answers "what fits", which on an idle
    large-VRAM card is far more than "what the GPU can use at once". This is the
    second bound, and it scales with the device's parallelism the way the memory
    bound scales with its VRAM.
    """
    if device.type == "cuda":
        try:
            sms = torch.cuda.get_device_properties(device).multi_processor_count
        except Exception:
            sms = 32
        return int(sms) * _SATURATING_POINTS_PER_SM
    if device.type == "mps":
        # No queryable core count; MPS is a small-GPU regime, so assume one.
        return 16 * _SATURATING_POINTS_PER_SM
    return max(1, os.cpu_count() or 1) * _SATURATING_POINTS_PER_CORE


def compute_registration_candidate_batch_size(
    n_points: int,
    n_candidates: int,
    device: torch.device,
    *,
    bytes_per_point: int = 52,
    max_batch_size: int = 4096,
    max_points: int | None = None,
) -> int:
    """Plan a batch of affine candidates evaluated over spatial points.

    ``bytes_per_point`` covers candidate-specific coordinates, sampling grids,
    interpolated values, and backend scratch; see
    ``processing/affine.py:batched_sample_bytes_per_point`` for the per-interp
    model. Available memory and safety factors come from this module so
    registration shares the global policy.

    ``batch * n_points`` is additionally capped at ``max_points``, which
    defaults to :func:`saturating_point_count` for the device. The memory bound
    alone would spend a whole idle card on a single launch, and that is not the
    binding constraint: a batch large enough to fill every SM already runs at
    the device's peak rate, so the doublings past it buy no throughput and only
    make the peak fragile against whatever else lands on the GPU mid-run. Both
    bounds scale with the hardware -- the memory one with VRAM, this one with
    the parallelism there is to fill.
    """
    if n_points < 1 or n_candidates < 1:
        return 1
    available = get_available_memory(device)
    per_candidate = max(1, n_points * bytes_per_point)
    return max(
        1,
        min(
            n_candidates,
            max_batch_size,
            max(1, (max_points or saturating_point_count(device)) // n_points),
            available // per_candidate,
        ),
    )


def estimate_nonlinear_memory_bytes(
    shape: tuple[int, int, int],
    engine: str,
    *,
    n_sources: int = 1,
) -> int:
    """Estimate the peak dense working set for a nonlinear registration engine.

    The models deliberately count live float32 volume equivalents rather than
    pretending dense fields can be voxel-chunked: every update depends on a
    spatial neighbourhood and the complete deformation field.
    """
    voxels = int(shape[0] * shape[1] * shape[2])
    # formwarp and optiwarp: what the allocator reserves, in volumes, constant to 5% from
    # 96x112x96 to 240x256x240 (2026-12-21): formwarp cc 120-130, lpa 153-168; optiwarp
    # demons 84-90, hs 78-82, lk and gradient 95-101. About 0.8 of it is live tensors.
    if engine == "formwarp":
        volume_equivalents = 165
    elif engine in ("optiwarp", "optiwarp_gradient"):
        volume_equivalents = 100
    elif engine == "qwarp":
        # Images/weights/warps plus the full-volume level-0 basis, coordinate,
        # interpolation, correlation, and Jacobian working sets. Measured peaks on
        # CUDA after the Gauss-Newton columns were bounded: 69.8 equivalents at
        # 193x229x193 padded to 9.89 M voxels, 76.9 at 256x300x256 padded to
        # 24.66 M. 85 leaves margin over the larger. The previous 61 was fitted
        # before the level-0 global patch was measured at all, and predicted
        # 5.9 GiB for a run that took over 14 and died.
        # Cached Pearson weights and weighted base add two planes per source.
        # The compact gather replaces the discarded int64 patch index. GN
        # also retains one smoothed weight plane throughout a phase.
        volume_equivalents = 88 + max(0, n_sources - 1) * 7
    else:
        raise ValueError(f"Unknown nonlinear engine {engine!r}")
    fixed_overhead = 300 * 1024**2 if engine == "qwarp" else 0
    return voxels * volume_equivalents * 4 + fixed_overhead


def gn_normal_eqs_voxel_chunk(
    n_patches: int,
    n_voxels: int,
    n_columns: int,
    device: torch.device,
    *,
    live_buffers: float = 3.0,
    max_elements: int = 16_000_000,
) -> int:
    """Voxels per chunk for the batched Gauss-Newton normal equations.

    The steepest-descent images are ``(B, V, D*nb)`` -- the only tensor in qwarp
    that carries a *column* axis on top of the volume, so it is ``D*nb`` times a
    volume equivalent. At the level-0 global patch (B=1, V the whole work grid)
    that is tens of gigabytes on a 0.7 mm pair, which is why this is chunked over
    voxels rather than sized by a volume-equivalent count like the rest of qwarp.

    Voxels, not patches, because chunking over ``V`` is correct at every level:
    ``B`` is 1 at level 0 and tens of thousands at the finest, while ``B * V`` is
    roughly the work grid throughout. ``live_buffers`` covers the assembled
    columns plus the copy that the direction-major reshape makes.

    ``max_elements`` is the binding bound in practice, and deliberately so: free
    memory answers "what fits", which on an idle card is far more slab than the
    GPU can use at once. Sweeping the cap over a 0.7 mm qwarp from 4M to 64M
    elements moved the run between 35.7 s and 37.3 s -- flat, inside the noise --
    while letting free memory decide instead cost 1.8 GiB of peak for none of it.

    Returns a chunk size in voxels, never larger than ``n_voxels``.
    """
    if n_patches < 1 or n_voxels < 1 or n_columns < 1:
        return max(1, n_voxels)
    per_chunk_voxel = max(1, n_patches * n_columns)
    budget = get_available_memory(device, empty_cache=False)
    chunk = min(
        int(budget // max(1, int(per_chunk_voxel * 4 * live_buffers))),
        max_elements // per_chunk_voxel,
    )
    return max(1, min(n_voxels, chunk))


def plan_nonlinear_memory(
    shape: tuple[int, int, int],
    device: torch.device,
    engine: str,
    *,
    n_sources: int = 1,
) -> tuple[int, int]:
    """Return ``(predicted_peak, available)`` for nonlinear registration. The predictions are
    of the allocator's peak, so nearly all of the free memory counts as available."""
    predicted = estimate_nonlinear_memory_bytes(shape, engine, n_sources=n_sources)
    available = get_available_memory(device, safety_factor=0.95, empty_cache=False)
    return predicted, available


NORDIC_REBUILD_BYTES = 2 * 1024**3


def nordic_rebuild_patches(m: int, n: int, dtype_bytes: int) -> int:
    """Patches of (m voxels, n frames) that the LLR pass rebuilds at a time.

    A rebuild holds a copy of its patches, the product with the kept vectors and the result:
    up to 2.5 times the patches themselves. On a whole batch of long-run patches (0.2 GiB
    each) that was more than the decomposition, and more than the estimate below counted
    (20 runs of 1649 frames ran out on a 16 GB card, 2026-12-20). The pass and the estimate
    both ask here."""
    return max(1, int(NORDIC_REBUILD_BYTES // _nordic_rebuild_bytes(m, n, dtype_bytes)))


def _nordic_rebuild_bytes(m: int, n: int, dtype_bytes: int) -> int:
    return (5 * m * n // 2 + 3 * n * n) * dtype_bytes


def estimate_nordic_llr_memory(
    shape: tuple[int, int, int, int],
    kernel_size: tuple[int, int, int],
    svd_batch_size: int,
    dtype_bytes: int,
    return_recon: bool = True,
    n_echoes: int = 1,
) -> dict[str, int]:
    """Estimate GPU memory breakdown for a single ``_llr_denoise`` call.

    Parameters
    ----------
    shape : (nx, ny, nz, nt)
        Volume shape (one echo).
    kernel_size : (wx, wy, wz)
        Patch kernel size (clamped to volume dims internally).
    svd_batch_size : int
        Batch size for decomposition.
    dtype_bytes : int
        Bytes per element (8 for complex64, 4 for float32).
    return_recon : bool
        Whether reconstruction is enabled (allocates recon_acc).
    n_echoes : int
        Number of echoes processed jointly (the multi-echo rescue path holds
        E echoes' data + E recon accumulators, and keeps all E echoes' temporal
        singular vectors ``vh`` live per batch for the cross-echo test). For
        ``n_echoes == 1`` this is exactly the single-echo footprint.

    Returns
    -------
    dict with keys:
        data : input volume bytes (already on GPU), summed over echoes
        recon_acc : reconstruction accumulator bytes, summed over echoes
        diag_maps : diagnostic map bytes
        batch_working : peak per-batch working set bytes
        total : sum of above
    """
    nx, ny, nz, nt = shape
    wx = min(kernel_size[0], nx)
    wy = min(kernel_size[1], ny)
    wz = min(kernel_size[2], nz)
    M = wx * wy * wz
    N = nt
    K = min(M, N)
    B = svd_batch_size
    n_spatial = nx * ny * nz
    E = max(1, n_echoes)

    data_bytes = E * n_spatial * nt * dtype_bytes
    recon_bytes = (E * n_spatial * nt * dtype_bytes) if return_recon else 0
    # weight + 4 maps (single-echo) or weight + 2 maps/echo (multi-echo).
    diag_bytes = (5 if E == 1 else 1 + 2 * E) * n_spatial * 4  # float32

    # Peak batch working set.
    #  single-echo, M >= 2N (eigh): the patches throughout, with either the Gram, its
    #    vectors and the solver's workspace (measured: 6.1 to 6.4 of (B,N,N)), or the vectors and one piece of
    #    the rebuild (nordic_rebuild_patches)
    #  single-echo, else (svd): 3*(B,M,N) + (B,N,N)
    #  multi-echo: all E temporal vectors vh(B,K,N) live at once for the
    #    cross-echo test, plus one echo's transient mats/proj/recon
    #    (2*(B,M,N) + (B,N,N)) during pass-3 reconstruction.
    if E == 1 and M >= 2 * N:
        batch_bytes = B * (M * N + 7 * N * N) * dtype_bytes
        if return_recon:
            piece = min(B, nordic_rebuild_patches(M, N, dtype_bytes))
            rebuild = piece * _nordic_rebuild_bytes(M, N, dtype_bytes)
            batch_bytes = max(batch_bytes, B * (M * N + N * N) * dtype_bytes + rebuild)
    elif E == 1:
        batch_bytes = (3 * B * M * N + B * N * N) * dtype_bytes
    else:
        batch_bytes = (E * B * K * N + 2 * B * M * N + B * N * N) * dtype_bytes

    return {
        "data": data_bytes,
        "recon_acc": recon_bytes,
        "diag_maps": diag_bytes,
        "batch_working": batch_bytes,
        "total": data_bytes + recon_bytes + diag_bytes + batch_bytes,
    }


def _largest_nordic_batch(limit: int, working: Callable[[int], int], budget: float) -> int:
    """Largest batch up to ``limit`` whose ``working`` bytes fit ``budget``; 0 if none does."""
    lo, hi = 0, limit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if working(mid) <= budget else (lo, mid - 1)
    return lo


def plan_nordic_llr_memory(
    shape: tuple[int, int, int, int],
    kernel_size: tuple[int, int, int],
    svd_batch_size: int,
    dtype_bytes: int,
    avail_bytes: int,
    return_recon: bool = True,
    n_echoes: int = 1,
    min_batch: int = 1,
) -> dict[str, object]:
    """Fit a NORDIC LLR pass into ``avail_bytes`` of GPU memory.

    The recon accumulator and diagnostic maps must stay resident on the GPU for
    the whole pass (they receive scattered per-batch reconstructions), so the
    only two knobs are: keep vs. offload the input volume, and how many patches
    to decompose per batch. The working set grows with the batch size, so once the
    input is offloaded the batch shrinks to fit whatever budget remains after the
    fixed accumulators.

    Offloading the input is *not* sufficient on its own: when the working set —
    not the input — is what overflows (large patch M×N, big batch), the batch
    size must come down too. Callers that only offload the input will OOM in
    that regime.

    Returns
    -------
    dict with keys:
        offload_data : bool  — move the input volume to CPU and stream patches.
        svd_batch_size : int — batch size that fits the budget (>= ``min_batch``).
        fits : bool          — False if even ``min_batch`` overruns the budget; caller should proceed as best-effort and expect
                               memory pressure.
        est : dict           — the estimate at the *original* batch size.
    """
    est = estimate_nordic_llr_memory(
        shape, kernel_size, svd_batch_size, dtype_bytes, return_recon, n_echoes
    )
    # Everything fits at the requested batch size — no changes needed.
    if est["total"] <= avail_bytes:
        return {
            "offload_data": False,
            "svd_batch_size": svd_batch_size,
            "fits": True,
            "est": est,
        }

    # Doesn't fit: offload the input and size the batch to the remaining budget.
    fixed_resident = est["recon_acc"] + est["diag_maps"]  # must stay on GPU

    def working(batch: int) -> int:
        return estimate_nordic_llr_memory(
            shape, kernel_size, batch, dtype_bytes, return_recon, n_echoes
        )["batch_working"]

    fitted = _largest_nordic_batch(svd_batch_size, working, avail_bytes - fixed_resident)
    return {
        "offload_data": True,
        "svd_batch_size": max(1, min_batch, fitted),
        "fits": fitted >= max(1, min_batch),
        "est": est,
    }


def nordic_llr_host_batch(
    shape: tuple[int, int, int, int],
    kernel_size: tuple[int, int, int],
    svd_batch_size: int,
    dtype_bytes: int,
    avail_bytes: int,
    n_echoes: int = 1,
) -> tuple[int, bool]:
    """Patches per batch that fit ``avail_bytes`` of host RAM, and whether even one does.

    The CPU twin of :func:`plan_nordic_llr_memory`: nothing can be offloaded, so the
    input stays counted and only the batch shrinks. Long runs make each patch huge
    (27^3 voxels x 1766 frames is ~0.8 GB of working set), and the GPU-only guard
    left 512 of them per batch: ~430 GB, past any FFS_MAX_RAM_GB budget.
    """
    patch_bytes = math.prod(min(k, n) for k, n in zip(kernel_size, shape[:3], strict=True))
    patch_bytes *= shape[3] * dtype_bytes * n_echoes
    svd_batch_size = cap_cpu_batch(svd_batch_size, patch_bytes, torch.device("cpu"))
    est = estimate_nordic_llr_memory(
        shape, kernel_size, svd_batch_size, dtype_bytes, True, n_echoes
    )
    if est["total"] <= avail_bytes:
        return svd_batch_size, True

    def working(batch: int) -> int:
        return estimate_nordic_llr_memory(shape, kernel_size, batch, dtype_bytes, True, n_echoes)[
            "batch_working"
        ]

    budget = avail_bytes - est["data"] - est["recon_acc"] - est["diag_maps"]
    fitted = _largest_nordic_batch(svd_batch_size, working, budget)
    return max(1, fitted), fitted > 0


# NORDIC LLR budgets an *itemized* footprint (estimate_nordic_llr_memory counts
# every large tensor explicitly), so it does not need the blanket multiplicative
# model-error cushion the per-voxel chunk estimators rely on. It needs only slack
# for the caching allocator's reservation/fragmentation, plus courtesy on a
# shared card. A fixed reserve protects other tenants when the card is nearly
# full; a fraction cap avoids hogging a big idle card.
NORDIC_GPU_RESERVE_BYTES = 2 * 1024**3  # allocator + fragmentation headroom
NORDIC_GPU_MAX_FRACTION = 0.8  # never grab more than this share of free memory


def _nordic_budget_from_free(free_bytes: int) -> int:
    """Policy: bytes usable for a NORDIC LLR pass given ``free_bytes`` free.

    ``free - reserve`` floored against ``fraction * free`` — the reserve binds on
    a nearly-full card, the fraction binds on a large idle one.
    """
    return max(
        0,
        min(free_bytes - NORDIC_GPU_RESERVE_BYTES, int(free_bytes * NORDIC_GPU_MAX_FRACTION)),
    )


def nordic_llr_gpu_budget(device: torch.device) -> int:
    """GPU memory budget (bytes) for a NORDIC LLR pass.

    Unlike :func:`get_available_memory`'s flat multiplicative safety factor, this
    uses a fixed reserve floored against a fraction of free memory, which suits
    the itemized LLR estimate (see :func:`estimate_nordic_llr_memory`). An
    explicit ``FFS_GPU_SAFETY_FACTOR`` override still wins, and non-CUDA devices
    or query failures fall back to :func:`get_available_memory`.
    """
    if device.type != "cuda" or "FFS_GPU_SAFETY_FACTOR" in os.environ:
        return get_available_memory(device)
    try:
        torch.cuda.empty_cache()
        # The itemized estimate counts the input volume we already hold, so the
        # budget is everything except what OTHER processes hold: driver-free plus
        # our own reservation. ``total - reserved`` used to stand in for this and
        # handed a co-tenant's VRAM to the plan (same bug as get_available_memory's).
        driver_free, _total = torch.cuda.mem_get_info(device)
        reserved, _allocated = _reserved_and_allocated(device)
        free = driver_free + reserved
    except Exception:
        return get_available_memory(device)
    return _nordic_budget_from_free(free)


def nordic_fits_on_gpu(device: torch.device, n_bytes: int) -> bool:
    """Whether ``n_bytes`` more can be allocated on ``device`` under the NORDIC policy.

    For whole-volume temporaries outside the LLR pass (e.g. the dd_phase low-pass),
    which are otherwise unplanned and sit next to the resident input volume.
    """
    if device.type != "cuda":
        return True
    return n_bytes <= _nordic_budget_from_free(get_available_memory(device, safety_factor=1.0))


def _bounded_chunk(
    fitted: int, floor: int, ceiling: int, bytes_per_voxel: float, device: torch.device
) -> int:
    """``fitted`` between ``floor`` and ``ceiling``. The floor keeps chunks worth their
    overhead: it may use up the safety margin, never outgrow the memory itself."""
    if bytes_per_voxel > 0 and fitted < floor:
        free = get_available_memory(device, safety_factor=0.9, empty_cache=False)
        floor = max(1, min(floor, int(free // bytes_per_voxel)))
    return max(floor, min(fitted, ceiling))


def offload_to_host(x: torch.Tensor) -> torch.Tensor:
    """``x.cpu()`` for a tensor being moved because the card is short of memory.

    ``.cpu()`` on a view with gaps (a series cut in time) first packs a full copy of it on
    the card: a 4.2 GiB NORDIC input ran out while making room. Packed here a slab at a time."""
    if x.device.type == "cpu" or x.is_contiguous():
        return x.cpu()
    host = torch.empty(x.shape, dtype=x.dtype)
    step = max(1, x.shape[0] * 2**26 // max(1, x.numel() * x.element_size()))
    for a in range(0, x.shape[0], step):
        host[a : a + step] = x[a : a + step].cpu()
    return host


def is_out_of_memory(exc: BaseException) -> bool:
    """Whether ``exc`` is an accelerator (or host) allocation that failed."""
    return isinstance(exc, (torch.OutOfMemoryError, MemoryError)) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def map_voxels(
    fn: Callable[[slice], tuple[torch.Tensor | None, ...]], n: int, device: torch.device
) -> tuple[torch.Tensor | None, ...]:
    """``fn(slice(0, n))``, and when that runs out of memory, ``fn`` on halves, their results
    joined along dim 0 (None stays None).

    For a chunk whose size came from an estimate: a wrong one then costs a retry, not the
    run. ``fn`` must depend on its slice alone, so that a repeat is harmless, and each voxel's
    result must not depend on the others'."""

    # A stack, not a recursive inner function: that one refers to itself, and the cycle kept
    # ``fn`` and the chunk it closes over on the card until Python's collector next ran, so
    # a streamed fit piled up its whole dataset.
    parts: list[tuple[torch.Tensor | None, ...]] = []
    todo = [(0, n)]
    while todo:
        lo, hi = todo.pop()
        try:
            parts.append(fn(slice(lo, hi)))
            continue
        except Exception as exc:
            if not is_out_of_memory(exc) or hi - lo < 2:
                raise
        # Outside the except block: the traceback holds the failed attempt's tensors.
        empty_device_cache(device)
        mid = (lo + hi) // 2
        todo += [(mid, hi), (lo, mid)]

    if len(parts) == 1:
        return parts[0]
    joined: list[torch.Tensor | None] = []
    for column in zip(*parts, strict=True):
        tensors = [t for t in column if t is not None]
        joined.append(torch.cat(tensors) if tensors else None)
    return tuple(joined)


def retry_smaller[T](
    fn: Callable[[int], T],
    batch: int,
    device: torch.device,
    before_retry: Callable[[], None] | None = None,
) -> T:
    """``fn(batch)``, with half the batch each time it runs out of memory.

    For a pass that accumulates into its own buffers, which :func:`map_voxels` cannot split:
    ``fn`` starts over, so it must leave its inputs as they were. ``before_retry`` may free
    something first."""
    while True:
        try:
            return fn(batch)
        except Exception as exc:
            if not is_out_of_memory(exc) or batch < 2:
                raise
        # Outside the except block: the traceback holds the failed attempt's tensors.
        if before_retry is not None:
            before_retry()
        empty_device_cache(device)
        batch //= 2
        print(f"  Out of memory on {device}: starting this pass again, {batch} at a time")


def dyn_chunk_estimator(
    n_voxels: int,
    n_timepoints: int,
    n_task_regressors: int,
    n_nuisance_regressors: int = 0,
    device: torch.device | None = None,
    operation: str = "glm",
    cv_strategy: int | float | str | None = None,
    n_runs: int = 1,
    max_components: int = 0,
    data_location: str = "auto",
    streaming_stats: bool | None = None,
    min_chunk_size: int | None = None,
    max_chunk_size: int | None = None,
    safety_factor: float | None = None,
    verbose: bool = False,
    per_component_actuals: bool = False,
    longest_run: int | None = None,
) -> int:
    """
    Dynamic chunk size estimator with operation-specific memory modeling.

    This is the next-generation chunk estimator that accounts for actual memory
    patterns including CV strategy, data location, and operation-specific needs.
    Currently used in 3dDenoisefast.py; will gradually replace estimate_chunk_size()
    as we validate across different operations.

    Parameters
    ----------
    n_voxels : int
        Total number of voxels to process
    n_timepoints : int
        Number of timepoints (temporal dimension)
    n_task_regressors : int
        Number of task-related regressors (trials, blocks, events, etc.)
        For single-trial: this will be large (one per trial)
        For block design: this will be small (one per condition)
    n_nuisance_regressors : int, default=0
        Number of nuisance regressors (polynomials, PCs, ICs, motion, etc.)
        Total design columns = n_task_regressors + n_nuisance_regressors
    device : torch.device, optional
        Target compute device (auto-detected if None)
    operation : str, default="glm"
        Operation type: "glm", "ridge", "denoise", "xval"
    cv_strategy : int, float, or str, optional
        Cross-validation strategy:
        - 1 or "loro": Leave-one-run-out (streaming stats)
        - int > 1: Leave-k-runs-out
        - float in (0, 1): Train fraction (e.g., 0.5 for split-half)
        - None: No cross-validation
    n_runs : int, default=1
        Number of runs (affects CV memory calculation)
    max_components : int, default=0
        For denoising: maximum number of PCs/ICs to test
        Affects memory when storing predictions for all component counts
    per_component_actuals : bool, default=False
        For denoising without streaming stats: the held-out data being scored
        against differs per component count, so it is stored once per count
        rather than once. Doubles the accumulator term.
    longest_run : int, optional
        Timepoints in the longest run, for work that streams one run at a time.
        Default: the mean run length, too small when runs differ.
    data_location : str, default="auto"
        Where full data lives: "cpu", "gpu", or "auto" (detect from device)
        "cpu" = data on CPU, chunks stream to GPU (lower GPU memory)
        "gpu" = data on GPU (higher GPU memory usage)
    streaming_stats : bool, optional
        Whether to use streaming statistics (LORO) vs full accumulators
        If None, auto-detected from cv_strategy (LORO → True, else → False)
    min_chunk_size : int, optional
        Minimum chunk size (default: 1000 or n_voxels if smaller)
    max_chunk_size : int, optional
        Maximum chunk size (default: device-dependent)
    safety_factor : float, optional
        Fraction of available memory to use (0 < safety_factor <= 1)
        Default: 0.3 for GPU, 0.5 for CPU
    verbose : bool, default=False
        Print detailed chunk size calculation

    Returns
    -------
    int
        Optimal chunk size (number of voxels)

    Notes
    -----
    Memory calculation accounts for:
    1. Data dimensions (n_voxels × n_timepoints)
    2. Design dimensions (n_timepoints × n_regressors)
    3. CV strategy (streaming stats vs full accumulators)
    4. Operation type (GLM vs ridge vs denoising)
    5. Device and data location

    Examples
    --------
    LORO denoising with data on CPU:
    >>> chunk_size = dyn_chunk_estimator(
    ...     n_voxels=300000,
    ...     n_timepoints=11520,
    ...     n_task_regressors=1,
    ...     n_nuisance_regressors=20,  # 20 PCs
    ...     device=torch.device("cuda"),
    ...     operation="denoise",
    ...     cv_strategy=1,  # LORO
    ...     n_runs=40,
    ...     max_components=20,
    ...     data_location="cpu",
    ... )

    Split-half ridge regression:
    >>> chunk_size = dyn_chunk_estimator(
    ...     n_voxels=50000,
    ...     n_timepoints=200,
    ...     n_task_regressors=10,
    ...     device=torch.device("cuda"),
    ...     operation="ridge",
    ...     cv_strategy=0.5,  # Split-half
    ... )
    """
    config = get_memory_config()

    # Auto-detect device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Set defaults from config
    if min_chunk_size is None:
        min_chunk_size = min(config.min_chunk_size, n_voxels)

    if max_chunk_size is None:
        if device.type == "cuda":
            max_chunk_size = min(config.max_chunk_size_gpu, n_voxels)
        else:
            max_chunk_size = min(config.max_chunk_size_cpu, n_voxels)

    if safety_factor is None:
        safety_factor = (
            config.cpu_safety_factor if device.type == "cpu" else config.gpu_safety_factor
        )

    # Auto-detect data location
    if data_location == "auto":
        # Assume CPU for large datasets on GPU to avoid OOM
        data_size_gb = (n_voxels * n_timepoints * 4) / (1024**3)
        if device.type == "cuda" and data_size_gb > config.data_threshold_gb:
            data_location = "cpu"
        else:
            data_location = device.type

    # Auto-detect streaming stats from cv_strategy
    if streaming_stats is None:
        if cv_strategy is None:
            streaming_stats = False
        elif cv_strategy == 1 or cv_strategy == "loro":
            streaming_stats = True
        else:
            streaming_stats = False

    # Normalize cv_strategy to determine train/test split
    if cv_strategy is None or cv_strategy == 1 or cv_strategy == "loro":
        # LORO: train = (n_runs - 1) / n_runs, test = 1 / n_runs
        train_fraction = (n_runs - 1) / n_runs if n_runs > 1 else 0.8
        test_fraction = 1 / n_runs if n_runs > 1 else 0.2
    elif isinstance(cv_strategy, float) and 0 < cv_strategy < 1:
        # Train fraction specified (e.g., 0.5 for split-half)
        train_fraction = cv_strategy
        test_fraction = 1 - cv_strategy
    elif isinstance(cv_strategy, int) and cv_strategy > 1:
        # Leave-k-out: train = (n_runs - k) / n_runs
        train_fraction = (n_runs - cv_strategy) / n_runs if n_runs > cv_strategy else 0.8
        test_fraction = cv_strategy / n_runs if n_runs > cv_strategy else 0.2
    else:
        # No CV or unknown: assume full dataset
        train_fraction = 1.0
        test_fraction = 0.0

    # Calculate memory per voxel based on operation and CV strategy
    n_total_regressors = n_task_regressors + n_nuisance_regressors
    n_train_tps = int(n_timepoints * train_fraction)
    n_test_tps = int(n_timepoints * test_fraction)

    operation = operation.lower()

    if operation == "denoise" and streaming_stats:
        # LORO denoising with streaming statistics
        # Runs are streamed one at a time, so this follows ONE run, not the series:
        # - the run uploaded, projected, predicted and scored: 6 copies, or 9 when
        #   the scoring reference is itself projected per count (clean_reference)
        # - per component count: X'y sums and betas, one value per task column
        # - per component count: 3 float64 streaming sums
        n_copies = 9 if per_component_actuals else 6
        n_counts = max_components + 1
        run_tps = n_test_tps if longest_run is None else longest_run
        bytes_per_voxel = 4 * (n_copies * run_tps + 3 * n_counts * n_task_regressors)
        bytes_per_voxel += 24 * n_counts

    elif operation == "denoise" and not streaming_stats:
        # Split-half or other CV with full prediction accumulators
        # GPU memory per voxel:
        # - Data: n_timepoints × 4 bytes
        # - Predictions for each PC count: (max_components + 1) × n_timepoints × 4 bytes
        # - Actuals: n_timepoints × 4 bytes, or one per PC count when the
        #   scoring reference is itself projected per count (clean_reference),
        #   which also carries a null prediction per count
        n_copies = 3 * (max_components + 1) if per_component_actuals else (max_components + 2)
        bytes_per_voxel = n_timepoints * n_copies * 4

    elif operation == "ridge":
        # Ridge regression with fraction grid
        # Memory per voxel: data + betas for all fractions + R² maps
        # Typical: ~10x n_timepoints for full ridge path
        bytes_per_voxel = n_timepoints * 10 * 4

    elif operation == "xval":
        # Cross-validated GLM
        if streaming_stats:
            # LORO with streaming stats
            bytes_per_voxel = (n_train_tps + n_test_tps) * 4
        else:
            # Full prediction storage
            bytes_per_voxel = n_timepoints * 6 * 4

    elif operation == "glm":
        # Standard GLM: data + design + betas + residuals
        bytes_per_voxel = (
            n_timepoints * 4  # data
            + n_total_regressors * 4  # betas
            + n_timepoints * 4  # residuals
            + n_timepoints * 4
        )  # intermediate arrays

    else:
        # Unknown operation: use conservative estimate
        bytes_per_voxel = n_timepoints * 6 * 4

    # Adjust for data location
    if data_location == "cpu" and device.type == "cuda":
        # Data on CPU, only chunks on GPU: already accounted for in per-voxel calculation
        # No adjustment needed
        pass
    elif data_location == "gpu" and device.type == "gpu":
        # Full data on GPU: need to account for it in available memory
        # But chunk calculation is per-voxel, so this is already handled
        pass

    # Get available memory
    available_bytes = get_available_memory(device, safety_factor)

    # Estimate chunk size
    if bytes_per_voxel > 0:
        estimated_chunk = available_bytes // bytes_per_voxel
    else:
        estimated_chunk = max_chunk_size

    chunk_size = _bounded_chunk(
        estimated_chunk, min_chunk_size, max_chunk_size, bytes_per_voxel, device
    )

    # Sanity check: don't exceed total voxels
    chunk_size = min(chunk_size, n_voxels)

    if verbose:
        memory_per_chunk_mb = (chunk_size * bytes_per_voxel) / (1024**2)
        available_mb = available_bytes / (1024**2)
        print(f"\n{'=' * 70}")
        print("Dynamic Chunk Size Estimation")
        print(f"{'=' * 70}")
        print(f"  Operation: {operation}")
        print(f"  Data: {n_voxels:,} voxels × {n_timepoints:,} timepoints")
        print(
            f"  Regressors: {n_task_regressors} task + {n_nuisance_regressors} nuisance = {n_total_regressors} total"
        )
        print(
            f"  CV strategy: {cv_strategy} ({'streaming stats' if streaming_stats else 'full accumulators'})"
        )
        if cv_strategy:
            print(
                f"  Train/test split: {train_fraction:.1%} / {test_fraction:.1%} ({n_train_tps}/{n_test_tps} TPs)"
            )
        print(f"  Device: {device} (data on {data_location})")
        print(f"  Max components: {max_components}" if max_components > 0 else "")
        print("\n  Memory calculation:")
        print(f"    Bytes per voxel: {bytes_per_voxel:,} bytes")
        print(f"    Available memory: {available_mb:.1f} MB (safety_factor={safety_factor})")
        print(f"    Estimated chunk: {estimated_chunk:,} voxels")
        print(f"    Bounds: [{min_chunk_size:,}, {max_chunk_size:,}]")
        print(f"\n  Final chunk size: {chunk_size:,} voxels")
        print(f"  Memory per chunk: {memory_per_chunk_mb:.1f} MB")
        print(f"  Number of chunks: {(n_voxels + chunk_size - 1) // chunk_size}")
        print(f"{'=' * 70}\n")

    return chunk_size


def bytes_per_voxel_interp_triton(ntaps: int) -> int:
    """Transient bytes per output point for staged fused interpolation.

    The wide-kernel CUDA path stores one float32 XY contraction per Z tap.
    Coordinate copies and output account for four further float32 values.
    The source volume is persistent and deliberately excluded.
    """
    return (ntaps + 4) * 4


def bytes_per_voxel_decay_fit(n_timepoints: int, n_echoes: int) -> int:
    """Complex per-timepoint echo fit (``complex_me/physics.py``), float32 bytes.

    Every (voxel, timepoint) is its own small solve, so the solver's per-echo
    workspace is multiplied by T; a GLM model misses it and ran 6-7x under.
    """
    return n_timepoints * (25 * n_echoes + 29) * 4


def bytes_per_voxel_t2s_curvefit(n_echoes: int) -> int:
    """Levenberg-Marquardt T2*/S0 fit (``multiecho.fit_curvefit_gpu``), float32 bytes."""
    return (11 * n_echoes + 27) * 4


def bytes_per_voxel_basis_fracridge(
    n_timepoints: int, n_regressors: int, n_fractions: int, n_test: int
) -> int:
    """FLOBS basis ridge, one fold: fit all fractions, then predict the held-out run.

    The rotated and final coefficient stacks (one of them float64) coexist, and the
    prediction, residual and its square are each ``n_test`` long per fraction.
    ``n_timepoints`` is the whole series: the clean data and its fold slice.
    """
    per_fraction = 3 * max(n_test, n_regressors) + n_regressors
    return 4 * (n_fractions * per_fraction + 4 * n_test + 2 * n_timepoints)


def bytes_per_voxel_varpart(
    n_trials: int,
    n_bands: int,
    n_folds: int,
    n_pairs: int = 0,
    max_rank: int = 1,
    n_taus: int = 0,
    nested: bool = True,
) -> int:
    """Variance partitioning with per-voxel gammas (``stats/variance_partition.py``).

    Nested gamma selection keeps every outer fold's inner predictions alive at once --
    ``n_folds x n_train x (n_bands + 1)`` -- which dwarfs the betas themselves. The rest
    is the partials and their active-band copies, and the rank/threshold sweeps.
    """
    n_train = n_trials * max(n_folds - 1, 1) // max(n_folds, 1)
    width = 5 + 2 * max(n_bands - 1, 0)
    elems = (3 * n_bands + 2) * n_trials
    elems += n_pairs * n_folds * (max_rank + 1) * width
    elems += 2 * n_folds * n_taus * width if n_pairs else 0
    if nested:
        elems += n_folds * n_train * (n_bands + 1)
    return 4 * elems


def bytes_per_voxel_trial_cv(
    n_variants: int, n_trials: int, n_conditions: int, n_test: int, n_runs: int, sse: bool
) -> int:
    """Beta-space cross-validation (``xval.single_trial_cv_helper``), float32 bytes.

    ``n_test`` is the largest fold's held-out trials. SSE sums betas and their squares on
    a run x condition grid; the other metrics hold the held-out betas, their prediction
    and residual, and a product that the float64 sum copies.
    """
    if sse:
        grid = n_runs * n_conditions
        elems = n_variants * (2 * n_trials + 3 * grid + 5 * n_conditions)
        return 4 * (elems + n_trials + 2 * grid + 2 * n_conditions)
    return 4 * n_variants * (n_trials + 6 * n_test + 4 * n_conditions)


def bytes_per_patch_complex_svd(n_rows: int, n_cols: int) -> int:
    """One complex64 patch through SVD, shrinkage and rebuild (``complex_me/unmix.py``)."""
    k = min(n_rows, n_cols)
    return 8 * (2 * n_rows * n_cols + 2 * n_rows * k + n_cols * k)


def bytes_per_column_flow_posterior(
    n_samples: int, hidden_dim: int, context_dim: int, param_dim: int
) -> int:
    """Posterior sampling through a coupling flow: every sample is a network row."""
    return 4 * n_samples * (2 * hidden_dim + context_dim + 5 * param_dim)


def bytes_per_voxel_blindspot(n_timepoints: int, hidden_channels: int, n_blocks: int) -> int:
    """One training step of the blind-spot denoiser: activations kept for backward."""
    return 4 * n_timepoints * hidden_channels * (28 + 17 * n_blocks)


def bytes_per_voxel_segment_apply(n_channels: int, n_gaussians: int, n_tissues: int) -> int:
    """Full-resolution posterior pass of the tissue segmentation, float32 bytes.

    Coordinates, warp and bias take ~22 values; on top sits either the resampled
    prior or the Gaussian likelihood's per-channel work, whichever is larger.
    """
    likelihood = (3 * n_channels + 1) * n_gaussians + n_tissues
    return 4 * (22 + max(6 * n_tissues, likelihood))


def estimate_chunk_size(
    n_voxels: int,
    n_timepoints: int,
    n_regressors: int,
    device: torch.device,
    operation: str = "glm",
    min_chunk_size: int | None = None,
    max_chunk_size: int | None = None,
    safety_factor: float | None = None,
    use_double: bool = False,
    n_fractions: int = 100,
    n_trials: int = 1,
    n_designs: int = 1,
    n_runs: int = 1,
    n_splits: int = 1,
    verbose: bool = False,
    empty_cache: bool = True,
    bytes_per_item: int | None = None,
) -> int:
    """
    Estimate optimal chunk size for memory-efficient processing.

    This is the unified chunk size estimator for all fastfuncstuff operations.
    Automatically uses appropriate defaults for CPU (aggressive) vs GPU (conservative).

    Parameters
    ----------
    n_voxels : int
        Total number of voxels to process
    n_timepoints : int
        Number of timepoints in design
    n_regressors : int
        Number of regressors in design matrix
    device : torch.device
        Target compute device
    operation : str, default="glm"
        Type of operation: "glm", "xval", "ridge", "denoise", "arma", "prf"
    min_chunk_size : int, optional
        Minimum chunk size. Default: from config (1000)
    max_chunk_size : int, optional
        Maximum chunk size. Default: 90000 for GPU, 1000000 for CPU
    safety_factor : float, optional
        Fraction of available memory to use. Default: 0.5 GPU, 0.75 CPU
    use_double : bool, default=False
        If True, account for float64 (2x memory)
    verbose : bool, default=False
        Print chunk size estimation details
    empty_cache : bool, default=True
        Passed to :func:`get_available_memory`. Pass False when planning
        inside a loop: a flush there is a device sync per iteration and hands
        back blocks the caching allocator is about to reuse anyway.
    bytes_per_item : int, optional
        Per-voxel float32 bytes from a ``bytes_per_*`` model, used in place of the
        one ``operation`` selects. For work no operation name describes.

    Returns
    -------
    int
        Optimal chunk size (number of voxels)

    Notes
    -----
    CPU vs GPU behavior:
    - CPU: Aggressive! Uses 75% of available RAM by default. Data is already
      in RAM, so chunking is for computation efficiency, not memory limits.
    - GPU: Conservative! Uses 50% of VRAM by default. We stream chunks from
      CPU to GPU, so careful chunking prevents OOM errors.

    The chunk size is determined by:
    1. Per-voxel memory requirement for the operation
    2. Available device memory (from config)
    3. Min/max bounds to ensure reasonable chunks

    Examples
    --------
    >>> chunk_size = estimate_chunk_size(
    ...     n_voxels=50000,
    ...     n_timepoints=200,
    ...     n_regressors=10,
    ...     device=torch.device("cuda"),
    ...     operation="xval",
    ... )

    Customize for aggressive GPU usage:
    >>> from fastfuncstuff.memory import MemoryConfig, set_memory_config
    >>> config = MemoryConfig(gpu_safety_factor=0.7)
    >>> set_memory_config(config)
    """
    config = get_memory_config()

    # Set defaults from config
    if min_chunk_size is None:
        min_chunk_size = min(config.min_chunk_size, n_voxels)

    if max_chunk_size is None:
        if device.type == "cuda":
            max_chunk_size = min(config.max_chunk_size_gpu, n_voxels)
        else:
            max_chunk_size = min(config.max_chunk_size_cpu, n_voxels)

    # Get per-voxel memory requirement
    operation = operation.lower()
    if bytes_per_item is not None:
        bytes_per_voxel = bytes_per_item
    elif operation == "glm":
        bytes_per_voxel = bytes_per_voxel_glm(n_timepoints, n_regressors)
    elif operation == "xval":
        bytes_per_voxel = bytes_per_voxel_xval(n_timepoints, n_regressors)
    elif operation == "hrf_xval":
        bytes_per_voxel = bytes_per_voxel_hrf_xval(
            n_timepoints, n_regressors, n_designs, n_runs=n_runs, n_splits=n_splits
        )
    elif operation == "ridge":
        bytes_per_voxel = bytes_per_voxel_ridge(
            n_timepoints,
            n_regressors,
            n_fractions=n_fractions,
        )
    elif operation == "cross_run_combos":
        bytes_per_voxel = bytes_per_voxel_cross_run_combos(
            n_timepoints_run=n_timepoints,
            n_other_runs=max(1, n_trials),
            n_combos=max(1, n_designs),
            n_conditions=n_regressors,
        )
    elif operation == "l1_detrend":
        bytes_per_voxel = bytes_per_voxel_l1_detrend(n_timepoints, n_regressors)
    elif operation == "denoise":
        bytes_per_voxel = bytes_per_voxel_denoise(n_timepoints, n_regressors)
    elif operation == "ica_varnorm":
        bytes_per_voxel = bytes_per_voxel_ica_varnorm(n_timepoints)
    elif operation == "warp_gram":
        # n_regressors carries the retained component count (the loadings pass).
        bytes_per_voxel = bytes_per_voxel_warp_gram(n_timepoints, n_regressors)
    elif operation == "vb_block_trace":
        bytes_per_voxel = bytes_per_bin_vb_block_trace(n_timepoints, n_trials, n_regressors)
    elif operation == "prf_grid":
        bytes_per_voxel = bytes_per_candidate_prf_grid(n_timepoints, n_regressors, n_trials)
    elif operation == "prf":
        # n_regressors carries the aperture pixel count, which is what the pRF
        # refinement actually scales with (see bytes_per_voxel_prf).
        bytes_per_voxel = bytes_per_voxel_prf(n_timepoints, n_regressors)
    elif operation == "arma":
        bytes_per_voxel = bytes_per_voxel_arma(n_timepoints, n_regressors)
    elif operation == "paired_corr":
        # n_trials carries the dataset count (the lss precedent for an
        # operation-specific multiplicity).
        bytes_per_voxel = bytes_per_voxel_paired_corr(n_timepoints, max(2, n_trials))
    elif operation == "laminar_dynamic":
        bytes_per_voxel = bytes_per_unit_laminar_dynamic(
            n_timepoints, n_regressors, n_runs, n_designs
        )
    elif operation == "laminar_design_cv":
        bytes_per_voxel = bytes_per_unit_laminar_design_cv(
            n_timepoints, n_regressors, n_runs, n_designs
        )
    elif operation == "laminar_voxel_gain":
        bytes_per_voxel = bytes_per_voxel_laminar_voxel_gain(n_timepoints, n_regressors, n_designs)
    elif operation == "lag_bank":
        bytes_per_voxel = bytes_per_voxel_lag_bank(n_timepoints, n_regressors, max(1, n_designs))
    elif operation == "phasereg":
        # n_trials > 1 flags the data-driven SGF search (phase_filter="explore").
        bytes_per_voxel = bytes_per_voxel_phasereg(n_timepoints, explore=n_trials > 1)
    elif operation == "arma_search":
        bytes_per_voxel = bytes_per_voxel_arma_search(n_timepoints, n_regressors)
    elif operation == "arma_dsort":
        # n_trials carries the dsort regressor count q (per the lss precedent of
        # overloading n_trials for an operation-specific multiplicity).
        bytes_per_voxel = bytes_per_voxel_arma_dsort(n_timepoints, n_regressors, n_dsort=n_trials)
    elif operation == "arma_gls":
        # n_trials > 1 flags GLT contrasts (per-voxel beta covariance), per the
        # phasereg precedent of overloading n_trials as a flag.
        bytes_per_voxel = bytes_per_voxel_arma_gls(
            n_timepoints, n_regressors, has_glts=n_trials > 1
        )
    elif operation == "single_trial_pc_cv":
        # All PC counts share a voxel batch. Allow for the host beta stack,
        # its normalized copy, device upload, squared betas and fold gathers.
        # SSE also accumulates sums and squares on a dense run x condition grid.
        # n_regressors counts conditions, n_designs counts candidate PC counts.
        bytes_per_voxel = bytes_per_voxel_glm(n_timepoints, n_trials)
        bytes_per_voxel += 4 * n_designs * (8 * n_trials + 4 * n_runs * n_regressors)
    elif operation == "ridge_cv":
        # n_splits == n_runs flags folds that partition the series (LORO).
        bytes_per_voxel = bytes_per_voxel_ridge_cv(
            n_timepoints, n_regressors, n_fractions, folds_partition=n_splits == n_runs > 1
        )
    elif operation == "slicetime":
        bytes_per_voxel = bytes_per_row_slicetime(n_timepoints)
    elif operation == "lss":
        bytes_per_voxel = bytes_per_voxel_lss(
            n_timepoints,
            n_regressors,
            n_trials=n_trials,
        )
    else:
        bytes_per_voxel = bytes_per_voxel_glm(n_timepoints, n_regressors)

    # Adjust for double precision
    if use_double:
        bytes_per_voxel = int(bytes_per_voxel * config.double_precision_multiplier)

    # Get available memory (uses config defaults if safety_factor is None)
    available_bytes = get_available_memory(device, safety_factor, empty_cache=empty_cache)
    if operation == "single_trial_pc_cv" and device.type == "cuda":
        # The pinned beta stack and normalized copy live in host RAM.
        available_bytes = min(available_bytes, get_available_memory(torch.device("cpu")))

    # Estimate chunk size based on memory
    if bytes_per_voxel > 0:
        estimated_chunk = available_bytes // bytes_per_voxel
    else:
        estimated_chunk = max_chunk_size

    chunk_size = _bounded_chunk(
        estimated_chunk, min_chunk_size, max_chunk_size, bytes_per_voxel, device
    )

    # Sanity check: don't exceed total voxels
    chunk_size = min(chunk_size, n_voxels)

    if verbose:
        memory_per_chunk_mb = (chunk_size * bytes_per_voxel) / (1024**2)
        available_mb = available_bytes / (1024**2)
        effective_safety = (
            safety_factor
            if safety_factor
            else (config.gpu_safety_factor if device.type == "cuda" else config.cpu_safety_factor)
        )
        print("\n  Chunk size estimation:")
        print(f"    Operation: {operation}")
        print(f"    Device: {device}")
        print(f"    Per-voxel memory: {bytes_per_voxel:,} bytes")
        print(f"    Available memory: {available_mb:.1f} MB (safety={effective_safety})")
        print(f"    Chunk size: {chunk_size:,} voxels")
        print(f"    Memory per chunk: {memory_per_chunk_mb:.1f} MB")
        print(f"    Number of chunks: {(n_voxels + chunk_size - 1) // chunk_size}")

    return chunk_size


def estimate_keep_on_cpu(
    n_voxels: int,
    n_timepoints_total: int,
    device: torch.device,
    force_cpu: bool = False,
    data_threshold_gb: float = DEFAULT_CPU_MEMORY_THRESHOLD_GB,
    gpu_safety_fraction: float | None = None,
    working_copies: float = 0.0,
) -> bool:
    """
    Estimate whether to keep data on CPU based on dataset size.

    This is a convenience wrapper that was previously duplicated in CLI files.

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
    data_threshold_gb : float, default=4.0
        Size threshold in GB for GPU memory
    gpu_safety_fraction : float, optional
        Fraction of free GPU memory the resident dataset *and* its declared
        working copies may occupy together. Defaults to the memory config's
        ``gpu_safety_factor`` (0.5, overridable with ``FFS_GPU_SAFETY_FACTOR``),
        so one knob governs both this gate and chunk sizing.
    working_copies : float, default=0.0
        Extra full-size copies of the dataset the caller needs resident beside
        it, as a multiple of the data size. The gate is otherwise blind to them:
        it used to pass a dataset that fit on its own and then OOM on the very
        next step, because a whole-dataset ``nan_to_num`` or boolean mask is
        another copy the budget never saw. Declare what the hot path actually
        holds; chunked work that goes through :func:`estimate_chunk_size` needs
        nothing here.

    Returns
    -------
    keep_on_cpu : bool
        True if data should be kept on CPU, False if direct GPU loading is safe
    """
    data_size_gb = (n_voxels * n_timepoints_total * 4) / (1024**3) * (1.0 + working_copies)
    if gpu_safety_fraction is None:
        gpu_safety_fraction = get_memory_config().gpu_safety_factor

    if force_cpu:
        return True
    elif device.type == "cuda":
        # Ask the driver, not ``total - reserved``: the latter counts VRAM that
        # OTHER processes hold as ours to spend, so on a shared card it routes
        # a dataset onto the GPU that does not fit beside the neighbour. Every
        # other sizing path in this module already goes through
        # get_available_memory; this gate was the last hand-rolled one.
        try:
            free_mem = get_available_memory(device, safety_factor=1.0, empty_cache=False) / (
                1024**3
            )
            return data_size_gb > free_mem * gpu_safety_fraction
        except Exception:
            return data_size_gb > data_threshold_gb
    else:
        # CPU or MPS - use threshold
        return data_size_gb > data_threshold_gb


class VRAMDebugger:
    """
    Context manager that records peak GPU allocation during chunk processing
    and compares it to the memory module's prediction.

    The peak is the allocator's own high-water mark
    (``torch.cuda.reset_peak_memory_stats`` / ``max_memory_allocated``), read once
    at exit.  A background sampling thread used to do this and was wrong in the
    one way that matters: on a tight GPU loop it got a single sample in 4.7 s, so
    the report said "0.00x, very conservative" about a stage whose true peak was
    gigabytes.  The allocator counter cannot miss a peak, and costs nothing while
    the loop runs.

    Parameters
    ----------
    device : torch.device
        CUDA device to monitor.
    predicted_peak_bytes : int
        Expected peak allocation for one chunk.  Take it from the same function
        the planner sized the chunk with, or the ratio compares two models.
    operation : str
        Label for the report header (e.g. ``"glm"``, ``"xval"``).
    chunk_size : int
        Chunk size used, for reporting.

    Examples
    --------
    As a context manager around the chunk loop::

        predicted = chunk_size * bytes_per_voxel_glm(n_tp, n_reg)
        with VRAMDebugger(device, predicted, operation="glm", chunk_size=chunk_size):
            for start in range(0, n_voxels, chunk_size):
                chunk = data[start : start + chunk_size].to(device)
                results[start : start + chunk_size] = fit_glm_chunk(chunk, design).cpu()

    Or use ``make_vram_debugger()`` so the same code path is a no-op when
    debug mode is off.
    """

    def __init__(
        self,
        device: torch.device,
        predicted_peak_bytes: int,
        operation: str = "unknown",
        chunk_size: int = 0,
    ) -> None:
        if device.type != "cuda":
            raise ValueError("VRAMDebugger only supports CUDA devices")
        self.device = device
        self.predicted_peak_bytes = predicted_peak_bytes
        self.operation = operation
        self.chunk_size = chunk_size
        self._baseline: int = 0
        self._peak: int = 0

    def start(self) -> None:
        """Flush pending GPU work, snapshot the baseline, reset the peak counter."""
        torch.cuda.synchronize(self.device)  # flush queued ops so baseline is clean
        self._baseline = torch.cuda.memory_allocated(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        self._peak = self._baseline

    def stop(self) -> dict[str, float]:
        """Read the allocator's peak and print the comparison report."""
        torch.cuda.synchronize(self.device)
        self._peak = max(self._baseline, torch.cuda.max_memory_allocated(self.device))
        return self.report()

    def report(self) -> dict[str, float]:
        """Print comparison and return a stats dict."""
        _gb = 1024**3
        net_peak = self._peak - self._baseline
        predicted = self.predicted_peak_bytes
        ratio = net_peak / predicted if predicted > 0 else float("nan")

        if ratio < 0.5:
            verdict = "VERY CONSERVATIVE — model over-predicted >2x; chunk size could be larger"
        elif ratio < 0.8:
            verdict = "conservative — safely under-utilized"
        elif ratio <= 1.05:
            verdict = "accurate — model matched reality"
        elif ratio <= 1.25:
            verdict = "TIGHT — model under-predicted; within 25%, watch for OOM on other hardware"
        else:
            verdict = "UNDER-PREDICTED — actual exceeded model; OOM risk was real"

        print(f"\n[VRAM DEBUG] operation={self.operation}  chunk_size={self.chunk_size:,}")
        print(f"  Baseline (pre-loop):    {self._baseline / _gb:.3f} GB")
        print(f"  Peak (during loop):     {self._peak / _gb:.3f} GB")
        print(f"  Net delta:              {net_peak / _gb:.3f} GB")
        print(f"  Model predicted:        {predicted / _gb:.3f} GB")
        print(f"  Ratio actual/predicted: {ratio:.2f}x  →  {verdict}")

        return {
            "baseline_gb": self._baseline / _gb,
            "peak_gb": self._peak / _gb,
            "net_peak_gb": net_peak / _gb,
            "predicted_gb": predicted / _gb,
            "ratio": ratio,
        }

    def __enter__(self) -> VRAMDebugger:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


def make_vram_debugger(
    device: torch.device,
    predicted_peak_bytes: int,
    operation: str = "unknown",
    chunk_size: int = 0,
    enabled: bool | None = None,
) -> VRAMDebugger | contextlib.AbstractContextManager[None]:
    """
    Return a :class:`VRAMDebugger` when debug mode is active, otherwise a
    no-op context manager.  Use this so a single code path handles both modes.

    Parameters
    ----------
    device : torch.device
    predicted_peak_bytes : int
        Predicted peak bytes for one chunk (``chunk_size × bytes_per_voxel``).
    operation : str
        Label for the report.
    chunk_size : int
        Chunk size, for the report.
    enabled : bool, optional
        If ``None``, checks the ``FFS_DEBUG_VRAM`` environment variable
        (any non-empty value other than ``"0"``, ``"false"``, or ``"no"``
        activates it).  Pass ``True`` / ``False`` to override.
    Returns
    -------
    context manager
        Wrap your chunk loop with ``with make_vram_debugger(...): ...``.

    Examples
    --------
    In a CLI that accepts ``-debug``::

        dbg = make_vram_debugger(
            device, chunk_size * bytes_per_voxel_glm(n_tp, n_reg),
            operation="glm", chunk_size=chunk_size,
            enabled=args.debug,
        )
        with dbg:
            for start in range(0, n_voxels, chunk_size):
                ...

    Via environment variable (no code change needed)::

        FFS_DEBUG_VRAM=1 ffs_ridge -input data.nii.gz ...
    """
    if enabled is None:
        raw = os.environ.get("FFS_DEBUG_VRAM", "0").strip().lower()
        enabled = raw not in ("", "0", "false", "no")

    if enabled and device.type == "cuda":
        return VRAMDebugger(device, predicted_peak_bytes, operation, chunk_size)
    return contextlib.nullcontext()
