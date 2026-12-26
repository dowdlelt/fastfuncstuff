"""Dense linear algebra that runs where :data:`utils._MPS_CPU_OPS` says it should.

Use these instead of the ``torch.linalg`` solvers. Off Metal each one is the torch
function behind a single device check. On Metal the matrices go to the CPU and the
answer comes back, because at every shape in ``scripts/bench_mps_policy.py`` the CPU
wins, by 800x for a (300,12) QR and 200x for a batched triangular solve, and a batched
SVD does not run at all. Batched ``eigh`` is the one that stays, at 3x.

A call site cannot know which of those it is in, so this is enforced rather than
remembered: ``tests/test_mps_cast_order.py`` forbids the bare torch names. Norms and
``matrix_exp`` are not here; they are elementwise work Metal is good at.

On the CPU a *batched* call is also dealt across threads here. ATen runs batched
LAPACK work -- every factorisation and solve in this module -- largely one matrix at
a time, whatever ``torch.set_num_threads`` says: on six cores a batched solve ran
1.5x its one-thread speed and a batched ``eigh`` 0.6x, against 6.4x and 3.4x once
the batch was split over six Python threads (ATen drops the GIL inside the call).
Lanes run MKL single-threaded (otherwise each opens its own OpenMP team and a
six-thread job ran 36), so a split call is bit-identical to the *one-thread*
native call. Against multi-threaded native it is too for small matrices; from
k ~ 64, where MKL threads inside a single matrix, the two differ at ~1e-15
relative -- the same as changing the thread count. See :func:`_cpu_batch_split`;
``scripts/bench_cpu_host.py`` measures the gap on a host.
"""

from __future__ import annotations

import math
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from itertools import pairwise

import torch

from fastfuncstuff.utils import cpu_if_mps, linalg_lstsq

# Below this much work (batch x k^3) the pool's dispatch costs more than the
# threads save; measured break-evens on a 6-core Xeon, float64, k = 3..100. The
# iterative decompositions win early (eigh/svd/lstsq 1.5-2x at 5e5, 4-5x by
# 1e7). Solves and Cholesky are a few k^3/3 flops per matrix and ATen already
# threads some of them, so they need 3e7 to come out ahead, 1.5-4x past it.
_SPLIT_MIN_WORK = {
    "eigh_batched": 5e5,
    "eigh_batched_large": 5e5,
    "svd_batched": 5e5,
    "pinv": 5e5,
    "lstsq": 5e5,
    "qr": 1e7,
}
_SPLIT_MIN_WORK_DEFAULT = 3e7
# torch 2.14.1's CPU batched LU (getrf: solve, inv, det, lu_*) hangs, after MKL
# prints "Parameter 6 was incorrect on entry to DLASWP", once k > 128 and more
# than one thread runs -- even for a batch of two, float32 or float64. Unbatched
# getrf does not, so those calls always loop one matrix at a time in a lane.
_LU_OPS = {"solve", "inv", "det", "lu"}
_LU_HANG_K = 128
# torch.unique(dim=0) is not a per-matrix op: splitting it would dedupe per chunk.
_NEVER_SPLIT = {"unique_rows"}
# Each lane must get a few matrices, or the split is all overhead.
_MIN_PER_LANE = 4
# A call that runs natively below this much work (batch x m x n x min(m, n)) runs on
# one thread, so its bits do not move with the thread count: MKL threading inside
# even a (146, 5) SVD changed them (GitHub issue #3), and ffs_ica's (240, 240) eigh
# moved its components (bench sweep 12-04). Threads buy little here: eigh 240^2
# 19 vs 8 ms on 1 vs 4 threads, 1000^2 0.20 vs 0.12 s, 1769^2 1.5 vs 1.65 s. Above
# it they do (a 100000 x 240 SVD 2.8 vs 1.4 s), and such calls are left threaded.
_ONE_THREAD_MAX_WORK = 1e9

# cuSOLVER's batched SVD is a batched Jacobi only while both sides are <= 32;
# past that torch loops one gesvd per matrix at 0.4-1 ms each, whatever the
# size, and float64 is 5-10x worse again on a consumer card. Measured on an RTX
# 5070 Ti against a 6-core CPU through _cpu_batch_split, copies both ways
# included (scripts/bench_gpu_host.py has the batched rows):
#   float32 (512,33,33) 330 ms vs 29; (512,100,40) 485 vs 72; (2000,60,30) 1025
#   vs 114; (4,400,200) a tie at 16M work; (4,1000,300) CUDA 1.6x at 90M
#   float64 CPU 3-40x ahead at every size up to (4,2000,300)
# so a batched SVD (and pinv, which is one) leaves CUDA below the f32 tie and
# always in float64. Unbatched SVD is not routed: it loses only below ~1M work,
# by about a millisecond.
_CUDA_JACOBI_MAX = 32
_CUDA_SVD_CPU_BELOW_F32 = 16e6
_CUDA_SVD_OPS = {"svd_batched", "pinv"}

_lane_thread_setters: list | None = None


def _loaded_library_paths() -> str:
    """Paths of the shared libraries in this process, one per line.

    ``/proc/self/maps`` on Linux; dyld's image list on macOS, which has no /proc. Without
    the macOS branch the OpenMP setter was never found there, so every one-thread
    "stable" reduction quietly ran on all threads and moved with the count: ffs_segment's
    warp CG step size (a sum over a (52, 71, 71, 3) field) gave 4 answers at 1-10 threads
    on an M4 Max (12-06), and the tissue maps 7.
    """
    try:
        with open("/proc/self/maps") as fh:
            return fh.read()
    except OSError:
        pass
    if sys.platform != "darwin":
        return ""
    import ctypes

    try:
        dyld = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        dyld._dyld_image_count.restype = ctypes.c_uint32
        dyld._dyld_get_image_name.restype = ctypes.c_char_p
        dyld._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        names = (dyld._dyld_get_image_name(i) for i in range(dyld._dyld_image_count()))
        return "\n".join(n.decode() for n in names if n)
    except (OSError, AttributeError):
        return ""


def _thread_local_setters() -> list:
    """Per-thread thread-count setters for the OpenMP runtime and MKL torch loaded.

    ``torch.set_num_threads`` is process-wide, so a lane cannot use it without
    shrinking every other caller. But OpenMP's ``nthreads-var`` and MKL's
    ``mkl_set_num_threads_local`` belong to the calling thread. Found by path
    among the loaded libraries (:func:`_loaded_library_paths`) so it is the copy
    torch actually uses.
    """
    global _lane_thread_setters
    if _lane_thread_setters is not None:
        return _lane_thread_setters
    import ctypes
    import re

    setters = []
    maps = _loaded_library_paths()
    for path in sorted(
        set(re.findall(r"(/\S*lib(?:gomp|iomp5|omp)[\w.-]*\.(?:so[\w.]*|dylib))", maps))
    ):
        try:
            setters.append(
                ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LAZY).omp_set_num_threads
            )
        except (OSError, AttributeError):
            pass
    for path in sorted(
        set(re.findall(r"(/\S*lib(?:torch_cpu|mkl_rt|mkl_core)[\w.-]*\.(?:so[\w.]*|dylib))", maps))
    ):
        try:
            # The C entry point; lowercase mkl_set_num_threads_local is the
            # Fortran binding, which takes a pointer and segfaults on an int.
            setters.append(
                ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LAZY).MKL_Set_Num_Threads_Local
            )
        except (OSError, AttributeError):
            pass
    _lane_thread_setters = setters
    return setters


def _init_lane() -> None:
    """Make a pool thread a single-threaded lane, for good.

    Without this every lane's ATen/MKL call opened its own OpenMP team: six lanes
    on six cores peaked at 36 running threads and 8.8 CPUs of time -- harmless on
    an idle desktop, but under a container CPU quota it is the over-subscription
    that freezes the whole process each period.

    ATen sets each thread's OpenMP and MKL counts to the global one on that
    thread's first parallel op (``lazy_init_num_threads``), which would undo the
    1 below the moment a lane did any work. ``get_num_threads`` runs that init,
    so call it first (the C entry point, which a test's monkeypatch cannot hide).
    """
    _in_lane.active = True
    torch._C.get_num_threads()
    for set_threads in _thread_local_setters():
        set_threads(1)


_pool: ThreadPoolExecutor | None = None
_pool_key: tuple[int, int] | None = None
_pool_lock = threading.Lock()
_in_lane = threading.local()


def _lane_pool(lanes: int) -> ThreadPoolExecutor:
    """One pool per (process, lane count). A forked child inherits the pool object
    but not its threads, so it builds its own rather than queue work to nobody."""
    global _pool, _pool_key
    key = (os.getpid(), lanes)
    with _pool_lock:
        if _pool_key != key:
            if _pool is not None and _pool_key is not None and _pool_key[0] == key[0]:
                _pool.shutdown(wait=False)
            _pool = ThreadPoolExecutor(
                lanes, thread_name_prefix="ffs-linalg", initializer=_init_lane
            )
            _pool_key = key
        assert _pool is not None
        return _pool


def close_lanes() -> None:
    """End the lane threads. The next batch starts new ones."""
    global _pool, _pool_key
    with _pool_lock:
        pool, key = _pool, _pool_key
        _pool = _pool_key = None
    if pool is not None and key is not None and key[0] == os.getpid():
        pool.shutdown(wait=True)


@contextmanager
def _modes(inference: bool, grad: bool):
    with torch.inference_mode(inference), torch.enable_grad() if grad else torch.no_grad():
        yield


def map_lanes(fn, items: list) -> list:
    """``[fn(x) for x in items]`` over the lane pool, each call on one single-threaded lane.
    For work whose data only stays in a core's cache when one core sees it through."""
    lanes = torch.get_num_threads()
    if lanes < 2 or len(items) < 2 or getattr(_in_lane, "active", False):
        return [fn(x) for x in items]
    inference, grad = torch.is_inference_mode_enabled(), torch.is_grad_enabled()

    def lane(x):
        with _modes(inference, grad):
            return fn(x)

    return list(_lane_pool(lanes).map(lane, items))


def _stack_like(items: list):
    """``torch.stack`` that keeps LAPACK's column-major matrices column-major (see _gather)."""
    first = items[0]
    if first.ndim >= 2 and first.mT.is_contiguous() and not first.is_contiguous():
        return torch.stack([t.mT for t in items]).mT
    return torch.stack(items)


def _gather(parts: list, bounds: list[int], batch: torch.Size, pool: ThreadPoolExecutor, modes):
    """Reassemble the lanes' results in batch order, copied by the lanes themselves.

    Not ``torch.cat`` on the calling thread: that opens an OpenMP region there,
    and libgomp then spins the caller's idle team for ~10 ms -- across a stream
    of short calls it held CPU/wall at 8.8 on a six-thread budget, against 5.3
    when the lanes do the copy (they are single-threaded, so no team wakes).
    """
    single = isinstance(parts[0], torch.Tensor)
    rows = [[p] if single else list(p) for p in parts]
    n = bounds[-1]
    outs: list = []
    filled: list[bool] = []
    for j in range(len(rows[0])):
        items = [r[j] for r in rows]
        first = items[0]
        if not isinstance(first, torch.Tensor):
            outs.append(first)
            filled.append(False)
        elif any(t.numel() == 0 for t in items):
            # lstsq leaves residuals / singular values empty unless its driver and
            # every matrix qualify; a chunk that didn't qualify empties them all.
            outs.append(first if all(t.numel() == 0 for t in items) else first.new_empty(0))
            filled.append(False)
        elif first.ndim >= 3 and first.mT.is_contiguous() and not first.is_contiguous():
            # LAPACK's column-major layout, as the unsplit call returns it: a GEMM on
            # a row-major copy takes another kernel, and other bits (issue #3).
            outs.append(first.new_empty((n, *first.shape[1:-2], *first.shape[:-3:-1])).mT)
            filled.append(True)
        else:
            outs.append(first.new_empty((n, *first.shape[1:])))
            filled.append(True)

    def copy(i: int) -> None:
        with modes():
            for j, out in enumerate(outs):
                if filled[j]:
                    out[bounds[i] : bounds[i + 1]].copy_(rows[i][j])

    list(pool.map(copy, range(len(parts))))
    outs = [o.reshape(*batch, *o.shape[1:]) if f else o for o, f in zip(outs, filled, strict=True)]
    # torch's return_types are structseqs: they take one sequence, not *args.
    return outs[0] if single else type(parts[0])(outs)


def _cpu_batch_split(op: str, fn, args: tuple, kwargs: dict):
    """``fn(*args, **kwargs)`` with the batch dealt across ``torch.get_num_threads()``
    lanes, or ``None`` when the call should simply run as it is.

    It declines whenever splitting could change anything but the speed: while
    tracing, under autograd, inside one of its own lanes (no nested pool), with a
    tensor keyword argument, or when an operand broadcasts in a way the split
    cannot mirror. An unbatched operand -- a single right-hand side against a batch
    of matrices -- is shared by every lane. If a lane raises (a singular matrix),
    the whole call is redone unsplit so the error names the caller's batch index.

    Batched LU past ``_LU_HANG_K`` always goes through the lanes, whatever the
    batch size, threshold or ``FFS_LINALG_SPLIT``: there it is the hang guard,
    not an optimisation.
    """
    if op in _NEVER_SPLIT:
        return None
    if getattr(_in_lane, "active", False) or torch.compiler.is_compiling():
        return None
    lanes = torch.get_num_threads()
    if lanes < 2:
        return None
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    if not tensors or any(isinstance(v, torch.Tensor) for v in kwargs.values()):
        return None
    if any(t.requires_grad for t in tensors) and torch.is_grad_enabled():
        return None
    primary = max(tensors, key=lambda t: t.ndim)
    if primary.ndim < 3:
        return None
    batch = primary.shape[:-2]
    nb = len(batch)
    n = math.prod(batch)
    k = max(primary.shape[-2:])
    lu_guard = op in _LU_OPS and k > _LU_HANG_K
    if lu_guard:
        # One lane, looping: concurrent large-k getrf from several lanes is safe
        # but contends inside MKL -- 96 x (200,200) took 1.48 s over six lanes
        # against 0.042 s in one (0.026 s for single-threaded native).
        lanes = 1
    else:
        if os.environ.get("FFS_LINALG_SPLIT", "1") == "0":
            return None
        lanes = min(lanes, n // _MIN_PER_LANE)
        if lanes < 2 or n * k**3 < _SPLIT_MIN_WORK.get(op, _SPLIT_MIN_WORK_DEFAULT):
            return None

    flat: list = []
    for a in args:
        if not isinstance(a, torch.Tensor):
            flat.append((False, a))
        elif a.shape[:nb] == batch and (
            a.ndim == primary.ndim or (a.ndim == primary.ndim - 1 and a.shape == primary.shape[:-1])
        ):
            flat.append((True, a.reshape(n, *a.shape[nb:])))
        elif a.ndim == primary.ndim:
            # Broadcast batch dims, e.g. one right-hand side per row of a grid.
            try:
                flat.append((True, a.expand(*batch, *a.shape[nb:]).reshape(n, *a.shape[nb:])))
            except RuntimeError:
                return None  # torch itself will raise the shape error
        elif a.ndim <= 2:
            flat.append((False, a))
        else:
            return None

    # Grad and inference mode are thread-local: carry the caller's into the lanes.
    inference, grad = torch.is_inference_mode_enabled(), torch.is_grad_enabled()

    def modes():
        return _modes(inference, grad)

    def lane(job):
        offset, chunk = job
        with modes():
            if not lu_guard:
                return fn(*chunk, **kwargs)
            # One matrix per call: ATen's *batched* LU is the path that hangs.
            m = next(c.shape[0] for (split, _), c in zip(flat, chunk, strict=True) if split)
            outs = []
            for i in range(m):
                one = [c[i] if split else c for (split, _), c in zip(flat, chunk, strict=True)]
                try:
                    outs.append(fn(*one, **kwargs))
                except RuntimeError as exc:
                    raise type(exc)(f"(Batch element {offset + i}): {exc}") from exc
            if isinstance(outs[0], torch.Tensor):
                return _stack_like(outs)
            return type(outs[0])([_stack_like(list(col)) for col in zip(*outs, strict=True)])

    bounds = [round(i * n / lanes) for i in range(lanes + 1)]
    jobs = [(lo, [a[lo:hi] if split else a for split, a in flat]) for lo, hi in pairwise(bounds)]
    pool = _lane_pool(torch.get_num_threads())
    try:
        parts = list(pool.map(lane, jobs))
    except RuntimeError:
        if lu_guard:  # already names the caller's batch index; a batched redo could hang
            raise
        return None  # redone unsplit by the caller, so the error names its batch index
    with modes():
        return _gather(parts, bounds, batch, pool, modes)


def cuda_svd_belongs_on_cpu(op: str, a, kwargs: dict | None = None) -> bool:
    """Whether a batched SVD-family call on CUDA is faster on the CPU (see ``_CUDA_JACOBI_MAX``)."""
    if op not in _CUDA_SVD_OPS or not isinstance(a, torch.Tensor) or a.device.type != "cuda":
        return False
    if (kwargs or {}).get("hermitian"):  # pinv(hermitian=True) is an eigh
        return False
    if a.ndim < 3 or math.prod(a.shape[:-2]) < 2 or torch.compiler.is_compiling():
        return False
    m, n = a.shape[-2:]
    if max(m, n) <= _CUDA_JACOBI_MAX:
        return False
    if a.dtype in (torch.float64, torch.complex128):
        return True
    return m * n * min(m, n) < _CUDA_SVD_CPU_BELOW_F32


def _cpu_native(fn, args, kwargs: dict):
    """An unsplit CPU call: on one thread when small (``_ONE_THREAD_MAX_WORK``)."""
    work = 0.0
    for a in (*args, *kwargs.values()):
        if isinstance(a, torch.Tensor) and a.ndim >= 2:
            m, n = a.shape[-2:]
            work = max(work, math.prod(a.shape[:-2]) * m * n * min(m, n))
    if work > _ONE_THREAD_MAX_WORK or torch.compiler.is_compiling():
        return fn(*args, **kwargs)
    with _blas_one_thread():
        return fn(*args, **kwargs)


def _routed(op: str, fn, *args, **kwargs):
    """``fn(*args, **kwargs)`` on the device *op* belongs on, returned to the input's."""
    devices = [a.device for a in (*args, *kwargs.values()) if isinstance(a, torch.Tensor)]
    # Not just the first: on a Mac a float64-only helper hands back a CPU tensor, so
    # solve(b_cpu, L_mps) is a normal thing to arrive here, and Metal is where it goes home to.
    home = next((d for d in devices if d.type == "mps"), devices[0])
    work = cpu_if_mps(home, op)
    if work == home and args and cuda_svd_belongs_on_cpu(op, args[0], kwargs):
        work = torch.device("cpu")
    if work == home:
        if home.type == "cpu":
            split = _cpu_batch_split(op, fn, args, kwargs)
            if split is not None:
                return split
            return _cpu_native(fn, args, kwargs)
        return fn(*args, **kwargs)
    moved = [a.to(work) if isinstance(a, torch.Tensor) else a for a in args]
    named = {k: v.to(work) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}
    result = _cpu_batch_split(op, fn, tuple(moved), named) if work.type == "cpu" else None
    if result is None:
        result = _cpu_native(fn, moved, named) if work.type == "cpu" else fn(*moved, **named)
    if isinstance(result, torch.Tensor):
        return result.to(home)
    # torch's return_types are structseqs: they take one sequence, not *args.
    return type(result)([x.to(home) if isinstance(x, torch.Tensor) else x for x in result])


# stable_mm cuts the output's long side into at most this many blocks, of at least
# _MM_MIN_ROWS rows: a function of the shape alone, never of the thread count.
_MM_BLOCKS = 64
_MM_MIN_ROWS = 64
_MM_KSPLIT_MIN = 8192  # one row block with an inner sum this long splits the sum instead


@contextmanager
def _blas_one_thread():
    """MKL and OpenMP single-threaded for the calling thread only (a lane already is)."""
    if getattr(_in_lane, "active", False):
        yield
        return
    # Read before lowering: under OpenMP get_num_threads is this thread's nthreads-var,
    # so reading it afterwards restored 1 and left every later op single-threaded.
    n = torch._C.get_num_threads()  # also ATen's lazy per-thread init (_init_lane)
    setters = _thread_local_setters()
    for set_threads in setters:
        set_threads(1)
    try:
        yield
    finally:
        for set_threads in setters:
            set_threads(n)


def stable_mm(a, b):
    """``a @ b`` (2-D) whose CPU result does not depend on the thread count.

    MKL splits the inner sum across threads for many shapes, not only few-row ones: 80
    of 180 float64 shapes tried moved with the thread count, up to 20000 x 5000 @
    5000 x 64 (6-core Xeon, 12-04), so betas moved with it (GitHub issue #3, the bench
    thread sweeps). Instead the output's long side is cut into blocks sized by the shape
    alone, and each block is one single-threaded GEMM, the blocks spread over the lane
    pool. Every element is then summed by the same kernel in the same order at any
    thread count. Same arithmetic, no extra precision.
    """
    if a.device.type != "cpu" or torch.compiler.is_compiling():
        return a @ b
    if b.shape[1] > a.shape[0]:  # the long side becomes the rows
        return stable_mm(b.T, a.T).T
    rows = a.shape[0]
    step = max(_MM_MIN_ROWS, -(-rows // _MM_BLOCKS))
    starts = list(range(0, rows, step))
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        with _blas_one_thread():  # out= has no autograd; same blocks, concatenated
            return torch.cat([a[i : i + step] @ b for i in starts])
    inference = torch.is_inference_mode_enabled()
    lanes = torch.get_num_threads()
    serial = lanes == 1 or getattr(_in_lane, "active", False)
    k = a.shape[1]
    if len(starts) == 1 and k >= _MM_KSPLIT_MIN:
        # Too few rows to share out (FastICA's (40, V) @ (V, 40) every iteration): cut the
        # inner sum into _MM_BLOCKS fixed chunks as one batched GEMM -- ATen hands each
        # batch member to one thread -- and add the partial products in chunk order.
        n = b.shape[1]
        step_k = k // _MM_BLOCKS
        cut = step_k * _MM_BLOCKS
        a3 = a[:, :cut].reshape(rows, _MM_BLOCKS, step_k).permute(1, 0, 2)
        parts = torch.bmm(a3, b[:cut].reshape(_MM_BLOCKS, step_k, n))
        with _blas_one_thread():
            out = parts.sum(0)
            if cut < k:
                out = out + a[:, cut:] @ b[cut:]
        return out
    out = torch.empty((rows, b.shape[1]), dtype=torch.result_type(a, b))

    def block(i: int) -> None:
        with _modes(inference, False):
            torch.matmul(a[i : i + step], b, out=out[i : i + step])

    if len(starts) == 1 or serial:
        with _blas_one_thread():
            for i in starts:
                block(i)
    else:
        list(_lane_pool(lanes).map(block, starts))
    return out


_EW_MIN_BLOCK = 1 << 15  # elements; at most _MM_BLOCKS blocks above that


def stable_elementwise(fn, *xs: torch.Tensor) -> torch.Tensor:
    """``fn(*xs)`` for an elementwise ``fn`` whose CPU result does not depend on the
    thread count.

    ATen's vectorised kernels (SLEEF ``atan2``, ``exp``, complex ``mul``/``angle``)
    finish each thread's chunk with scalar code that rounds differently, and the chunk
    ends move with the thread count: ``atan2`` of a (500, 700) array gave 6 answers over
    1-8 threads (ffs_physio slice phases, 12-05). Here the flattened inputs are cut into
    fixed blocks, each run whole on one lane, so every element takes the same path at
    any count. Lanes and the serial path are both one thread, so a block of any size is
    computed whole by one thread."""
    xs = torch.broadcast_tensors(*xs)
    if (
        xs[0].device.type != "cpu"
        or torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and any(x.requires_grad for x in xs))
    ):
        return fn(*xs)
    flat = [x.reshape(-1) for x in xs]
    n = flat[0].numel()
    step = max(_EW_MIN_BLOCK, (-(-n // _MM_BLOCKS) + 4095) // 4096 * 4096)
    starts = list(range(0, n, step))
    with _blas_one_thread():
        first = fn(*(f[:step] for f in flat))
    out = torch.empty(n, dtype=first.dtype)
    out[: first.numel()] = first
    inference = torch.is_inference_mode_enabled()

    def block(i: int) -> None:
        with _modes(inference, False):
            out[i : i + step] = fn(*(f[i : i + step] for f in flat))

    lanes = torch.get_num_threads()
    rest = starts[1:]
    if lanes == 1 or getattr(_in_lane, "active", False) or len(rest) < 2:
        with _blas_one_thread():
            for i in rest:
                block(i)
    else:
        list(_lane_pool(lanes).map(block, rest))
    return out.reshape(xs[0].shape)


def eigh_top(g: torch.Tensor, k: int, tol: float = 1e-12, max_iter: int = 300):
    """Top ``k`` eigenpairs of a symmetric PSD ``g`` (n, n), largest first:
    ``(values (k,), vectors (n, k))``, the same at any CPU thread count.

    A threaded LAPACK eigh tridiagonalises in thread-dependent order (ffs_physio's
    1769^2 temporal Gram, 12-05). Block subspace iteration with Rayleigh-Ritz on 2k
    vectors uses only stable_mm and small one-thread factorisations: on that Gram
    (lam21/lam20 ~ 0.89) it converges in 34 iterations to 2e-15 in the eigenvalues,
    0.12 s at 6 threads and 0.23 s at 1 against 0.38 s and 0.95 s for a full eigh.
    Converged means every kept pair's residual |g x - w x| < tol * w_max; otherwise,
    and for a matrix too small to gain, a full eigh on one thread."""
    n = g.shape[0]
    p = min(n, max(2 * k, k + 20))
    if g.device.type != "cpu" or 3 * p >= n:
        with _blas_one_thread():
            w, v = torch.linalg.eigh(g)
        return w.flip(0)[:k], v.flip(1)[:, :k]
    gen = torch.Generator().manual_seed(0)
    v, _ = qr(torch.randn(n, p, generator=gen, dtype=g.dtype))
    for _ in range(max_iter):
        gv = stable_mm(g, v)
        h = stable_mm(v.T, gv)
        w, u = eigh(0.5 * (h + h.T))
        w, u = w.flip(0)[:k], u.flip(1)[:, :k]
        x = stable_mm(v, u)
        res = (stable_mm(gv, u) - x * w).norm(dim=0).max()
        if res <= tol * w[0].abs().clamp_min(torch.finfo(g.dtype).tiny):
            return w, x
        v, _ = qr(gv)
    with _blas_one_thread():
        w, v = torch.linalg.eigh(g)
    return w.flip(0)[:k], v.flip(1)[:, :k]


_BLOCKED_MIN = 1 << 16  # below this a one-thread reduction costs less than the split


def _reduce_args(x: torch.Tensor, args, kwargs):
    """(dim, keepdim, dtype) of a ``sum``/``mean`` call, or None for a form not handled
    here (a tuple or non-last dim, an unknown keyword)."""
    if len(args) > 2 or set(kwargs) - {"dim", "keepdim", "dtype"}:
        return None
    bound = dict(zip(("dim", "keepdim"), args, strict=False), **kwargs)
    dim, keepdim, dtype = bound.get("dim"), bool(bound.get("keepdim", False)), bound.get("dtype")
    if dim is not None and (not isinstance(dim, int) or dim not in (-1, x.dim() - 1)):
        return None
    return dim, keepdim, dtype


def _blocked_eligible(x: torch.Tensor, red) -> bool:
    # Decided by shape, dtype and autograd alone -- never the thread count -- so every
    # thread count takes the same path and gets the same bits.
    return (
        red is not None
        and x.is_floating_point()
        and x.dim() >= 1
        and x.numel() >= _BLOCKED_MIN
        and x.shape[-1] >= 64
        and not (torch.is_grad_enabled() and x.requires_grad)
        and not torch.compiler.is_compiling()
    )


def _blocked_last_sum(x: torch.Tensor, dtype) -> torch.Tensor:
    """Sum over the last axis, parallel and in a fixed order: each row of length C is
    viewed (no copy) as an (A, B) block with A >= B ~ sqrt(C); ATen splits a reduction
    across threads by its largest dimension, which here is never the reduced one, so each
    length-B partial is summed whole by one thread whatever the count. The A partials
    and the C - A*B tail are then added on one thread."""
    c = x.shape[-1]
    xr = x.reshape(-1, c)
    rows = xr.shape[0]
    b = math.isqrt(c)
    a = c // b
    blocks = xr.as_strided((rows, a, b), (xr.stride(0), b * xr.stride(1), xr.stride(1)))
    part = blocks.sum(2, dtype=dtype)  # (rows, a), threaded over rows x a
    with _blas_one_thread():
        out = part.sum(1)
        if a * b < c:
            out = out + xr[:, a * b :].sum(1, dtype=dtype)
    return out.reshape(x.shape[:-1])


def stable_sum(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """``x.sum(...)`` whose CPU result does not depend on the thread count.

    ATen splits a reduction's partial sums by thread count: a float32 volume's mean
    moved at 6 threads and its sum of squares at 2 (ds006947 field map, 12-04), and a
    blipflip scale taken from it moved the whole fit. A full or last-axis sum of a large
    float tensor runs threaded in fixed-size blocks (:func:`_blocked_last_sum`; 27 us
    against 18 us for the plain threaded sum of a 258k volume at 6 threads, 51 us on one
    thread); anything else runs on one thread."""
    if x.device.type != "cpu":
        return x.sum(*args, **kwargs)
    red = _reduce_args(x, args, kwargs)
    if _blocked_eligible(x, red):
        dim, keepdim, dtype = red
        if dim is None:
            out = _blocked_last_sum(x.reshape(1, -1), dtype).reshape(())
            return out.reshape((1,) * x.dim()) if keepdim else out
        out = _blocked_last_sum(x, dtype)
        return out.unsqueeze(-1) if keepdim else out
    with _blas_one_thread():
        return x.sum(*args, **kwargs)


def stable_mean(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """``x.mean(...)`` that does not depend on the thread count (:func:`stable_sum`)."""
    if x.device.type != "cpu":
        return x.mean(*args, **kwargs)
    red = _reduce_args(x, args, kwargs)
    if _blocked_eligible(x, red):
        dim = red[0]
        n = x.numel() if dim is None else x.shape[-1]
        return stable_sum(x, *args, **kwargs) / n
    with _blas_one_thread():
        return x.mean(*args, **kwargs)


def stable_var(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    """``x.var(...)`` on one CPU thread (:func:`stable_sum`)."""
    if x.device.type != "cpu":
        return x.var(*args, **kwargs)
    with _blas_one_thread():
        return x.var(*args, **kwargs)


def xt_y(x, y):
    """``x.T @ y.T`` for a design ``x`` (T, k) and voxel rows ``y`` (V, T): shape (k, V),
    computed as ``(y @ x).T`` so the voxels are the rows (:func:`stable_mm`)."""
    return stable_mm(y, x).T


def qr(a, *args, **kwargs):
    return _routed("qr", torch.linalg.qr, a, *args, **kwargs)


def svd(a, *args, **kwargs):
    op = "svd_batched" if a.ndim > 2 else "svd"
    return _routed(op, torch.linalg.svd, a, *args, **kwargs)


def svdvals(a, *args, **kwargs):
    op = "svd_batched" if a.ndim > 2 else "svdvals"
    return _routed(op, torch.linalg.svdvals, a, *args, **kwargs)


def matrix_rank(a, *args, **kwargs):
    op = "svd_batched" if a.ndim > 2 else "svd"
    return _routed(op, torch.linalg.matrix_rank, a, *args, **kwargs)


def cond(a, *args, **kwargs):
    op = "svd_batched" if a.ndim > 2 else "svd"
    return _routed(op, torch.linalg.cond, a, *args, **kwargs)


def pinv(a, *args, **kwargs):
    return _routed("pinv", torch.linalg.pinv, a, *args, **kwargs)


def lstsq(a, b, **kwargs):
    if a.device.type == "cpu" and b.device.type == "cpu":
        split = _cpu_batch_split("lstsq", torch.linalg.lstsq, (a, b), kwargs)
        if split is not None:
            return split
    return linalg_lstsq(a, b, **kwargs)


def solve(a, b, **kwargs):
    return _routed("solve", torch.linalg.solve, a, b, **kwargs)


def solve_triangular(a, b, **kwargs):
    return _routed("solve_triangular", torch.linalg.solve_triangular, a, b, **kwargs)


def cholesky(a, **kwargs):
    return _routed("cholesky", torch.linalg.cholesky, a, **kwargs)


def cholesky_ex(a, **kwargs):
    return _routed("cholesky", torch.linalg.cholesky_ex, a, **kwargs)


def cholesky_solve(b, l, **kwargs):  # noqa: E741 -- torch's own name for the factor
    return _routed("cholesky_solve", torch.cholesky_solve, b, l, **kwargs)


def cholesky_inverse(l, **kwargs):  # noqa: E741 -- torch's own name for the factor
    return _routed("cholesky_inverse", torch.cholesky_inverse, l, **kwargs)


def inv(a, **kwargs):
    return _routed("inv", torch.linalg.inv, a, **kwargs)


def inv_ex(a, **kwargs):
    return _routed("inv", torch.linalg.inv_ex, a, **kwargs)


def det(a):
    return _routed("det", torch.linalg.det, a)


def slogdet(a):
    return _routed("det", torch.linalg.slogdet, a)


def logdet(a):
    return _routed("det", torch.logdet, a)


def lu_factor(a, **kwargs):
    return _routed("lu", torch.linalg.lu_factor, a, **kwargs)


def lu_solve(lu, pivots, b, **kwargs):
    return _routed("lu", torch.linalg.lu_solve, lu, pivots, b, **kwargs)


# A batch of matrices this small or smaller stays on Metal; larger ones go to the CPU's
# lane split, which beat Metal from n = 32 up (see _MPS_CPU_OPS["eigh_batched_large"]).
_EIGH_MPS_MAX_N = 16


def _eigh_op(a: torch.Tensor) -> str:
    if a.ndim <= 2:
        return "eigh"
    return "eigh_batched" if a.shape[-1] <= _EIGH_MPS_MAX_N else "eigh_batched_large"


def eigh(a, *args, **kwargs):
    return _routed(_eigh_op(a), torch.linalg.eigh, a, *args, **kwargs)


def eigvalsh(a, *args, **kwargs):
    return _routed(_eigh_op(a), torch.linalg.eigvalsh, a, *args, **kwargs)


# Below this the per-matrix ctypes call costs more than the vectors it saves: complex64,
# 30% kept, M4 Max ten lanes -- n = 90 0.8x the routed eigh, 200 1.2x, 400 1.6x,
# 800 2.0x, 1769 5.4x.
_EVR_MIN_N = 128


def eigh_above_native(a: torch.Tensor) -> bool:
    """Whether :func:`eigh_above` takes the partial LAPACK solve for ``a`` rather than
    a full :func:`eigh`; callers that keep a full-solve path use it to pick one."""
    from fastfuncstuff import lapack_evr

    return (
        a.shape[-1] >= _EVR_MIN_N
        and cpu_if_mps(a.device, _eigh_op(a)).type == "cpu"
        and not torch.compiler.is_compiling()
        and not (a.requires_grad and torch.is_grad_enabled())
        and lapack_evr.available(a.dtype)
    )


class EighAbove:
    """A queued :func:`eigh_above`; :meth:`result` waits for it.

    Submitting only queues the per-matrix solves on the lane pool, so the caller's
    thread is free -- NORDIC computes the next batch's Grams on Metal meanwhile, and
    queued batches keep every lane busy even when memory allows a batch smaller than
    the lane count. Only the thread that submitted may call :meth:`result`: it moves
    the answer back to the input's device, and Metal aborts the process when a second
    thread enters it.
    """

    def __init__(self, a: torch.Tensor, vl: float):
        from fastfuncstuff import lapack_evr

        self._batch = a.shape[:-2]
        self._n = a.shape[-1]
        self._home = a.device
        self._dtype = a.dtype
        flat = a.reshape(-1, self._n, self._n)
        self._done = None
        self._futures = None
        self._pairs = None
        if not eigh_above_native(a):
            self._done = self._full_eigh(flat, vl)
            return
        mats = flat.detach().to("cpu").resolve_conj().numpy()
        if torch.get_num_threads() > 1 and len(mats) > 1 and not getattr(_in_lane, "active", False):
            pool = _lane_pool(torch.get_num_threads())
            self._futures = [pool.submit(lapack_evr.eigh_above, m, vl) for m in mats]
        else:
            self._pairs = [lapack_evr.eigh_above(m, vl) for m in mats]

    @staticmethod
    def _full_eigh(flat, vl):
        w_all, v_all = eigh(flat)
        w_all, v_all = w_all.flip(-1), v_all.flip(-1)
        keep = w_all > vl
        counts = keep.sum(-1)
        kmax = max(1, int(counts.max())) if flat.shape[0] else 1
        mask = keep[:, :kmax]
        return w_all[:, :kmax] * mask, v_all[:, :, :kmax] * mask[:, None, :], counts

    def result(self):
        if self._done is None:
            pairs = [f.result() for f in self._futures] if self._futures else self._pairs
            assert pairs is not None
            n = self._n
            counts = torch.tensor([len(w) for w, _ in pairs], dtype=torch.long)
            kmax = max(1, int(counts.max())) if pairs else 1
            real = torch.empty((), dtype=self._dtype).real.dtype
            w_out = torch.zeros(len(pairs), kmax, dtype=real)
            v_out = torch.zeros(len(pairs), n, kmax, dtype=self._dtype)
            for i, (w, v) in enumerate(pairs):
                k = len(w)
                if k:
                    w_out[i, :k] = torch.from_numpy(w[::-1].copy())
                    v_out[i, :, :k] = torch.from_numpy(v[:, ::-1].copy())
            home = self._home
            self._done = (w_out.to(home), v_out.to(home), counts.to(home))
            self._futures = self._pairs = None
        w_out, v_out, counts = self._done
        kmax = w_out.shape[-1]
        return (
            w_out.reshape(*self._batch, kmax),
            v_out.reshape(*self._batch, self._n, kmax),
            counts.reshape(self._batch),
        )


def eigh_above(a: torch.Tensor, vl: float):
    """Eigenpairs of each Hermitian matrix in ``a`` (..., n, n) with eigenvalue > ``vl``.

    Returns ``(w, v, k)`` on ``a``'s device: ``w`` (..., kmax) *descending*, ``v``
    (..., n, kmax) the matching vectors, ``k`` (...,) how many each matrix has; past
    its own ``k`` a matrix's ``w`` and ``v`` are zero. ``kmax`` is the largest ``k``
    (at least 1, so slicing stays shaped).

    Where the solve runs on the CPU and Accelerate is present (:mod:`lapack_evr`) it
    computes only the wanted vectors, one matrix per lane; that is 2x less work per
    matrix and, unlike Accelerate's full ``eigh``, scales over the cores. Elsewhere
    it is :func:`eigh` followed by the same selection. :class:`EighAbove` is the
    same call queued, for a caller with other work to do meanwhile.
    """
    return EighAbove(a, vl).result()


def unique_rows(x, **kwargs):
    """``torch.unique(x, dim=0, ...)``. The plain 1-D unique is 5x faster on Metal; this is 770x slower."""
    return _routed("unique_rows", torch.unique, x, dim=0, **kwargs)
