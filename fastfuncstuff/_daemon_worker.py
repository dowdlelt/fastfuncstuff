"""Exec-only macOS worker. One command at a time on the interpreter's main thread."""

from __future__ import annotations

import ctypes
import gc
import importlib
import logging
import os
import signal
import socket
import sys
import threading
import traceback
import warnings
from contextlib import ExitStack, contextmanager, suppress

from . import daemon

_RSS_GROWTH = 1536 * 1024**2


@contextmanager
def _stdio(fds):
    # Fresh Python wrappers prevent stdin read-ahead crossing invocations. Restore
    # the underlying descriptors too, so C writers and subprocess pipes see EOF.
    with ExitStack() as stack:
        for fd, (src, name) in enumerate(zip(fds, ("stdin", "stdout", "stderr"), strict=True)):
            saved = os.dup(fd)
            stack.callback(os.close, saved)
            stack.callback(os.dup2, saved, fd)
            os.dup2(src, fd)
            os.close(src)
            old = getattr(sys, name)
            stream = stack.enter_context(
                open(
                    fd,
                    "r" if not fd else "w",
                    closefd=False,
                    encoding=old.encoding,
                    errors=old.errors,
                    buffering=1 if fd == 2 or os.isatty(fd) else -1,
                )
            )
            for attr in (name, f"__{name}__"):
                stack.callback(setattr, sys, attr, getattr(sys, attr))
                setattr(sys, attr, stream)
        yield


@contextmanager
def _request(req, fds):
    env, cwd, argv = os.environ.copy(), os.getcwd(), sys.argv
    main = sys.modules["__main__"]
    spec, filename = main.__spec__, main.__file__
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    with _stdio(fds), warnings.catch_warnings():
        try:
            os.chdir(req["cwd"])
            os.environ.clear()
            os.environ.update(req["env"])
            os.environ["FFS_DAEMON"] = "0"  # nested commands cannot queue behind themselves
            sys.argv = [req["prog"], *req["argv"]]
            main.__spec__, main.__file__ = None, req["prog"]
            yield
        finally:
            main.__spec__, main.__file__ = spec, filename
            sys.argv = argv
            os.chdir(cwd)
            os.environ.clear()
            os.environ.update(env)
            for handler in root.handlers[:]:
                if handler not in handlers:
                    root.removeHandler(handler)
                    handler.close()
            root.handlers[:] = handlers
            root.setLevel(level)


def _invoke(module):
    try:
        result = importlib.import_module(module).main()
        return int(result) if isinstance(result, int) else int(result is not None)
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return int(exc.code or 0)
        print(exc.code, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    except BaseException:
        traceback.print_exc()
        return 1


def _cleanup():
    # Keep compiled code, never metadata from another subject's input files.
    memory = sys.modules.get("fastfuncstuff.memory")
    if memory is not None:
        memory.reset_memory_config()
    afni = sys.modules.get("fastfuncstuff.io.afni")
    if afni is not None:
        afni._SPACE_BY_GRID.clear()
        afni._reference_geometry_cached.cache_clear()
    gzip = sys.modules.get("fastfuncstuff.io.fastgzip")
    if gzip is not None:
        gzip._close_all()
    arma = sys.modules.get("fastfuncstuff.glm.arma")
    if arma is not None:
        arma.set_afni_mode(False)  # -afni_mode sets it for the rest of the process
    linalg = sys.modules.get("fastfuncstuff.policy_linalg")
    if linalg is not None:
        linalg.close_lanes()  # surviving threads would retire the worker
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")
    utils = sys.modules.get("fastfuncstuff.utils")
    if utils is not None:
        utils._MPS_FLOAT32_WARNED = False
        utils._MPS_CPU_FALLBACK_WARNED.clear()
        if utils._MPS_SELECTED:
            utils._MPS_SELECTED = False
            sys.modules["torch"].mps.synchronize()
            return True
    return False


def _memory(process, baseline, used_mps):
    rss = process.memory_info().rss if process else 0
    limit = baseline + _RSS_GROWTH
    if rss > limit:
        gc.collect()
        torch = sys.modules.get("torch")
        if used_mps and torch is not None:
            torch.mps.empty_cache()
        # Most of it is already free but still ours: ~0.5 GB after a small ffs_reml. Only
        # here, because claiming it back slows the next job by a few percent.
        with suppress(OSError, AttributeError):
            relief = ctypes.CDLL("/usr/lib/libSystem.B.dylib").malloc_zone_pressure_relief
            relief.argtypes, relief.restype = [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_size_t
            relief(None, 0)
        rss = process.memory_info().rss
    return rss, rss > limit


def run(sock):
    daemon._IN_DAEMON = True
    # The coordinator owns cancellation. A signal must never resume the loop.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    config, _ = daemon._recv_json_with_fds(sock, 0)
    loaded = daemon._preload_modules(tuple(config["preload"]))
    psutil = sys.modules.get("psutil")
    process = psutil.Process() if psutil else None
    if "tqdm" in loaded:
        # Start any multiprocessing resource tracker on /dev/null, before
        # attaching client pipes. A long-lived tracker must not retain stderr.
        sys.modules["tqdm"].tqdm.get_lock()
    torch = sys.modules.get("torch")
    baseline = process.memory_info().rss if process else 0
    daemon._send_json(
        sock,
        {
            "preloaded": len(loaded),
            "rss": baseline,
            "available": psutil.virtual_memory().available if psutil else None,
        },
    )
    while True:
        try:
            req, fds = daemon._recv_json_with_fds(sock)
        except EOFError:
            return
        threads = set(threading.enumerate())
        num_threads = torch.get_num_threads() if torch else None
        precision = torch.get_float32_matmul_precision() if torch else None
        with _request(req, fds):
            rc = _invoke(req["module"])
            try:
                used_mps = _cleanup()
                if torch and torch.get_float32_matmul_precision() != precision:
                    torch.set_float32_matmul_precision(precision)
                if torch and torch.get_num_threads() != num_threads:
                    torch.set_num_threads(num_threads)
            except Exception:
                traceback.print_exc()
                return  # coordinator reports failure and replaces this worker
        rss, large = _memory(process, baseline, used_mps)
        extra = set(threading.enumerate()) - threads
        if "tqdm" in loaded:
            # tqdm's monitor survives the first progress bar by design. Each tqdm class has
            # its own: tqdm.auto's is not the one on tqdm.tqdm.
            monitor = sys.modules["tqdm"].TMonitor
            extra = {thread for thread in extra if not isinstance(thread, monitor)}
        # Closing figures does not restore backend choice or plotting defaults.
        retire = (
            not req["reuse"]
            or large
            or rc != 0
            or bool(extra)
            or "matplotlib.pyplot" in sys.modules
        )
        daemon._send_json(
            sock,
            {
                "rc": rc & 255,
                "rss": rss,
                "retire": retire,
                "available": psutil.virtual_memory().available if psutil else None,
            },
        )
        if retire:
            return
        del req, fds


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        channel.set_inheritable(False)
        run(channel)
