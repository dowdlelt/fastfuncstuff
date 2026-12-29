"""Warm CLI dispatch before the tool imports its dependencies.

macOS automatically discovers a per-installation pool of exec-started
interpreters. Metal must never run in a fork child before exec. Other POSIX
platforms retain the opt-in fork server (FFS_DAEMON=1).

Why keep fork where supported:
  * Each command gets a clean copy-on-write address space: no OpenMP / Numba
    thread-count leaks, no ``torch.compile`` cache exhaustion, no CUDA
    allocator fragmentation, and no ``os.environ`` / ``cwd`` / singleton
    leakage between runs.
  * Crashes, OOMs, and Ctrl-C affect only that child.
  * Concurrent commands fork in parallel without blocking one another.
  * The parent stays strictly single-threaded and never initializes CUDA, MPS,
    or OpenMP thread pools before ``fork()``.

This module imports **only the Python standard library** at top level so the
client path adds minimal overhead and falls back transparently to normal cold
execution if no daemon is listening.
"""

from __future__ import annotations

import array
import errno
import fcntl
import importlib
import json
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Set True inside the daemon parent and its forked children so children never
# re-enter the cli/__init__.py intercept when importing their own CLI module.
# Subprocesses spawned *by* a child get a fresh interpreter where this is False,
# so nested CLI subprocesses can still use the daemon cleanly.
_IN_DAEMON: bool = False

# Non-GUI console scripts from pyproject.toml [project.scripts].
# Verified against pyproject.toml in tests/test_daemon.py so it cannot drift.
# GUI apps (pyrsos/pyr/ffs_viewer/ffs_dataviz) and ffs_daemon itself are
# excluded deliberately: Qt must never run inside a forked child.
SCRIPT_TO_MODULE: dict[str, str] = {
    "ffs_allineate": "fastfuncstuff.cli.allineate",
    "ffs_autoproc": "fastfuncstuff.cli.autoproc",
    "ffs_bbr": "fastfuncstuff.cli.bbr",
    "ffs_benchmark": "fastfuncstuff.cli.benchmark",
    "ffs_blipflip": "fastfuncstuff.cli.blipflip",
    "ffs_bsds": "fastfuncstuff.cli.bsds",
    "ffs_build_design": "fastfuncstuff.cli.build_design",
    "ffs_clustsim": "fastfuncstuff.cli.clustsim",
    "ffs_completion": "fastfuncstuff.cli.completion",
    "ffs_connfield": "fastfuncstuff.cli.connfield",
    "ffs_decompose": "fastfuncstuff.cli.decompose",
    "ffs_deconvolve": "fastfuncstuff.cli.deconvolve",
    "ffs_demo": "fastfuncstuff.cli.demo",
    "ffs_denoise": "fastfuncstuff.cli.denoise",
    "ffs_design_spec": "fastfuncstuff.cli.design_spec",
    "ffs_dynaica": "fastfuncstuff.cli.dynaica",
    "ffs_fc": "fastfuncstuff.cli.fc",
    "ffs_fitbasis": "fastfuncstuff.cli.fitbasis",
    "ffs_formwarp": "fastfuncstuff.cli.formwarp",
    "ffs_gradients": "fastfuncstuff.cli.gradients",
    "ffs_group": "fastfuncstuff.cli.group",
    "ffs_hrfopt": "fastfuncstuff.cli.hrfopt",
    "ffs_hrftdv": "fastfuncstuff.cli.hrftdv",
    "ffs_hrftdv_plot": "fastfuncstuff.cli.hrftdv_plot",
    "ffs_ica": "fastfuncstuff.cli.ica",
    "ffs_info": "fastfuncstuff.cli.info",
    "ffs_laminar": "fastfuncstuff.cli.laminar",
    "ffs_laminascope": "fastfuncstuff.cli.laminascope",
    "ffs_librarian": "fastfuncstuff.cli.librarian",
    "ffs_locomoco": "fastfuncstuff.cli.locomoco",
    "ffs_medic": "fastfuncstuff.cli.medic",
    "ffs_megre": "fastfuncstuff.cli.megre",
    "ffs_micare": "fastfuncstuff.cli.micare",
    "ffs_moco": "fastfuncstuff.cli.moco",
    "ffs_motsim": "fastfuncstuff.cli.motsim",
    "ffs_nordic": "fastfuncstuff.cli.nordic",
    "ffs_nwarp": "fastfuncstuff.cli.nwarp",
    "ffs_optiwarp": "fastfuncstuff.cli.optiwarp",
    "ffs_perm": "fastfuncstuff.cli.ffs_perm",
    "ffs_phase_unwrap": "fastfuncstuff.cli.phase_unwrap",
    "ffs_phasedrift": "fastfuncstuff.cli.phasedrift",
    "ffs_phasereg": "fastfuncstuff.cli.phasereg",
    "ffs_physio": "fastfuncstuff.cli.physio",
    "ffs_plexica": "fastfuncstuff.cli.plexica",
    "ffs_profile": "fastfuncstuff.cli.profile",
    "ffs_pyrf": "fastfuncstuff.cli.pyrf",
    "ffs_qc_report": "fastfuncstuff.cli.qc_report",
    "ffs_qc_stack": "fastfuncstuff.cli.qc_stack",
    "ffs_qc_table": "fastfuncstuff.cli.qc_table",
    "ffs_qwarp": "fastfuncstuff.cli.qwarp",
    "ffs_rbr": "fastfuncstuff.cli.rbr",
    "ffs_reml": "fastfuncstuff.cli.reml",
    "ffs_ridge": "fastfuncstuff.cli.ridge",
    "ffs_segment": "fastfuncstuff.cli.segment",
    "ffs_simulate": "fastfuncstuff.cli.simulate",
    "ffs_single": "fastfuncstuff.cli.single",
    "ffs_slicetime": "fastfuncstuff.cli.slicetime",
    "ffs_spatial_xcorr": "fastfuncstuff.cli.spatial_xcorr",
    "ffs_surffast": "fastfuncstuff.cli.surffast",
    "ffs_synthbench": "fastfuncstuff.cli.synthbench",
    "ffs_t2smap": "fastfuncstuff.cli.t2smap",
    "ffs_tunewarp": "fastfuncstuff.cli.tunewarp",
    "ffs_util_3dmath": "fastfuncstuff.cli.util_3dmath",
    "ffs_util_autobox": "fastfuncstuff.cli.util_autobox",
    "ffs_util_automask": "fastfuncstuff.cli.automask",
    "ffs_util_b0fmap": "fastfuncstuff.cli.util_b0fmap",
    "ffs_util_blursurf": "fastfuncstuff.cli.util_blursurf",
    "ffs_util_complex": "fastfuncstuff.cli.util_complex",
    "ffs_util_concalc": "fastfuncstuff.cli.util_concalc",
    "ffs_util_config": "fastfuncstuff.cli.util_config",
    "ffs_util_convert_medic": "fastfuncstuff.cli.util_convert_medic",
    "ffs_util_cost": "fastfuncstuff.cli.util_cost",
    "ffs_util_eventcheck": "fastfuncstuff.cli.util_eventcheck",
    "ffs_util_extwarp": "fastfuncstuff.cli.util_extwarp",
    "ffs_util_fsmend": "fastfuncstuff.cli.util_fsmend",
    "ffs_util_fwhm": "fastfuncstuff.cli.util_fwhm",
    "ffs_util_gmm": "fastfuncstuff.cli.util_gmm",
    "ffs_util_headscans": "fastfuncstuff.cli.util_headscans",
    "ffs_util_localstat": "fastfuncstuff.cli.util_localstat",
    "ffs_util_mp2rage_denoise": "fastfuncstuff.cli.util_mp2rage_denoise",
    "ffs_util_noiseceiling": "fastfuncstuff.cli.util_noiseceiling",
    "ffs_util_outcount": "fastfuncstuff.cli.util_outcount",
    "ffs_util_pcwarp": "fastfuncstuff.cli.pcwarp",
    "ffs_util_physio2bids": "fastfuncstuff.cli.util_physio2bids",
    "ffs_util_presurf": "fastfuncstuff.cli.util_presurf",
    "ffs_util_prfplot": "fastfuncstuff.cli.util_prfplot",
    "ffs_util_reface": "fastfuncstuff.cli.util_reface",
    "ffs_util_resample": "fastfuncstuff.cli.util_resample",
    "ffs_util_shiftcorr": "fastfuncstuff.cli.util_shiftcorr",
    "ffs_util_spikehunt": "fastfuncstuff.cli.util_spikehunt",
    "ffs_util_surf2layers": "fastfuncstuff.cli.util_surf2layers",
    "ffs_util_surf2vox": "fastfuncstuff.cli.util_surf2vox",
    "ffs_util_placesurf": "fastfuncstuff.cli.util_placesurf",
    "ffs_util_surfmask": "fastfuncstuff.cli.util_surfmask",
    "ffs_util_surfplot": "fastfuncstuff.cli.util_surfplot",
    "ffs_util_tcorr": "fastfuncstuff.cli.util_tcorr",
    "ffs_util_tproject": "fastfuncstuff.cli.util_tproject",
    "ffs_util_blur": "fastfuncstuff.cli.util_blur",
    "ffs_util_updatedof": "fastfuncstuff.cli.util_updatedof",
    "ffs_util_warpqc": "fastfuncstuff.cli.util_warpqc",
    "ffs_varpart": "fastfuncstuff.cli.varpart",
    "ffs_veinmask": "fastfuncstuff.cli.veinmask",
    "ffs_xval_r2": "fastfuncstuff.cli.xval_r2",
    "ffs_z_blind_denoise": "fastfuncstuff.cli.blind_denoise",
    "ffs_z_complex_me": "fastfuncstuff.cli.complex_me",
    "ffs_z_denoisatorial": "fastfuncstuff.cli.denoisatorial",
    "ffs_z_laminar_sbi": "fastfuncstuff.cli.laminar_sbi",
    "ffs_z_laminar_tdv": "fastfuncstuff.cli.laminar_tdv",
    "ffs_z_otalign": "fastfuncstuff.cli.otalign",
    "ffs_z_pathfinder": "fastfuncstuff.cli.pathfinder",
    "ffs_z_pcpatch": "fastfuncstuff.cli.pcpatch",
    "ffs_z_sauna": "fastfuncstuff.cli.sauna",
    "ffs_z_spherewarp": "fastfuncstuff.cli.spherewarp",
    "ffs_z_tps": "fastfuncstuff.cli.tps",
    "ffs_z_waves": "fastfuncstuff.cli.waves",
}

# BigBench owns the interactive terminal and must receive interrupts alongside its workers.
EXCLUDED_SCRIPTS: frozenset[str] = frozenset(
    {"pyrsos", "pyr", "ffs_viewer", "ffs_dataviz", "ffs_daemon", "ffs_bigbench"}
)

# Preload list for the fork server parent. Strictly pure-import modules:
# never touch CUDA, MPS, or run OpenMP/Numba parallel loops before fork().
DEFAULT_PRELOAD_MODULES: tuple[str, ...] = (
    "numpy",
    "torch",
    "nibabel",
    "scipy",
    "scipy.linalg",
    "scipy.ndimage",
    "scipy.optimize",
    "scipy.signal",
    "scipy.stats",
    "numba",
    "tqdm",
    "psutil",
    "fastfuncstuff.utils",
    "fastfuncstuff.policy_linalg",
    "fastfuncstuff.cli_utils",
    "fastfuncstuff.io.afni",
    "fastfuncstuff.io.dsetinfo",
    "fastfuncstuff.processing.io",
    "fastfuncstuff.processing.numba_kernels",
)

DEFAULT_IDLE_TIMEOUT = 0.0 if sys.platform == "darwin" else 1800.0
_POOL_ACK = -2  # Cancellation travels over this request's socket, never by PID.


def _installation() -> str:
    import hashlib

    identity = (
        sys.prefix,
        os.path.realpath(sys.executable),
        sys.implementation.cache_tag,
        os.path.realpath(__file__),
    )
    return hashlib.sha256(os.fsencode(repr(identity))).hexdigest()[:16]


_CONNECT_TIMEOUT = 0.25
_HDR_STRUCT = struct.Struct("!I")
_INT_STRUCT = struct.Struct("!i")


def default_socket_path() -> str:
    """Return the default per-user Unix domain socket path."""
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    if runtime_dir and os.path.isdir(runtime_dir):
        base = os.path.join(runtime_dir, "ffs_daemon")
    else:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        base = os.path.join("/tmp", f"ffs_daemon_{uid}")
    if sys.platform == "darwin":
        return os.path.join(base, f"pool-{_installation()}.sock")
    return os.path.join(base, "daemon.sock")


def resolve_socket_path() -> str | None:
    """Return socket path if daemon dispatch is opted in, else ``None``."""
    flag = os.environ.get("FFS_DAEMON", "").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return None
    explicit = os.environ.get("FFS_DAEMON_SOCK", "").strip()
    if explicit:
        return explicit
    if sys.platform == "darwin" or flag in {"1", "true", "yes", "on"}:
        return default_socket_path()
    return None


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except InterruptedError:
            continue
        if not chunk:
            raise EOFError("daemon connection closed")
        buf.extend(chunk)
    return bytes(buf)


def _send_json(sock: socket.socket, payload: dict[str, Any], fds: list[int] | None = None) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    hdr = _HDR_STRUCT.pack(len(body))
    if fds is not None:
        anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))]
        sent = sock.sendmsg([hdr], anc)
        if sent < len(hdr):
            sock.sendall(hdr[sent:])
    else:
        sock.sendall(hdr)
    if body:
        sock.sendall(body)


def _recv_json_with_fds(sock: socket.socket, max_fds: int = 3) -> tuple[dict[str, Any], list[int]]:
    fds = array.array("i")
    try:
        return _read_frame(sock, max_fds, fds)
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise


def _read_frame(
    sock: socket.socket, max_fds: int, fds: array.array
) -> tuple[dict[str, Any], list[int]]:
    cmsg_space = socket.CMSG_SPACE(max_fds * fds.itemsize) if max_fds > 0 else 0
    hdr_chunks = bytearray()
    while len(hdr_chunks) < _HDR_STRUCT.size:
        try:
            msg, ancdata, _flags, _addr = sock.recvmsg(
                _HDR_STRUCT.size - len(hdr_chunks), cmsg_space
            )
        except InterruptedError:
            continue
        if not msg:
            raise EOFError("client closed connection")
        hdr_chunks.extend(msg)
        for cmsg_level, cmsg_type, cmsg_data in ancdata:
            if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                fds.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)])
        if len(fds) > max_fds or _flags & socket.MSG_CTRUNC:
            raise ValueError("unexpected descriptors")
    (length,) = _HDR_STRUCT.unpack(hdr_chunks)
    if length > 16 * 1024 * 1024:
        raise ValueError(f"daemon request too large: {length} bytes")
    raw = _recv_exact(sock, length)
    return json.loads(raw.decode("utf-8")), list(fds)


# ---------------------------------------------------------------------------
# Client side (pure stdlib)
# ---------------------------------------------------------------------------


def dispatch_to_daemon(
    module: str,
    prog: str,
    argv: list[str],
    *,
    sock_path: str,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> int | None:
    """Send one CLI invocation to a running daemon.

    Returns the child's exit code on success, or ``None`` if no daemon is
    reachable (allowing transparent fallback to cold execution).
    """
    if sys.platform == "win32" or not hasattr(socket, "AF_UNIX"):
        return None
    pool = sys.platform == "darwin"
    if pool:
        # Automatic discovery must never hand env and stdio to another user.
        try:
            if os.lstat(sock_path).st_uid != os.getuid():
                return None
        except OSError:
            return None
    if not os.path.exists(sock_path):
        return None

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(_CONNECT_TIMEOUT)
    try:
        sock.connect(sock_path)
    except OSError:
        sock.close()
        return None

    # Connected: from here on the daemon owns execution.
    sock.settimeout(None)
    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)
    child_pid = 0
    try:
        req = {
            "op": "run",
            "module": module,
            "prog": prog,
            "argv": list(argv),
            "cwd": os.getcwd() if cwd is None else cwd,
            "env": dict(os.environ) if env is None else dict(env),
        }
        if pool:
            req.update(op="pool_run", installation=_installation())
        # Flush client buffers before handing stdio descriptors over.
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        _send_json(sock, req, fds=[0, 1, 2])
        (child_pid,) = _INT_STRUCT.unpack(_recv_exact(sock, _INT_STRUCT.size))
        if child_pid <= 0 and child_pid != _POOL_ACK:
            return None

        def _forward_signal(signum: int, _frame: Any) -> None:
            if child_pid == _POOL_ACK:
                try:
                    sock.send(bytes([signum]))
                except OSError:
                    pass
            elif child_pid > 0:
                try:
                    os.kill(child_pid, signum)
                except OSError:
                    pass

        signal.signal(signal.SIGINT, _forward_signal)
        signal.signal(signal.SIGTERM, _forward_signal)

        (rc,) = _INT_STRUCT.unpack(_recv_exact(sock, _INT_STRUCT.size))
        return rc
    except EOFError:
        return 1
    except OSError:
        # Connection dropped before fork ack -> fall back to cold execution.
        return None if not pool and child_pid <= 0 else 1
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        sock.close()


def maybe_dispatch_from_cli_init() -> None:
    """Dispatch supported scripts before importing tool dependencies."""
    if _IN_DAEMON or sys.platform == "win32":
        return
    if not sys.argv:
        return
    prog = os.path.basename(sys.argv[0])
    module = SCRIPT_TO_MODULE.get(prog)
    if module is None and sys.argv[0] == "-m":
        # `python -m fastfuncstuff.cli.X`: argv[0] stays "-m" while the package imports, and
        # the module name is only in orig_argv. Scripts and users launch tools this way
        # too, and those calls should not skip the daemon.
        orig = getattr(sys, "orig_argv", [])
        name = orig[orig.index("-m") + 1] if "-m" in orig[:-1] else ""
        prog = next((s for s, m in SCRIPT_TO_MODULE.items() if m == name), "")
        module = name if prog else None
    if module is None:
        return
    if sys.platform == "darwin" and os.environ.get("FFS_AUDIT"):
        # The client's audit hook finishes at interpreter exit.
        return
    sock_path = resolve_socket_path()
    if sock_path is None:
        return
    rc = dispatch_to_daemon(
        module, prog if sys.argv[0] == "-m" else sys.argv[0], sys.argv[1:], sock_path=sock_path
    )
    if rc is not None:
        os._exit(rc)


def query_daemon(
    op: str, sock_path: str | None = None, timeout: float = 2.0
) -> dict[str, Any] | None:
    """Send a control command (``status`` or ``stop``) to a running daemon."""
    path = sock_path or default_socket_path()
    if not os.path.exists(path):
        return None
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(path)
        _send_json(sock, {"op": op})
        resp, _ = _recv_json_with_fds(sock, max_fds=0)
        return resp
    except (OSError, EOFError):
        return None
    finally:
        sock.close()


# ---------------------------------------------------------------------------
# Server side (single-threaded fork server)
# ---------------------------------------------------------------------------


def _preload_modules(modules: tuple[str, ...]) -> list[str]:
    """Import heavy modules once in the parent before any ``fork()``.

    Strictly import-only: must never touch GPU contexts or OpenMP pools.
    """
    loaded: list[str] = []
    for name in modules:
        try:
            importlib.import_module(name)
            loaded.append(name)
        except Exception:
            # Optional deps (e.g. missing in minimal env) should not abort startup.
            continue
    return loaded


def _waitstatus_to_exitcode(status: int) -> int:
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return 128 + os.WTERMSIG(status)
    return 1


def _run_in_child(req: dict[str, Any], fds: list[int]) -> None:
    """Execute one CLI request inside a freshly forked child process."""
    # Restore default signal behaviour so Ctrl-C / pipes act like a normal CLI.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    if hasattr(signal, "SIGPIPE"):
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)

    # Wire client's stdin/stdout/stderr onto fds 0, 1, 2.
    # Duplicate to safe temp slots first in case any received fd is already 0/1/2.
    if len(fds) >= 3:
        staged = [os.dup(fd) for fd in fds[:3]]
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        for target, src_fd in enumerate(staged):
            os.dup2(src_fd, target)
            os.close(src_fd)

    # Re-sync Python text stream buffering with the new underlying fds.
    for stream, fd in ((sys.stdout, 1), (sys.stderr, 2)):
        reconf = getattr(stream, "reconfigure", None)
        if reconf is not None:
            try:
                reconf(line_buffering=os.isatty(fd))
            except Exception:
                pass

    rc = 0
    try:
        os.chdir(req["cwd"])
        os.environ.clear()
        os.environ.update(req["env"])
        sys.argv = [req["prog"], *req["argv"]]
        # Python 3.14 argparse checks __main__.__spec__ before sys.argv[0];
        # clearing it makes tools launched from `python -m ...daemon` report
        # their real console-script name (e.g. `ffs_ica`), matching cold runs.
        main_mod = sys.modules.get("__main__")
        if main_mod is not None:
            main_mod.__spec__ = None
            main_mod.__file__ = req["prog"]

        mod = importlib.import_module(req["module"])
        result = mod.main()
        if isinstance(result, int):
            rc = int(result)
        elif result is not None:
            rc = 1
    except SystemExit as exc:
        code = exc.code
        if code is None:
            rc = 0
        elif isinstance(code, int):
            rc = code
        else:
            sys.stderr.write(f"{code}\n")
            rc = 1
    except KeyboardInterrupt:
        rc = 130
    except BaseException:
        traceback.print_exc()
        rc = 1
    finally:
        # os._exit skips multiprocessing's exit hook, so semaphores the tool made
        # (tqdm's write lock) stay registered and the resource tracker warns about
        # a "leak" on the client's stderr. Its finalizers skip the parent's objects.
        try:
            from multiprocessing import util as mp_util

            getattr(mp_util, "_exit_function")()  # noqa: B009  # private, absent from typeshed
        except Exception:
            pass
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
    os._exit(rc)


def _prepare_socket_dir(sock_path: str) -> None:
    parent = Path(sock_path).parent
    parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(parent, 0o700)
    except OSError:
        pass


def serve(
    sock_path: str | None = None,
    *,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    preload: tuple[str, ...] = DEFAULT_PRELOAD_MODULES,
    ready_fd: int | None = None,
) -> int:
    """Run the selected backend until stopped or idle-timed-out."""
    global _IN_DAEMON
    if sys.platform == "win32" or not hasattr(os, "fork"):
        raise RuntimeError("ffs_daemon requires a POSIX platform with os.fork()")

    path = sock_path or default_socket_path()
    _prepare_socket_dir(path)
    if sys.platform == "darwin" and os.stat(Path(path).parent).st_uid != os.getuid():
        raise PermissionError("daemon socket directory must belong to this user")

    # Refuse to clobber a live daemon on the same socket.
    if os.path.exists(path):
        if sys.platform == "darwin":
            # A second start during preload must not unlink a live socket.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.3)
                try:
                    probe.connect(path)
                except (ConnectionRefusedError, FileNotFoundError):
                    pass
                else:
                    raise RuntimeError(f"ffs_daemon is already listening at {path}")
        elif query_daemon("status", sock_path=path, timeout=0.3) is not None:
            raise RuntimeError(f"ffs_daemon is already listening at {path}")
        try:
            os.unlink(path)
        except OSError:
            pass

    _IN_DAEMON = True
    t_start = time.monotonic()
    if sys.platform == "darwin":
        from ._daemon_pool import serve_pool

        return serve_pool(path, idle_timeout, preload, ready_fd)
    loaded = _preload_modules(preload)

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(path)
        os.chmod(path, 0o600)
        srv.listen(64)
        srv.setblocking(False)
    except Exception:
        srv.close()
        raise

    # Self-pipe for instant SIGCHLD / SIGTERM wakeup without spawning threads.
    wake_r, wake_w = os.pipe()
    for fd in (wake_r, wake_w):
        fl = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, fl | os.O_NONBLOCK)
        os.set_inheritable(fd, False)
    os.set_inheritable(srv.fileno(), False)

    stop_requested = False

    def _on_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    def _on_sigchld(_signum: int, _frame: Any) -> None:
        pass  # wakeup_fd wakes select() immediately

    prev_wakeup = signal.set_wakeup_fd(wake_w, warn_on_full_buffer=False)
    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)
    signal.signal(signal.SIGCHLD, _on_sigchld)

    # Notify spawner (if any) that preload + bind + listen are complete.
    if ready_fd is not None:
        try:
            os.write(ready_fd, b"OK\n")
        finally:
            os.close(ready_fd)

    active: dict[int, socket.socket] = {}
    requests_served = 0
    last_activity = time.monotonic()

    def _reap_children() -> None:
        nonlocal last_activity
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid <= 0:
                break
            conn = active.pop(pid, None)
            if conn is not None:
                rc = _waitstatus_to_exitcode(status)
                try:
                    conn.sendall(_INT_STRUCT.pack(rc))
                except OSError:
                    pass
                finally:
                    conn.close()
            last_activity = time.monotonic()

    try:
        while not stop_requested:
            _reap_children()
            if (
                idle_timeout > 0
                and not active
                and (time.monotonic() - last_activity) >= idle_timeout
            ):
                break

            wait_s = 1.0
            if idle_timeout > 0 and not active:
                rem = idle_timeout - (time.monotonic() - last_activity)
                wait_s = max(0.05, min(1.0, rem))

            try:
                rlist, _, _ = select.select([srv, wake_r], [], [], wait_s)
            except InterruptedError:
                continue

            if wake_r in rlist:
                try:
                    while os.read(wake_r, 4096):
                        pass
                except BlockingIOError:
                    pass
                _reap_children()

            if srv not in rlist:
                continue

            while True:
                try:
                    conn, _ = srv.accept()
                except BlockingIOError:
                    break
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
                        break
                    raise

                conn.setblocking(True)
                fds: list[int] = []
                try:
                    req, fds = _recv_json_with_fds(conn, max_fds=3)
                except Exception:
                    for fd in fds:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    conn.close()
                    continue

                op = req.get("op")
                if op == "status":
                    resp = {
                        "pid": os.getpid(),
                        "socket": path,
                        "uptime_s": round(time.monotonic() - t_start, 2),
                        "requests": requests_served,
                        "active_children": len(active),
                        "preloaded": len(loaded),
                        "idle_timeout_s": idle_timeout,
                        "python": sys.executable,
                    }
                    try:
                        _send_json(conn, resp)
                    except OSError:
                        pass
                    conn.close()
                    continue

                if op == "stop":
                    stop_requested = True
                    try:
                        _send_json(conn, {"stopping": True, "pid": os.getpid()})
                    except OSError:
                        pass
                    conn.close()
                    break

                if op == "run":
                    # Flush parent buffers before fork so buffered bytes don't duplicate.
                    try:
                        sys.stdout.flush()
                        sys.stderr.flush()
                    except Exception:
                        pass

                    pid = os.fork()
                    if pid == 0:
                        # Child: close server/peer sockets immediately, then execute.
                        try:
                            signal.set_wakeup_fd(-1)
                        except Exception:
                            pass
                        for fd in (wake_r, wake_w, srv.fileno(), conn.fileno()):
                            try:
                                os.close(fd)
                            except OSError:
                                pass
                        for peer in active.values():
                            try:
                                os.close(peer.fileno())
                            except OSError:
                                pass
                        _run_in_child(req, fds)
                        os._exit(1)  # unreachable

                    # Parent: close our copies of the client's stdio fds.
                    for fd in fds:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    requests_served += 1
                    last_activity = time.monotonic()
                    try:
                        conn.sendall(_INT_STRUCT.pack(pid))
                        active[pid] = conn
                    except OSError:
                        conn.close()
                        active[pid] = conn
                    continue

                # Unknown op
                for fd in fds:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                conn.close()

        # Drain any active children before shutdown.
        while active:
            try:
                pid, status = os.waitpid(-1, 0)
            except ChildProcessError:
                break
            conn = active.pop(pid, None)
            if conn is not None:
                try:
                    conn.sendall(_INT_STRUCT.pack(_waitstatus_to_exitcode(status)))
                except OSError:
                    pass
                finally:
                    conn.close()
    finally:
        signal.set_wakeup_fd(prev_wakeup)
        os.close(wake_r)
        os.close(wake_w)
        srv.close()
        try:
            os.unlink(path)
        except OSError:
            pass
        parent_dir = Path(path).parent
        if parent_dir.name.startswith("ffs_daemon_scoped_"):
            try:
                parent_dir.rmdir()
            except OSError:
                pass
    return 0


def start_background(
    sock_path: str | None = None,
    *,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    startup_timeout: float = 30.0,
) -> dict[str, Any]:
    """Spawn the daemon detached in the background and wait until ready."""
    path = sock_path or default_socket_path()
    existing = query_daemon("status", sock_path=path, timeout=0.3)
    if existing is not None:
        return existing

    read_fd, write_fd = os.pipe()
    os.set_inheritable(write_fd, True)
    cmd = [
        sys.executable,
        "-m",
        "fastfuncstuff.cli.daemon",
        "_serve",
        "-socket",
        path,
        "-idle_timeout",
        str(idle_timeout),
        "-ready_fd",
        str(write_fd),
    ]
    env = dict(os.environ)
    env["FFS_DAEMON"] = "0"
    if sys.platform == "darwin":
        env.pop("FFS_AUDIT", None)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        pass_fds=(write_fd,),
        start_new_session=True,
        env=env,
    )
    os.close(write_fd)

    try:
        rlist, _, _ = select.select([read_fd], [], [], startup_timeout)
        if not rlist:
            proc.terminate()
            raise TimeoutError(f"ffs_daemon did not become ready within {startup_timeout:.0f}s")
        msg = os.read(read_fd, 64)
    finally:
        os.close(read_fd)

    if not msg.startswith(b"OK"):
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"ffs_daemon failed to start:\n{err.strip()}")
    if proc.stderr:
        proc.stderr.close()

    status = query_daemon("status", sock_path=path, timeout=2.0)
    if status is None:
        raise RuntimeError(f"ffs_daemon started but did not respond at {path}")
    return status


def stop_daemon(sock_path: str | None = None, timeout: float = 5.0) -> bool:
    """Ask a running daemon to shut down and wait until its socket disappears."""
    path = sock_path or default_socket_path()
    resp = query_daemon("stop", sock_path=path, timeout=1.0)
    if resp is None:
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not os.path.exists(path):
            return True
        time.sleep(0.02)
    return not os.path.exists(path)
