"""Standard-library macOS coordinator. Never imports the computational stack."""

from __future__ import annotations

import os
import select
import signal
import socket
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from . import _daemon_policy as policy
from . import daemon as d

_MAX_WORKERS = 4
_SPARE_SECONDS = 60
_IMPORT_ENV = (
    "FFS_NUM_THREADS",
    "SLURM_CPUS_PER_TASK",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONIOENCODING",
    "PYTHONUNBUFFERED",
    "MPLBACKEND",
)


def _fingerprint(env):
    return {
        k: v
        for k, v in env.items()
        if k in _IMPORT_ENV or k.startswith(("NUMBA_", "PYTORCH_", "TORCH_"))
    }


def _compatible(req):
    # Inter-op thread counts cannot be reconfigured once parallel work begins.
    return (
        req.get("installation") == d._installation()
        and not req["env"].get("FFS_AUDIT")
        and not policy.needs_cold(req["module"], req["argv"])
        and _fingerprint(req["env"]) == _fingerprint(os.environ)
        and not any(arg.lower().split("=")[-1].startswith("cpu,") for arg in req["argv"])
    )


def _reply(conn, value):
    with conn, suppress(OSError):
        conn.sendall(d._INT_STRUCT.pack(value))


@dataclass
class Worker:
    proc: subprocess.Popen
    channel: socket.socket
    ready: bool = False
    client: socket.socket | None = None
    leaving: bool = False  # runs a single-use job, and its replacement is not started yet
    idle_since: float = 0
    rss: int = 0

    def close(self, *, interrupt=False):
        self.channel.close()
        if not interrupt and self.ready:
            # Let idle interpreters finish multiprocessing and atexit cleanup.
            with suppress(subprocess.TimeoutExpired):
                self.proc.wait(timeout=0.25)
        if self.proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc.wait()


class Pool:
    def __init__(self, path, preload):
        self.path = path
        self.preload = preload
        self.workers: list[Worker] = []
        self.pending = {}
        self.started = self.activity = time.monotonic()
        self.requests = self.recycled = self.preloaded = 0
        self.stopping = False
        self.single_use = 0
        self.limit = _MAX_WORKERS
        self.retry_after = 0.0

    def spawn(self):
        parent, child = socket.socketpair()
        with child:
            proc = subprocess.Popen(
                [sys.executable, "-m", "fastfuncstuff._daemon_worker", str(child.fileno())],
                pass_fds=(child.fileno(),),
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        worker = Worker(proc, parent)
        self.workers.append(worker)
        d._send_json(parent, {"preload": self.preload})
        return worker

    def status(self):
        return dict(
            pid=os.getpid(),
            socket=self.path,
            backend="persistent",
            uptime_s=time.monotonic() - self.started,
            requests=self.requests,
            preloaded=self.preloaded,
            workers=len(self.workers),
            active_children=sum(w.client is not None for w in self.workers),
            idle=sum(w.ready and w.client is None for w in self.workers),
            queued=len(self.pending),
            recycled=self.recycled,
            single_use=self.single_use,
            worker_rss=sum(w.rss for w in self.workers),
        )

    def accept(self, conn):
        fds = []
        try:
            conn.settimeout(2)
            req, fds = d._recv_json_with_fds(conn)
            if not isinstance(req, dict):
                return
            op = req.get("op")
            if op == "status":
                d._send_json(conn, self.status())
            elif op == "stop":
                self.stopping = True
                d._send_json(conn, {"stopping": True, "pid": os.getpid()})
            elif (
                op == "pool_run"
                and len(fds) == 3
                and _compatible(req)
                and (self.workers or time.monotonic() >= self.retry_after)
            ):
                conn.sendall(d._INT_STRUCT.pack(d._POOL_ACK))
                # Decide in the coordinator, even for direct protocol clients.
                req["reuse"] = req["module"] in policy.REUSABLE
                self.pending[conn] = (req, fds)
                fds = []
                self.activity = time.monotonic()
            else:
                _reply(conn, 0)  # safe cold fallback before accepting ownership
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError):
            pass
        finally:
            for fd in fds:
                os.close(fd)
            if conn not in self.pending:
                conn.close()

    def schedule(self):
        now = time.monotonic()
        for w in self.workers.copy():
            if not w.ready or w.client:
                continue
            if self.pending:
                w.client = next(iter(self.pending))
                req, fds = self.pending.pop(w.client)
                try:
                    d._send_json(w.channel, req, fds)
                    self.requests += 1
                    if not req["reuse"]:
                        self.single_use += 1
                        w.leaving = True
                except OSError:
                    self.remove(w, 1)
                finally:
                    for fd in fds:
                        os.close(fd)
            elif len(self.workers) > 1 and now - w.idle_since >= _SPARE_SECONDS:
                self.remove(w)
        busy = sum(w.client is not None for w in self.workers)
        # A single-use worker does not come back. Load its replacement while it works, or
        # the next command waits for the imports (~1.2 s, longer than many whole jobs).
        # Once per job: a spare that outlives _SPARE_SECONDS is dropped, not renewed.
        ahead = int(any(w.leaving for w in self.workers))
        target = min(self.limit, max(1, busy + len(self.pending) + ahead))
        while len(self.workers) < target and now >= self.retry_after:
            try:
                self.spawn()
            except OSError:
                self.backoff()
                break
        for w in self.workers:
            w.leaving = False

    def backoff(self):
        # A failed expansion must not terminate unrelated running jobs or
        # trigger a tight respawn loop under memory pressure.
        self.retry_after = time.monotonic() + 5
        if not self.workers:
            for conn, (_, fds) in self.pending.items():
                for fd in fds:
                    os.close(fd)
                _reply(conn, 1)
            self.pending.clear()

    def remove(self, w, rc=1, *, interrupt=False):
        self.workers.remove(w)
        w.close(interrupt=interrupt)
        if w.client:
            _reply(w.client, rc)
        self.activity = time.monotonic()
        self.recycled += 1

    def receive(self, w):
        try:
            msg, _ = d._recv_json_with_fds(w.channel, 0)
        except (EOFError, OSError):
            # A native abort closes the control socket before waitpid completes.
            try:
                code = w.proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                code = 1
            if not w.ready:
                self.remove(w)
                self.backoff()
                return
            self.remove(w, 128 - code if code < 0 else code or 1)
            return
        w.rss = msg["rss"]
        if msg.get("available") and w.rss:
            # Reserve at least one more worker's footprint for the OS and the job.
            spare = max(0, msg["available"] // max(w.rss, 512 * 1024**2) - 1)
            self.limit = min(_MAX_WORKERS, len(self.workers) + spare)
        if not w.ready:
            self.preloaded = msg["preloaded"]
            w.ready = True
        elif msg["retire"]:
            self.remove(w, msg["rc"])
            return
        else:
            _reply(w.client, msg["rc"])
            w.client = None
        w.idle_since = self.activity = time.monotonic()

    def cancel(self, conn):
        try:
            data = conn.recv(1)
        except OSError:
            data = b""
        sig = signal.SIGINT if data == bytes([signal.SIGINT]) else signal.SIGTERM
        if conn in self.pending:
            _, fds = self.pending.pop(conn)
            for fd in fds:
                os.close(fd)
            _reply(conn, 128 + sig)
            return
        for w in self.workers:
            if w.client is conn:
                # A tool may catch SIGINT. Never let a cancelled interpreter be reused.
                self.remove(w, 128 + sig, interrupt=True)
                return

    def stop(self, *_):
        self.stopping = True

    def loop(self, server, idle_timeout, ready_fd):
        first = self.spawn()
        first.channel.settimeout(30)
        self.receive(first)
        if not first.ready:
            raise RuntimeError("ffs_daemon worker failed during preload")
        first.channel.settimeout(None)
        if ready_fd is not None:
            os.write(ready_fd, b"OK\n")
            os.close(ready_fd)
        while not self.stopping:
            self.schedule()
            clients = list(self.pending) + [w.client for w in self.workers if w.client]
            if (
                not clients
                and idle_timeout > 0
                and time.monotonic() - self.activity >= idle_timeout
            ):
                break
            channels = [w.channel for w in self.workers]
            readable, _, _ = select.select([server, *clients, *channels], [], [], 0.5)
            for conn in clients:
                if conn in readable:
                    self.cancel(conn)
            for w in self.workers.copy():
                if w.channel in readable:
                    self.receive(w)
            if server in readable:
                self.accept(server.accept()[0])

    def close(self):
        for conn in list(self.pending):
            _, fds = self.pending.pop(conn)
            for fd in fds:
                os.close(fd)
            _reply(conn, 143)
        for w in self.workers.copy():
            self.remove(w, 143, interrupt=w.client is not None)


def serve_pool(path, idle_timeout, preload, ready_fd):
    pool = Pool(path, preload)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(path)
        try:
            os.chmod(path, 0o600)
            server.listen(64)
            signal.signal(signal.SIGTERM, pool.stop)
            signal.signal(signal.SIGINT, pool.stop)
            pool.loop(server, idle_timeout, ready_fd)
        finally:
            pool.close()
            with suppress(FileNotFoundError):
                os.unlink(path)
            parent = Path(path).parent
            if parent.name.startswith("ffs_daemon_scoped_"):
                with suppress(OSError):
                    parent.rmdir()
    return 0
