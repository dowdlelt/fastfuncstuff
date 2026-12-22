"""Bring a unit's input files to local disk: local trees are read in place, S3 is cached.

Only downloaded copies are ever handed to the pruner; a private dataset's original files
are never registered as artifacts, so pruning cannot touch them.
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import os
import shutil
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .census import LocalSource, S3Source


def source_from_manifest(manifest: dict) -> LocalSource | S3Source:
    src = manifest["source"]
    if src["kind"] == "s3":
        bucket, _, prefix = src["uri"][5:].partition("/")
        return S3Source(prefix.strip("/"), bucket=bucket)
    # a bundled host set names its data relative to the root it runs from
    return LocalSource(Path(os.path.expandvars(src["uri"])))


# One lock per cached file: a unit that needs a file the downloader is on waits for it
# instead of fetching it a second time.
_FILE_LOCKS: dict[Path, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _file_lock(dest: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(dest, threading.Lock())


def fetch(manifest: dict, rels: list[str], cache_dir: Path) -> tuple[dict[str, Path], list[Path]]:
    """Local path per input, and the list of files this call downloaded (prunable)."""
    src = source_from_manifest(manifest)
    paths: dict[str, Path] = {}
    downloaded: list[Path] = []
    for rel in rels:
        if isinstance(src, LocalSource):
            p = src.root / rel
            if not p.exists():
                raise FileNotFoundError(p)
            paths[rel] = p
            continue
        dest = Path(cache_dir) / manifest["dataset_id"] / rel
        with _file_lock(dest):
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Per-process and per-thread: parallel workers may fetch a file units share
                # (a stimulus set); the rename is atomic.
                part = dest.with_name(f"{dest.name}.part{os.getpid()}-{threading.get_ident()}")
                url = f"{src._host}/{urllib.parse.quote(src.prefix + rel)}"
                download(url, part)
                part.replace(dest)
                downloaded.append(dest)
        paths[rel] = dest
    return paths, downloaded


def elsewhere(dest: Path, fresh_s: float = 60.0) -> bool:
    """Whether another process is downloading ``dest`` now (its part file still grows)."""
    mine = f".part{os.getpid()}-"
    for p in dest.parent.glob(f"{glob.escape(dest.name)}.part*"):
        with contextlib.suppress(OSError):
            if mine not in p.name and time.time() - p.stat().st_mtime < fresh_s:
                return True
    return False


class Downloader:
    """Fetches the inputs of the units coming up, in order, while the current one runs.

    ``want`` replaces the list; a download under way finishes first. Files another worker is
    fetching are skipped, and a unit that cannot be fetched is reported once and left for its
    own claim to fail on."""

    def __init__(self, cache: Path, stop: Callable[[], bool] = lambda: False):
        self.cache = Path(cache)
        self.stop = stop
        self._todo: list[tuple[int, dict, list[str]]] = []
        self._failed: set[int] = set()
        self._closed = False
        self._cv = threading.Condition()
        self._idle = True
        self._thread = threading.Thread(target=self._run, name="downloads", daemon=True)
        self._thread.start()

    def want(self, units: list[tuple[int, dict, list[str]]]) -> None:
        """``(unit id, manifest, inputs)`` in the order they will be needed."""
        with self._cv:
            self._todo = [
                (i, m, [r])
                for i, m, rels in units
                if i not in self._failed and m.get("source", {}).get("kind") == "s3"
                for r in rels
            ]
            self._idle = not self._todo
            self._cv.notify_all()

    def wait_idle(self, timeout: float | None = None) -> bool:
        with self._cv:
            return self._cv.wait_for(lambda: self._idle, timeout)

    def close(self) -> None:
        """Let the file under way finish (a killed thread leaves a part file) and stop."""
        with self._cv:
            self._closed, self._todo = True, []
            self._cv.notify_all()
        self._thread.join()

    def _run(self) -> None:
        while True:
            with self._cv:
                if not self._todo:
                    self._idle = True
                    self._cv.notify_all()
                self._cv.wait_for(lambda: self._todo or self._closed)
                if self._closed:
                    return
                uid, manifest, rels = self._todo.pop(0)
            if uid in self._failed or self.stop():
                continue
            if elsewhere(self.cache / manifest["dataset_id"] / rels[0]):
                continue
            try:
                fetch(manifest, rels, self.cache)
            except Exception as e:  # noqa: BLE001 - the claim fetches again and reports it
                self._failed.add(uid)
                print(
                    f"    download ahead for unit {uid} failed: {type(e).__name__}: {e}", flush=True
                )


RANGE_PARTS = 8  # 12-02, Chronos <- OpenNeuro: 1 stream 6.4 MB/s, 8 ranges 28, 16 ranges 24
RANGE_MIN_BYTES = 32 << 20


def download(url: str, dest: Path, parts: int = RANGE_PARTS) -> None:
    """``url`` to ``dest``, as ``parts`` concurrent byte ranges when the file is large.

    One S3 stream runs at a fraction of the link; the bench's per-unit time was mostly the
    input download (a 723 MB run: 113 s of a 140 s unit). Any server that does not answer a
    range request with 206 gets the single stream."""
    size = 0
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            size = int(r.headers.get("Content-Length") or 0)
            ranged = r.headers.get("Accept-Ranges", "").lower() == "bytes"
    except (OSError, ValueError):
        ranged = False
    if not ranged or size < RANGE_MIN_BYTES or parts < 2:
        with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        return
    from concurrent.futures import ThreadPoolExecutor

    step = -(-size // parts)
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, size)

        def get(a: int) -> None:
            b = min(size, a + step) - 1
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"range request answered {r.status}")
                off = a
                while chunk := r.read(1 << 20):
                    os.pwrite(fd, chunk, off)
                    off += len(chunk)
            if off != b + 1:
                raise OSError(f"range {a}-{b} ended at {off - 1}")

        with ThreadPoolExecutor(parts) as ex:
            list(ex.map(get, range(0, size, step)))
    finally:
        os.close(fd)


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()
