"""Bring a unit's input files to local disk: local trees are read in place, S3 is cached.

Only downloaded copies are ever handed to the pruner; a private dataset's original files
are never registered as artifacts, so pruning cannot touch them.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import urllib.parse
import urllib.request
from pathlib import Path

from .census import LocalSource, S3Source


def source_from_manifest(manifest: dict) -> LocalSource | S3Source:
    src = manifest["source"]
    if src["kind"] == "s3":
        bucket, _, prefix = src["uri"][5:].partition("/")
        return S3Source(prefix.strip("/"), bucket=bucket)
    # a bundled host set names its data relative to the root it runs from
    return LocalSource(Path(os.path.expandvars(src["uri"])))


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
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Per-process and per-thread: parallel workers, and a worker's prefetch of the next
            # unit, may fetch a file units share (a stimulus set); the rename is atomic.
            part = dest.with_name(f"{dest.name}.part{os.getpid()}-{threading.get_ident()}")
            url = f"{src._host}/{urllib.parse.quote(src.prefix + rel)}"
            download(url, part)
            part.replace(dest)
            downloaded.append(dest)
        paths[rel] = dest
    return paths, downloaded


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
