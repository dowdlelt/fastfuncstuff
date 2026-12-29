"""Write ``(H, W, 3)`` uint8 frames as a small movie file.

mp4 goes through the system ffmpeg (h264, no pip dependency, a fraction of the size
of a GIF); GIF goes through imageio and is the fallback when ffmpeg is missing.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from itertools import chain
from pathlib import Path

import numpy as np

MOVIE_FORMATS = ("mp4", "gif")


def find_ffmpeg() -> str | None:
    """System ffmpeg binary path, if available."""
    return shutil.which("ffmpeg")


def default_movie_format() -> str:
    """mp4 when ffmpeg is on PATH, else gif."""
    return "mp4" if find_ffmpeg() else "gif"


def _write_mp4_ffmpeg(frames: Iterator[np.ndarray], path: str, fps: int, ffmpeg: str) -> None:
    first = next(frames)
    h, w = first.shape[:2]
    # h264 + yuv420p needs even dimensions. The border is repeated, so the added row does
    # not show on any background.
    pad = ((0, h % 2), (0, w % 2), (0, 0))
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w + w % 2}x{h + h % 2}", "-r", str(fps),
        "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", path,
    ]  # fmt: skip
    # Its messages go to a file: a pipe nobody reads while frames are written could fill up.
    with tempfile.TemporaryFile() as said:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=said, stderr=said)
        assert proc.stdin is not None
        try:
            for frame in chain([first], frames):
                proc.stdin.write(np.pad(frame, pad, mode="edge").tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass  # ffmpeg stopped, and says why
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if proc.wait() != 0:
            said.seek(0)
            raise RuntimeError(said.read().decode(errors="replace")[-500:])


def write_movie(frames: Iterable[np.ndarray], path: str, fps: int, fmt: str) -> str:
    """Write ``(H, W, 3)`` uint8 frames as a movie; return the path actually written.

    ``frames`` may be one ``(T, H, W, 3)`` array, or anything that yields them one by one, for
    a movie too long to hold in memory. An mp4 request without ffmpeg on PATH writes a GIF
    next to ``path`` instead.
    """
    if fmt not in MOVIE_FORMATS:
        raise ValueError(f"movie format must be one of {MOVIE_FORMATS}, got {fmt!r}")
    if fmt == "mp4":
        ffmpeg = find_ffmpeg()
        if ffmpeg is not None:
            _write_mp4_ffmpeg(iter(frames), path, fps, ffmpeg)
            return path
        gif_path = str(Path(path).with_suffix(".gif"))
        print(f"  ⚠️  no ffmpeg on PATH; writing GIF instead: {gif_path}")
        path = gif_path

    import imageio.v2 as imageio

    with imageio.get_writer(path, duration=1000.0 / max(fps, 1), loop=0) as out:
        for frame in frames:
            out.append_data(frame)  # ty: ignore
    return path


def movie_path(prefix: str, fmt: str) -> str:
    """``prefix`` with the container extension, unless it already names one."""
    p = Path(prefix)
    if p.suffix.lower().lstrip(".") in MOVIE_FORMATS:
        return str(p)
    return f"{prefix}.{fmt}"
