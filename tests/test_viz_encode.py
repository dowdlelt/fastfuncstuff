"""Movie files from frames that come one by one."""

import numpy as np
import pytest

from fastfuncstuff.viz import encode


def _frames(n=7, h=33, w=47):
    for k in range(n):
        yield np.full((h, w, 3), 30 * k, np.uint8)


@pytest.mark.parametrize("fmt", ["gif", "mp4"])
def test_every_frame_of_a_generator_is_written_in_order(tmp_path, fmt):
    if fmt == "mp4" and encode.find_ffmpeg() is None:
        pytest.skip("no ffmpeg")
    path = encode.write_movie(_frames(), str(tmp_path / f"m.{fmt}"), 10, fmt)
    if fmt == "gif":
        import imageio.v2 as imageio

        levels = [f[..., 0].mean() for f in imageio.mimread(path)]
    else:  # odd sides are padded to even ones
        import subprocess

        raw = subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True,
            check=True,
        ).stdout
        levels = np.frombuffer(raw, np.uint8).reshape(-1, 34 * 48).mean(1)
    np.testing.assert_allclose(levels, 30 * np.arange(7), atol=3)


def test_a_failing_ffmpeg_is_reported(tmp_path):
    if encode.find_ffmpeg() is None:
        pytest.skip("no ffmpeg")
    with pytest.raises(RuntimeError):
        encode.write_movie(_frames(), str(tmp_path / "missing" / "m.mp4"), 10, "mp4")
