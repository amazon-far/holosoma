"""Delivered movies when the simulator's OpenCV bundle cannot encode them."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from holosoma.utils import video_utils

imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")

pytestmark = pytest.mark.no_sim


@pytest.fixture
def no_opencv_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fault injection at the native codec boundary; the fallback and file
    # encoding remain real and are checked through independently decoded pixels.
    monkeypatch.setattr(
        video_utils.cv2,
        "VideoWriter",
        lambda *_args: SimpleNamespace(isOpened=lambda: False, release=lambda: None),
    )


def test_video_without_opencv_codec_preserves_frames_and_dimensions(tmp_path: Path, no_opencv_encoder: None) -> None:
    frames = np.zeros((72, 98, 130, 3), dtype=np.uint8)
    for index, frame in enumerate(frames):
        left = 15 if index < 24 or index >= 48 else 75
        frame[30:60, left : left + 20, 0] = 255
    movie = video_utils.create_video(frames, 50, tmp_path, output_format="mp4", wandb_logging=False)
    assert movie is not None and movie.is_file()
    decoder = imageio_ffmpeg.read_frames(str(movie), pix_fmt="rgb24")
    try:
        metadata = next(decoder)
        assert metadata["size"] == (130, 98), "encoder resized non-macroblock frame dimensions"
        assert metadata["fps"] == 50
        assert metadata["codec"] == "mpeg4"
        frame_count = 0
        for index, raw in enumerate(decoder):
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape(98, 130, 3).astype(np.int16)
            rows, cols = np.nonzero((rgb[..., 0] > rgb[..., 1] + 40) & (rgb[..., 0] > rgb[..., 2] + 40))
            assert cols.size > 500
            assert abs(float(rows.mean()) - 44.5) < 1
            expected_col = 24.5 if index < 24 or index >= 48 else 84.5
            assert abs(float(cols.mean()) - expected_col) < 1, "encoded video lost or reordered motion"
            frame_count += 1
        assert frame_count == 72
    finally:
        decoder.close()
    assert list(tmp_path.iterdir()) == [movie]
