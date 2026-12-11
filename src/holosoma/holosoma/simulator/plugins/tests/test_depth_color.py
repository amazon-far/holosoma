"""Unit tests for colorize_depth (pure numpy/cv2; no simulator)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from holosoma.simulator.plugins.depth_color import colorize_depth

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize(("depth_range", "allowed_differing"), [((0.1, 5.0), 0), ((0.5, 100.0), 1)])
def test_colorize_depth_tracks_the_reference_ramp(depth_range: tuple[float, float], allowed_differing: int) -> None:
    # Against the rounded reference, so a rounding-mode change or brightness bias fails.
    lo, hi = depth_range
    sweep: npt.NDArray[np.float32] = np.linspace(lo - 1.0, hi + 1.0, 20000, dtype=np.float32).reshape(100, 200)
    reference = ((1.0 - (np.clip(sweep, lo, hi) - lo) / (hi - lo)) * 255.0).round().astype(np.uint8)
    got = colorize_depth(sweep, depth_range, "gray")[..., 0]

    deviation = np.abs(got.astype(np.int16) - reference.astype(np.int16))
    assert deviation.max() <= 1, "the ramp may differ by at most one level"
    # Samples within float32 ULPs of a half step may round either way depending on the SIMD path.
    assert int(np.count_nonzero(deviation)) <= allowed_differing + 8
    # Monotone and spanning the full range: near stays brightest, far darkest.
    assert got[0, 0] == 255 and got[-1, -1] == 0
    assert np.all(np.diff(got.ravel().astype(np.int16)) <= 0)


@pytest.mark.parametrize("channel_axis", [False, True], ids=["hw", "hw1"])
def test_colorize_depth_leaves_the_caller_array_untouched(channel_axis: bool) -> None:
    # The input is the host snapshot shared with every other consumer of the stream.
    dep: npt.NDArray[np.float32] = np.array([[0.5, np.inf], [np.nan, 7.0]], np.float32)
    if channel_axis:
        dep = dep[..., None]
    before = dep.copy()
    colorize_depth(dep, (0.1, 5.0), "gray")
    assert np.array_equal(dep, before, equal_nan=True)


def test_colorize_depth_colormapped_output_is_the_ramp_byte_in_rgb() -> None:
    # Every other case here uses "gray", which skips both the colormap lookup and the BGR->RGB
    # reorder. This pins the colorized path end to end: the mid-range depth must produce exactly
    # cv2's inferno entry for its ramp byte, in RGB order.
    import cv2

    lo, hi = 0.0, 4.0
    depth: npt.NDArray[np.float32] = np.full((2, 3), 1.0, np.float32)
    expected_gray = round((1.0 - (1.0 - lo) / (hi - lo)) * 255.0)  # 191
    bgr = cv2.applyColorMap(np.full((1, 1), expected_gray, np.uint8), cv2.COLORMAP_INFERNO)
    expected_rgb = bgr[0, 0][::-1]

    out = colorize_depth(depth, (lo, hi), "inferno")
    assert out.shape == (2, 3, 3) and out.dtype == np.uint8
    assert np.array_equal(out, np.broadcast_to(expected_rgb, (2, 3, 3)))


def test_colorize_depth_maps_negative_infinity_to_the_far_plane() -> None:
    # 0 is "far" because the ramp is inverted (near -> 255).
    got = colorize_depth(np.full((4, 4), -np.inf, np.float32), (0.1, 5.0), "gray")
    assert np.array_equal(got, np.zeros((4, 4, 3), np.uint8))
