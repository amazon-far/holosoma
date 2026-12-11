"""Unit tests for tile_images (pure numpy/cv2; no simulator)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from holosoma.simulator.plugins.viz.image_grid import _BORDER, _draw_label, tile_images

pytestmark = pytest.mark.no_sim

_B = 2 * _BORDER  # per-cell growth in each dimension from the white border


def _blank(h: int, w: int) -> npt.NDArray[np.uint8]:
    return np.zeros((h, w, 3), np.uint8)


@pytest.mark.parametrize(
    ("images", "layout", "expected"),
    [
        pytest.param([_blank(10, 12)], None, (10 + _B, 12 + _B, 3), id="single"),
        # auto near-square: cols=ceil(sqrt(2))=2 -> 1 row
        pytest.param([_blank(8, 8)] * 2, None, (8 + _B, 2 * (8 + _B), 3), id="two_in_a_row"),
        pytest.param([_blank(8, 8)] * 3, None, (2 * (8 + _B), 2 * (8 + _B), 3), id="three_padded_2x2"),
        # cell = max(h)=12, max(w)=10
        pytest.param(
            [_blank(6, 10), _blank(12, 4), _blank(8, 8), _blank(5, 5)],
            None,
            (2 * (12 + _B), 2 * (10 + _B), 3),
            id="mixed_sizes_common_cell",
        ),
        pytest.param([_blank(8, 8)] * 2, (1, 3), (8 + _B, 3 * (8 + _B), 3), id="explicit_layout"),
    ],
)
def test_grid_shape(
    images: list[npt.NDArray[np.uint8]], layout: tuple[int, int] | None, expected: tuple[int, int, int]
) -> None:
    g = tile_images(images, layout=layout)
    assert tuple(g.shape) == expected
    assert g.dtype == np.uint8


def test_letterbox_preserves_aspect_with_pad_bars() -> None:
    # A wide image (4x12) tiled with a tall one (12x4) -> 12x12 cells. The wide image keeps its
    # 1:3 aspect: scaled to 4x12 inside a 12x12 cell, leaving pad_value bars above and below.
    wide: npt.NDArray[np.uint8] = np.full((4, 12, 3), 200, np.uint8)
    tall: npt.NDArray[np.uint8] = np.full((12, 4, 3), 200, np.uint8)
    g = tile_images([wide, tall], layout=(1, 2), pad_value=0)
    cell = 12 + _B
    # First cell interior (drop the white border): the wide image fills the full 12 width but only
    # the middle 4 rows; the top rows are pad_value (0) letterbox bars, the centre band is the image.
    interior = g[_BORDER : cell - _BORDER, _BORDER : cell - _BORDER]  # 12x12 cell interior
    assert int(interior[0].max()) == 0  # top row is a letterbox bar (would be 200 if stretched)
    assert int(interior[6].max()) == 200  # centre band holds the (aspect-preserved) image


def test_pad_value_fills_trailing_cells() -> None:
    g = tile_images([np.full((4, 4, 3), 100, np.uint8)] * 3, layout=(2, 2), pad_value=7)
    # The 4th (padded) cell is bottom-right; its interior pixels (inside the border) equal pad_value.
    cell = 4 + _B
    interior = g[cell + _BORDER : 2 * cell - _BORDER, cell + _BORDER : 2 * cell - _BORDER]
    assert int(interior.min()) == 7 and int(interior.max()) == 7


def test_labels_draw_pixels() -> None:
    # Drawing a label must alter the cell (text is white-on-black over a mid-grey fill).
    img: npt.NDArray[np.uint8] = np.full((40, 80, 3), 128, np.uint8)
    plain = tile_images([img.copy()])
    labeled = tile_images([img.copy()], labels=["cam0"])
    assert not np.array_equal(plain, labeled)


def test_short_label_stays_one_line() -> None:
    # A continuous label that fits draws on a single line (only the top band has text).
    cell: npt.NDArray[np.uint8] = np.full((48, 240, 3), 0, np.uint8)
    _draw_label(cell, "env0/front")
    assert cell[4:18].max() > 200  # first line drawn
    assert cell[22:].max() == 0  # nothing wrapped onto a second line


def test_label_wraps_at_delimiter_when_too_wide() -> None:
    # Too wide for one line -> wraps at "/"/":" onto stacked lines (text in two bands).
    cell: npt.NDArray[np.uint8] = np.full((64, 90, 3), 0, np.uint8)
    _draw_label(cell, "env0/front_camera:rgb")
    assert cell[4:18].max() > 200 and cell[20:40].max() > 200  # two lines present


def test_label_never_clips_right_edge() -> None:
    # An unbreakable over-long segment must shrink to fit, never clip past the right edge.
    cell: npt.NDArray[np.uint8] = np.full((40, 60, 3), 0, np.uint8)
    _draw_label(cell, "env12/extremely_long_camera_name_xyz")
    assert not (cell[:, -2:] > 50).any()  # rightmost columns untouched by text


@pytest.mark.parametrize(
    ("images", "kwargs", "match"),
    [
        pytest.param(
            [_blank(8, 8)] * 2, {"labels": ["only_one"]}, "labels has 1 entries but there are 2 images", id="labels"
        ),
        pytest.param([], {}, "at least one", id="empty"),
        pytest.param([np.zeros((8, 8), np.uint8)], {}, "H.W.3", id="wrong_shape"),
        pytest.param([_blank(4, 4)] * 5, {"layout": (2, 2)}, "cells", id="layout_too_small"),
    ],
)
def test_invalid_input_raises(images: list[npt.NDArray[np.uint8]], kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        tile_images(images, **kwargs)
