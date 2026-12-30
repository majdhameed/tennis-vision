"""Acceptance tests for Task 1.5."""

import numpy as np
import pytest

from src.utils.visualization import draw_box, draw_marker

GREEN = (0, 255, 0)
RED = (0, 0, 255)


@pytest.fixture
def frame() -> np.ndarray:
    """A black frame, 80 pixels high and 120 pixels wide."""
    return np.zeros((80, 120, 3), dtype=np.uint8)


def test_box_edges_are_at_the_given_points(frame: np.ndarray) -> None:
    result = draw_box(frame, (20, 30), (100, 60), color=GREEN)
    assert result[30, 60].tolist() == list(GREEN)  # top edge
    assert result[60, 60].tolist() == list(GREEN)  # bottom edge
    assert result[45, 20].tolist() == list(GREEN)  # left edge
    assert result[45, 100].tolist() == list(GREEN)  # right edge


def test_box_is_an_outline(frame: np.ndarray) -> None:
    result = draw_box(frame, (20, 30), (100, 60))
    assert not result[45, 60].any()


def test_box_label_is_optional_and_adds_pixels(frame: np.ndarray) -> None:
    plain = draw_box(frame, (20, 30), (100, 60))
    labeled = draw_box(frame, (20, 30), (100, 60), label="P1")
    assert np.count_nonzero(labeled) > np.count_nonzero(plain)


def test_marker_is_at_the_given_point(frame: np.ndarray) -> None:
    result = draw_marker(frame, (90, 20), radius=6, color=RED)
    rows, columns = result.any(axis=2).nonzero()
    assert rows.mean() == pytest.approx(20, abs=1)
    assert columns.mean() == pytest.approx(90, abs=1)


def test_marker_uses_the_radius_and_color(frame: np.ndarray) -> None:
    small = draw_marker(frame, (60, 40), radius=4, color=RED)
    large = draw_marker(frame, (60, 40), radius=15, color=RED)
    assert np.count_nonzero(large) > np.count_nonzero(small)
    assert (large == RED).all(axis=2).any()


def test_drawing_returns_a_copy(frame: np.ndarray) -> None:
    for result in (
        draw_box(frame, (20, 30), (100, 60), label="P1"),
        draw_marker(frame, (60, 40)),
    ):
        assert result.shape == frame.shape
        assert result.dtype == np.uint8
        assert result.any()
    assert not frame.any()
