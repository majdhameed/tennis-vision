"""Acceptance tests for Task 1.3."""

import matplotlib

matplotlib.use("Agg")  # Draw off-screen, so no window opens during tests.

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.utils.visualization import show_frame
from src.video.transforms import bgr_to_rgb


@pytest.fixture
def bgr_frame() -> np.ndarray:
    """A 4x6 frame where every channel has a different value."""
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frame[:, :] = (200, 100, 50)  # blue, green, red
    return frame


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> list[tuple[np.ndarray, str]]:
    """Record the image and title on the current axes whenever plt.show runs."""
    records: list[tuple[np.ndarray, str]] = []

    def record(*args: object, **kwargs: object) -> None:
        axes = plt.gca()
        image = np.asarray(axes.images[0].get_array())
        records.append((image, axes.get_title()))

    plt.close("all")
    monkeypatch.setattr(plt, "show", record)
    yield records
    plt.close("all")


def test_converts_channel_order(bgr_frame: np.ndarray) -> None:
    assert bgr_to_rgb(bgr_frame)[0, 0].tolist() == [50, 100, 200]


def test_keeps_shape_and_dtype(bgr_frame: np.ndarray) -> None:
    rgb = bgr_to_rgb(bgr_frame)
    assert rgb.shape == bgr_frame.shape
    assert rgb.dtype == np.uint8


def test_does_not_move_pixels(bgr_frame: np.ndarray) -> None:
    bgr_frame[1, 4] = (10, 20, 30)
    assert bgr_to_rgb(bgr_frame)[1, 4].tolist() == [30, 20, 10]


def test_does_not_modify_the_input(bgr_frame: np.ndarray) -> None:
    original = bgr_frame.copy()
    bgr_to_rgb(bgr_frame)
    assert np.array_equal(bgr_frame, original)


def test_shows_true_colors(
    bgr_frame: np.ndarray, shown: list[tuple[np.ndarray, str]]
) -> None:
    show_frame(bgr_frame)
    assert len(shown) == 1
    image, title = shown[0]
    assert image[0, 0].tolist() == [50, 100, 200]
    assert title == ""


def test_shows_the_title(
    bgr_frame: np.ndarray, shown: list[tuple[np.ndarray, str]]
) -> None:
    show_frame(bgr_frame, title="Frame 0")
    assert shown[0][1] == "Frame 0"
