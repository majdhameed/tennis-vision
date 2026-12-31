"""Acceptance tests for Task 2.1."""

import numpy as np
import pytest

from src.detection.heatmap import make_heatmap

HEIGHT, WIDTH = 40, 60


def test_shape_and_dtype() -> None:
    heatmap = make_heatmap((20, 10), HEIGHT, WIDTH, sigma=2.0)
    assert heatmap.shape == (HEIGHT, WIDTH)
    assert heatmap.dtype == np.float32


def test_peak_is_one_at_the_ball() -> None:
    heatmap = make_heatmap((45, 12), HEIGHT, WIDTH, sigma=2.0)
    row, column = np.unravel_index(heatmap.argmax(), heatmap.shape)
    assert (column, row) == (45, 12)
    assert heatmap.max() == pytest.approx(1.0)


def test_values_stay_between_zero_and_one() -> None:
    heatmap = make_heatmap((20.3, 10.7), HEIGHT, WIDTH, sigma=3.0)
    assert heatmap.min() >= 0.0
    assert heatmap.max() <= 1.0


def test_value_one_sigma_away() -> None:
    heatmap = make_heatmap((30, 20), HEIGHT, WIDTH, sigma=4.0)
    neighbors = [heatmap[20, 34], heatmap[20, 26], heatmap[24, 30], heatmap[16, 30]]
    assert neighbors == pytest.approx([0.6065] * 4, abs=1e-3)


def test_fades_to_nothing_far_away() -> None:
    heatmap = make_heatmap((10, 10), HEIGHT, WIDTH, sigma=2.0)
    assert heatmap[35, 55] == pytest.approx(0.0, abs=1e-6)


def test_larger_sigma_makes_a_wider_blob() -> None:
    narrow = make_heatmap((30, 20), HEIGHT, WIDTH, sigma=1.5)
    wide = make_heatmap((30, 20), HEIGHT, WIDTH, sigma=5.0)
    assert (wide > 0.5).sum() > (narrow > 0.5).sum()


def test_keeps_fractional_positions() -> None:
    heatmap = make_heatmap((20.5, 10), HEIGHT, WIDTH, sigma=2.0)
    # The ball is halfway between two pixels, so neither one is favored.
    assert heatmap[10, 20] == pytest.approx(heatmap[10, 21])
    assert heatmap[10, 20] > heatmap[10, 19]
    assert heatmap.max() < 1.0


def test_ball_in_the_corner_is_cut_off() -> None:
    heatmap = make_heatmap((0, 0), HEIGHT, WIDTH, sigma=2.0)
    assert heatmap.shape == (HEIGHT, WIDTH)
    assert heatmap[0, 0] == pytest.approx(1.0)
    assert heatmap[-1, -1] == pytest.approx(0.0, abs=1e-6)


def test_invisible_ball_gives_an_empty_heatmap() -> None:
    heatmap = make_heatmap(None, HEIGHT, WIDTH, sigma=2.0)
    assert heatmap.shape == (HEIGHT, WIDTH)
    assert heatmap.dtype == np.float32
    assert not heatmap.any()
