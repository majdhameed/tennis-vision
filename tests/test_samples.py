"""Acceptance tests for Task 2.3."""

import numpy as np
import pytest
import torch

from src.detection.samples import make_sample

HEIGHT, WIDTH = 36, 64
Color = tuple[int, int, int]


def solid_frame(color: Color = (0, 0, 0), height: int = 108, width: int = 192) -> np.ndarray:
    """A frame filled with one BGR color."""
    return np.full((height, width, 3), color, dtype=np.uint8)


def peak(target: torch.Tensor) -> tuple[int, int]:
    """The (x, y) position of the brightest pixel in a (1, H, W) target."""
    row, column = np.unravel_index(int(target.argmax()), tuple(target.shape[1:]))
    return int(column), int(row)


def test_shapes_and_dtypes() -> None:
    inputs, target = make_sample([solid_frame()] * 3, (90, 60), HEIGHT, WIDTH, sigma=2.0)
    assert inputs.shape == (9, HEIGHT, WIDTH)
    assert target.shape == (1, HEIGHT, WIDTH)
    assert inputs.dtype == target.dtype == torch.float32


def test_number_of_frames_sets_the_channels() -> None:
    inputs, _ = make_sample([solid_frame()] * 5, None, HEIGHT, WIDTH, sigma=2.0)
    assert inputs.shape == (15, HEIGHT, WIDTH)


def test_channels_are_rgb_with_the_oldest_frame_first() -> None:
    colors = [(30, 20, 10), (60, 50, 40), (90, 80, 70)]  # blue, green, red
    inputs, _ = make_sample([solid_frame(c) for c in colors], None, HEIGHT, WIDTH, sigma=2.0)
    channel_means = (inputs.mean(dim=(1, 2)) * 255).tolist()
    assert channel_means == pytest.approx([10, 20, 30, 40, 50, 60, 70, 80, 90], abs=0.5)


def test_label_is_scaled_with_the_frame() -> None:
    _, target = make_sample([solid_frame()] * 3, (90, 60), HEIGHT, WIDTH, sigma=2.0)
    assert peak(target) == (30, 20)


def test_each_axis_has_its_own_scale() -> None:
    frame = solid_frame(height=72, width=256)
    _, target = make_sample([frame] * 3, (200, 20), HEIGHT, WIDTH, sigma=2.0)
    assert peak(target) == (50, 10)


def test_blob_lands_on_the_ball() -> None:
    frame = solid_frame()
    frame[45:48, 120:123] = 255
    inputs, target = make_sample([solid_frame(), solid_frame(), frame], (121, 46), HEIGHT, WIDTH, sigma=2.0)
    assert peak(target) == peak(inputs[-1:])


def test_tiny_objects_survive_shrinking() -> None:
    # A single bright pixel must leave a trace wherever it happens to be.
    for offset in range(3):
        frame = solid_frame()
        frame[60 + offset, 90 + offset] = 255
        inputs, _ = make_sample([frame] * 3, None, HEIGHT, WIDTH, sigma=2.0)
        assert inputs.max() > 0.05, "a small detail vanished when the frame was resized"


def test_invisible_ball_gives_an_empty_target() -> None:
    _, target = make_sample([solid_frame()] * 3, None, HEIGHT, WIDTH, sigma=2.0)
    assert target.shape == (1, HEIGHT, WIDTH)
    assert not target.any()


def test_values_stay_between_zero_and_one() -> None:
    frames = [solid_frame((255, 255, 255))] * 3
    inputs, target = make_sample(frames, (90, 60), HEIGHT, WIDTH, sigma=2.0)
    for tensor in (inputs, target):
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0
