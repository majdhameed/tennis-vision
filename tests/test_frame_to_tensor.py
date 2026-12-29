"""Acceptance tests for Task 1.4."""

import numpy as np
import pytest
import torch

from src.video.transforms import frame_to_tensor


@pytest.fixture
def bgr_frame() -> np.ndarray:
    """A 4x6 black frame with one colored pixel at row 1, column 4."""
    frame = np.zeros((4, 6, 3), dtype=np.uint8)
    frame[1, 4] = (255, 102, 51)  # blue, green, red
    return frame


def test_returns_a_float32_cpu_tensor(bgr_frame: np.ndarray) -> None:
    tensor = frame_to_tensor(bgr_frame)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"


def test_shape_is_channels_first(bgr_frame: np.ndarray) -> None:
    assert tuple(frame_to_tensor(bgr_frame).shape) == (3, 4, 6)


def test_values_are_rgb_and_scaled(bgr_frame: np.ndarray) -> None:
    pixel = frame_to_tensor(bgr_frame)[:, 1, 4]
    assert pixel.tolist() == pytest.approx([0.2, 0.4, 1.0])


def test_pixels_stay_in_place(bgr_frame: np.ndarray) -> None:
    tensor = frame_to_tensor(bgr_frame)
    colored_positions = tensor.sum(dim=0).nonzero().tolist()
    assert colored_positions == [[1, 4]]


def test_dark_frames_are_not_brightened() -> None:
    dark_frame = np.full((4, 6, 3), 51, dtype=np.uint8)
    assert frame_to_tensor(dark_frame).max().item() == pytest.approx(0.2)


def test_does_not_modify_the_input(bgr_frame: np.ndarray) -> None:
    original = bgr_frame.copy()
    frame_to_tensor(bgr_frame)
    assert np.array_equal(bgr_frame, original)
