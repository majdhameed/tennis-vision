"""Convert frames between the formats used by OpenCV, Matplotlib and PyTorch."""

import numpy as np
import torch


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert a frame from OpenCV's channel order to RGB.

    Args:
        frame: Array of shape (height, width, 3), dtype uint8, in BGR order.

    Returns:
        Array of the same shape and dtype, in RGB order.

    Concepts to understand:
        - Why channel order is a convention that the array cannot tell you
        - NumPy views versus copies, and what negative strides mean
    """
    # TODO (Task 1.3): Implement this function.
    raise NotImplementedError


def frame_to_tensor(frame: np.ndarray) -> torch.Tensor:
    """Convert an OpenCV frame into a tensor suitable for a CNN.

    Args:
        frame: Array of shape (height, width, 3), dtype uint8, in BGR order.

    Returns:
        Tensor of shape (3, height, width), dtype float32, in RGB order, with
        values in [0, 1]. No batch dimension, and located on the CPU.

    Concepts to understand:
        - Channels-last (HWC) versus channels-first (CHW) layouts
        - Reordering axes versus reshaping, and why they are not the same
        - Why networks train better on small, floating-point inputs
        - When a tensor shares memory with a NumPy array
    """
    # TODO (Task 1.4): Implement this function.
    raise NotImplementedError
