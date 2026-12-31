"""Turn video frames and ball labels into training samples."""

from collections.abc import Sequence

import numpy as np
import torch
import cv2

from src.detection.heatmap import make_heatmap
from src.video.transforms import frame_to_tensor

def make_sample(
    frames: Sequence[np.ndarray],
    center: tuple[float, float] | None,
    height: int,
    width: int,
    sigma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create one input and target pair for the ball detector.

    Args:
        frames: Consecutive frames, oldest first, each of shape
            (frame_height, frame_width, 3), dtype uint8, in BGR order.
        center: (x, y) position of the ball in the last frame, in pixels of
            the original frame. None means the ball is not visible.
        height: Height of the network's input in pixels.
        width: Width of the network's input in pixels.
        sigma: Standard deviation of the target blob, in pixels of the
            network's input.

    Returns:
        A tuple (inputs, target), both float32 with values in [0, 1].
        inputs has shape (3 * len(frames), height, width): the RGB channels
        of the oldest frame come first and those of the last frame come last.
        target has shape (1, height, width).

    Concepts to understand:
        - Applying the same transformation to an image and its label
        - Stacking frames along the channel dimension
        - How the interpolation method affects tiny objects when shrinking
        - Why the target keeps a channel dimension
    """
    tensors = []
    for frame in frames:
        small_frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        tensors.append(frame_to_tensor(small_frame))
    inputs = torch.cat(tensors, dim = 0)

    if center is not None:
        original_height = frames[0].shape[0]
        original_width = frames[0].shape[1]

        x = center[0] * (width / original_width)
        y = center[1] * (height / original_height)

        center = (x, y)

    heatmap = make_heatmap(center, height, width, sigma)
    target = torch.from_numpy(heatmap).unsqueeze(0)

    return inputs, target

