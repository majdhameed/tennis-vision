"""Build the heatmaps that a ball detector learns to predict."""

import numpy as np


def make_heatmap(
    center: tuple[float, float] | None, height: int, width: int, sigma: float
) -> np.ndarray:
    """Create the training target for one frame.

    The heatmap is brightest at the ball and fades smoothly with distance.

    Args:
        center: (x, y) pixel coordinates of the ball, which may be fractional.
            None means the ball is not visible.
        height: Height of the heatmap in pixels.
        width: Width of the heatmap in pixels.
        sigma: Standard deviation of the blob in pixels. Larger means wider.

    Returns:
        Array of shape (height, width), dtype float32, with values in [0, 1].
        A ball centered exactly on a pixel gives that pixel the value 1. If
        the ball is not visible, every value is 0.

    Concepts to understand:
        - The 2D Gaussian function, and what sigma controls
        - (x, y) points versus [row, column] array indexing
        - Coordinate grids and NumPy broadcasting
    """

    if center is None:
        return np.zeros((height, width), dtype=np.float32)

    x, y = center
    y_grid, x_grid = np.indices((height, width))
    heatmap = np.exp(-((x_grid - x) ** 2 + (y_grid - y) ** 2) / (2 * sigma ** 2))
    return heatmap.astype(np.float32)
