"""Display frames and draw annotations on them."""

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.video.transforms import bgr_to_rgb

Color = tuple[int, int, int]


def show_frame(frame: np.ndarray, title: str | None = None) -> None:
    """Display a single frame with Matplotlib, in its true colors.

    Args:
        frame: Array of shape (height, width, 3), dtype uint8, in BGR order.
        title: Optional text shown above the image.

    Concepts to understand:
        - Which channel order Matplotlib expects
        - Image coordinates: where the origin is and which way y increases
    """
    frame_rgb = bgr_to_rgb(frame)
    plt.imshow(frame_rgb)
    plt.axis("off")  # Hides pixel coordinate axes
    plt.title(title)
    plt.show()


def draw_box(
    frame: np.ndarray,
    top_left: tuple[int, int],
    bottom_right: tuple[int, int],
    label: str | None = None,
    color: Color = (0, 255, 0),
) -> np.ndarray:
    """Draw a rectangle, with an optional text label, on a copy of a frame.

    Args:
        frame: Array of shape (height, width, 3), dtype uint8, in BGR order.
        top_left: (x, y) pixel coordinates of the top-left corner.
        bottom_right: (x, y) pixel coordinates of the bottom-right corner.
        label: Optional text drawn next to the box.
        color: BGR color of the box and label.

    Returns:
        An annotated copy. The input frame must be left unchanged.

    Concepts to understand:
        - (x, y) points versus [row, column] array indexing
        - In-place mutation of arrays
    """
    image = frame.copy()

    cv2.rectangle(img=image, pt1=top_left, pt2=bottom_right, color=color, thickness=2)
    if label:
        cv2.putText(image, label, bottom_right, cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    return image


def draw_marker(
    frame: np.ndarray,
    center: tuple[int, int],
    radius: int = 5,
    color: Color = (0, 255, 255),
) -> np.ndarray:
    """Draw a circle on a copy of a frame, e.g. to mark the ball.

    Args:
        frame: Array of shape (height, width, 3), dtype uint8, in BGR order.
        center: (x, y) pixel coordinates of the circle's center.
        radius: Radius in pixels.
        color: BGR color of the circle.

    Returns:
        An annotated copy. The input frame must be left unchanged.

    Concepts to understand:
        - The same coordinate and mutation concepts as draw_box
    """
    image = frame.copy()

    cv2.circle(img=image, center=center, radius=radius, color=color, thickness=2)

    return image
