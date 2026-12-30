"""Write processed frames to a video file."""

from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np


def write_video(frames: Iterable[np.ndarray], output_path: Path, fps: float) -> int:
    """Encode a stream of frames to a video file.

    The frames may come from a generator, so they can be consumed only once
    and their number is not known in advance.

    Args:
        frames: Frames of identical shape (height, width, 3), dtype uint8, in
            BGR order.
        output_path: Destination file. Missing parent directories are created.
        fps: Playback frame rate of the output.

    Returns:
        The number of frames written.

    Raises:
        ValueError: If there are no frames, or if frame sizes differ.
        OSError: If the output file cannot be opened for writing.

    Concepts to understand:
        - FourCC codes and codec availability on different platforms
        - (height, width) versus (width, height) argument order
        - Why a writer can fail without raising an exception
        - Why the file may be unreadable if the writer is never released
    """
    # TODO (Task 1.6): Implement this function.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(output_path , fourcc, fps, (frames[0].shape[1], frames[0].shape[0]))	

    if not writer.isOpened():
        raise ValueError("error opening file")

    for frame in frames:
        writer.write(frame)

    writer.release()