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
    writer = None
    count = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.is_dir():
        raise OSError("Output path must be a file.")

    try: 
        for frame in frames:
            if writer is None:
                four_cc = cv2.VideoWriter_fourcc(*"mp4v")
                width, height = frame.shape[1], frame.shape[0]
                writer = cv2.VideoWriter(str(output_path), four_cc, fps, (width, height))
                if not writer.isOpened():
                    raise OSError("Failed to open video writer for the output file.")
            f_width, f_height = frame.shape[1], frame.shape[0]
            if f_width != width or f_height != height:
                raise ValueError("All frames must have the same dimensions.")
            writer.write(frame)
            count += 1
    finally:
        if writer is not None:
            writer.release()

    if count == 0:
        raise ValueError("No frames were provided.")
    return count