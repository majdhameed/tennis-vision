"""Read metadata and frames from local video files."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import cv2


@dataclass(frozen=True)
class VideoMetadata:
    """Basic properties of a video file.

    Attributes:
        fps: Frames per second. Often not a whole number (e.g. 29.97).
        width: Frame width in pixels.
        height: Frame height in pixels.
        frame_count: Number of frames reported by the container. This can be
            an estimate, so never rely on it as a loop bound.
    """

    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        """Length of the video in seconds.

        Returns:
            The duration, derived from the other fields.

        Concepts to understand:
            - How frame rate relates a number of frames to elapsed time
        """
        return self.frame_count / self.fps


def read_metadata(video_path: Path) -> VideoMetadata:
    """Read a video's properties without decoding all of its frames.

    Args:
        video_path: Path to a local video file.

    Returns:
        The video's metadata, using the types declared on VideoMetadata.

    Raises:
        FileNotFoundError: If video_path does not exist.
        ValueError: If the file exists but cannot be opened as a video, or if
            it reports a frame rate that is not positive.

    Concepts to understand:
        - Containers (.mp4) versus codecs (H.264)
        - How OpenCV reports a failure to open a file
        - Which Python type OpenCV uses for every property it returns
        - Releasing a native resource even when an error occurs
    """

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found at: {video_path.resolve()}")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("This is not a video")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if fps <= 0.0:
        raise ValueError("Fps must be a positive number, video is likely corrupted")

    return VideoMetadata(fps=fps, width=width, height=height, frame_count=frame_count)


def iter_frames(
    video_path: Path, max_frames: int | None = None
) -> Iterator[np.ndarray]:
    """Yield a video's frames one at a time, in order.

    Only a small, constant number of frames should be in memory at once,
    regardless of the length of the video.

    Args:
        video_path: Path to a local video file.
        max_frames: Stop after this many frames. None means read to the end.

    Yields:
        Frames of shape (height, width, 3), dtype uint8, in BGR order.

    Raises:
        FileNotFoundError: If video_path does not exist.
        ValueError: If the file cannot be opened as a video.

    Concepts to understand:
        - Generators and lazy evaluation
        - When the body of a generator function actually starts running
        - What happens to a generator's resources if the caller stops early
    """

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found at: {video_path.resolve()}")

    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            raise ValueError("This is not a video")

        frames_yielded = 0
        while True:
            if max_frames is not None and max_frames == frames_yielded:
                break
            success, frame = cap.read()
            if not success:
                break
            yield frame
            frames_yielded += 1

    finally:
        cap.release()
