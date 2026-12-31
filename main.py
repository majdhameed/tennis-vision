"""Command-line entry point.

Usage:
    python main.py info VIDEO
    python main.py process VIDEO --output outputs/annotated.mp4
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterable, Iterator

import numpy as np
import cv2
from src.video.reader import read_metadata, iter_frames
from src.video.writer import write_video
import time

@dataclass(frozen=True)
class ProcessingStats:
    """Measured results of one processing run."""

    frames_processed: int
    elapsed_seconds: float


def annotate_frames(frames: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
    """Yield each frame with its frame number drawn on it."""
    for i, frame in enumerate(frames):
        annotated_frame = frame.copy()
        cv2.putText(
            annotated_frame,
            str(i),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )
        yield annotated_frame


def process_video(
    input_path: Path, output_path: Path, max_frames: int | None = None
) -> ProcessingStats:
    """Read a video, annotate every frame, and write the result.

    Combine the functions from the earlier tasks. Draw at least the current
    frame number or timestamp on each frame.

    Args:
        input_path: Path to a local video file.
        output_path: Destination of the annotated video.
        max_frames: Stop after this many frames. None means the whole video.

    Returns:
        The number of frames processed and the wall-clock time taken.

    Concepts to understand:
        - Chaining generators so that frames stream from reader to writer
        - Which clock is appropriate for measuring elapsed time
        - Processing FPS versus the video's own playback FPS
    """
    fps = read_metadata(input_path).fps

    frames = iter_frames(input_path, max_frames)
    annotated_frames = annotate_frames(frames)
    start_time = time.perf_counter()
    frames_processed = write_video(annotated_frames, output_path, fps)
    elapsed_seconds = time.perf_counter() - start_time
    
    return ProcessingStats(frames_processed=frames_processed, elapsed_seconds=elapsed_seconds)


def print_info(video_path: Path) -> None:
    """Print a video's metadata."""
    metadata = read_metadata(video_path)
    print(f"Resolution: {metadata.width}x{metadata.height}")
    print(f"FPS:        {metadata.fps:.3f}")
    print(f"Frames:     {metadata.frame_count}")
    print(f"Duration:   {metadata.duration_seconds:.2f} s")


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line interface."""
    parser = argparse.ArgumentParser(description="Tennis video analysis")
    commands = parser.add_subparsers(dest="command", required=True)

    info = commands.add_parser("info", help="print video metadata")
    info.add_argument("video", type=Path)

    process = commands.add_parser("process", help="export an annotated video")
    process.add_argument("video", type=Path)
    process.add_argument("--output", type=Path, required=True)
    process.add_argument("--max-frames", type=int, default=None)
    return parser


def main() -> None:
    """Run the requested command."""
    args = build_parser().parse_args()
    if args.command == "info":
        print_info(args.video)
    else:
        stats = process_video(args.video, args.output, args.max_frames)
        fps = stats.frames_processed / stats.elapsed_seconds
        print(
            f"Processed {stats.frames_processed} frames in "
            f"{stats.elapsed_seconds:.2f} s ({fps:.1f} FPS)"
        )


if __name__ == "__main__":
    main()
