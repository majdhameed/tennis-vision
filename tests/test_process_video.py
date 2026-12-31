"""Acceptance tests for Task 1.7."""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from main import process_video
from src.video.reader import iter_frames, read_metadata
from src.video.writer import write_video

SAMPLE_VIDEO = Path(__file__).parent / "fixtures" / "synthetic_rally.mp4"
SAMPLE_FRAME_COUNT = 60


def annotation_masks(output_path: Path, plain_path: Path) -> list[np.ndarray]:
    """Find the pixels that were drawn on in each frame.

    The output is compared with an unannotated copy that went through the same
    encoder, so that compression is not mistaken for an annotation.
    """
    write_video(iter_frames(SAMPLE_VIDEO), plain_path, read_metadata(SAMPLE_VIDEO).fps)
    pairs = zip(iter_frames(output_path), iter_frames(plain_path), strict=True)
    return [cv2.absdiff(output, plain).max(axis=2) > 60 for output, plain in pairs]


def test_reports_the_number_of_frames(tmp_path: Path) -> None:
    stats = process_video(SAMPLE_VIDEO, tmp_path / "out.mp4")
    assert stats.frames_processed == SAMPLE_FRAME_COUNT


def test_output_matches_the_input_format(tmp_path: Path) -> None:
    output_path = tmp_path / "out.mp4"
    process_video(SAMPLE_VIDEO, output_path)
    source, output = read_metadata(SAMPLE_VIDEO), read_metadata(output_path)
    assert (output.width, output.height) == (source.width, source.height)
    assert output.fps == pytest.approx(source.fps, abs=0.01)
    assert sum(1 for _ in iter_frames(output_path)) == SAMPLE_FRAME_COUNT


def test_max_frames_limits_the_output(tmp_path: Path) -> None:
    output_path = tmp_path / "out.mp4"
    stats = process_video(SAMPLE_VIDEO, output_path, max_frames=7)
    assert stats.frames_processed == 7
    assert sum(1 for _ in iter_frames(output_path)) == 7


def test_every_frame_is_annotated(tmp_path: Path) -> None:
    output_path = tmp_path / "out.mp4"
    process_video(SAMPLE_VIDEO, output_path)
    masks = annotation_masks(output_path, tmp_path / "plain.mp4")
    assert all(mask.any() for mask in masks)


def test_annotation_changes_over_time(tmp_path: Path) -> None:
    output_path = tmp_path / "out.mp4"
    process_video(SAMPLE_VIDEO, output_path)
    masks = annotation_masks(output_path, tmp_path / "plain.mp4")
    assert not np.array_equal(masks[0], masks[-1])


def test_elapsed_time_covers_the_work(tmp_path: Path) -> None:
    start = time.perf_counter()
    stats = process_video(SAMPLE_VIDEO, tmp_path / "out.mp4")
    total_seconds = time.perf_counter() - start
    # The lower bound is loose because setup may happen outside the timed part.
    assert 0.3 * total_seconds < stats.elapsed_seconds <= total_seconds


def test_frames_are_streamed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    waiting = 0
    most_waiting = 0
    real_capture, real_writer = cv2.VideoCapture, cv2.VideoWriter

    class SpyCapture:
        def __init__(self, *args: object) -> None:
            self._capture = real_capture(*args)

        def __getattr__(self, name: str) -> object:
            return getattr(self._capture, name)

        def read(self, *args: object) -> tuple[bool, np.ndarray | None]:
            nonlocal waiting, most_waiting
            success, frame = self._capture.read(*args)
            waiting += int(success)
            most_waiting = max(most_waiting, waiting)
            return success, frame

    class SpyWriter:
        def __init__(self, *args: object) -> None:
            self._writer = real_writer(*args)

        def __getattr__(self, name: str) -> object:
            return getattr(self._writer, name)

        def write(self, frame: np.ndarray) -> None:
            nonlocal waiting
            waiting -= 1
            self._writer.write(frame)

    monkeypatch.setattr(cv2, "VideoCapture", SpyCapture)
    monkeypatch.setattr(cv2, "VideoWriter", SpyWriter)
    process_video(SAMPLE_VIDEO, tmp_path / "out.mp4")
    assert 1 <= most_waiting <= 3, "frames piled up in memory before being written"


def test_missing_input_raises_and_writes_nothing(tmp_path: Path) -> None:
    output_path = tmp_path / "out.mp4"
    with pytest.raises(FileNotFoundError):
        process_video(tmp_path / "missing.mp4", output_path)
    assert not output_path.exists()
