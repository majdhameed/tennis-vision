"""Acceptance tests for Task 1.6."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from src.video.reader import iter_frames, read_metadata
from src.video.writer import write_video

BLUE_BGR = (200, 60, 30)


def make_frames(count: int, height: int = 120, width: int = 160) -> Iterator[np.ndarray]:
    """Yield solid blue frames one at a time."""
    for _ in range(count):
        yield np.full((height, width, 3), BLUE_BGR, dtype=np.uint8)


def test_returns_the_number_of_frames_written(tmp_path: Path) -> None:
    assert write_video(make_frames(12), tmp_path / "out.mp4", fps=25.0) == 12


def test_output_can_be_read_back(tmp_path: Path) -> None:
    output_path = tmp_path / "out.mp4"
    write_video(make_frames(12), output_path, fps=25.0)
    metadata = read_metadata(output_path)
    assert (metadata.width, metadata.height) == (160, 120)
    assert metadata.fps == pytest.approx(25.0, abs=0.01)
    assert sum(1 for _ in iter_frames(output_path)) == 12


def test_keeps_fractional_fps(tmp_path: Path) -> None:
    output_path = tmp_path / "out.mp4"
    write_video(make_frames(12), output_path, fps=30000 / 1001)
    assert read_metadata(output_path).fps == pytest.approx(29.97, abs=0.01)


def test_colors_survive_the_round_trip(tmp_path: Path) -> None:
    output_path = tmp_path / "out.mp4"
    write_video(make_frames(5), output_path, fps=25.0)
    frame = next(iter_frames(output_path))
    # Compression is lossy, so the colors are close rather than identical.
    assert frame.mean(axis=(0, 1)) == pytest.approx(BLUE_BGR, abs=12)


def test_creates_missing_folders(tmp_path: Path) -> None:
    output_path = tmp_path / "new" / "folder" / "out.mp4"
    write_video(make_frames(3), output_path, fps=25.0)
    assert output_path.exists()


def test_no_frames_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_video(make_frames(0), tmp_path / "out.mp4", fps=25.0)


def test_different_frame_sizes_raise_value_error(tmp_path: Path) -> None:
    frames = [*make_frames(2), *make_frames(1, height=60, width=80)]
    with pytest.raises(ValueError):
        write_video(frames, tmp_path / "out.mp4", fps=25.0)


def test_unwritable_output_raises_os_error(tmp_path: Path) -> None:
    folder_in_the_way = tmp_path / "out.mp4"
    folder_in_the_way.mkdir()
    with pytest.raises(OSError):
        write_video(make_frames(3), folder_in_the_way, fps=25.0)
