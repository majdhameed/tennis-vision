"""Acceptance tests for Task 1.1.

synthetic_rally.mp4 is a tiny generated clip: 160x120 pixels, 60 frames at
30000/1001 (about 29.97) FPS.
"""

from pathlib import Path

import cv2
import pytest

from src.video.reader import VideoMetadata, read_metadata

SAMPLE_VIDEO = Path(__file__).parent / "fixtures" / "synthetic_rally.mp4"


def test_duration_is_derived_from_the_other_fields() -> None:
    metadata = VideoMetadata(fps=50.0, width=1920, height=1080, frame_count=125)
    assert metadata.duration_seconds == pytest.approx(2.5)


def test_reads_resolution_and_frame_count() -> None:
    metadata = read_metadata(SAMPLE_VIDEO)
    assert (metadata.width, metadata.height) == (160, 120)
    assert metadata.frame_count == 60


def test_keeps_fractional_fps() -> None:
    metadata = read_metadata(SAMPLE_VIDEO)
    assert metadata.fps == pytest.approx(30000 / 1001, abs=0.001)


def test_uses_the_declared_types() -> None:
    metadata = read_metadata(SAMPLE_VIDEO)
    assert isinstance(metadata.fps, float)
    assert isinstance(metadata.width, int)
    assert isinstance(metadata.height, int)
    assert isinstance(metadata.frame_count, int)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_metadata(tmp_path / "missing.mp4")


def test_file_that_is_not_a_video_raises_value_error(tmp_path: Path) -> None:
    fake_video = tmp_path / "fake.mp4"
    fake_video.write_text("this is not a video")
    with pytest.raises(ValueError):
        read_metadata(fake_video)


@pytest.mark.parametrize("bad_fps", [0.0, -1.0])
def test_non_positive_fps_raises_and_releases(
    monkeypatch: pytest.MonkeyPatch, bad_fps: float
) -> None:
    released = []

    class FakeCapture:
        """Stands in for a video that opens but reports a bad frame rate."""

        def __init__(self, *args: object) -> None:
            pass

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            return bad_fps if prop == cv2.CAP_PROP_FPS else 100.0

        def release(self) -> None:
            released.append(True)

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    with pytest.raises(ValueError):
        read_metadata(SAMPLE_VIDEO)
    assert released
