"""Acceptance tests for Task 1.2."""

from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.video.reader import iter_frames

SAMPLE_VIDEO = Path(__file__).parent / "fixtures" / "synthetic_rally.mp4"


class SpyCapture:
    """A real VideoCapture that also counts reads and releases."""

    reads = 0
    releases = 0
    _real_capture = cv2.VideoCapture

    def __init__(self, *args: object) -> None:
        self._capture = self._real_capture(*args)

    def __getattr__(self, name: str) -> object:
        return getattr(self._capture, name)

    def read(self, *args: object) -> tuple[bool, np.ndarray | None]:
        type(self).reads += 1
        return self._capture.read(*args)

    def release(self) -> None:
        type(self).releases += 1
        self._capture.release()


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> type[SpyCapture]:
    monkeypatch.setattr(SpyCapture, "reads", 0)
    monkeypatch.setattr(SpyCapture, "releases", 0)
    monkeypatch.setattr(cv2, "VideoCapture", SpyCapture)
    return SpyCapture


def test_yields_every_frame() -> None:
    assert sum(1 for _ in iter_frames(SAMPLE_VIDEO)) == 60


def test_frame_shape_and_dtype() -> None:
    frame = next(iter(iter_frames(SAMPLE_VIDEO)))
    assert frame.shape == (120, 160, 3)
    assert frame.dtype == np.uint8


def test_frames_change_over_time() -> None:
    first, second = islice(iter_frames(SAMPLE_VIDEO), 2)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize(("max_frames", "expected"), [(0, 0), (5, 5), (60, 60), (1000, 60)])
def test_max_frames(max_frames: int, expected: int) -> None:
    assert sum(1 for _ in iter_frames(SAMPLE_VIDEO, max_frames)) == expected


def test_reads_lazily(spy: type[SpyCapture]) -> None:
    frames = iter_frames(SAMPLE_VIDEO)
    next(frames)
    assert spy.reads <= 2


def test_releases_after_the_last_frame(spy: type[SpyCapture]) -> None:
    for _ in iter_frames(SAMPLE_VIDEO):
        pass
    assert spy.releases >= 1


def test_releases_when_the_caller_stops_early(spy: type[SpyCapture]) -> None:
    frames = iter_frames(SAMPLE_VIDEO)
    next(frames)
    frames.close()
    assert spy.releases >= 1


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        next(iter_frames(tmp_path / "missing.mp4"))


def test_file_that_is_not_a_video_raises_value_error(tmp_path: Path) -> None:
    fake_video = tmp_path / "fake.mp4"
    fake_video.write_text("this is not a video")
    with pytest.raises(ValueError):
        next(iter_frames(fake_video))
