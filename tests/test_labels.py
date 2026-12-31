"""Acceptance tests for Task 2.2."""

from pathlib import Path

import pytest

from src.detection.labels import read_ball_labels


def write_csv(folder: Path, *lines: str) -> Path:
    """Write the lines to a label file and return its path."""
    path = folder / "000_ball.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_reads_visible_positions(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Frame,Visibility,X,Y", "9,1,947,292", "20,1,810,426")
    assert read_ball_labels(path) == {9: (947, 292), 20: (810, 426)}


def test_values_are_numbers(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Frame,Visibility,X,Y", "9,1,947,292")
    [(frame, position)] = read_ball_labels(path).items()
    assert isinstance(frame, int)
    assert position is not None
    assert all(isinstance(value, float) for value in position)


def test_invisible_ball_is_none(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Frame,Visibility,X,Y", "9,1,947,292", "127,0,0,0")
    labels = read_ball_labels(path)
    assert labels[9] == (947, 292)
    assert labels[127] is None


def test_visibility_decides_and_not_the_position(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Frame,Visibility,X,Y", "3,1,0,0", "4,0,500,300")
    assert read_ball_labels(path) == {3: (0, 0), 4: None}


def test_unlabeled_frames_are_left_out(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Frame,Visibility,X,Y", "9,1,947,292", "20,0,0,0")
    labels = read_ball_labels(path)
    assert set(labels) == {9, 20}


def test_column_order_does_not_matter(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Frame,X,Y,Visibility", "9,947,292,1", "20,0,0,0")
    assert read_ball_labels(path) == {9: (947, 292), 20: None}


def test_file_without_rows_gives_no_labels(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Frame,Visibility,X,Y")
    assert read_ball_labels(path) == {}


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_ball_labels(tmp_path / "missing.csv")
