"""Read ball position labels."""

from pathlib import Path

import csv


def read_ball_labels(csv_path: Path) -> dict[int, tuple[float, float] | None]:
    """Read the labeled ball positions for one video clip.

    The file has a header row with the columns Frame, Visibility, X and Y.
    Visibility is 1 if the ball can be seen and 0 if it cannot. Only some of
    the clip's frames are labeled.

    Args:
        csv_path: Path to a RacketVision ball label file.

    Returns:
        A dictionary from frame number to the (x, y) position of the ball in
        pixels, or to None if the frame is labeled as having no visible ball.
        Frames without a label are left out.

    Raises:
        FileNotFoundError: If csv_path does not exist.

    Concepts to understand:
        - The type of every value read from a CSV file
        - Placeholder values, and why they are dangerous in training data
        - "Labeled as not visible" versus "not labeled"
    """
    # TODO (Task 2.2): Implement this function.
    labels: dict[int, tuple[float, float] | None] = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frame = int(row["Frame"])
            visibility = int(row["Visibility"])
            if visibility == 0:
                labels[frame] = None
            else:
                x = float(row["X"])
                y = float(row["Y"])
                labels[frame] = (x, y)
    return labels
    
