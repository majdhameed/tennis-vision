# Tennis Vision

A computer vision project that aims to track the ball and both players in tennis
footage, then predict who will win the current rally using only the frames seen
so far.

**Status:** Phase 1 of 8, video processing fundamentals, in progress. Detection,
tracking and prediction are not implemented yet. See [ROADMAP.md](ROADMAP.md).

## Planned pipeline

```text
video → frames → ball, player and court detection → tracking
      → court coordinates and features → rally win probability
```

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

## Usage

Put a video you have the right to use in `data/raw/`, then run:

```bash
python main.py info data/raw/match.mp4
python main.py process data/raw/match.mp4 --output outputs/annotated.mp4
```

Both commands depend on Phase 1 functions that are still being written, and raise
`NotImplementedError` until those are finished.

## Tests

```bash
python -m pytest
```

Tests use a tiny synthetic clip in `tests/fixtures/`, so no match footage is needed.

## Layout

| Path | Contents |
| --- | --- |
| `src/video/` | Reading, converting and writing frames |
| `src/detection/` | Ball, player and court detection |
| `src/tracking/` | Player identities across frames |
| `src/features/` | Spatial and temporal features |
| `src/prediction/` | Rally outcome models |
| `src/utils/` | Visualization |
| `notebooks/` | Exploration |
| `data/`, `models/`, `outputs/` | Local files, not committed |

## Results

None yet. Only measured results will be reported here.
