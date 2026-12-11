"""
Step 3 - Interpretation labels: WHICH sensors were involved in each anomaly.

SMD gives two kinds of ground truth for the test half of each machine:
    test_label/           one 0/1 per time step  -> WHEN anomalies happen  (used for detection)
    interpretation_label/ one line per anomaly   -> WHICH sensors were involved (used for localization)

Each interpretation line looks like
    15849-16368:1,9,10,12,13,14,15
    └ time range ┘ └ sensors involved ┘

Decisions made here (verified by scripts/check_step3.py):
    1. Sensor numbers in this file start at 1, not 0. Reading them as 1-based lists far fewer
       sensors that were dropped as constant than reading them as 0-based, and no line uses 0.
       So every number is shifted down by 1 to match the 0-based channel indices in src/data.py.
    2. A listed sensor may be one we dropped as constant in training. It cannot be ranked by any
       model, so it is kept aside (`dropped_dims`) and reported, not silently lost.
    3. Detection uses test_label. Interpretation ranges are only used to say which sensors belong
       to which anomaly. Each anomaly event is matched to the test_label segment it overlaps.
    4. An event that lists at least half of the kept sensors is marked machine-wide: almost any
       guess would count as correct for it, so localization is reported with and without such events.
    5. The file writes ranges Python-style: `start-end` with `end` NOT included. On 34 of the 35
       events in our four machines, the file's end is exactly test_label's last step + 1.
       The one exception (machine-1-1, event 0: file says 16368, test_label runs to 16394) is a
       genuine disagreement between the two files and is reported by check_step3.py.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data import DEFAULT_ROOT, MachineData

# An event listing at least this share of the kept sensors is "machine-wide".
MACHINE_WIDE_SHARE = 0.5


@dataclass
class AnomalyEvent:
    """One labelled anomaly with the sensors involved."""

    index: int                 # position in the interpretation file (0-based)
    start: int                 # first test step of the interpretation range
    end: int                   # end of the range AS WRITTEN in the file (exclusive, see decision 5)
    dims_original: list        # involved sensors, 0-based ORIGINAL channel numbers (0..37)
    dims: list                 # involved sensors as indices into the KEPT sensors (0..N-1)
    dropped_dims: list         # involved sensors that were dropped as constant (original numbers)
    machine_wide: bool         # lists >= MACHINE_WIDE_SHARE of the kept sensors
    segment: tuple | None = None   # matching (start, end) segment from test_label, inclusive

    @property
    def n_dims(self) -> int:
        return len(self.dims)

    @property
    def last_step(self) -> int:
        """Last test step covered by the file's range (inclusive)."""
        return self.end - 1

    @property
    def agrees_with_test_label(self) -> bool:
        """True when the file's range is exactly the matched test_label segment."""
        return self.segment is not None and (self.start, self.last_step) == tuple(self.segment)


def read_interpretation_file(path: Path) -> list:
    """Parses an interpretation file into (start, end, [1-based sensor numbers]) tuples."""
    rows = []
    for line_no, line in enumerate(Path(path).read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            time_part, dims_part = line.split(":")
            start, end = (int(v) for v in time_part.split("-"))
            dims = sorted({int(v) for v in dims_part.split(",") if v.strip()})
        except ValueError as exc:
            raise ValueError(f"{path}, line {line_no}: cannot parse '{line}'") from exc
        if end < start:
            raise ValueError(f"{path}, line {line_no}: end {end} is before start {start}")
        rows.append((start, end, dims))
    return rows


def label_segments(labels: np.ndarray) -> list:
    """Turns a 0/1 label array into a list of (start, end) anomaly segments, end inclusive."""
    padded = np.concatenate([[0], labels.astype(int), [0]])
    change = np.diff(padded)
    starts = np.where(change == 1)[0]
    ends = np.where(change == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _overlap(a: tuple, b: tuple) -> int:
    """Number of time steps shared by two inclusive ranges."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)


def load_events(d: MachineData, root: Path = DEFAULT_ROOT) -> list:
    """Loads one machine's interpretation labels as AnomalyEvent objects, in kept-sensor indices."""
    rows = read_interpretation_file(Path(root) / "interpretation_label" / f"{d.name}.txt")
    position = {int(c): i for i, c in enumerate(d.kept_channels)}   # original channel -> kept index
    dropped_set = set(d.dropped_channels.tolist())
    segments = label_segments(d.test_labels)

    events = []
    for k, (start, end, dims_1based) in enumerate(rows):
        dims_original = [v - 1 for v in dims_1based]                 # decision 1: 1-based -> 0-based
        kept = [position[c] for c in dims_original if c in position]
        dropped = [c for c in dims_original if c in dropped_set]     # decision 2
        best = max(segments, key=lambda s: _overlap(s, (start, end)), default=None)
        events.append(AnomalyEvent(
            index=k,
            start=start,
            end=end,
            dims_original=dims_original,
            dims=sorted(kept),
            dropped_dims=dropped,
            machine_wide=len(kept) >= MACHINE_WIDE_SHARE * d.n_sensors,   # decision 4
            segment=best if best is not None and _overlap(best, (start, end)) > 0 else None,
        ))
    return events


def event_of_step(events: list, n_steps: int) -> np.ndarray:
    """For every test step, the index of the event whose test_label segment covers it, else -1.

    Used later to collect a model's per-sensor scores over each anomaly for localization.
    """
    owner = np.full(n_steps, -1, dtype=np.int64)
    for ev in events:
        if ev.segment is not None:
            owner[ev.segment[0]:ev.segment[1] + 1] = ev.index
    return owner
