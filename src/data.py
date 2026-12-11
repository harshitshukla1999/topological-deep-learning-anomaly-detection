"""
Step 1 - Data loading and preprocessing for the Server Machine Dataset (SMD).

What this module does, in order:
    1. Reads one machine's train, test and test_label files.
    2. Finds channels (sensors) that are constant in the TRAINING data and drops them,
       because a constant signal has no variance, so its correlation with any other
       sensor is undefined (division by zero) and it carries no information.
    3. Z-scores every remaining channel using the TRAINING mean and standard deviation only.
       The test data is never used to compute any statistic (no leakage).
    4. Guards against near-constant channels. SMD values are already scaled to [0, 1], and some
       channels barely move in training (std ~1e-5). Dividing by such a tiny std turns a small
       test change into a z-score of tens of thousands, which would swamp every model's error.
       So the std used for scaling is floored at STD_FLOOR (1% of the [0, 1] range), and the
       final z-scores are clipped to +/- Z_CLIP. A clipped value still reads as extreme.
       The floor does not change correlations at all. Clipping changes only correlations that
       were driven by rare training spikes, which is intended (it removes false links).

Everything is returned in one MachineData object so later steps (windows, complex,
models) all read from the same, already-cleaned data.

Step 2 - Chronological split and sliding windows (bottom of this file):
    5. Splits the training data in time order: first 80% = fit, last 20% = validation.
       Validation is used to set thresholds and fusion statistics, never the test labels.
    6. Cuts each split into overlapping windows of WINDOW_LEN time steps. Each window is
       identified by the index of its LAST time step, which is the moment it scores.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Default location of the dataset, relative to the project root.
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "smd"

# A channel whose training std is below this is treated as constant.
CONSTANT_STD_THRESHOLD = 1e-8

# Never divide by a std smaller than this (SMD values lie in [0, 1], so 0.01 = 1% of the range).
STD_FLOOR = 1e-2

# Final z-scores are clipped to [-Z_CLIP, Z_CLIP].
Z_CLIP = 20.0


@dataclass
class MachineData:
    """All cleaned data for one SMD machine."""

    name: str                      # e.g. "machine-1-1"
    train: np.ndarray              # (T_train, N) z-scored training data
    test: np.ndarray               # (T_test, N)  z-scored test data
    test_labels: np.ndarray        # (T_test,)    0 = normal, 1 = anomaly
    kept_channels: np.ndarray      # original 0-based index of each kept channel, length N
    dropped_channels: np.ndarray   # original 0-based index of each dropped channel
    mean: np.ndarray               # (N,) training mean of each kept channel
    std: np.ndarray                # (N,) training std actually used for scaling (after the floor)
    raw_std: np.ndarray            # (N,) true training std before the floor
    floored_channels: np.ndarray   # original 0-based index of channels whose std was floored
    test_clip_fraction: float      # share of test values that hit the +/- Z_CLIP cap
    raw_shape: tuple = field(default=(0, 0))  # shape of the raw training file

    @property
    def n_sensors(self) -> int:
        return self.train.shape[1]


def _read_matrix(path: Path) -> np.ndarray:
    """Reads a comma-separated SMD file into a float array."""
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return np.loadtxt(path, delimiter=",", dtype=np.float64)


def find_constant_channels(train: np.ndarray, threshold: float = CONSTANT_STD_THRESHOLD) -> np.ndarray:
    """Returns the 0-based indices of channels whose training std is below the threshold."""
    return np.where(train.std(axis=0) < threshold)[0]


def zscore_fit(train: np.ndarray, std_floor: float = STD_FLOOR):
    """Computes per-channel mean and std from training data only.

    Returns (mean, std_used, raw_std): std_used = max(raw_std, std_floor).
    """
    mean = train.mean(axis=0)
    raw_std = train.std(axis=0)
    std_used = np.maximum(raw_std, std_floor)
    return mean, std_used, raw_std


def zscore_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray, clip: float = Z_CLIP) -> np.ndarray:
    """Applies a z-score fitted on training data to any split, then clips extreme values."""
    return np.clip((x - mean) / std, -clip, clip)


def load_machine(name: str = "machine-1-1", root: Path = DEFAULT_ROOT) -> MachineData:
    """Loads, cleans and normalizes one SMD machine."""
    root = Path(root)
    train_raw = _read_matrix(root / "train" / f"{name}.txt")
    test_raw = _read_matrix(root / "test" / f"{name}.txt")
    labels = np.loadtxt(root / "test_label" / f"{name}.txt", dtype=np.int64)

    # Basic consistency checks on the raw files.
    if train_raw.shape[1] != test_raw.shape[1]:
        raise ValueError("Train and test have a different number of channels.")
    if len(labels) != len(test_raw):
        raise ValueError("Test labels and test data have different lengths.")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Test labels must be 0 or 1.")

    # 1) Drop channels that are constant in TRAINING data.
    dropped = find_constant_channels(train_raw)
    kept = np.setdiff1d(np.arange(train_raw.shape[1]), dropped)
    train_kept = train_raw[:, kept]
    test_kept = test_raw[:, kept]

    # 2) Z-score with TRAINING statistics only (std floored, values clipped).
    mean, std, raw_std = zscore_fit(train_kept)
    train_z = zscore_apply(train_kept, mean, std)
    test_z = zscore_apply(test_kept, mean, std)

    return MachineData(
        name=name,
        train=train_z,
        test=test_z,
        test_labels=labels,
        kept_channels=kept,
        dropped_channels=dropped,
        mean=mean,
        std=std,
        raw_std=raw_std,
        floored_channels=kept[raw_std < STD_FLOOR],
        test_clip_fraction=float(np.mean(np.abs(test_z) >= Z_CLIP)),
        raw_shape=train_raw.shape,
    )


# ---------------------------------------------------------------------------------------------
# Step 2 - Chronological split and sliding windows
# ---------------------------------------------------------------------------------------------

# Defaults (tuned later on validation only).
WINDOW_LEN = 100       # time steps per window
TRAIN_STRIDE = 10      # gap between training windows (fewer, less redundant windows)
SCORE_STRIDE = 1       # gap between scoring windows (one score per time step)
VAL_FRACTION = 0.2     # last 20% of the training period


@dataclass
class WindowSet:
    """Sliding windows over one split, stored WITHOUT copying the data.

    A window is described by the index of its last time step: window k covers
    series[end[k] - L + 1 : end[k] + 1] and "scores" at end[k].
    The windows themselves are produced on demand, a batch at a time, with `get(idx)`.
    (Materialising all test windows at once would need ~680 MB for machine-1-1.)
    """

    series: np.ndarray    # (T, N) the series the windows are cut from
    length: int           # L, time steps per window
    end: np.ndarray       # (K,) index of each window's last step, in the split's own time axis
    labels: np.ndarray    # (K,) label of the last step (all zeros when the split is unlabelled)
    offset: int = 0       # series index = end + offset (non-zero only for test windows with context)

    def __len__(self) -> int:
        return len(self.end)

    @property
    def n_sensors(self) -> int:
        return self.series.shape[1]

    def get(self, idx) -> np.ndarray:
        """Returns windows for the given window indices as a (B, L, N) float32 array."""
        idx = np.atleast_1d(idx)
        last = self.end[idx] + self.offset                       # (B,)
        steps = last[:, None] - np.arange(self.length - 1, -1, -1)[None, :]   # (B, L)
        return self.series[steps].astype(np.float32)

    def batches(self, batch_size: int = 512):
        """Yields (window indices, (B, L, N) windows) in time order."""
        for start in range(0, len(self), batch_size):
            idx = np.arange(start, min(start + batch_size, len(self)))
            yield idx, self.get(idx)


def chronological_split(train: np.ndarray, val_fraction: float = VAL_FRACTION):
    """Splits the training period in time order. Returns (fit, val, boundary index)."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1.")
    boundary = int(round(len(train) * (1 - val_fraction)))
    return train[:boundary], train[boundary:], boundary


def make_windows(series: np.ndarray, length: int = WINDOW_LEN, stride: int = 1,
                 labels: np.ndarray | None = None) -> WindowSet:
    """Describes windows of `length` steps over a (T, N) series, one every `stride` steps.

    The last window always ends at the last time step, so the end of the series is never skipped.
    """
    T = len(series)
    if T < length:
        raise ValueError(f"Series of length {T} is shorter than one window ({length}).")
    ends = np.arange(length - 1, T, stride)
    if ends[-1] != T - 1:
        ends = np.append(ends, T - 1)
    lab = np.zeros(len(ends), dtype=np.int64) if labels is None else labels[ends]
    return WindowSet(series=series, length=length, end=ends, labels=lab)


def make_test_windows(train: np.ndarray, test: np.ndarray, test_labels: np.ndarray,
                      length: int = WINDOW_LEN) -> WindowSet:
    """Windows that give EVERY test time step its own score (stride 1).

    The first L-1 test steps do not have L test steps of history, so the last L-1 training steps
    are placed in front as context. This is legitimate: at test time the past training data is
    already known. Only the scored (last) step of each window is a test step.
    `end` is in TEST time (0 = first test step).
    """
    context = train[-(length - 1):]
    joined = np.concatenate([context, test], axis=0)
    ends = np.arange(len(test))
    return WindowSet(series=joined, length=length, end=ends, labels=test_labels.copy(),
                     offset=length - 1)


@dataclass
class Splits:
    """Everything the models need from one machine, already split and windowed."""

    fit: np.ndarray            # (T_fit, N) first 80% of training data
    val: np.ndarray            # (T_val, N) last 20% of training data
    boundary: int              # index in the training data where validation starts
    fit_windows: WindowSet     # stride TRAIN_STRIDE, for training models
    val_windows: WindowSet     # stride SCORE_STRIDE, for thresholds and fusion statistics
    test_windows: WindowSet    # stride 1, one per test step, for final evaluation


def build_splits(d: MachineData, length: int = WINDOW_LEN, train_stride: int = TRAIN_STRIDE,
                 val_fraction: float = VAL_FRACTION) -> Splits:
    """Builds the fit / validation / test windows for one machine."""
    fit, val, boundary = chronological_split(d.train, val_fraction)
    return Splits(
        fit=fit,
        val=val,
        boundary=boundary,
        fit_windows=make_windows(fit, length, stride=train_stride),
        val_windows=make_windows(val, length, stride=SCORE_STRIDE),
        test_windows=make_test_windows(d.train, d.test, d.test_labels, length),
    )
