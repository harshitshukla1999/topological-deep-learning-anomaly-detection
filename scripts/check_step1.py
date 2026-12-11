"""
Step 1 checks: run with   python scripts/check_step1.py
Every check prints PASS or FAIL. All must pass before moving to step 2.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DEFAULT_ROOT, STD_FLOOR, Z_CLIP, load_machine  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


for name in MACHINES:
    d = load_machine(name)
    raw_train = np.loadtxt(DEFAULT_ROOT / "train" / f"{name}.txt", delimiter=",")[:, d.kept_channels]
    normal = d.raw_std >= STD_FLOOR          # channels scaled by their true std
    train_clip = np.mean(np.abs(d.train) >= Z_CLIP)

    print(f"\n=== {name} ===")
    print(f"  raw train shape          : {d.raw_shape}")
    print(f"  dropped (constant) chans : {d.dropped_channels.tolist()}")
    print(f"  floored (near-constant)  : {d.floored_channels.tolist()}")
    print(f"  kept sensors N           : {d.n_sensors}")
    print(f"  train shape / test shape : {d.train.shape} / {d.test.shape}")
    print(f"  test anomaly ratio       : {d.test_labels.mean():.4f}")
    print(f"  max |z| train / test     : {np.abs(d.train).max():.1f} / {np.abs(d.test).max():.1f}")
    print(f"  clipped values train/test: {100 * train_clip:.3f}% / {100 * d.test_clip_fraction:.3f}%")

    check(d.n_sensors == len(d.kept_channels), "kept channel list matches data width")
    check(len(d.kept_channels) + len(d.dropped_channels) == 38, "kept + dropped = 38 channels")
    check(np.isfinite(d.train).all() and np.isfinite(d.test).all(), "no NaN or infinite values")
    check(d.train.shape[1] == d.test.shape[1], "train and test have the same sensors")
    check(np.abs(d.test).max() <= Z_CLIP and np.abs(d.train).max() <= Z_CLIP, f"all values within +/-{Z_CLIP:.0f}")
    # Mean/std are exact only for channels with their true std AND no clipped training values.
    unclipped = (np.abs(d.train) < Z_CLIP).all(axis=0)
    exact = normal & unclipped
    check(np.allclose(d.train[:, exact].mean(0), 0, atol=1e-6), f"{exact.sum()} untouched channels: train mean = 0")
    check(np.allclose(d.train[:, exact].std(0), 1, atol=1e-6), f"{exact.sum()} untouched channels: train std = 1")
    check(train_clip < 0.001, "almost no training values clipped (< 0.1%)")

    # (a) Scaling alone (before clipping) must not change correlations at all.
    scaled_only = (raw_train - d.mean) / d.std
    corr_raw = np.corrcoef(raw_train, rowvar=False)
    check(np.abs(corr_raw - np.corrcoef(scaled_only, rowvar=False)).max() < 1e-9, "scaling alone leaves correlations unchanged")
    # (b) Clipping is meant to change correlations that were driven by rare spikes: report it.
    change = np.abs(corr_raw - np.corrcoef(d.train, rowvar=False))
    print(f"  info: clipping changed {np.sum(np.triu(change, 1) > 0.05)} sensor pairs by > 0.05 (max {change.max():.3f})")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
