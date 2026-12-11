"""
Step 15 - Day 3 checkpoint: criteria declared BEFORE fusion is built or any fused score is seen.

This file is FROZEN. Its SHA-256 (line endings normalised to LF) is written in README.md
("Step 15" section) and checked by scripts/check_step15.py and by every later step.
If any rule here is changed after Day 4 results are seen, the check fails and the change
must be reported openly as a deviation.

Three parts:
    1. Day 3 gates (D1-D5): may the project go on to fusion, or does it switch to the fallback?
       Judged now, from step 5 / 12 / 14 results and validation scores only.
    2. The fusion rule (fixed now): how Branch A and Branch B are combined on Day 4.
    3. Day 4 success criteria (F1-F4) and the claims each outcome allows in the report.
"""

import numpy as np

# ------------------------------------------------------------------------------------------
# Shared constants
# ------------------------------------------------------------------------------------------
MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
SEEDS = [0, 1, 2]
MIN_MACHINES = 3            # a criterion "holds" when it holds on at least 3 of the 4 machines
QUANTILE = 0.99             # alert threshold = 99th percentile of validation scores (unchanged)
LOCALIZATION_TOLERANCE = 0.02   # fusion may lose at most 0.02 Hit@100% against Branch A
CHANCE_MARGIN = 0.05            # "clearly above chance" for localization (as in steps 12 and 14)
REDUNDANCY_LIMIT = 0.90         # D4: Spearman correlation of A and B validation scores below this

# ------------------------------------------------------------------------------------------
# 1. Day 3 gates - all must pass to proceed to fusion
# ------------------------------------------------------------------------------------------
DAY3_GATES = {
    "D1": "Protocol: 12 runs per branch (4 machines x 3 seeds), every threshold from validation q0.99.",
    "D2": "Both branches detect above random (mean AUPRC > anomaly ratio) on all 4 machines.",
    "D3": "Branch B beats its non-topological bar ('predict each edge's usual value') on validation, "
          "every machine and every seed.",
    "D4": f"Branch B is not a copy of Branch A: Spearman correlation of their validation scores "
          f"< {REDUNDANCY_LIMIT} on at least {MIN_MACHINES} of 4 machines (validation data only).",
    "D5": f"At least one branch localizes clearly above chance (Hit@100% > chance + {CHANCE_MARGIN}) "
          f"on all 4 machines.",
}

FALLBACK = (
    "If any Day 3 gate fails, or if F1 and F3 both fail on Day 4: drop the learned simplicial branch and use "
    "Hodge-spectral features + a classical scorer. Per window, the edge signals are split by the Hodge "
    "decomposition of L1 into gradient, curl and harmonic parts; their energies (per part and per sensor) "
    "are scored with Isolation Forest, under the same protocol. The topology then enters as features, "
    "and its value is tested with the same ablation (with vs without the curl part, which needs triangles)."
)

# ------------------------------------------------------------------------------------------
# 2. Fusion rule - fixed now, no weights or settings tuned on test data
# ------------------------------------------------------------------------------------------
FUSION_RULE = (
    "Detection: each branch's step score is put on a common scale with its VALIDATION median and "
    "inter-quartile range, z = (s - median_val) / IQR_val; fused score = mean of the two z-scores "
    "(equal weights). Threshold = 99th percentile of the fused validation scores. "
    "Localization: both branches' sensor scores already have mean 1 per sensor on validation; "
    "fused sensor score = mean of the two. Seeds are paired (A seed s with B seed s)."
)


def robust_scale(val_scores: np.ndarray):
    """(median, IQR) of validation scores; IQR floored so a flat score cannot divide by zero."""
    val_scores = np.asarray(val_scores, dtype=float)
    q25, med, q75 = np.percentile(val_scores, [25, 50, 75])
    return float(med), float(max(q75 - q25, 1e-8))


def fuse_detection(val_a, test_a, val_b, test_b):
    """Fused (validation, test) step scores following FUSION_RULE."""
    med_a, iqr_a = robust_scale(val_a)
    med_b, iqr_b = robust_scale(val_b)
    za = lambda s: (np.asarray(s, dtype=float) - med_a) / iqr_a  # noqa: E731
    zb = lambda s: (np.asarray(s, dtype=float) - med_b) / iqr_b  # noqa: E731
    n_val = min(len(val_a), len(val_b))                # windows end at the same last step; align tails
    fused_val = (za(val_a)[-n_val:] + zb(val_b)[-n_val:]) / 2
    if len(test_a) != len(test_b):
        raise ValueError("both branches must score every test step exactly once")
    fused_test = (za(test_a) + zb(test_b)) / 2
    return fused_val, fused_test


def fuse_sensors(sensor_a, sensor_b):
    """Fused (T, N) sensor scores: plain mean (both are already validation-normalised)."""
    sensor_a, sensor_b = np.asarray(sensor_a, dtype=float), np.asarray(sensor_b, dtype=float)
    if sensor_a.shape != sensor_b.shape:
        raise ValueError(f"sensor score shapes differ: {sensor_a.shape} vs {sensor_b.shape}")
    return (sensor_a + sensor_b) / 2


# ------------------------------------------------------------------------------------------
# 3. Day 4 success criteria (judged on test data, mean of 3 seeds, AFTER fusion is built)
# ------------------------------------------------------------------------------------------
DAY4_CRITERIA = {
    "F1": f"Fusion helps detection: fused AUPRC >= max(Branch A, Branch B) AUPRC on at least "
          f"{MIN_MACHINES} of 4 machines.",
    "F2": f"Fusion keeps localization: fused Hit@100% >= Branch A Hit@100% - {LOCALIZATION_TOLERANCE} "
          f"on at least {MIN_MACHINES} of 4 machines.",
    "F3": f"Triangles matter (ablation): fusion with the full Branch B beats fusion with Branch B trained "
          f"without L1_up (use_up=False) in AUPRC on at least {MIN_MACHINES} of 4 machines.",
    "F4": f"Real structure matters (rewiring control): fusion with Branch B on the real complex beats "
          f"fusion with Branch B on a degree-preserving rewired complex in AUPRC on at least "
          f"{MIN_MACHINES} of 4 machines.",
}

REPORTED_NOT_GATED = (
    "Fused results are always shown next to Isolation Forest and PCA (step 5) and, when available, "
    "GDN and HLSAD. Beating them is reported honestly either way; it is not a gate."
)

CLAIMS = {
    "F1 and F3 and F4": "Higher-order topology adds measurable value to behaviour-based detection.",
    "F1 only": "Combining relation-level and sensor-level scores helps; the triangles themselves are not "
               "shown to matter.",
    "F2": "Fusion keeps Branch A's localization quality.",
    "F1 and F3 fail": "Learned simplicial branch adds no value here -> fallback (FALLBACK) is run and "
                      "reported, together with this negative result.",
}


def holds(wins: list) -> bool:
    """A criterion holds when it is true on at least MIN_MACHINES machines."""
    return sum(bool(w) for w in wins) >= MIN_MACHINES


def file_fingerprint(path) -> str:
    """SHA-256 of a text file with line endings normalised to LF (same on Windows and Linux)."""
    import hashlib
    from pathlib import Path
    text = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(text).hexdigest()
