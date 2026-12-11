"""
Day 4 helpers shared by steps 16-18: load saved branch scores, apply the FROZEN fusion rule of
src/criteria.py, and grade the result with the same metrics as every other model.

Nothing here chooses a weight, threshold or setting from test data.
"""

import re
import sys
from pathlib import Path

import numpy as np

from src import criteria as C
from src.metrics import detection_report, localization_report, reference_metrics, threshold_from_validation

ROOT = Path(__file__).resolve().parents[1]


def require_frozen_criteria():
    """Stops the program if src/criteria.py differs from the fingerprint declared in README.md."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"criteria\.py SHA-256: `([0-9a-f]{64})`", readme)
    actual = C.file_fingerprint(ROOT / "src" / "criteria.py")
    if match is None or match.group(1) != actual:
        sys.exit("STOP: src/criteria.py does not match the fingerprint declared in README.md (step 15). "
                 "Day 4 results may only be produced under the declared criteria.")


def load_branch_a(results_dir: Path, machine: str, seed: int) -> dict:
    """Branch A scores saved by experiments/e3_branch_a.py (step 12)."""
    f = np.load(results_dir / "step12" / "scores" / f"E3_{machine}_branch_a_seed{seed}.npz")
    return {"val": f["val_sensor_scores"].mean(axis=1), "test": f["score"], "sensors": f["sensor_scores"]}


def load_branch_b(path: Path) -> dict:
    """Branch B scores saved by experiments/e4_branch_b.py (step 14) or the step 17 ablation."""
    f = np.load(path)
    return {"val": f["val_score"], "test": f["score"], "sensors": f["sensor_scores"]}


def evaluate_fusion(a: dict, b: dict, labels: np.ndarray, events: list):
    """Fuses two branches with the frozen rule and grades the result.

    Returns (row, fused_val, fused_test, fused_sensors); row holds the logged metrics.
    """
    fused_val, fused_test = C.fuse_detection(a["val"], a["test"], b["val"], b["test"])
    if len(fused_test) != len(labels):
        raise ValueError("fused scores must cover every test step exactly once")
    fused_sensors = C.fuse_sensors(a["sensors"], b["sensors"])
    threshold = threshold_from_validation(fused_val, C.QUANTILE)                 # validation only
    row = {"threshold_source": f"validation_q{C.QUANTILE}",
           **detection_report(labels, fused_test, threshold)}
    for tag, include in [("", True), ("nomw_", False)]:
        row.update({f"{tag}{k}": v for k, v in
                    localization_report(fused_sensors, events, include_machine_wide=include).items()})
    row.update(reference_metrics(labels, fused_test))
    return row, fused_val, fused_test, fused_sensors


def machine_means(rows: list, key: str) -> dict:
    """{machine: mean of key over seeds} for the rows given."""
    out = {}
    for name in C.MACHINES:
        vals = [float(r[key]) for r in rows if r["machine"] == name]
        out[name] = float(np.mean(vals)) if vals else float("nan")
    return out
