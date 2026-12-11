"""
Step 4 checks: run with   python scripts/check_step4.py
Every metric is tested on small examples whose answers were worked out by hand,
then on real labels with random scores (which must score like chance).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_machine  # noqa: E402
from src.labels import AnomalyEvent, load_events  # noqa: E402
from src.metrics import (auprc, detection_report, localization_report, point_adjust,  # noqa: E402
                         precision_recall_f1, roc_auc, threshold_from_validation)

all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ============================================================================================
print("\n=== Detection metrics on hand-worked examples ===")

# 1) Perfect ranking: both anomalies score above both normals.
y = [0, 0, 1, 1]
check(close(auprc(y, [0.1, 0.2, 0.8, 0.9]), 1.0) and close(roc_auc(y, [0.1, 0.2, 0.8, 0.9]), 1.0),
      "perfect ranking -> AUPRC = 1, ROC-AUC = 1")

# 2) Fully reversed ranking.
check(close(roc_auc(y, [0.9, 0.8, 0.2, 0.1]), 0.0), "reversed ranking -> ROC-AUC = 0")

# 3) Mixed ranking. y = [1,0,1,0], scores [0.9,0.8,0.7,0.1]
#    Ranked: 1(+) 2(-) 3(+) 4(-). Precision at each anomaly: 1/1 and 2/3 -> AUPRC = (1 + 2/3)/2 = 0.8333
#    ROC: anomaly-normal pairs ranked correctly: (0.9>0.8, 0.9>0.1, 0.7>0.1) = 3 of 4 -> 0.75
y, s = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]
check(close(auprc(y, s), (1 + 2 / 3) / 2), f"mixed ranking -> AUPRC = 0.8333 (got {auprc(y, s):.4f})")
check(close(roc_auc(y, s), 0.75), f"mixed ranking -> ROC-AUC = 0.75 (got {roc_auc(y, s):.4f})")

# 4) Precision / recall / F1. y = [1,1,0,0,1], p = [1,0,1,0,1] -> TP 2, FP 1, FN 1 -> all 2/3
r = precision_recall_f1([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
check(close(r["precision"], 2 / 3) and close(r["recall"], 2 / 3) and close(r["f1"], 2 / 3),
      "TP=2, FP=1, FN=1 -> precision = recall = F1 = 0.667")

# 5) Point adjustment. Two true segments: steps 1-3 and 5-6. Only step 2 is flagged.
#    Plain:    P = 1/1, R = 1/5        -> F1 = 0.333
#    Adjusted: whole first segment counts -> P = 3/3, R = 3/5 -> F1 = 0.75
y, p = [0, 1, 1, 1, 0, 1, 1], [0, 0, 1, 0, 0, 0, 0]
check(np.array_equal(point_adjust(y, p), [0, 1, 1, 1, 0, 0, 0]), "point adjustment fills only the touched segment")
plain, adj = precision_recall_f1(y, p), precision_recall_f1(y, point_adjust(y, p))
check(close(plain["f1"], 1 / 3) and close(adj["f1"], 0.75),
      f"one flagged step: plain F1 = 0.333, point-adjusted F1 = 0.75 (got {plain['f1']:.3f}, {adj['f1']:.3f})")

# 6) Threshold from validation: 99th percentile of 0..99 = 98.01 (linear interpolation).
check(close(threshold_from_validation(np.arange(100), 0.99), 98.01), "99% quantile of 0..99 = 98.01")

# 7) Report uses the given threshold: scores above it are alerts.
rep = detection_report([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], threshold=0.5)
check(close(rep["alert_ratio"], 0.5) and close(rep["precision"], 0.5) and close(rep["recall"], 0.5),
      "threshold 0.5 on [0.1, 0.6, 0.4, 0.9] -> 2 alerts, precision = recall = 0.5")

# ============================================================================================
print("\n=== Localization metrics on a hand-worked example ===")
# 5 sensors, 10 steps. Event A on steps 2-4, labelled sensors {1, 3}.
# Event B on steps 6-8, labelled sensors {0, 2, 4}.
scores = np.zeros((10, 5))
scores[2:5] = [3, 4, 2, 5, 1]   # ranking A: 3, 1, 0, 2, 4
scores[6:9] = [4, 5, 2, 3, 1]   # ranking B: 1, 0, 3, 2, 4
ev_a = AnomalyEvent(0, 2, 5, [], [1, 3], [], False, (2, 4))
ev_b = AnomalyEvent(1, 6, 9, [], [0, 2, 4], [], False, (6, 8))
# A: p@1 = 1,  p@3 = 2/3, r@3 = 1,   hit@100% (top 2) = 1,   hit@150% (top 3) = 1
# B: p@1 = 0,  p@3 = 1/3, r@3 = 1/3, hit@100% (top 3) = 1/3, hit@150% (top 4) = 2/3
loc = localization_report(scores, [ev_a, ev_b])
expected = {"p@1": 0.5, "p@3": 0.5, "r@3": 2 / 3, "hit@100%": 2 / 3, "hit@150%": 5 / 6}
for key, value in expected.items():
    check(close(loc[key], value), f"{key:>8} averaged over 2 events = {value:.4f} (got {loc[key]:.4f})")
ev_b.machine_wide = True
loc = localization_report(scores, [ev_a, ev_b], include_machine_wide=False)
check(loc["n_events"] == 1 and close(loc["p@1"], 1.0), "excluding machine-wide events drops event B")

# ============================================================================================
print("\n=== Sanity checks on real labels (machine-1-1) ===")
d = load_machine("machine-1-1")
rng = np.random.default_rng(0)
ratio = d.test_labels.mean()

ap = [auprc(d.test_labels, rng.random(len(d.test))) for _ in range(20)]
auc = [roc_auc(d.test_labels, rng.random(len(d.test))) for _ in range(20)]
print(f"  random scores, 20 runs: AUPRC {np.mean(ap):.4f} (anomaly ratio {ratio:.4f}), ROC-AUC {np.mean(auc):.4f}")
check(abs(np.mean(ap) - ratio) < 0.005, "random scores -> AUPRC = anomaly ratio (no leakage, no bias)")
check(abs(np.mean(auc) - 0.5) < 0.01, "random scores -> ROC-AUC = 0.5")

# Why point-adjusted F1 is reported separately: flag a random 1% of steps.
flags = rng.random(len(d.test)) < 0.01
plain = precision_recall_f1(d.test_labels, flags)["f1"]
adjusted = precision_recall_f1(d.test_labels, point_adjust(d.test_labels, flags))["f1"]
print(f"  random 1% alerts: plain F1 {plain:.3f}  vs  point-adjusted F1 {adjusted:.3f}")
check(adjusted > 3 * plain, "point adjustment inflates a random detector's F1 several times over")

# Random sensor scores: expected HitRate@100% for an event = (labelled sensors) / (all sensors).
events = load_events(d)
expected_hit = np.mean([ev.n_dims / d.n_sensors for ev in events])
hits = [localization_report(rng.random((len(d.test), d.n_sensors)), events)["hit@100%"] for _ in range(200)]
print(f"  random sensor scores, 200 runs: HitRate@100% {np.mean(hits):.3f} (chance level {expected_hit:.3f})")
check(abs(np.mean(hits) - expected_hit) < 0.03, "random sensor ranking -> HitRate@100% at chance level")
wide = localization_report(rng.random((len(d.test), d.n_sensors)), events, include_machine_wide=False)
check(wide["n_events"] == len(events) - sum(ev.machine_wide for ev in events), "machine-wide events excluded on request")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
