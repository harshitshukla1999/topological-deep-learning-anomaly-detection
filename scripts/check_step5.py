"""
Step 5 checks: run AFTER   python experiments/e1_baselines.py
then:                      python scripts/check_step5.py

Reads results/step5/runs.csv and re-computes some runs in memory. It writes NO files.
Checks that the baselines beat random, that thresholds come from validation only (never from the
oracle reference column), and that results reproduce exactly.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import IsolationForestBaseline, PCABaseline  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import (REFERENCE_COLUMN, auprc, best_f1_oracle, detection_report,  # noqa: E402
                         threshold_from_validation)
from src.results import RESULTS_DIR, read_runs  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
RUNS_PATH = RESULTS_DIR / "step5" / "runs.csv"
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


print("\n=== Oracle reference metric ===")
# y = [1,0,1,0], scores [0.9,0.8,0.7,0.1]: flag top 1 -> F1 0.667; flag top 3 -> P 2/3, R 1, F1 0.8
check(abs(best_f1_oracle([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]) - 0.8) < 1e-9, "hand example: best F1 over all thresholds = 0.8")
standard = detection_report([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], threshold=0.5)
check(not any("oracle" in k for k in standard), "detection_report contains no oracle figure (kept separate)")

runs = [r for r in read_runs(RUNS_PATH) if r["experiment"] == "E1"]
print(f"\n=== {RUNS_PATH.relative_to(RESULTS_DIR.parent)} ===")
if not runs:
    print(f"  [FAIL] no E1 runs found in {RUNS_PATH}")
    print("         Run   python experiments/e1_baselines.py   first. It should print four machine")
    print("         blocks and end with 'Logged to ...results/step5/runs.csv' (about 25 seconds).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
check(len(runs) == 16, f"16 E1 runs logged: 4 machines x (3 Isolation Forest seeds + 1 PCA) (found {len(runs)})")
check(len(runs) > 0 and all(r.get(REFERENCE_COLUMN) for r in runs), f"every run has the reference column '{REFERENCE_COLUMN}'")
check(len(runs) > 0 and all(r.get("threshold_source") == "validation_q0.99" for r in runs), "every run records threshold_source = validation_q0.99")

print("\n=== Baselines vs random, per machine (mean over seeds) ===")
print(f"  {'machine':<12} {'model':<17} {'AUPRC':>6} {'random':>7} {'ROC':>6} {'F1':>6} {'alerts':>7} "
      f"{'Hit@100%':>9} {'chance':>7}   {'[ref] oracle F1':>15}")
pca_beats_chance = 0
for name in MACHINES:
    d = load_machine(name)
    events = load_events(d)
    chance = np.mean([ev.n_dims / d.n_sensors for ev in events])
    for model in ["isolation_forest", "pca"]:
        rows = [r for r in runs if r["machine"] == name and r["model"] == model]
        if not rows:
            check(False, f"{name} {model} missing from runs.csv")
            continue
        mean = lambda key: np.mean([float(r[key]) for r in rows])  # noqa: E731
        ratio = float(rows[0]["anomaly_ratio"])
        hit = f"{float(rows[0]['hit@100%']):9.3f} {chance:7.3f}" if model == "pca" else " " * 17
        print(f"  {name:<12} {model:<17} {mean('auprc'):6.3f} {ratio:7.4f} {mean('roc_auc'):6.3f} "
              f"{mean('f1'):6.3f} {100 * mean('alert_ratio'):6.1f}% {hit}   {mean(REFERENCE_COLUMN):15.3f}")
        check(mean("auprc") > ratio and mean("roc_auc") > 0.5, f"{name} {model}: AUPRC above random and ROC-AUC above 0.5")
        if model == "pca":
            pca_beats_chance += float(rows[0]["hit@100%"]) > chance
check(pca_beats_chance >= 3, f"PCA localizes above chance on {pca_beats_chance} of 4 machines (needs >= 3)")

print("\n=== Protocol: evaluation uses the VALIDATION threshold, not the oracle (machine-1-1) ===")
d = load_machine("machine-1-1")
s = build_splits(d)
logged = {r["model"] + r["seed"]: r for r in runs if r["machine"] == "machine-1-1"}
if "pca0" not in logged or "isolation_forest0" not in logged:
    print("  [FAIL] machine-1-1 PCA or Isolation Forest (seed 0) missing from runs.csv; cannot check protocol")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)

pca = PCABaseline().fit(s.fit)
val_scores, test_scores = pca.score(s.val), pca.score(d.test)
threshold = threshold_from_validation(val_scores, 0.99)
row = logged["pca0"]
check(abs(float(row["threshold"]) - threshold) < 1e-4, "logged PCA threshold = 99th percentile of validation scores")
check(abs((val_scores > threshold).mean() - 0.01) < 0.002, "that threshold flags ~1% of validation steps")
recomputed = detection_report(d.test_labels, test_scores, threshold)
check(abs(float(row["f1"]) - recomputed["f1"]) < 1e-5, "logged F1 = F1 recomputed with the validation threshold")
check(abs(float(row["f1"]) - float(row[REFERENCE_COLUMN])) > 1e-3, "logged F1 differs from the oracle reference (they are separate)")
check(abs(auprc(d.test_labels, test_scores) - float(row["auprc"])) < 1e-6, "PCA re-run reproduces the logged AUPRC exactly")

forest = IsolationForestBaseline(seed=0).fit(s.fit_windows)
f_threshold = threshold_from_validation(forest.score(s.val_windows), 0.99)
check(abs(float(logged["isolation_forest0"]["threshold"]) - f_threshold) < 1e-6,
      "logged Isolation Forest threshold = 99th percentile of its validation scores")
check(abs(auprc(d.test_labels, forest.score(s.test_windows)) - float(logged["isolation_forest0"]["auprc"])) < 1e-6,
      "Isolation Forest (seed 0) re-run reproduces the logged AUPRC exactly")

normal_alerts = (test_scores[d.test_labels == 0] > threshold).mean()
print(f"  info: PCA flags {100 * normal_alerts:.1f}% of NORMAL test steps (1% expected without drift)")
print("        -> the test period drifts from training; AUPRC (threshold-free) is the main metric")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")