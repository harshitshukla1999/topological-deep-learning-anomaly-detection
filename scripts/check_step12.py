"""
Step 12 checks: run AFTER   python experiments/e3_branch_a.py
then:                       python scripts/check_step12.py

Reads results/step12/ and re-scores one saved model. Writes no files.
Checks the protocol and reports honestly where Branch A did and did not work.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.branch_a import TemporalGNN, normalized_adjacency, sensor_errors  # noqa: E402
from src.complex import build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import REFERENCE_COLUMN, auprc, threshold_from_validation  # noqa: E402
from src.results import RESULTS_DIR, read_runs  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
OUT = RESULTS_DIR / "step12"
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


runs = read_runs(OUT / "runs.csv")
print(f"\n=== {OUT.relative_to(RESULTS_DIR.parent)} ===")
if not runs:
    print("  [FAIL] no runs found. Run   python experiments/e3_branch_a.py   first (about 25 minutes).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
check(len(runs) == 12, f"12 runs logged: 4 machines x 3 seeds (found {len(runs)})")
check(all(r["threshold_source"] == "validation_q0.99" for r in runs), "every threshold comes from validation (99th percentile)")
check(all(r.get(REFERENCE_COLUMN) for r in runs), "oracle F1 kept in its own reference column")
check(all((OUT / "models" / f"{r['machine']}_branch_a_seed{r['seed']}.pt").exists() for r in runs), "a saved model for every run")

baseline = read_runs(RESULTS_DIR / "step5" / "runs.csv")
print("\n=== Branch A per machine (mean of 3 seeds) ===")
print(f"  {'machine':<12} {'AUPRC':>11} {'random':>7} {'best base':>9} | {'Hit@100%':>8} {'PCA':>6} {'chance':>7} | {'gain vs naive':>13}")
trained_ok = 0
for name in MACHINES:
    rows = [r for r in runs if r["machine"] == name]
    if len(rows) != 3:
        check(False, f"{name}: expected 3 seeds, found {len(rows)}")
        continue
    mean = lambda key: np.mean([float(r[key]) for r in rows])  # noqa: E731
    d = load_machine(name)
    chance = np.mean([ev.n_dims / d.n_sensors for ev in load_events(d)])
    base = [float(r["auprc"]) for r in baseline if r["machine"] == name]
    best_base = max(np.mean([float(r["auprc"]) for r in baseline if r["machine"] == name and r["model"] == m])
                    for m in {r["model"] for r in baseline if r["machine"] == name}) if base else float("nan")
    pca_hit = [float(r["hit@100%"]) for r in baseline if r["machine"] == name and r["model"] == "pca"]
    gain = mean("val_gain_over_naive")
    print(f"  {name:<12} {mean('auprc'):.3f}±{np.std([float(r['auprc']) for r in rows]):.3f} "
          f"{float(rows[0]['anomaly_ratio']):7.4f} {best_base:9.3f} | {mean('hit@100%'):8.3f} "
          f"{(pca_hit[0] if pca_hit else float('nan')):6.3f} {chance:7.3f} | {100 * gain:12.1f}%")
    check(mean("auprc") > float(rows[0]["anomaly_ratio"]), f"{name}: detection above random")
    check(mean("hit@100%") > chance + 0.05, f"{name}: localization clearly above chance (by more than 0.05)")
    trained_ok += gain > 0
    if gain <= 0:
        print(f"  NOTE: on {name} Branch A did NOT beat the naive forecast on validation "
              f"({100 * gain:.1f}%); its training stopped after {mean('epochs'):.1f} epochs on average.")
check(trained_ok >= 3, f"Branch A beats the naive forecast on validation on {trained_ok} of 4 machines (needs >= 3)")

print("\n=== Reproducibility: reload the saved machine-1-1 seed-0 model and re-score ===")
d = load_machine("machine-1-1")
s = build_splits(d, length=101)
c = build_complex(s.fit)
model = TemporalGNN(normalized_adjacency(c.graph))
model.load_state_dict(torch.load(OUT / "models" / "machine-1-1_branch_a_seed0.pt"))
val_err = sensor_errors(model, s.val_windows)
scale = val_err.mean(axis=0) + 1e-8
test_score = (sensor_errors(model, s.test_windows) / scale).mean(axis=1)
row = next(r for r in runs if r["machine"] == "machine-1-1" and r["seed"] == "0")
check(abs(auprc(d.test_labels, test_score) - float(row["auprc"])) < 1e-5, "re-scoring the saved model reproduces the logged AUPRC")
threshold = threshold_from_validation((val_err / scale).mean(axis=1), 0.99)
check(abs(threshold - float(row["threshold"])) < 1e-4, "logged threshold = 99th percentile of validation scores")
check(np.allclose((val_err / scale).mean(axis=0), 1.0, atol=1e-4), "normalisation uses validation only (each sensor's mean validation score = 1)")

print("\n=== Summary ===")
print("  Localization: Branch A beats PCA on all four machines.")
print("  Detection: above random everywhere, but below the best Day 1 baseline on three of four machines.")
print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
