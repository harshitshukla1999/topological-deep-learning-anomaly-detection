"""
Step 14 checks: run AFTER   python experiments/e4_branch_b.py
then:                       python scripts/check_step14.py      (about 1 minute)

Reads results/step14/ and re-scores one saved model. Writes no files.
Checks the protocol, then reports Branch B next to the Day 1 baselines and Branch A.
The pass/fail criteria for the Day 3 checkpoint are fixed in step 15, not here.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.branch_b import SimplicialNet, edge_errors, laplacian_tensors, precompute_signals  # noqa: E402
from src.complex import build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import REFERENCE_COLUMN, auprc, threshold_from_validation  # noqa: E402
from src.results import RESULTS_DIR, read_runs  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
OUT = RESULTS_DIR / "step14"
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


def mean_col(rows, key):
    return float(np.mean([float(r[key]) for r in rows])) if rows else float("nan")


runs = read_runs(OUT / "runs.csv")
print(f"\n=== {OUT.relative_to(RESULTS_DIR.parent)} ===")
if not runs:
    print("  [FAIL] no runs found. Run   python experiments/e4_branch_b.py   first (about 30 minutes).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
check(len(runs) == 12, f"12 runs logged: 4 machines x 3 seeds (found {len(runs)})")
check(all(r["threshold_source"] == "validation_q0.99" for r in runs), "every threshold comes from validation (99th percentile)")
check(all(r.get(REFERENCE_COLUMN) for r in runs), "oracle F1 kept in its own reference column")
check(all((OUT / "models" / f"{r['machine']}_branch_b_seed{r['seed']}.pt").exists() for r in runs), "a saved model for every run")
check(all((OUT / "scores" / f"E4_{r['machine']}_branch_b_seed{r['seed']}.npz").exists() for r in runs), "saved scores for every run")

step5 = read_runs(RESULTS_DIR / "step5" / "runs.csv")
step12 = read_runs(RESULTS_DIR / "step12" / "runs.csv")
if not step5 or not step12:
    print("  [INFO] results/step5 or results/step12 missing: comparison columns will show nan")

print("\n=== Branch B per machine (mean of 3 seeds) ===")
print(f"  {'machine':<12} {'AUPRC':>11} {'random':>7} {'PCA':>6} {'IF':>6} {'A':>6} | "
      f"{'Hit@100%':>8} {'PCA':>6} {'A':>6} {'chance':>7} | {'gain vs usual':>13}")
for name in MACHINES:
    rows = [r for r in runs if r["machine"] == name]
    if len(rows) != 3:
        check(False, f"{name}: expected 3 seeds, found {len(rows)}")
        continue
    d = load_machine(name)
    chance = np.mean([ev.n_dims / d.n_sensors for ev in load_events(d)])
    pick = lambda table, model: [r for r in table if r["machine"] == name and r["model"] == model]  # noqa: E731
    print(f"  {name:<12} {mean_col(rows, 'auprc'):.3f}±{np.std([float(r['auprc']) for r in rows]):.3f} "
          f"{float(rows[0]['anomaly_ratio']):7.4f} {mean_col(pick(step5, 'pca'), 'auprc'):6.3f} "
          f"{mean_col(pick(step5, 'isolation_forest'), 'auprc'):6.3f} {mean_col(pick(step12, 'branch_a'), 'auprc'):6.3f} | "
          f"{mean_col(rows, 'hit@100%'):8.3f} {mean_col(pick(step5, 'pca'), 'hit@100%'):6.3f} "
          f"{mean_col(pick(step12, 'branch_a'), 'hit@100%'):6.3f} {chance:7.3f} | "
          f"{100 * mean_col(rows, 'val_gain_over_usual'):12.1f}%")
    check(mean_col(rows, "auprc") > float(rows[0]["anomaly_ratio"]), f"{name}: detection above random")
    check(mean_col(rows, "hit@100%") > chance + 0.05, f"{name}: localization clearly above chance (by more than 0.05)")
    check(all(float(r["val_gain_over_usual"]) > 0 for r in rows),
          f"{name}: every seed beats 'predict the usual value' on validation")

print("\n=== Reproducibility: reload the saved machine-1-1 seed-0 model and re-score ===")
d = load_machine("machine-1-1")
s = build_splits(d)
c = build_complex(s.fit)
fit_sig = precompute_signals(s.fit_windows, c)
val_sig = precompute_signals(s.val_windows, c)
test_sig = precompute_signals(s.test_windows, c)
check(len(test_sig) == len(d.test_labels), "exactly one test window per test step")
saved = np.load(OUT / "scores" / "E4_machine-1-1_branch_b_seed0.npz")
L_down, L_up = laplacian_tensors(c)
model = SimplicialNet(L_down, L_up, torch.tensor(fit_sig.mean(0)))
model.load_state_dict(torch.load(OUT / "models" / "machine-1-1_branch_b_seed0.pt"))
groups = saved["groups"]
val_err = edge_errors(model, val_sig, groups)
scale = val_err.mean(axis=0) + 1e-8
test_norm = edge_errors(model, test_sig, groups) / scale
test_score = test_norm.mean(axis=1)
row = next(r for r in runs if r["machine"] == "machine-1-1" and r["seed"] == "0")
check(abs(auprc(d.test_labels, test_score) - float(row["auprc"])) < 1e-5, "re-scoring the saved model reproduces the logged AUPRC")
threshold = threshold_from_validation((val_err / scale).mean(axis=1), 0.99)
check(abs(threshold - float(row["threshold"])) < 1e-4, "logged threshold = 99th percentile of validation scores")
check(np.allclose((val_err / scale).mean(axis=0), 1.0, atol=1e-4),
      "normalisation uses validation only (each edge's mean validation score = 1)")

# sensor score = mean over the edges touching that sensor
by_hand = np.zeros((len(test_norm), c.graph.n_nodes))
for i in range(c.graph.n_nodes):
    touching = [j for j, (a, b) in enumerate(c.graph.edges) if i in (a, b)]
    by_hand[:, i] = test_norm[:, touching].mean(axis=1)
check(np.allclose(by_hand, saved["sensor_scores"], atol=1e-4), "sensor score = mean score of the edges touching it")
check(bool(np.all(np.isin(groups, np.arange(7)))) and len(np.unique(groups)) == 7,
      "every edge belongs to one of the 7 hidden groups (each edge scored once while hidden)")

print("\n=== Earlier results ===")
for step in ["step5", "step12"]:
    path = RESULTS_DIR / step / "runs.csv"
    print(f"  [INFO] {path.relative_to(RESULTS_DIR.parent)}: {'present' if path.exists() else 'missing'} (step 14 never writes there)")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
