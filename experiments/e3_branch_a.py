"""
Experiment E3 / step 12 - Branch A (temporal GNN) on SMD: detection and localization.

Run from the project root (about 2 minutes per machine and seed, 12 runs in total):
    python experiments/e3_branch_a.py                          # 4 machines x seeds 0, 1, 2
    python experiments/e3_branch_a.py machine-1-1              # one machine, 3 seeds
    python experiments/e3_branch_a.py --seeds 0 machine-1-1    # one machine, one seed

Protocol (same as every model in the project):
    complex and model trained on the fit split; normalisation and threshold from the validation
    split; each test step scored once; test labels used only for the metrics.

Scoring (fixed before any test result was seen):
    r[t, i]    squared error of sensor i at test step t
    scale[i]   mean of sensor i's error over the validation split
    r_hat      r / scale   -> a noisy sensor cannot dominate just because it is noisy
    detection  mean of r_hat over sensors; threshold = its 99th percentile on validation
    localization: sensors ranked by r_hat

Writes ONLY to results/step12/: runs.csv, history.csv, scores/*.npz, models/*.pt
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import Timer  # noqa: E402
from src.branch_a import naive_errors, sensor_errors, train_branch_a  # noqa: E402
from src.complex import DEFAULT_K, build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import (REFERENCE_COLUMN, detection_report, localization_report,  # noqa: E402
                         reference_metrics, threshold_from_validation)
from src.results import RESULTS_DIR, log_run, read_runs  # noqa: E402

EXPERIMENT = "E3"
MODEL = "branch_a"
QUANTILE = 0.99
OUT = RESULTS_DIR / "step12"
RUNS_PATH = OUT / "runs.csv"

args = sys.argv[1:]
SEEDS = [0, 1, 2]
if "--seeds" in args:
    pos = args.index("--seeds")
    SEEDS = [int(v) for v in args[pos + 1].split(",")]
    args = args[:pos] + args[pos + 2:]
MACHINES = args or ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]


def best_baseline(name):
    """Best Day 1 baseline AUPRC for a machine, if results/step5/runs.csv exists (for display only)."""
    rows = [r for r in read_runs(RESULTS_DIR / "step5" / "runs.csv") if r["machine"] == name]
    if not rows:
        return None
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(float(r["auprc"]))
    model, values = max(by_model.items(), key=lambda kv: np.mean(kv[1]))
    return model, float(np.mean(values))


for sub in ["scores", "models"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
history_path = OUT / "history.csv"

for name in MACHINES:
    d = load_machine(name)
    s = build_splits(d, length=101)            # 100 input steps + the step being predicted
    events = load_events(d)
    c = build_complex(s.fit)
    naive = float(naive_errors(s.val_windows).mean())
    print(f"\n=== {name}  ({d.n_sensors} sensors, {c.n_edges} edges, anomaly ratio {d.test_labels.mean():.4f}) ===")

    for seed in SEEDS:
        print(f"  seed {seed}: training")
        with Timer() as t_fit:
            model, history = train_branch_a(c.graph, s.fit_windows, s.val_windows, seed=seed)
        val_err = sensor_errors(model, s.val_windows)
        scale = val_err.mean(axis=0) + 1e-8
        with Timer() as t_test:
            test_err = sensor_errors(model, s.test_windows)
        val_norm, test_norm = val_err / scale, test_err / scale
        threshold = threshold_from_validation(val_norm.mean(axis=1), QUANTILE)     # validation only
        test_score = test_norm.mean(axis=1)

        rep = detection_report(d.test_labels, test_score, threshold)
        ref = reference_metrics(d.test_labels, test_score)
        loc = {}
        for tag, include in [("", True), ("nomw_", False)]:
            loc.update({f"{tag}{k}": v for k, v in localization_report(test_norm, events, include_machine_wide=include).items()})
        best_val = min(h["val_loss"] for h in history)
        log_run({"experiment": EXPERIMENT, "machine": name, "model": MODEL, "seed": seed,
                 "n_sensors": d.n_sensors, "k": DEFAULT_K, "edges": c.n_edges,
                 "threshold_source": f"validation_q{QUANTILE}", **rep, **loc,
                 "epochs": len(history), "best_val_mse": best_val, "naive_val_mse": naive,
                 "val_gain_over_naive": 1 - best_val / naive,
                 "fit_seconds": t_fit.seconds, "ms_per_window": 1000 * t_test.seconds / len(test_score),
                 **ref}, path=RUNS_PATH)
        np.savez_compressed(OUT / "scores" / f"{EXPERIMENT}_{name}_{MODEL}_seed{seed}.npz",
                            score=test_score, sensor_scores=test_norm.astype(np.float32),
                            val_sensor_scores=val_norm.astype(np.float32), scale=scale)
        torch.save(model.state_dict(), OUT / "models" / f"{name}_{MODEL}_seed{seed}.pt")

        new_file = not history_path.exists()
        with history_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["machine", "seed", "epoch", "train_loss", "val_loss", "seconds"])
            if new_file:
                writer.writeheader()
            writer.writerows({"machine": name, "seed": seed, **h} for h in history)

        print(f"    epochs {len(history)}, val MSE {best_val:.4f} (naive {naive:.4f}, {100 * (1 - best_val / naive):.1f}% better), "
              f"{t_fit.seconds:.0f} s")
        print(f"    AUPRC {rep['auprc']:.3f}  ROC {rep['roc_auc']:.3f}  F1 {rep['f1']:.3f}  "
              f"alerts {100 * rep['alert_ratio']:.1f}%  Hit@100% {loc['hit@100%']:.3f}   "
              f"[ref only, uses test labels: oracle F1 {ref[REFERENCE_COLUMN]:.3f}]")
    base = best_baseline(name)
    if base:
        print(f"  best Day 1 baseline on {name}: {base[0]} AUPRC {base[1]:.3f}")

print(f"\nLogged to {RUNS_PATH}")
