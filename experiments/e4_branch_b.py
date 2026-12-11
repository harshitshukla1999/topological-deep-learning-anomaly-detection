"""
Experiment E4 / step 14 - Branch B (simplicial neural network) on SMD: detection and localization.

Run from the project root (about 2 minutes per machine and seed, 12 runs in total):
    python experiments/e4_branch_b.py                          # 4 machines x seeds 0, 1, 2
    python experiments/e4_branch_b.py machine-1-1              # one machine, 3 seeds
    python experiments/e4_branch_b.py --seeds 0 machine-1-1    # one machine, one seed

Protocol (same as every model in the project):
    complex and model trained on the fit split; normalisation and threshold from the validation
    split; each test step scored once; test labels used only for the metrics.

Scoring (fixed before any test result was seen):
    e[t, j]    squared error of edge j at test step t, predicted while its group is hidden
    scale[j]   mean of edge j's error over the validation split
    e_hat      e / scale   -> a naturally jumpy sensor pair cannot dominate
    detection  mean of e_hat over edges; threshold = its 99th percentile on validation
    localization: sensor i's score = mean of e_hat over the edges touching sensor i
                  (a sensor is suspicious when its relations with its neighbours break)

Writes ONLY to results/step14/: runs.csv, history.csv, scores/*.npz, models/*.pt
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import Timer  # noqa: E402
from src.branch_b import edge_errors, precompute_signals, train_branch_b, usual_value_errors  # noqa: E402
from src.complex import DEFAULT_K, build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import (REFERENCE_COLUMN, detection_report, localization_report,  # noqa: E402
                         reference_metrics, threshold_from_validation)
from src.results import RESULTS_DIR, log_run, read_runs  # noqa: E402

EXPERIMENT = "E4"
MODEL = "branch_b"
QUANTILE = 0.99
OUT = RESULTS_DIR / "step14"
RUNS_PATH = OUT / "runs.csv"

args = sys.argv[1:]
SEEDS = [0, 1, 2]
if "--seeds" in args:
    pos = args.index("--seeds")
    SEEDS = [int(v) for v in args[pos + 1].split(",")]
    args = args[:pos] + args[pos + 2:]
MACHINES = args or ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]


def incidence(c) -> np.ndarray:
    """(E, N) matrix: row j has 1/deg(i) at both sensors i of edge j, so (e_hat @ M) averages
    each sensor's incident-edge scores."""
    m = np.zeros((c.n_edges, c.graph.n_nodes), dtype=np.float32)
    for j, (a, b) in enumerate(c.graph.edges):
        m[j, a] = m[j, b] = 1.0
    deg = m.sum(axis=0)
    if (deg == 0).any():
        raise ValueError("isolated sensor: it has no edge, so Branch B cannot score it")
    return m / deg


def mean_of(name, model, key):
    """Mean of a column for one machine in an earlier step's runs.csv (for display only)."""
    rows = [float(r[key]) for r in read_runs(RESULTS_DIR / name / "runs.csv")
            if r["model"] == model and r["machine"] == MACHINE_NOW]
    return float(np.mean(rows)) if rows else float("nan")


for sub in ["scores", "models"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
history_path = OUT / "history.csv"

for name in MACHINES:
    MACHINE_NOW = name
    d = load_machine(name)
    s = build_splits(d)
    events = load_events(d)
    c = build_complex(s.fit)
    to_sensor = incidence(c)
    print(f"\n=== {name}  ({d.n_sensors} sensors, {c.n_edges} edges, {c.n_triangles} triangles, "
          f"anomaly ratio {d.test_labels.mean():.4f}) ===")
    with Timer() as t_sig:
        fit_sig = precompute_signals(s.fit_windows, c)
        val_sig = precompute_signals(s.val_windows, c)
        test_sig = precompute_signals(s.test_windows, c)
    assert len(test_sig) == len(d.test_labels), "one test window per test step"
    usual_bar = float(usual_value_errors(val_sig, fit_sig.mean(axis=0)).mean())
    print(f"  edge signals computed in {t_sig.seconds:.0f} s; bar to beat on validation (usual value) {usual_bar:.4f}")

    for seed in SEEDS:
        print(f"  seed {seed}: training")
        with Timer() as t_fit:
            model, history, groups = train_branch_b(c, fit_sig, val_sig, seed=seed, verbose=False)
        val_err = edge_errors(model, val_sig, groups)
        scale = val_err.mean(axis=0) + 1e-8
        with Timer() as t_test:
            test_err = edge_errors(model, test_sig, groups)
        val_norm, test_norm = val_err / scale, test_err / scale
        threshold = threshold_from_validation(val_norm.mean(axis=1), QUANTILE)     # validation only
        test_score = test_norm.mean(axis=1)
        sensor_scores = test_norm @ to_sensor

        rep = detection_report(d.test_labels, test_score, threshold)
        ref = reference_metrics(d.test_labels, test_score)
        loc = {}
        for tag, include in [("", True), ("nomw_", False)]:
            loc.update({f"{tag}{k}": v for k, v in localization_report(sensor_scores, events, include_machine_wide=include).items()})
        best_val = min(h["val_loss"] for h in history)
        log_run({"experiment": EXPERIMENT, "machine": name, "model": MODEL, "seed": seed,
                 "n_sensors": d.n_sensors, "k": DEFAULT_K, "edges": c.n_edges, "triangles": c.n_triangles,
                 "threshold_source": f"validation_q{QUANTILE}", **rep, **loc,
                 "epochs": len(history), "best_val_mse": best_val, "usual_val_mse": usual_bar,
                 "val_gain_over_usual": 1 - best_val / usual_bar,
                 "fit_seconds": t_fit.seconds, "ms_per_window": 1000 * t_test.seconds / len(test_score),
                 **ref}, path=RUNS_PATH)
        np.savez_compressed(OUT / "scores" / f"{EXPERIMENT}_{name}_{MODEL}_seed{seed}.npz",
                            score=test_score, sensor_scores=sensor_scores.astype(np.float32),
                            val_score=val_norm.mean(axis=1), scale=scale, groups=groups)
        torch.save(model.state_dict(), OUT / "models" / f"{name}_{MODEL}_seed{seed}.pt")

        new_file = not history_path.exists()
        with history_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["machine", "seed", "epoch", "train_loss", "val_loss", "seconds"])
            if new_file:
                writer.writeheader()
            writer.writerows({"machine": name, "seed": seed, **h} for h in history)

        print(f"    epochs {len(history)}, val error {best_val:.4f} (usual value {usual_bar:.4f}, "
              f"{100 * (1 - best_val / usual_bar):.1f}% better), {t_fit.seconds:.0f} s")
        print(f"    AUPRC {rep['auprc']:.3f}  ROC {rep['roc_auc']:.3f}  F1 {rep['f1']:.3f}  "
              f"alerts {100 * rep['alert_ratio']:.1f}%  Hit@100% {loc['hit@100%']:.3f}   "
              f"[ref only, uses test labels: oracle F1 {ref[REFERENCE_COLUMN]:.3f}]")
    print(f"  for comparison: PCA AUPRC {mean_of('step5', 'pca', 'auprc'):.3f}, "
          f"IF AUPRC {mean_of('step5', 'isolation_forest', 'auprc'):.3f}, "
          f"Branch A AUPRC {mean_of('step12', 'branch_a', 'auprc'):.3f} / Hit@100% {mean_of('step12', 'branch_a', 'hit@100%'):.3f}")

print(f"\nLogged to {RUNS_PATH}")
