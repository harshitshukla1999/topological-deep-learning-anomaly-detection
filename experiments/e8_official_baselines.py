"""
Experiment E8 / step 19 - official published baselines under this project's protocol:
    GDN    Graph Deviation Network (Deng & Hooi, AAAI 2021)      src/gdn.py     3 seeds, trained
    HLSAD  Hodge Laplacian-based Simplicial Anomaly Detection     src/hlsad.py   deterministic, no training
           (Frantzen & Schaub, KDD 2025)

Run from the project root (about 35 minutes for GDN and 20 minutes for HLSAD on the laptop):
    python experiments/e8_official_baselines.py                       # both, all machines
    python experiments/e8_official_baselines.py --models gdn          # GDN only
    python experiments/e8_official_baselines.py --models hlsad machine-1-1
    python experiments/e8_official_baselines.py --seeds 0 --models gdn machine-1-1

Protocol (same as every model): fit on the fit split; normalisation and threshold (99th percentile)
from the validation split; each test step scored once; test labels only for the metrics.
Every deviation from the original papers is declared in src/gdn.py, src/hlsad.py and README.md.

Writes ONLY to results/step19/: runs.csv, history.csv, scores/*.npz, models/*.pt
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import gdn as G  # noqa: E402
from src import hlsad as H  # noqa: E402
from src.baselines import Timer  # noqa: E402
from src.complex import build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import (REFERENCE_COLUMN, detection_report, localization_report,  # noqa: E402
                         reference_metrics, threshold_from_validation)
from src.results import RESULTS_DIR, log_run  # noqa: E402

EXPERIMENT = "E8"
QUANTILE = 0.99
OUT = RESULTS_DIR / "step19"
RUNS_PATH = OUT / "runs.csv"

args = sys.argv[1:]
SEEDS, MODELS = [0, 1, 2], ["gdn", "hlsad"]
for flag in ("--seeds", "--models"):
    if flag in args:
        pos = args.index(flag)
        values = args[pos + 1].split(",")
        if flag == "--seeds":
            SEEDS = [int(v) for v in values]
        else:
            MODELS = values
        args = args[:pos] + args[pos + 2:]
MACHINES = args or ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]

for sub in ["scores", "models"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
history_path = OUT / "history.csv"


def grade(d, events, val_score, test_score, sensor_scores=None):
    threshold = threshold_from_validation(val_score, QUANTILE)                # validation only
    row = {"threshold_source": f"validation_q{QUANTILE}", **detection_report(d.test_labels, test_score, threshold)}
    if sensor_scores is not None:
        for tag, include in [("", True), ("nomw_", False)]:
            row.update({f"{tag}{k}": v for k, v in
                        localization_report(sensor_scores, events, include_machine_wide=include).items()})
    return row, reference_metrics(d.test_labels, test_score)


for name in MACHINES:
    d = load_machine(name)
    events = load_events(d)
    print(f"\n=== {name}  ({d.n_sensors} sensors, anomaly ratio {d.test_labels.mean():.4f}) ===")

    if "gdn" in MODELS:
        s = build_splits(d, length=G.WIN + 1, train_stride=1)                 # 5 inputs + the forecast step
        naive = float(np.mean([((w[:, -1] - w[:, -2]) ** 2).mean() for _, w in s.val_windows.batches(4096)]))
        for seed in SEEDS:
            print(f"  GDN seed {seed}: training")
            with Timer() as t_fit:
                model, history = G.train_gdn(s.fit_windows, s.val_windows, seed=seed)
            val_err = G.predict_errors(model, s.val_windows)
            test_err = G.predict_errors(model, s.test_windows)
            med, iqr = G.robust_stats(val_err)                                 # validation only
            val_dev, test_dev = G.deviation_scores(val_err, med, iqr), G.deviation_scores(test_err, med, iqr)
            val_score, test_score = val_dev.max(axis=1), test_dev.max(axis=1)
            row, ref = grade(d, events, val_score, test_score, test_dev)
            best_val = min(h["val_loss"] for h in history)
            log_run({"experiment": EXPERIMENT, "machine": name, "model": "gdn", "seed": seed,
                     "n_sensors": d.n_sensors, **row, "epochs": len(history), "best_val_mse": best_val,
                     "naive_val_mse": naive, "val_gain_over_naive": 1 - best_val / naive,
                     "fit_seconds": t_fit.seconds, **ref}, path=RUNS_PATH)
            np.savez_compressed(OUT / "scores" / f"{EXPERIMENT}_{name}_gdn_seed{seed}.npz", score=test_score,
                                val_score=val_score, sensor_scores=test_dev.astype(np.float32), median=med, iqr=iqr)
            torch.save(model.state_dict(), OUT / "models" / f"{name}_gdn_seed{seed}.pt")
            new_file = not history_path.exists()
            with history_path.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["machine", "model", "seed", "epoch", "train_loss", "val_loss", "seconds"])
                if new_file:
                    writer.writeheader()
                writer.writerows({"machine": name, "model": "gdn", "seed": seed, **h} for h in history)
            print(f"    epochs {len(history)}, val MSE {best_val:.4f} (naive {naive:.4f}, "
                  f"{100 * (1 - best_val / naive):.1f}% better), {t_fit.seconds:.0f} s")
            print(f"    AUPRC {row['auprc']:.3f}  ROC {row['roc_auc']:.3f}  F1 {row['f1']:.3f}  "
                  f"alerts {100 * row['alert_ratio']:.1f}%  Hit@100% {row['hit@100%']:.3f}   "
                  f"[ref only, uses test labels: oracle F1 {ref[REFERENCE_COLUMN]:.3f}]")

    if "hlsad" in MODELS:
        s = build_splits(d)
        target = build_complex(s.fit).n_edges
        theta = H.choose_theta(s.fit, target)                                  # fit split only
        print(f"  HLSAD: theta = {theta:.3f} (snapshots as dense as the k = 3 graph: {target} edges); scoring")
        with Timer() as t_run:
            val_score, _ = H.hlsad_scores(d.train, len(s.fit), theta)          # past = fit split
            test_score, _ = H.hlsad_scores(np.concatenate([d.train, d.test]), len(d.train), theta)
        assert len(test_score) == len(d.test_labels), "one score per test step"
        row, ref = grade(d, events, val_score, test_score)                     # no sensor ranking
        log_run({"experiment": EXPERIMENT, "machine": name, "model": "hlsad", "seed": 0,
                 "n_sensors": d.n_sensors, **row, "theta": theta, "target_edges": target,
                 "fit_seconds": t_run.seconds, **ref}, path=RUNS_PATH)
        np.savez_compressed(OUT / "scores" / f"{EXPERIMENT}_{name}_hlsad_seed0.npz", score=test_score,
                            val_score=val_score, theta=theta)
        print(f"    AUPRC {row['auprc']:.3f}  ROC {row['roc_auc']:.3f}  F1 {row['f1']:.3f}  "
              f"alerts {100 * row['alert_ratio']:.1f}%  (no sensor ranking)  {t_run.seconds:.0f} s   "
              f"[ref only, uses test labels: oracle F1 {ref[REFERENCE_COLUMN]:.3f}]")

print(f"\nLogged to {RUNS_PATH}")
print("Next: python scripts/check_step19.py")
