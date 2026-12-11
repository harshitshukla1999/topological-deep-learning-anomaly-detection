"""
Experiment E5 / step 16 - fusion of Branch A and Branch B with the FROZEN rule of step 15.

Run from the project root (no training; about 1-2 minutes):
    python experiments/e5_fusion.py

Needs the saved scores of step 12 (results/step12/scores) and step 14 (results/step14/scores).
Stops at once if src/criteria.py differs from the fingerprint declared in README.md.

Fusion rule (src/criteria.py, declared before this file was run):
    detection    each branch's step score scaled by its own VALIDATION median and IQR,
                 fused = mean of the two; threshold = 99th percentile of fused validation scores
    localization fused sensor score = mean of the two branches' sensor scores
    seeds        A seed s is paired with B seed s

Writes ONLY to results/step16/: runs.csv, scores/*.npz
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import criteria as C  # noqa: E402
from src.data import load_machine  # noqa: E402
from src.fusion import evaluate_fusion, load_branch_a, load_branch_b, require_frozen_criteria  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import REFERENCE_COLUMN  # noqa: E402
from src.results import RESULTS_DIR, log_run  # noqa: E402

EXPERIMENT = "E5"
MODEL = "fusion_a_b"
OUT = RESULTS_DIR / "step16"
RUNS_PATH = OUT / "runs.csv"

require_frozen_criteria()

missing = [p for name in C.MACHINES for seed in C.SEEDS for p in
           (RESULTS_DIR / "step12" / "scores" / f"E3_{name}_branch_a_seed{seed}.npz",
            RESULTS_DIR / "step14" / "scores" / f"E4_{name}_branch_b_seed{seed}.npz") if not p.exists()]
if missing:
    sys.exit(f"STOP: {len(missing)} saved score files are missing, e.g. {missing[0]}. "
             f"Run experiments/e3_branch_a.py and experiments/e4_branch_b.py first.")

(OUT / "scores").mkdir(parents=True, exist_ok=True)
for name in C.MACHINES:
    d = load_machine(name)
    events = load_events(d)
    print(f"\n=== {name} ===")
    for seed in C.SEEDS:
        a = load_branch_a(RESULTS_DIR, name, seed)
        b = load_branch_b(RESULTS_DIR / "step14" / "scores" / f"E4_{name}_branch_b_seed{seed}.npz")
        row, fused_val, fused_test, fused_sensors = evaluate_fusion(a, b, d.test_labels, events)
        log_run({"experiment": EXPERIMENT, "machine": name, "model": MODEL, "seed": seed,
                 "n_sensors": d.n_sensors, "branch_b": "step14_full", **row}, path=RUNS_PATH)
        np.savez_compressed(OUT / "scores" / f"{EXPERIMENT}_{name}_{MODEL}_seed{seed}.npz",
                            score=fused_test, val_score=fused_val, sensor_scores=fused_sensors.astype(np.float32))
        print(f"  seed {seed}: AUPRC {row['auprc']:.3f}  ROC {row['roc_auc']:.3f}  F1 {row['f1']:.3f}  "
              f"alerts {100 * row['alert_ratio']:.1f}%  Hit@100% {row['hit@100%']:.3f}   "
              f"[ref only, uses test labels: oracle F1 {row[REFERENCE_COLUMN]:.3f}]")

print(f"\nLogged to {RUNS_PATH}")
print("Next: python scripts/check_step16.py   (judges criteria F1 and F2)")
