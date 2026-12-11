"""
Experiment E1 - classical baselines (Isolation Forest, PCA) on SMD.

Run from the project root:
    python experiments/e1_baselines.py                      # all four machines
    python experiments/e1_baselines.py machine-1-1          # one machine

Protocol (the same for every later model):
    1. fit on the fit split (first 80% of training data)
    2. threshold = 99th percentile of scores on the validation split (last 20%)
    3. score every test step once, then compute metrics with the test labels

Outputs go ONLY to results/step5/ (runs.csv and scores/). Nothing outside that folder is written.
Re-running replaces this experiment's own rows and score files inside results/step5/.

The reference column ref_oracle_best_f1_uses_test_labels is computed separately and is NOT a model
result: it picks a threshold with the test labels and exists only for comparison with papers.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import IsolationForestBaseline, PCABaseline, Timer  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import (REFERENCE_COLUMN, detection_report, localization_report,  # noqa: E402
                         reference_metrics, threshold_from_validation)
from src.results import RESULTS_DIR, log_run  # noqa: E402

EXPERIMENT = "E1"
MACHINES = sys.argv[1:] or ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
IF_SEEDS = [0, 1, 2]
QUANTILE = 0.99
OUT_DIR = RESULTS_DIR / "step5"
RUNS_PATH = OUT_DIR / "runs.csv"
SCORES_DIR = OUT_DIR / "scores"
SCORES_DIR.mkdir(parents=True, exist_ok=True)


def loc_metrics(sensor_scores, events):
    """Localization with all events and without machine-wide ones, as flat dict entries."""
    out = {}
    for tag, include in [("", True), ("nomw_", False)]:
        rep = localization_report(sensor_scores, events, include_machine_wide=include)
        out.update({f"{tag}{k}": v for k, v in rep.items()})
    return out


def show(model, seed, rep, ref, loc=None):
    line = (f"  {model:<17} seed {seed}  AUPRC {rep['auprc']:.3f}  ROC {rep['roc_auc']:.3f}  "
            f"F1 {rep['f1']:.3f}  PA-F1 {rep['pa_f1']:.3f}  alerts {100 * rep['alert_ratio']:5.1f}%")
    if loc:
        line += f"  Hit@100% {loc['hit@100%']:.3f}"
    line += f"   [ref only, uses test labels: oracle F1 {ref[REFERENCE_COLUMN]:.3f}]"
    print(line)


for name in MACHINES:
    d = load_machine(name)
    s = build_splits(d)
    events = load_events(d)
    print(f"\n=== {name}  ({d.n_sensors} sensors, anomaly ratio {d.test_labels.mean():.4f}) ===")

    # ---- Isolation Forest: detection only, 3 seeds (the forest is random) ----
    for seed in IF_SEEDS:
        model = IsolationForestBaseline(seed=seed)
        with Timer() as t_fit:
            model.fit(s.fit_windows)
        threshold = threshold_from_validation(model.score(s.val_windows), QUANTILE)   # validation only
        with Timer() as t_test:
            test_scores = model.score(s.test_windows)
        rep = detection_report(d.test_labels, test_scores, threshold)
        ref = reference_metrics(d.test_labels, test_scores)
        log_run({"experiment": EXPERIMENT, "machine": name, "model": model.name, "seed": seed,
                 "n_sensors": d.n_sensors, "threshold_source": f"validation_q{QUANTILE}", **rep,
                 "fit_seconds": t_fit.seconds, "ms_per_window": 1000 * t_test.seconds / len(test_scores),
                 **ref}, path=RUNS_PATH)
        np.savez_compressed(SCORES_DIR / f"{EXPERIMENT}_{name}_{model.name}_seed{seed}.npz", score=test_scores)
        show(model.name, seed, rep, ref)

    # ---- PCA: detection + localization, deterministic (one run) ----
    model = PCABaseline()
    with Timer() as t_fit:
        model.fit(s.fit)
    threshold = threshold_from_validation(model.score(s.val), QUANTILE)                # validation only
    with Timer() as t_test:
        sensor_scores = model.sensor_scores(d.test)
    test_scores = sensor_scores.sum(axis=1)
    rep = detection_report(d.test_labels, test_scores, threshold)
    ref = reference_metrics(d.test_labels, test_scores)
    loc = loc_metrics(sensor_scores, events)
    log_run({"experiment": EXPERIMENT, "machine": name, "model": model.name, "seed": 0,
             "n_sensors": d.n_sensors, "pca_components": model.n_components,
             "threshold_source": f"validation_q{QUANTILE}", **rep, **loc,
             "fit_seconds": t_fit.seconds, "ms_per_window": 1000 * t_test.seconds / len(test_scores),
             **ref}, path=RUNS_PATH)
    np.savez_compressed(SCORES_DIR / f"{EXPERIMENT}_{name}_{model.name}_seed0.npz",
                        score=test_scores, sensor_scores=sensor_scores.astype(np.float32))
    show(f"pca ({model.n_components} comp.)", 0, rep, ref, loc)

print(f"\nLogged to {RUNS_PATH}")
