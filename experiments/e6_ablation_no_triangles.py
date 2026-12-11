"""
Experiment E6 / step 17 - ablation: Branch B WITHOUT the triangle term (use_up=False), alone and fused.

Run from the project root (trains 12 models; about 35-40 minutes on the laptop):
    python experiments/e6_ablation_no_triangles.py
    python experiments/e6_ablation_no_triangles.py --seeds 0 machine-1-1     # quick partial run

Everything is identical to step 14 except one switch: the layers drop the L1_up term, so each edge
hears its neighbours only through shared sensors (L1_down), never through filled triangles.
Same complex, signals, seeds, hidden-edge groups, epochs, scoring and threshold rule.
The ablated branch is then fused with Branch A by the frozen rule, exactly as in step 16.

Criterion F3 (src/criteria.py): fusion with the full Branch B (step 16) must beat fusion with this
ablated Branch B in AUPRC on at least 3 of 4 machines. It is judged by scripts/check_step17.py.

Writes ONLY to results/step17/: runs.csv, history.csv, scores/*.npz, models/*.pt
"""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import criteria as C  # noqa: E402
from src.baselines import Timer  # noqa: E402
from src.branch_b import edge_errors, precompute_signals, train_branch_b, usual_value_errors  # noqa: E402
from src.complex import DEFAULT_K, build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.fusion import evaluate_fusion, load_branch_a, require_frozen_criteria  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import REFERENCE_COLUMN, detection_report, localization_report, reference_metrics  # noqa: E402
from src.metrics import threshold_from_validation  # noqa: E402
from src.results import RESULTS_DIR, log_run  # noqa: E402

EXPERIMENT = "E6"
MODEL = "branch_b_no_up"
FUSED = "fusion_a_b_no_up"
OUT = RESULTS_DIR / "step17"
RUNS_PATH = OUT / "runs.csv"

args = sys.argv[1:]
SEEDS = list(C.SEEDS)
if "--seeds" in args:
    pos = args.index("--seeds")
    SEEDS = [int(v) for v in args[pos + 1].split(",")]
    args = args[:pos] + args[pos + 2:]
MACHINES = args or list(C.MACHINES)

require_frozen_criteria()
missing = [name for name in MACHINES for seed in SEEDS
           if not (RESULTS_DIR / "step12" / "scores" / f"E3_{name}_branch_a_seed{seed}.npz").exists()]
if missing:
    sys.exit(f"STOP: Branch A scores missing for {sorted(set(missing))}. Run experiments/e3_branch_a.py first.")


def incidence(c) -> np.ndarray:
    """(E, N): averages each sensor's incident-edge scores (same as step 14)."""
    m = np.zeros((c.n_edges, c.graph.n_nodes), dtype=np.float32)
    for j, (a, b) in enumerate(c.graph.edges):
        m[j, a] = m[j, b] = 1.0
    return m / m.sum(axis=0)


for sub in ["scores", "models"]:
    (OUT / sub).mkdir(parents=True, exist_ok=True)
history_path = OUT / "history.csv"

for name in MACHINES:
    d = load_machine(name)
    s = build_splits(d)
    events = load_events(d)
    c = build_complex(s.fit)
    to_sensor = incidence(c)
    print(f"\n=== {name}  ({c.n_edges} edges, {c.n_triangles} triangles - NOT used by this model) ===")
    fit_sig = precompute_signals(s.fit_windows, c)
    val_sig = precompute_signals(s.val_windows, c)
    test_sig = precompute_signals(s.test_windows, c)
    usual_bar = float(usual_value_errors(val_sig, fit_sig.mean(axis=0)).mean())

    for seed in SEEDS:
        print(f"  seed {seed}: training without L1_up")
        with Timer() as t_fit:
            model, history, groups = train_branch_b(c, fit_sig, val_sig, seed=seed, use_up=False, verbose=False)
        val_err = edge_errors(model, val_sig, groups)
        scale = val_err.mean(axis=0) + 1e-8
        test_norm = edge_errors(model, test_sig, groups) / scale
        val_norm = val_err / scale
        test_score, val_score = test_norm.mean(axis=1), val_norm.mean(axis=1)
        sensor_scores = test_norm @ to_sensor

        # ---- the ablated branch alone (same protocol as step 14)
        threshold = threshold_from_validation(val_score, C.QUANTILE)
        alone = {"threshold_source": f"validation_q{C.QUANTILE}",
                 **detection_report(d.test_labels, test_score, threshold)}
        for tag, include in [("", True), ("nomw_", False)]:
            alone.update({f"{tag}{k}": v for k, v in
                          localization_report(sensor_scores, events, include_machine_wide=include).items()})
        best_val = min(h["val_loss"] for h in history)
        log_run({"experiment": EXPERIMENT, "machine": name, "model": MODEL, "seed": seed, "use_up": False,
                 "n_sensors": d.n_sensors, "k": DEFAULT_K, "edges": c.n_edges, **alone,
                 "epochs": len(history), "best_val_mse": best_val, "usual_val_mse": usual_bar,
                 "val_gain_over_usual": 1 - best_val / usual_bar, "fit_seconds": t_fit.seconds,
                 **reference_metrics(d.test_labels, test_score)}, path=RUNS_PATH)
        np.savez_compressed(OUT / "scores" / f"{EXPERIMENT}_{name}_{MODEL}_seed{seed}.npz",
                            score=test_score, sensor_scores=sensor_scores.astype(np.float32),
                            val_score=val_score, scale=scale, groups=groups)
        torch.save(model.state_dict(), OUT / "models" / f"{name}_{MODEL}_seed{seed}.pt")

        # ---- fused with Branch A by the frozen rule (same as step 16)
        a = load_branch_a(RESULTS_DIR, name, seed)
        b = {"val": val_score, "test": test_score, "sensors": sensor_scores}
        fused, fused_val, fused_test, fused_sensors = evaluate_fusion(a, b, d.test_labels, events)
        log_run({"experiment": EXPERIMENT, "machine": name, "model": FUSED, "seed": seed, "use_up": False,
                 "n_sensors": d.n_sensors, "branch_b": "step17_no_up", **fused}, path=RUNS_PATH)
        np.savez_compressed(OUT / "scores" / f"{EXPERIMENT}_{name}_{FUSED}_seed{seed}.npz",
                            score=fused_test, val_score=fused_val, sensor_scores=fused_sensors.astype(np.float32))

        new_file = not history_path.exists()
        with history_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["machine", "seed", "epoch", "train_loss", "val_loss", "seconds"])
            if new_file:
                writer.writeheader()
            writer.writerows({"machine": name, "seed": seed, **h} for h in history)

        print(f"    epochs {len(history)}, val error {best_val:.4f} (usual value {usual_bar:.4f}), {t_fit.seconds:.0f} s")
        print(f"    alone : AUPRC {alone['auprc']:.3f}  Hit@100% {alone['hit@100%']:.3f}")
        print(f"    fused : AUPRC {fused['auprc']:.3f}  Hit@100% {fused['hit@100%']:.3f}   "
              f"[ref only, uses test labels: oracle F1 {fused[REFERENCE_COLUMN]:.3f}]")

print(f"\nLogged to {RUNS_PATH}")
print("Next: python scripts/check_step17.py   (judges criterion F3)")
