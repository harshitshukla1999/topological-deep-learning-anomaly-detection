"""
Experiment E7 / step 18 - rewiring control: Branch B on a RANDOM complex of the same size, alone and fused.

Run from the project root (trains 12 models; about 40 minutes on the laptop):
    python experiments/e7_rewiring_control.py
    python experiments/e7_rewiring_control.py --seeds 0 machine-1-1     # quick partial run

Everything is identical to step 14 except the complex: the real k = 3 sensor graph is rewired by
degree-preserving double-edge swaps (src/rewiring.py), so every sensor keeps its number of
neighbours but the PAIRS are random. Triangles are recomputed on the rewired graph. The rewiring
seed equals the model seed, so the 3 seeds also cover 3 different random graphs.
Same signals definition, model (with L1_up), epochs, hidden-edge groups, scoring and threshold rule;
each model is scored alone and fused with Branch A by the frozen rule, exactly as in step 16.

Criterion F4 (src/criteria.py): fusion with Branch B on the real complex (step 16) must beat fusion
with this rewired Branch B in AUPRC on at least 3 of 4 machines. Judged by scripts/check_step18.py.

Writes ONLY to results/step18/: runs.csv, history.csv, graphs.csv, scores/*.npz, models/*.pt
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
from src.metrics import (REFERENCE_COLUMN, detection_report, localization_report,  # noqa: E402
                         reference_metrics, threshold_from_validation)
from src.results import RESULTS_DIR, log_run  # noqa: E402
from src.rewiring import SWAPS_PER_EDGE, edges_kept, rewire_complex  # noqa: E402

EXPERIMENT = "E7"
MODEL = "branch_b_rewired"
FUSED = "fusion_a_b_rewired"
OUT = RESULTS_DIR / "step18"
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
graphs_path = OUT / "graphs.csv"

for name in MACHINES:
    d = load_machine(name)
    s = build_splits(d)
    events = load_events(d)
    real = build_complex(s.fit)
    print(f"\n=== {name}  (real complex: {real.n_edges} edges, {real.n_triangles} triangles) ===")

    for seed in SEEDS:
        c = rewire_complex(real, seed)
        kept = edges_kept(real.graph, c.graph)
        print(f"  seed {seed}: rewired complex {c.n_edges} edges, {c.n_triangles} triangles, "
              f"{100 * kept:.0f}% of real pairs kept; training")
        new_file = not graphs_path.exists()
        with graphs_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["machine", "seed", "edges", "triangles", "real_triangles",
                                                   "share_real_edges_kept", "swaps_per_edge", "edge_list"])
            if new_file:
                writer.writeheader()
            writer.writerow({"machine": name, "seed": seed, "edges": c.n_edges, "triangles": c.n_triangles,
                             "real_triangles": real.n_triangles, "share_real_edges_kept": round(kept, 4),
                             "swaps_per_edge": SWAPS_PER_EDGE,
                             "edge_list": " ".join(f"{a}-{b}" for a, b in c.graph.edges)})

        fit_sig = precompute_signals(s.fit_windows, c)
        val_sig = precompute_signals(s.val_windows, c)
        test_sig = precompute_signals(s.test_windows, c)
        usual_bar = float(usual_value_errors(val_sig, fit_sig.mean(axis=0)).mean())
        with Timer() as t_fit:
            model, history, groups = train_branch_b(c, fit_sig, val_sig, seed=seed, verbose=False)
        val_err = edge_errors(model, val_sig, groups)
        scale = val_err.mean(axis=0) + 1e-8
        test_norm = edge_errors(model, test_sig, groups) / scale
        val_norm = val_err / scale
        test_score, val_score = test_norm.mean(axis=1), val_norm.mean(axis=1)
        sensor_scores = test_norm @ incidence(c)

        # ---- the rewired branch alone (same protocol as step 14)
        threshold = threshold_from_validation(val_score, C.QUANTILE)
        alone = {"threshold_source": f"validation_q{C.QUANTILE}",
                 **detection_report(d.test_labels, test_score, threshold)}
        for tag, include in [("", True), ("nomw_", False)]:
            alone.update({f"{tag}{k}": v for k, v in
                          localization_report(sensor_scores, events, include_machine_wide=include).items()})
        best_val = min(h["val_loss"] for h in history)
        log_run({"experiment": EXPERIMENT, "machine": name, "model": MODEL, "seed": seed, "rewire_seed": seed,
                 "n_sensors": d.n_sensors, "k": DEFAULT_K, "edges": c.n_edges, "triangles": c.n_triangles,
                 "share_real_edges_kept": kept, **alone,
                 "epochs": len(history), "best_val_mse": best_val, "usual_val_mse": usual_bar,
                 "val_gain_over_usual": 1 - best_val / usual_bar, "fit_seconds": t_fit.seconds,
                 **reference_metrics(d.test_labels, test_score)}, path=RUNS_PATH)
        np.savez_compressed(OUT / "scores" / f"{EXPERIMENT}_{name}_{MODEL}_seed{seed}.npz",
                            score=test_score, sensor_scores=sensor_scores.astype(np.float32),
                            val_score=val_score, scale=scale, groups=groups, edges=c.graph.edges)
        torch.save(model.state_dict(), OUT / "models" / f"{name}_{MODEL}_seed{seed}.pt")

        # ---- fused with Branch A by the frozen rule (same as step 16)
        a = load_branch_a(RESULTS_DIR, name, seed)
        b = {"val": val_score, "test": test_score, "sensors": sensor_scores}
        fused, fused_val, fused_test, fused_sensors = evaluate_fusion(a, b, d.test_labels, events)
        log_run({"experiment": EXPERIMENT, "machine": name, "model": FUSED, "seed": seed, "rewire_seed": seed,
                 "n_sensors": d.n_sensors, "branch_b": "step18_rewired", **fused}, path=RUNS_PATH)
        np.savez_compressed(OUT / "scores" / f"{EXPERIMENT}_{name}_{FUSED}_seed{seed}.npz",
                            score=fused_test, val_score=fused_val, sensor_scores=fused_sensors.astype(np.float32))

        new_file = not history_path.exists()
        with history_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["machine", "seed", "epoch", "train_loss", "val_loss", "seconds"])
            if new_file:
                writer.writeheader()
            writer.writerows({"machine": name, "seed": seed, **h} for h in history)

        print(f"    epochs {len(history)}, val error {best_val:.4f} (usual value {usual_bar:.4f}, "
              f"{100 * (1 - best_val / usual_bar):.1f}% better), {t_fit.seconds:.0f} s")
        print(f"    alone : AUPRC {alone['auprc']:.3f}  Hit@100% {alone['hit@100%']:.3f}")
        print(f"    fused : AUPRC {fused['auprc']:.3f}  Hit@100% {fused['hit@100%']:.3f}   "
              f"[ref only, uses test labels: oracle F1 {fused[REFERENCE_COLUMN]:.3f}]")

print(f"\nLogged to {RUNS_PATH}")
print("Next: python scripts/check_step18.py   (judges criterion F4)")
