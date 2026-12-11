"""
Experiment E10 / step 21 - robustness to noisy and missing test data (no retraining).

Run from the project root, after steps 5, 12, 14, 16 and 19 (about 30-40 minutes on the laptop):
    python experiments/e10_robustness.py
    python experiments/e10_robustness.py machine-1-1          # one machine

For each machine and each condition of src/robustness.py (noise 0.25, noise 0.5, missing 10%,
missing 25%) the SAVED seed-0 models are re-scored on the degraded test data; thresholds and
normalisation stay those of the clean validation data. The fusion uses the frozen rule of step 15.
Clean results are the ones already logged (seed 0); scripts/check_step21.py checks that this
pipeline reproduces them.

Writes ONLY to results/step21/: runs.csv
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import robustness as R  # noqa: E402
from src.baselines import PCABaseline, Timer  # noqa: E402
from src.branch_b import precompute_signals  # noqa: E402
from src.complex import build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.fusion import evaluate_fusion  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import detection_report, localization_report  # noqa: E402
from src.results import RESULTS_DIR, log_run, read_runs  # noqa: E402

EXPERIMENT = "E10"
OUT = RESULTS_DIR / "step21"
RUNS_PATH = OUT / "runs.csv"
MACHINES = sys.argv[1:] or R.MACHINES
NEEDED = {"A": ("step12", "E3_{m}_branch_a_seed0.npz", "models/{m}_branch_a_seed0.pt"),
          "B": ("step14", "E4_{m}_branch_b_seed0.npz", "models/{m}_branch_b_seed0.pt"),
          "GDN": ("step19", "E8_{m}_gdn_seed0.npz", "models/{m}_gdn_seed0.pt")}

missing = [str(RESULTS_DIR / f / p.format(m=m)) for m in MACHINES for f, sc, mo in NEEDED.values()
           for p in ("scores/" + sc, mo) if not (RESULTS_DIR / f / p.format(m=m)).exists()]
if missing:
    sys.exit(f"STOP: {len(missing)} saved files are missing, e.g. {missing[0]}. Run steps 12, 14 and 19 first.")


def logged_threshold(step, model, machine):
    row = next(r for r in read_runs(RESULTS_DIR / step / "runs.csv")
               if r["model"] == model and r["machine"] == machine and r["seed"] == "0")
    return float(row["threshold"])


def grade(d, events, score, sensors, threshold):
    row = detection_report(d.test_labels, score, threshold)
    row.update(localization_report(sensors, events))
    return row


OUT.mkdir(parents=True, exist_ok=True)
for name in MACHINES:
    d = load_machine(name)
    s = build_splits(d)
    c = build_complex(s.fit)
    events = load_events(d)
    fit_sig = precompute_signals(s.fit_windows, c)
    pca = PCABaseline().fit(s.fit)
    files = {k: np.load(RESULTS_DIR / f / "scores" / sc.format(m=name)) for k, (f, sc, _) in NEEDED.items()}
    model = {k: RESULTS_DIR / f / mo.format(m=name) for k, (f, _, mo) in NEEDED.items()}
    thr = {"A": logged_threshold("step12", "branch_a", name), "B": logged_threshold("step14", "branch_b", name),
           "GDN": logged_threshold("step19", "gdn", name), "PCA": logged_threshold("step5", "pca", name)}
    val_a = files["A"]["val_sensor_scores"].mean(axis=1)
    print(f"\n=== {name} ===")
    print(f"  {'condition':<13} {'model':<11} {'AUPRC':>6} {'Hit@100%':>9} {'alerts':>7}")
    for kind, level in R.CONDITIONS:
        cond = R.condition_name(kind, level)
        test, dead = R.perturb(d.test, kind, level, name)
        with Timer() as t:
            sa, na = R.score_branch_a(d, c, model["A"], files["A"]["scale"], test)
            sb, nb = R.score_branch_b(d, c, fit_sig, model["B"], files["B"]["scale"], files["B"]["groups"], test)
            sg, ng = R.score_gdn(d, model["GDN"], files["GDN"]["median"], files["GDN"]["iqr"], test)
            sp, npca = R.score_pca(pca, test)
        rows = {"Branch A": grade(d, events, sa, na, thr["A"]), "Branch B": grade(d, events, sb, nb, thr["B"]),
                "GDN": grade(d, events, sg, ng, thr["GDN"]), "PCA": grade(d, events, sp, npca, thr["PCA"])}
        fused, _, _, _ = evaluate_fusion({"val": val_a, "test": sa, "sensors": na},
                                         {"val": files["B"]["val_score"], "test": sb, "sensors": nb},
                                         d.test_labels, events)
        rows["Fusion A+B"] = fused
        for m, row in rows.items():
            # the condition is part of the experiment key, so the 4 conditions never overwrite each other
            log_run({"experiment": f"{EXPERIMENT} {cond}", "machine": name, "model": m, "seed": 0, "condition": cond,
                     "kind": kind, "level": level, "dead_sensors": " ".join(map(str, dead)),
                     "threshold_source": "clean validation (logged)", "auprc": row["auprc"],
                     "roc_auc": row["roc_auc"], "alert_ratio": row["alert_ratio"], "f1": row["f1"],
                     "hit@100%": row["hit@100%"], "seconds": t.seconds}, path=RUNS_PATH)
            print(f"  {cond:<13} {m:<11} {row['auprc']:6.3f} {row['hit@100%']:9.3f} {100 * row['alert_ratio']:6.1f}%")

print(f"\nLogged to {RUNS_PATH}")
print("Next: python scripts/check_step21.py")
