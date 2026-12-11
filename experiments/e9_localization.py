"""
Experiment E9 / step 20 - localization analysis, event by event (no training; under 1 minute).

Run from the project root, after steps 5, 12, 14, 16 and 19:
    python experiments/e9_localization.py

Question: the step 19 averages say Branch A (0.724) and the fusion (0.703) localize better than GDN
(0.584) and PCA (0.499). Does that hold event by event, or does it come from a few events?
Uses only the SAVED sensor scores and the step 4 metric definitions. Descriptive and post-hoc: the
models and their averages were already known when this analysis was written (see src/localization.py).

Writes ONLY to results/step20/: events.csv, comparisons.csv, per_event_hits.png
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.localization import paired_comparison, per_event, used_events  # noqa: E402
from src.results import RESULTS_DIR  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
MODELS = {                      # name: (results folder, file pattern, seeds)
    "PCA": ("step5", "E1_{m}_pca_seed{s}.npz", [0]),
    "GDN": ("step19", "E8_{m}_gdn_seed{s}.npz", [0, 1, 2]),
    "Branch A": ("step12", "E3_{m}_branch_a_seed{s}.npz", [0, 1, 2]),
    "Branch B": ("step14", "E4_{m}_branch_b_seed{s}.npz", [0, 1, 2]),
    "Fusion A+B": ("step16", "E5_{m}_fusion_a_b_seed{s}.npz", [0, 1, 2]),
}
PAIRS = [("Branch A", "GDN"), ("Fusion A+B", "GDN"), ("Branch A", "PCA"), ("GDN", "PCA"), ("Branch A", "Fusion A+B")]
METRICS = ["hit@100%", "hit@150%", "p@1", "p@3"]
OUT = RESULTS_DIR / "step20"

missing = [str(RESULTS_DIR / folder / "scores" / pat.format(m=m, s=s))
           for folder, pat, seeds in MODELS.values() for m in MACHINES for s in seeds
           if not (RESULTS_DIR / folder / "scores" / pat.format(m=m, s=s)).exists()]
if missing:
    sys.exit(f"STOP: {len(missing)} saved score files are missing, e.g. {missing[0]}. Run steps 5, 12, 14, 16, 19 first.")
OUT.mkdir(parents=True, exist_ok=True)

rows = []
for name in MACHINES:
    d = load_machine(name)
    events = used_events(load_events(d))
    per_model = {}
    for model, (folder, pat, seeds) in MODELS.items():
        runs = [per_event(np.load(RESULTS_DIR / folder / "scores" / pat.format(m=name, s=s))["sensor_scores"], events)
                for s in seeds]
        per_model[model] = runs
    for e, ev in enumerate(events):
        row = {"machine": name, "event": ev.index, "n_dims": ev.n_dims, "n_sensors": d.n_sensors,
               "chance_hit@100%": round(ev.n_dims / d.n_sensors, 6), "machine_wide": ev.machine_wide,
               "segment_steps": ev.segment[1] - ev.segment[0] + 1}
        for model, runs in per_model.items():
            for metric in METRICS:
                row[f"{model}|{metric}"] = round(float(np.mean([r[e][metric] for r in runs])), 6)
            row[f"{model}|hit@100%_seed_std"] = round(float(np.std([r[e]["hit@100%"] for r in runs])), 6)
        rows.append(row)

with (OUT / "events.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

# ---- paired comparisons, all events and without machine-wide events
comparisons = []
for subset, keep in [("all events", lambda r: True), ("without machine-wide", lambda r: not r["machine_wide"])]:
    sub = [r for r in rows if keep(r)]
    for a, b in PAIRS:
        res = paired_comparison([r[f"{a}|hit@100%"] for r in sub], [r[f"{b}|hit@100%"] for r in sub])
        comparisons.append({"subset": subset, "model": a, "versus": b, **{k: round(v, 6) if isinstance(v, float) else v
                                                                          for k, v in res.items()}})
with (OUT / "comparisons.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
    writer.writeheader()
    writer.writerows(comparisons)

# ---- print
names = list(MODELS)
print(f"\n=== Hit@100% per event (mean over seeds) - {len(rows)} events ===")
print(f"  {'machine':<12} {'ev':>3} {'dims':>4} {'MW':>3} {'chance':>7} " + "".join(f"{n[:9]:>10}" for n in names))
for r in rows:
    print(f"  {r['machine']:<12} {r['event']:>3} {r['n_dims']:>4} {'yes' if r['machine_wide'] else '':>3} "
          f"{r['chance_hit@100%']:7.3f} " + "".join(f"{r[f'{n}|hit@100%']:10.3f}" for n in names))

print("\n=== Event size: mean Hit@100% by number of sensors involved ===")
for label, lo, hi in [("1-3 sensors", 1, 3), ("4-8 sensors", 4, 8), ("9+ sensors", 9, 999)]:
    sub = [r for r in rows if lo <= r["n_dims"] <= hi]
    if sub:
        print(f"  {label:<12} ({len(sub):2d} events)  chance {np.mean([r['chance_hit@100%'] for r in sub]):.3f}  "
              + "  ".join(f"{n} {np.mean([r[f'{n}|hit@100%'] for r in sub]):.3f}" for n in names))

print("\n=== Paired comparisons, event by event (Hit@100%) ===")
print(f"  {'subset':<21} {'model':<11} {'vs':<11} {'win/tie/loss':>12} {'mean diff':>9} {'95% bootstrap CI':>19} {'Wilcoxon p':>10}")
for c in comparisons:
    print(f"  {c['subset']:<21} {c['model']:<11} {c['versus']:<11} {c['wins']:>4}/{c['ties']}/{c['losses']:<4} "
          f"{c['mean_diff']:+9.3f}   [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] "
          f"{'n/a' if np.isnan(c['wilcoxon_p']) else format(c['wilcoxon_p'], '.4f'):>10}")
print("  (post-hoc and descriptive; events on the same machine are not independent, so p-values are only indicative;")
print("   n/a = fewer than 6 events differ, too few for a Wilcoxon test)")

# ---- figure
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    colors = {"machine-1-1": "#1f77b4", "machine-1-2": "#ff7f0e", "machine-2-1": "#2ca02c", "machine-3-1": "#9467bd"}
    for m in MACHINES:
        sub = [r for r in rows if r["machine"] == m]
        ax.scatter([r["GDN|hit@100%"] for r in sub], [r["Branch A|hit@100%"] for r in sub], s=[20 + 6 * r["n_dims"] for r in sub],
                   alpha=0.75, color=colors[m], label=m, edgecolor="white", linewidth=0.5)
    ax.plot([0, 1], [0, 1], color="#888888", linewidth=1, linestyle="--")
    ax.set_xlim(-0.03, 1.03), ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("GDN  Hit@100%"), ax.set_ylabel("Branch A  Hit@100%")
    ax.set_title("Localization per event (above the line: Branch A better)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "per_event_hits.png", dpi=150)
    print(f"\nFigure: {OUT / 'per_event_hits.png'}  (marker size = number of sensors in the event)")
except ImportError:
    print("\nmatplotlib not installed: figure skipped")

print(f"Written to {OUT}")
print("Next: python scripts/check_step20.py")
