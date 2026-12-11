"""
Step 20 checks: run AFTER   python experiments/e9_localization.py
then:                       python scripts/check_step20.py      (under 1 minute)

[PASS]/[FAIL]  the per-event numbers are the SAME metric as before: averaged per machine and seed they
               reproduce every Hit@100% already logged in steps 5, 12, 14, 16 and 19; the comparison
               statistics are recomputed and match. Then the findings, stated as descriptive results.
Writes no files.
"""

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.localization import paired_comparison, per_event, used_events  # noqa: E402
from src.results import RESULTS_DIR, read_runs  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
OUT = RESULTS_DIR / "step20"
SOURCES = {"PCA": ("step5", "E1_{m}_pca_seed{s}.npz", "pca"), "GDN": ("step19", "E8_{m}_gdn_seed{s}.npz", "gdn"),
           "Branch A": ("step12", "E3_{m}_branch_a_seed{s}.npz", "branch_a"),
           "Branch B": ("step14", "E4_{m}_branch_b_seed{s}.npz", "branch_b"),
           "Fusion A+B": ("step16", "E5_{m}_fusion_a_b_seed{s}.npz", "fusion_a_b")}
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


print(f"\n=== {OUT.relative_to(RESULTS_DIR.parent)} ===")
if not (OUT / "events.csv").exists():
    print("  [FAIL] no results found. Run   python experiments/e9_localization.py   first (under 1 minute).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
rows = read_csv(OUT / "events.csv")
comps = read_csv(OUT / "comparisons.csv")
n_expected = sum(len(used_events(load_events(load_machine(m)))) for m in MACHINES)
check(len(rows) == n_expected, f"one row per graded event: {len(rows)} (expected {n_expected})")
check(len(comps) == 10, f"10 paired comparisons: 5 pairs x (all events, without machine-wide) (found {len(comps)})")
check((OUT / "per_event_hits.png").exists(), "figure per_event_hits.png written")

print("\n=== Same metric as before: per-event results reproduce every logged Hit@100% ===")
worst, compared = 0.0, 0
for model, (folder, pat, logged_name) in SOURCES.items():
    logged = [r for r in read_runs(RESULTS_DIR / folder / "runs.csv") if r["model"] == logged_name and r.get("hit@100%")]
    for r in logged:
        events = load_events(load_machine(r["machine"]))
        scores = np.load(RESULTS_DIR / folder / "scores" / pat.format(m=r["machine"], s=r["seed"]))["sensor_scores"]
        mean = np.mean([e["hit@100%"] for e in per_event(scores, events)])
        worst = max(worst, abs(mean - float(r["hit@100%"])))
        compared += 1
check(compared >= 4 + 12 * 4 and worst < 1e-5,
      f"{compared} logged runs reproduced from per-event values (largest difference {worst:.1e})")

print("\n=== Comparison statistics recomputed from events.csv ===")
c = next(x for x in comps if x["subset"] == "all events" and x["model"] == "Branch A" and x["versus"] == "GDN")
again = paired_comparison([float(r["Branch A|hit@100%"]) for r in rows], [float(r["GDN|hit@100%"]) for r in rows])
check(abs(again["mean_diff"] - float(c["mean_diff"])) < 1e-5 and abs(again["ci_low"] - float(c["ci_low"])) < 1e-5
      and int(c["wins"]) == again["wins"], "Branch A vs GDN: counts, mean difference and bootstrap CI reproduce exactly")

# ------------------------------------------------------------------------------------------
print("\n=== Findings (descriptive, post-hoc) ===")
pooled = {m: np.mean([float(r[f"{m}|hit@100%"]) for r in rows]) for m in SOURCES}
chance = np.mean([float(r["chance_hit@100%"]) for r in rows])
print(f"  Mean Hit@100% over all {len(rows)} events (each event counts once; chance {chance:.3f}):")
print("    " + ", ".join(f"{m} {v:.3f}" for m, v in sorted(pooled.items(), key=lambda kv: -kv[1])))
for x in comps:
    if x["versus"] in ("GDN", "PCA") or x["model"] == "Branch A":
        ci_excludes_zero = float(x["ci_low"]) > 0 or float(x["ci_high"]) < 0
        print(f"  {x['subset']:<21} {x['model']} vs {x['versus']}: better on {x['wins']}, equal on {x['ties']}, "
              f"worse on {x['losses']} events; mean {float(x['mean_diff']):+.3f} "
              f"[{float(x['ci_low']):+.3f}, {float(x['ci_high']):+.3f}]"
              f"{'  (CI excludes 0)' if ci_excludes_zero else '  (CI includes 0)'}")
below = {m: sum(float(r[f"{m}|hit@100%"]) <= float(r["chance_hit@100%"]) for r in rows) for m in SOURCES}
print("  Events at or below chance: " + ", ".join(f"{m} {v}" for m, v in below.items()))

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
