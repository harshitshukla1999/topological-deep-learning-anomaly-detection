"""
Step 22 checks: run AFTER   python experiments/e11_final_results.py
then:                       python scripts/check_step22.py      (under 1 minute)

Confirms every output exists and that the reported numbers are right, using code INDEPENDENT of
src/summary.py: means are recomputed directly from each runs.csv, the F1-F4 verdicts are recomputed
from scratch, and RESULTS.md must be newer than every results file it summarises. Writes no files.
"""

import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.results import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "step22"
MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
SOURCES = {"Isolation Forest": ("step5", "isolation_forest"), "PCA": ("step5", "pca"), "GDN": ("step19", "gdn"),
           "HLSAD": ("step19", "hlsad"), "Branch A": ("step12", "branch_a"), "Branch B": ("step14", "branch_b"),
           "Fusion A+B": ("step16", "fusion_a_b")}
TABLES = ["t1_dataset", "t2_complex", "t3_detection_auprc", "t4_detection_roc_auc", "t5_localization_hit100",
          "t6_localization_hit150", "t7_day4_criteria", "t8_topology_tests", "t9_event_comparisons",
          "t10_robustness_auprc", "t11_robustness_hit100", "t12_seed_stability"]
FIGURES = ["fig1_detection_auprc", "fig2_localization_hit100", "fig3_topology_tests", "fig4_robustness",
           "fig5_per_event_localization"]
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


def rows_of(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean_of(folder, model, machine, key):
    vals = [float(r[key]) for r in rows_of(RESULTS_DIR / folder / "runs.csv")
            if r["model"] == model and r["machine"] == machine and r.get(key)]
    return sum(vals) / len(vals)


print(f"\n=== {OUT.relative_to(RESULTS_DIR.parent)} ===")
if not (OUT / "RESULTS.md").exists():
    print("  [FAIL] no results found. Run   python experiments/e11_final_results.py   first (about 1 minute).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
check(all((OUT / "tables" / f"{t}.{ext}").exists() for t in TABLES for ext in ("csv", "md")),
      f"all {len(TABLES)} tables written as CSV and Markdown")
check(all((OUT / "figures" / f"{f}.png").exists() for f in FIGURES), f"all {len(FIGURES)} figures written")
newest = max(p.stat().st_mtime for p in RESULTS_DIR.glob("step*/runs.csv"))
check((OUT / "RESULTS.md").stat().st_mtime >= newest, "RESULTS.md is newer than every runs.csv (not stale)")

print("\n=== Numbers in the main tables, recomputed independently from runs.csv ===")
for table, key, models in [("t3_detection_auprc", "auprc", list(SOURCES)),
                           ("t5_localization_hit100", "hit@100%", ["PCA", "GDN", "Branch A", "Branch B", "Fusion A+B"])]:
    worst = 0.0
    for row in rows_of(OUT / "tables" / f"{table}.csv"):
        folder, model = SOURCES[row["model"]]
        for m in MACHINES:
            shown = float(re.match(r"[-\d.]+", row[m.replace("machine-", "M")]).group())
            worst = max(worst, abs(shown - mean_of(folder, model, m, key)))
    check(worst <= 0.0006, f"{table}: every cell equals the mean of its runs.csv rows (largest gap {worst:.4f})")

print("\n=== Day 4 verdicts recomputed from scratch ===")
f = {s: rows_of(RESULTS_DIR / s / "runs.csv") for s in ("step12", "step14", "step16", "step17", "step18")}
def m_(rows, model, mach, key):  # noqa: E302
    v = [float(r[key]) for r in rows if r["model"] == model and r["machine"] == mach]
    return sum(v) / len(v)
wins = {"F1": sum(m_(f["step16"], "fusion_a_b", m, "auprc") >= max(m_(f["step12"], "branch_a", m, "auprc"),  # noqa: E305
                                                                      m_(f["step14"], "branch_b", m, "auprc")) for m in MACHINES),
        "F2": sum(m_(f["step16"], "fusion_a_b", m, "hit@100%") >= m_(f["step12"], "branch_a", m, "hit@100%") - 0.02 for m in MACHINES),
        "F3": sum(m_(f["step16"], "fusion_a_b", m, "auprc") > m_(f["step17"], "fusion_a_b_no_up", m, "auprc") for m in MACHINES),
        "F4": sum(m_(f["step16"], "fusion_a_b", m, "auprc") > m_(f["step18"], "fusion_a_b_rewired", m, "auprc") for m in MACHINES)}
shown = {r["criterion"]: r for r in rows_of(OUT / "tables" / "t7_day4_criteria.csv")}
check(all(shown[k]["holds on"] == f"{v} of 4" and (shown[k]["verdict"] == "HOLDS") == (v >= 3) for k, v in wins.items()),
      "F1-F4 in the table match an independent recomputation: " + ", ".join(
          f"{k} {'HOLDS' if v >= 3 else 'does not hold'} ({v}/4)" for k, v in wins.items()))

doc = (OUT / "RESULTS.md").read_text(encoding="utf-8")
check(all((OUT / "tables" / f"{t}.md").read_text(encoding="utf-8").split("\n", 2)[2].strip() in doc for t in TABLES),
      "RESULTS.md contains every table exactly as written to tables/")
check("Claims allowed" in doc, "RESULTS.md states the claims allowed by the declared rules (step 15)")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
