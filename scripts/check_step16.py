"""
Step 16 checks: run AFTER   python experiments/e5_fusion.py
then:                       python scripts/check_step16.py      (under 1 minute)

Two kinds of output, kept apart on purpose:
    [PASS]/[FAIL]  integrity checks - was the fusion built exactly as declared in step 15?
    HOLDS / DOES NOT HOLD   the Day 4 criteria F1 and F2 - scientific results, reported either way.
A criterion that does not hold is NOT a failed check. Writes no files.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import criteria as C  # noqa: E402
from src.data import load_machine  # noqa: E402
from src.fusion import evaluate_fusion, load_branch_a, load_branch_b, machine_means  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.metrics import REFERENCE_COLUMN  # noqa: E402
from src.results import RESULTS_DIR, read_runs  # noqa: E402

OUT = RESULTS_DIR / "step16"
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


def verdict(key: str, wins: list, detail: str):
    status = "HOLDS" if C.holds(wins) else "DOES NOT HOLD"
    print(f"  {key}: {status} ({sum(bool(w) for w in wins)} of 4 machines)  - {detail}")
    return C.holds(wins)


print("\n=== Criteria are still the ones declared in step 15 ===")
import re  # noqa: E402
match = re.search(r"criteria\.py SHA-256: `([0-9a-f]{64})`", (ROOT / "README.md").read_text(encoding="utf-8"))
check(match is not None and match.group(1) == C.file_fingerprint(ROOT / "src" / "criteria.py"),
      "src/criteria.py unchanged (fingerprint matches README.md)")

runs = read_runs(OUT / "runs.csv")
print(f"\n=== {OUT.relative_to(RESULTS_DIR.parent)} ===")
if not runs:
    print("  [FAIL] no runs found. Run   python experiments/e5_fusion.py   first (1-2 minutes).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
check(len(runs) == 12, f"12 fused runs: 4 machines x 3 seeds (found {len(runs)})")
check(all(r["threshold_source"] == f"validation_q{C.QUANTILE}" for r in runs), "every threshold comes from validation (99th percentile)")
check(all(r["branch_b"] == "step14_full" for r in runs), "every run fuses Branch A with the full Branch B of step 14")
check(all(r.get(REFERENCE_COLUMN) for r in runs), "oracle F1 kept in its own reference column")
check(all((OUT / "scores" / f"E5_{r['machine']}_fusion_a_b_seed{r['seed']}.npz").exists() for r in runs),
      "saved fused scores for every run")

print("\n=== Reproducibility: rebuild the machine-1-1 seed-0 fusion from the saved branch scores ===")
d = load_machine("machine-1-1")
a = load_branch_a(RESULTS_DIR, "machine-1-1", 0)
b = load_branch_b(RESULTS_DIR / "step14" / "scores" / "E4_machine-1-1_branch_b_seed0.npz")
row_new, fv, ft, fs = evaluate_fusion(a, b, d.test_labels, load_events(d))
row = next(r for r in runs if r["machine"] == "machine-1-1" and r["seed"] == "0")
saved = np.load(OUT / "scores" / "E5_machine-1-1_fusion_a_b_seed0.npz")
check(abs(row_new["auprc"] - float(row["auprc"])) < 1e-5, "re-fusing reproduces the logged AUPRC")
check(np.allclose(ft, saved["score"]) and np.allclose(fs, saved["sensor_scores"], atol=1e-5),
      "saved fused scores = frozen rule applied to the saved branch scores")
check(abs(np.quantile(saved["val_score"], C.QUANTILE) - float(row["threshold"])) < 1e-4,
      "threshold = 99th percentile of FUSED VALIDATION scores (no test data used)")
check(len(ft) == len(d.test_labels), "every test step scored exactly once")

# ------------------------------------------------------------------------------------------
base = read_runs(RESULTS_DIR / "step5" / "runs.csv")
A, B = read_runs(RESULTS_DIR / "step12" / "runs.csv"), read_runs(RESULTS_DIR / "step14" / "runs.csv")
auc = {k: machine_means(v, "auprc") for k, v in [("A", A), ("B", B), ("F", runs)]}
hit = {k: machine_means(v, "hit@100%") for k, v in [("A", A), ("B", B), ("F", runs)]}
best_base = {n: max(machine_means([r for r in base if r["model"] == m], "auprc")[n] for m in ("isolation_forest", "pca"))
             for n in C.MACHINES}
print("\n=== Results (mean of 3 seeds) ===")
print(f"  {'machine':<12} {'AUPRC A':>8} {'B':>6} {'fused':>6} {'best base':>9} | {'Hit A':>6} {'B':>6} {'fused':>6}")
for n in C.MACHINES:
    print(f"  {n:<12} {auc['A'][n]:8.3f} {auc['B'][n]:6.3f} {auc['F'][n]:6.3f} {best_base[n]:9.3f} | "
          f"{hit['A'][n]:6.3f} {hit['B'][n]:6.3f} {hit['F'][n]:6.3f}")
alerts = machine_means(runs, "alert_ratio")
print("  alerts at the validation threshold: " + ", ".join(f"{n[-3:]} {100 * v:.1f}%" for n, v in alerts.items()))

print("\n=== Day 4 criteria (declared in step 15; scientific results, not checks) ===")
f1 = verdict("F1", [auc["F"][n] >= max(auc["A"][n], auc["B"][n]) for n in C.MACHINES],
             "fused AUPRC >= max(Branch A, Branch B)")
f2 = verdict("F2", [hit["F"][n] >= hit["A"][n] - C.LOCALIZATION_TOLERANCE for n in C.MACHINES],
             f"fused Hit@100% >= Branch A - {C.LOCALIZATION_TOLERANCE}")
beats = sum(auc["F"][n] > best_base[n] for n in C.MACHINES)
print(f"  Reported, not gated: fused AUPRC beats the best Day 1 baseline on {beats} of 4 machines.")
print("  F3 (triangles) is judged in step 17, F4 (rewiring) in step 18.")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
