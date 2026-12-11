"""
Step 15 checks - Day 3 checkpoint.   Run:   python scripts/check_step15.py   (under 1 minute)

Needs results/step5, results/step12 and results/step14 (runs.csv and scores/) from earlier steps.
Writes no files and trains nothing. It:
    1. confirms the criteria file src/criteria.py is frozen (its fingerprint matches README.md);
    2. tests the fusion rule on hand-worked examples (no real fused score is computed);
    3. judges the Day 3 gates D1-D5 from earlier results and VALIDATION scores only;
    4. prints the decision: go on to fusion (Day 4), or switch to the fallback.
"""

import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import criteria as C  # noqa: E402
from src.data import load_machine  # noqa: E402
from src.labels import load_events  # noqa: E402
from src.results import RESULTS_DIR, read_runs  # noqa: E402

all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


def mean_col(rows, key):
    return float(np.mean([float(r[key]) for r in rows])) if rows else float("nan")


# ============================================================================================
print("\n=== 1. The criteria are frozen ===")
readme = (ROOT / "README.md").read_text(encoding="utf-8")
match = re.search(r"criteria\.py SHA-256: `([0-9a-f]{64})`", readme)
actual = C.file_fingerprint(ROOT / "src" / "criteria.py")
check(match is not None, "README.md records the fingerprint of src/criteria.py")
check(match is not None and match.group(1) == actual,
      f"src/criteria.py is unchanged since it was declared (fingerprint {actual[:12]}...)")

# ============================================================================================
print("\n=== 2. Fusion rule on hand-worked examples ===")
med, iqr = C.robust_scale([1, 2, 3, 4, 5])
check(med == 3.0 and iqr == 2.0, "robust scale of [1..5]: median 3, IQR 2")
check(C.robust_scale([2, 2, 2, 2])[1] > 0, "a flat validation score cannot cause division by zero")
val_a, test_a = np.array([1, 2, 3, 4, 5.]), np.array([3, 7.])
val_b, test_b = np.array([10, 20, 30, 40, 50.]), np.array([30, 10.])
fv, ft = C.fuse_detection(val_a, test_a, val_b, test_b)
check(np.allclose(ft, [0.0, (2.0 + -1.0) / 2]), "fused test = mean of the two validation-scaled scores")
check(np.allclose(np.median(fv), 0.0), "fused validation scores are centred at 0")
fv2, ft2 = C.fuse_detection(val_a, test_a, val_b * 1000, test_b * 1000)
check(np.allclose(ft, ft2) and np.allclose(fv, fv2), "a branch's raw units do not change the fusion (scale-free)")
fv3, _ = C.fuse_detection(val_a, test_a, val_b[1:], test_b)
check(len(fv3) == 4, "validation series of different lengths are aligned on their last steps")
try:
    C.fuse_detection(val_a, test_a, val_b, test_b[:1])
    check(False, "different test lengths are rejected")
except ValueError:
    check(True, "different test lengths are rejected (every test step must be scored once by both)")
check(np.allclose(C.fuse_sensors([[1, 3]], [[3, 1]]), [[2, 2]]), "fused sensor score = mean of the two branches")
check(C.holds([True, True, True, False]) and not C.holds([True, True, False, False]),
      "a criterion holds on 3 of 4 machines, not on 2 of 4")

# ============================================================================================
print("\n=== 3. Day 3 gates (earlier results and validation scores only) ===")
base = read_runs(RESULTS_DIR / "step5" / "runs.csv")
runs_a = read_runs(RESULTS_DIR / "step12" / "runs.csv")
runs_b = read_runs(RESULTS_DIR / "step14" / "runs.csv")
gates = {}

ok = (len(runs_a) == 12 and len(runs_b) == 12
      and all(r["threshold_source"] == f"validation_q{C.QUANTILE}" for r in runs_a + runs_b))
check(ok, f"D1  {C.DAY3_GATES['D1']}  (A: {len(runs_a)} runs, B: {len(runs_b)} runs)")
gates["D1"] = ok

table, d2, d3, d4, d5 = [], [], [], [], []
for name in C.MACHINES:
    a = [r for r in runs_a if r["machine"] == name]
    b = [r for r in runs_b if r["machine"] == name]
    d = load_machine(name)
    chance = float(np.mean([ev.n_dims / d.n_sensors for ev in load_events(d)]))
    ratio = float(d.test_labels.mean())
    d2.append(mean_col(a, "auprc") > ratio and mean_col(b, "auprc") > ratio)
    d3.append(bool(b) and all(float(r["val_gain_over_usual"]) > 0 for r in b))
    d5.append(max(mean_col(a, "hit@100%"), mean_col(b, "hit@100%")) > chance + C.CHANCE_MARGIN)
    rhos = []
    for seed in C.SEEDS:
        fa = RESULTS_DIR / "step12" / "scores" / f"E3_{name}_branch_a_seed{seed}.npz"
        fb = RESULTS_DIR / "step14" / "scores" / f"E4_{name}_branch_b_seed{seed}.npz"
        if fa.exists() and fb.exists():
            va = np.load(fa)["val_sensor_scores"].mean(axis=1)
            vb = np.load(fb)["val_score"]
            n = min(len(va), len(vb))
            rhos.append(float(spearmanr(va[-n:], vb[-n:])[0]))
    rho = float(np.mean(rhos)) if len(rhos) == len(C.SEEDS) else float("nan")
    d4.append(rho < C.REDUNDANCY_LIMIT)
    table.append((name, ratio, mean_col(a, "auprc"), mean_col(b, "auprc"), chance,
                  mean_col(a, "hit@100%"), mean_col(b, "hit@100%"), mean_col(b, "val_gain_over_usual"), rho))

gates["D2"] = all(d2)
check(gates["D2"], f"D2  {C.DAY3_GATES['D2']}")
gates["D3"] = all(d3)
check(gates["D3"], f"D3  {C.DAY3_GATES['D3']}")
missing = [t[0] for t in table if np.isnan(t[-1])]
if missing:
    gates["D4"] = None                                    # cannot be judged: not a method failure
    check(False, f"D4  cannot be judged: score files missing for {missing} "
                 f"(need results/step12/scores and results/step14/scores, all 3 seeds)")
else:
    gates["D4"] = C.holds(d4)
    check(gates["D4"], f"D4  {C.DAY3_GATES['D4']}  ({sum(d4)} of 4)")
gates["D5"] = all(d5)
check(gates["D5"], f"D5  {C.DAY3_GATES['D5']}")

print(f"\n  {'machine':<12} {'random':>7} {'AUPRC A':>8} {'AUPRC B':>8} | {'chance':>7} {'Hit A':>6} {'Hit B':>6} | "
      f"{'B vs usual':>10} | {'rho(A,B) val':>12}")
for name, ratio, aa, ab, ch, ha, hb, gain, rho in table:
    print(f"  {name:<12} {ratio:7.4f} {aa:8.3f} {ab:8.3f} | {ch:7.3f} {ha:6.3f} {hb:6.3f} | "
          f"{100 * gain:9.1f}% | {rho:12.3f}")
best_base = {name: max(mean_col([r for r in base if r["machine"] == name and r["model"] == m], "auprc")
                       for m in ("isolation_forest", "pca")) for name in C.MACHINES} if base else {}
if best_base:
    print("  For the record (reported, not a gate): best Day 1 baseline AUPRC "
          + ", ".join(f"{n[-3:]} {v:.3f}" for n, v in best_base.items()))

# ============================================================================================
print("\n=== 4. Criteria declared before any fused result ===")
later = [p.name for p in RESULTS_DIR.glob("step1[6-9]*") if p.is_dir()]
if not later:
    check(True, "no Day 4 results folder exists yet (criteria declared before any fused score)")
else:
    print(f"  [INFO] Day 4 folders now exist ({', '.join(sorted(later))}). The criteria were declared before them; "
          f"section 1 confirms they have not changed since.")

print("\n=== Decision ===")
if any(v is None for v in gates.values()):
    print("  NO DECISION: some inputs are missing (see the FAIL lines above). Re-run the earlier steps that")
    print("  produce them; nothing about the method is concluded from missing files.")
elif all(gates.values()):
    print("  DAY 3 CHECKPOINT PASSED -> proceed to Day 4: fusion, then ablation (F3) and rewiring control (F4).")
    print("  Day 4 will be judged against F1-F4 in src/criteria.py:")
    for key, text in C.DAY4_CRITERIA.items():
        print(f"    {key}: {text}")
else:
    failed = [k for k, v in gates.items() if not v]
    print(f"  DAY 3 CHECKPOINT FAILED on {failed} -> switch to the fallback:")
    print(f"    {C.FALLBACK}")
print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
