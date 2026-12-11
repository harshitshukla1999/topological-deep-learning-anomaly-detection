"""
Step 18 checks: run AFTER   python experiments/e7_rewiring_control.py   (and steps 16, 17)
then:                       python scripts/check_step18.py      (about 1 minute)

[PASS]/[FAIL]  integrity: the rewired graphs keep every sensor's degree, really change the pairs,
               can be rebuilt from their seed, and everything else matches step 14.
HOLDS / DOES NOT HOLD   criterion F4, then the full Day 4 verdict (F1-F4) and the claims it allows.
Writes no files.
"""

import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import criteria as C  # noqa: E402
from src.branch_b import SimplicialNet, edge_errors, laplacian_tensors, precompute_signals  # noqa: E402
from src.complex import build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.fusion import machine_means  # noqa: E402
from src.metrics import auprc  # noqa: E402
from src.results import RESULTS_DIR, read_runs  # noqa: E402
from src.rewiring import rewire_complex  # noqa: E402

OUT = RESULTS_DIR / "step18"
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


print("\n=== Criteria are still the ones declared in step 15 ===")
match = re.search(r"criteria\.py SHA-256: `([0-9a-f]{64})`", (ROOT / "README.md").read_text(encoding="utf-8"))
check(match is not None and match.group(1) == C.file_fingerprint(ROOT / "src" / "criteria.py"),
      "src/criteria.py unchanged (fingerprint matches README.md)")

runs = read_runs(OUT / "runs.csv")
print(f"\n=== {OUT.relative_to(RESULTS_DIR.parent)} ===")
if not runs:
    print("  [FAIL] no runs found. Run   python experiments/e7_rewiring_control.py   first (about 40 minutes).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
alone = [r for r in runs if r["model"] == "branch_b_rewired"]
fused = [r for r in runs if r["model"] == "fusion_a_b_rewired"]
check(len(alone) == 12 and len(fused) == 12, f"12 rewired + 12 fused runs (found {len(alone)} + {len(fused)})")
check(all(r["threshold_source"] == f"validation_q{C.QUANTILE}" for r in runs), "every threshold comes from validation (99th percentile)")
check(all(r["rewire_seed"] == r["seed"] for r in runs), "rewiring seed = model seed (3 different random graphs per machine)")
check(all((OUT / "models" / f"{r['machine']}_branch_b_rewired_seed{r['seed']}.pt").exists() for r in alone),
      "a saved model for every rewired run")

print("\n=== The rewired graphs are fair controls ===")
degrees_ok, rebuilt_ok, changed_ok, sizes = True, True, True, []
for name in C.MACHINES:
    real = build_complex(build_splits(load_machine(name)).fit)
    for r in [r for r in alone if r["machine"] == name]:
        saved = np.load(OUT / "scores" / f"E7_{name}_branch_b_rewired_seed{r['seed']}.npz")["edges"]
        again = rewire_complex(real, int(r["seed"]))
        rebuilt_ok &= np.array_equal(saved, again.graph.edges)
        degrees_ok &= np.array_equal(real.graph.degrees(), again.graph.degrees()) and again.n_edges == real.n_edges
        changed_ok &= float(r["share_real_edges_kept"]) < 0.5
        sizes.append((name, real.n_triangles, again.n_triangles))
check(degrees_ok, "every sensor keeps exactly its number of neighbours; same number of edges")
check(changed_ok, "fewer than half of the real sensor pairs survive rewiring (the pairing is really random)")
check(rebuilt_ok, "each rewired graph is rebuilt exactly from its seed (reproducible)")
tri = {n: (rt, np.mean([t for m, _, t in sizes if m == n])) for n, rt, _ in sizes}
print("  [INFO] triangles real -> rewired (mean): " + ", ".join(f"{n[-3:]} {a} -> {b:.0f}" for n, (a, b) in tri.items())
      + "  (random graphs close fewer triangles)")

print("\n=== Reproducibility: re-score the saved machine-1-1 seed-0 rewired model ===")
d = load_machine("machine-1-1")
s = build_splits(d)
c = rewire_complex(build_complex(s.fit), 0)
fit_sig = precompute_signals(s.fit_windows, c)
L_down, L_up = laplacian_tensors(c)
model = SimplicialNet(L_down, L_up, torch.tensor(fit_sig.mean(0)))
model.load_state_dict(torch.load(OUT / "models" / "machine-1-1_branch_b_rewired_seed0.pt"))
groups = np.load(OUT / "scores" / "E7_machine-1-1_branch_b_rewired_seed0.npz")["groups"]
val_err = edge_errors(model, precompute_signals(s.val_windows, c), groups)
score = (edge_errors(model, precompute_signals(s.test_windows, c), groups) / (val_err.mean(axis=0) + 1e-8)).mean(axis=1)
row = next(r for r in alone if r["machine"] == "machine-1-1" and r["seed"] == "0")
check(abs(auprc(d.test_labels, score) - float(row["auprc"])) < 1e-5, "re-scoring the saved rewired model reproduces the logged AUPRC")

# ------------------------------------------------------------------------------------------
A, B = read_runs(RESULTS_DIR / "step12" / "runs.csv"), read_runs(RESULTS_DIR / "step14" / "runs.csv")
F16 = read_runs(RESULTS_DIR / "step16" / "runs.csv")
F17 = [r for r in read_runs(RESULTS_DIR / "step17" / "runs.csv") if r["model"] == "fusion_a_b_no_up"]
if not F16 or not F17:
    check(False, "steps 16 and 17 results found (needed for the full Day 4 verdict)")
gain_real, gain_rw = machine_means(B, "val_gain_over_usual"), machine_means(alone, "val_gain_over_usual")
auc_real, auc_rw = machine_means(B, "auprc"), machine_means(alone, "auprc")
fus_real, fus_rw, fus_noup = machine_means(F16, "auprc"), machine_means(fused, "auprc"), machine_means(F17, "auprc")
hit_real, hit_rw = machine_means(F16, "hit@100%"), machine_means(fused, "hit@100%")
print("\n=== Real vs rewired complex (mean of 3 seeds) ===")
print(f"  {'machine':<12} {'gain vs usual':>15} | {'AUPRC B alone':>15} | {'AUPRC fused':>15} | {'Hit fused':>15}")
print(f"  {'':<12} {'real':>7} {'rewired':>7} | {'real':>7} {'rewired':>7} | {'real':>7} {'rewired':>7} | {'real':>7} {'rewired':>7}")
for n in C.MACHINES:
    print(f"  {n:<12} {100 * gain_real[n]:6.1f}% {100 * gain_rw[n]:6.1f}% | {auc_real[n]:7.3f} {auc_rw[n]:7.3f} | "
          f"{fus_real[n]:7.3f} {fus_rw[n]:7.3f} | {hit_real[n]:7.3f} {hit_rw[n]:7.3f}")
print("  ('gain vs usual' = how much better than predicting each edge's usual value, on validation)")

print("\n=== Day 4 criterion F4 (declared in step 15; a scientific result, not a check) ===")
f4 = [fus_real[n] > fus_rw[n] for n in C.MACHINES]
print(f"  F4: {'HOLDS' if C.holds(f4) else 'DOES NOT HOLD'} ({sum(f4)} of 4 machines)  "
      f"- fusion with Branch B on the real complex beats fusion with the rewired one (AUPRC)")

print("\n=== Full Day 4 verdict and the claims it allows (rules of step 15) ===")
auc_a, auc_b = machine_means(A, "auprc"), machine_means(B, "auprc")
hit_a = machine_means(A, "hit@100%")
verdict = {"F1": C.holds([fus_real[n] >= max(auc_a[n], auc_b[n]) for n in C.MACHINES]),
           "F2": C.holds([hit_real[n] >= hit_a[n] - C.LOCALIZATION_TOLERANCE for n in C.MACHINES]),
           "F3": C.holds([fus_real[n] > fus_noup[n] for n in C.MACHINES]),
           "F4": C.holds(f4)}
for key, ok in verdict.items():
    print(f"  {key}: {'HOLDS' if ok else 'DOES NOT HOLD'}  - {C.DAY4_CRITERIA[key]}")
print("  Allowed claims:")
if verdict["F1"] and verdict["F3"] and verdict["F4"]:
    print(f"    - {C.CLAIMS['F1 and F3 and F4']}")
elif verdict["F1"]:
    print(f"    - {C.CLAIMS['F1 only']}")
if verdict["F2"]:
    print(f"    - {C.CLAIMS['F2']}")
if not verdict["F1"] and not verdict["F3"]:
    print(f"    - {C.CLAIMS['F1 and F3 fail']}")
if verdict["F4"] and not (verdict["F1"] and verdict["F3"]):
    print("    - F4 is reported as a measured result only: step 15 declared no separate claim for it.")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
