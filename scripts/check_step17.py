"""
Step 17 checks: run AFTER   python experiments/e6_ablation_no_triangles.py   (and step 16)
then:                       python scripts/check_step17.py      (about 1 minute)

[PASS]/[FAIL]  integrity: the ablated model really ignores triangles, and differs from step 14 in
               nothing else (same seeds, same hidden-edge groups, same protocol).
HOLDS / DOES NOT HOLD   criterion F3 - a scientific result, reported either way.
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

OUT = RESULTS_DIR / "step17"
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
    print("  [FAIL] no runs found. Run   python experiments/e6_ablation_no_triangles.py   first (about 40 minutes).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
alone = [r for r in runs if r["model"] == "branch_b_no_up"]
fused = [r for r in runs if r["model"] == "fusion_a_b_no_up"]
check(len(alone) == 12 and len(fused) == 12, f"12 ablated + 12 fused runs (found {len(alone)} + {len(fused)})")
check(all(r["use_up"] == "False" for r in runs), "every run has the triangle term switched off (use_up=False)")
check(all(r["threshold_source"] == f"validation_q{C.QUANTILE}" for r in runs), "every threshold comes from validation (99th percentile)")
check(all((OUT / "models" / f"{r['machine']}_branch_b_no_up_seed{r['seed']}.pt").exists() for r in alone), "a saved model for every ablated run")

pairs_ok = True
for r in alone:
    f14 = RESULTS_DIR / "step14" / "scores" / f"E4_{r['machine']}_branch_b_seed{r['seed']}.npz"
    f17 = OUT / "scores" / f"E6_{r['machine']}_branch_b_no_up_seed{r['seed']}.npz"
    pairs_ok &= f14.exists() and f17.exists() and np.array_equal(np.load(f14)["groups"], np.load(f17)["groups"])
check(pairs_ok, "same seeds and same hidden-edge groups as step 14 (a fair one-switch comparison)")

print("\n=== The ablated model really ignores triangles (machine-1-1, seed 0) ===")
d = load_machine("machine-1-1")
s = build_splits(d)
c = build_complex(s.fit)
fit_sig = precompute_signals(s.fit_windows, c)
L_down, L_up = laplacian_tensors(c)
model = SimplicialNet(L_down, L_up, torch.tensor(fit_sig.mean(0)), use_up=False)
model.load_state_dict(torch.load(OUT / "models" / "machine-1-1_branch_b_no_up_seed0.pt"))
model.eval()
x = torch.from_numpy(precompute_signals(s.val_windows, c)[:64])
hide = torch.zeros(x.shape[:2], dtype=torch.bool)
hide[:, ::7] = True
with torch.no_grad():
    out1 = model(x, hide)
    model.L_up.copy_(torch.randn_like(model.L_up))          # scramble the triangle operator
    out2 = model(x, hide)
check(torch.allclose(out1, out2), "scrambling L1_up does not change a single prediction")
model.L_up.copy_(L_up)
groups = np.load(OUT / "scores" / "E6_machine-1-1_branch_b_no_up_seed0.npz")["groups"]
val_err = edge_errors(model, precompute_signals(s.val_windows, c), groups)
test_score = (edge_errors(model, precompute_signals(s.test_windows, c), groups) / (val_err.mean(axis=0) + 1e-8)).mean(axis=1)
row = next(r for r in alone if r["machine"] == "machine-1-1" and r["seed"] == "0")
check(abs(auprc(d.test_labels, test_score) - float(row["auprc"])) < 1e-5, "re-scoring the saved ablated model reproduces the logged AUPRC")

# ------------------------------------------------------------------------------------------
step14 = read_runs(RESULTS_DIR / "step14" / "runs.csv")
step16 = read_runs(RESULTS_DIR / "step16" / "runs.csv")
if not step16:
    check(False, "step 16 results found (needed to judge F3): run experiments/e5_fusion.py first")
val_full, val_no = machine_means(step14, "best_val_mse"), machine_means(alone, "best_val_mse")
auc_full, auc_no = machine_means(step14, "auprc"), machine_means(alone, "auprc")
fus_full, fus_no = machine_means(step16, "auprc"), machine_means(fused, "auprc")
hit_full, hit_no = machine_means(step16, "hit@100%"), machine_means(fused, "hit@100%")
print("\n=== With vs without triangles (mean of 3 seeds) ===")
print(f"  {'machine':<12} {'val error':>17} | {'AUPRC B alone':>17} | {'AUPRC fused':>17} | {'Hit fused':>15}")
print(f"  {'':<12} {'full':>8} {'no-up':>8} | {'full':>8} {'no-up':>8} | {'full':>8} {'no-up':>8} | {'full':>7} {'no-up':>7}")
for n in C.MACHINES:
    print(f"  {n:<12} {val_full[n]:8.4f} {val_no[n]:8.4f} | {auc_full[n]:8.3f} {auc_no[n]:8.3f} | "
          f"{fus_full[n]:8.3f} {fus_no[n]:8.3f} | {hit_full[n]:7.3f} {hit_no[n]:7.3f}")
better_val = sum(val_full[n] < val_no[n] for n in C.MACHINES)
print(f"  Validation only: the triangle term lowers the prediction error on {better_val} of 4 machines.")

print("\n=== Day 4 criterion (declared in step 15; a scientific result, not a check) ===")
wins = [fus_full[n] > fus_no[n] for n in C.MACHINES]
print(f"  F3: {'HOLDS' if C.holds(wins) else 'DOES NOT HOLD'} ({sum(wins)} of 4 machines)  "
      f"- fusion with full Branch B beats fusion with Branch B without triangles (AUPRC)")
if not C.holds(wins):
    print("  Per the declared claims, the report may not say that the triangles themselves add value.")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
