"""
Step 21 checks: run AFTER   python experiments/e10_robustness.py
then:                       python scripts/check_step21.py      (about 1-2 minutes)

[PASS]/[FAIL]  integrity: the perturbations are exactly as declared (noise level, dead sensors, fixed
               randomness), and re-scoring CLEAN test data through the robustness code reproduces the
               saved scores of every model - so the degraded results come from the same models.
Then: clean vs degraded results, and how stable each model is across seeds. Writes no files.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import robustness as R  # noqa: E402
from src.baselines import PCABaseline  # noqa: E402
from src.branch_b import precompute_signals  # noqa: E402
from src.complex import build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.results import RESULTS_DIR, read_runs  # noqa: E402

OUT = RESULTS_DIR / "step21"
MODELS = ["Branch A", "Branch B", "Fusion A+B", "GDN", "PCA"]
CLEAN = {"Branch A": ("step12", "branch_a"), "Branch B": ("step14", "branch_b"), "Fusion A+B": ("step16", "fusion_a_b"),
         "GDN": ("step19", "gdn"), "PCA": ("step5", "pca")}
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


runs = read_runs(OUT / "runs.csv")
print(f"\n=== {OUT.relative_to(RESULTS_DIR.parent)} ===")
if not runs:
    print("  [FAIL] no runs found. Run   python experiments/e10_robustness.py   first (about 30-40 minutes).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
conds = [R.condition_name(k, l) for k, l in R.CONDITIONS]
check(len(runs) == len(R.MACHINES) * len(conds) * len(MODELS),
      f"{len(R.MACHINES)} machines x {len(conds)} conditions x {len(MODELS)} models = "
      f"{len(R.MACHINES) * len(conds) * len(MODELS)} rows (found {len(runs)})")
check(all(r["threshold_source"] == "clean validation (logged)" for r in runs), "thresholds stay the clean-validation ones")

print("\n=== The perturbations are exactly as declared (machine-1-1) ===")
d = load_machine("machine-1-1")
noisy, _ = R.perturb(d.test, "noise", 0.5, "machine-1-1")
check(abs(np.std(noisy - d.test) - 0.5) < 0.01, f"noise 0.5: added noise has std {np.std(noisy - d.test):.3f}")
again, _ = R.perturb(d.test, "noise", 0.5, "machine-1-1")
check(np.array_equal(noisy, again), "the random draw is fixed: the same perturbation every time")
dead_test, dead = R.perturb(d.test, "missing", 0.25, "machine-1-1")
alive = np.setdiff1d(np.arange(d.n_sensors), dead)
check(len(dead) == round(0.25 * d.n_sensors) and np.all(dead_test[:, dead] == 0)
      and np.array_equal(dead_test[:, alive], d.test[:, alive]),
      f"missing 25%: exactly {len(dead)} sensors set to their training mean, all others untouched")
logged_dead = {r["dead_sensors"] for r in runs if r["machine"] == "machine-1-1" and r["condition"] == "missing 25%"}
check(logged_dead == {" ".join(map(str, dead))}, "every model saw the same dead sensors")

print("\n=== Re-scoring CLEAN data through the robustness code reproduces the saved scores (machine-1-1) ===")
s = build_splits(d)
c = build_complex(s.fit)
fa = np.load(RESULTS_DIR / "step12" / "scores" / "E3_machine-1-1_branch_a_seed0.npz")
fb = np.load(RESULTS_DIR / "step14" / "scores" / "E4_machine-1-1_branch_b_seed0.npz")
fg = np.load(RESULTS_DIR / "step19" / "scores" / "E8_machine-1-1_gdn_seed0.npz")
fp = np.load(RESULTS_DIR / "step5" / "scores" / "E1_machine-1-1_pca_seed0.npz")
sa, _ = R.score_branch_a(d, c, RESULTS_DIR / "step12" / "models" / "machine-1-1_branch_a_seed0.pt", fa["scale"], d.test)
check(np.allclose(sa, fa["score"], atol=1e-4), "Branch A")
sb, _ = R.score_branch_b(d, c, precompute_signals(s.fit_windows, c), RESULTS_DIR / "step14" / "models" / "machine-1-1_branch_b_seed0.pt",
                         fb["scale"], fb["groups"], d.test)
check(np.allclose(sb, fb["score"], atol=1e-4), "Branch B")
sg, _ = R.score_gdn(d, RESULTS_DIR / "step19" / "models" / "machine-1-1_gdn_seed0.pt", fg["median"], fg["iqr"], d.test)
check(np.allclose(sg, fg["score"], atol=1e-4), "GDN")
sp, _ = R.score_pca(PCABaseline().fit(s.fit), d.test)
check(np.allclose(sp, fp["score"], rtol=1e-4, atol=1e-4), "PCA")

# ------------------------------------------------------------------------------------------
def clean_value(model, machine, key):
    step, logged = CLEAN[model]
    rows = [r for r in read_runs(RESULTS_DIR / step / "runs.csv") if r["model"] == logged and r["machine"] == machine
            and r["seed"] == "0" and r.get(key)]
    return float(rows[0][key]) if rows else float("nan")


def mean_over_machines(model, cond, key):
    if cond == "clean":
        return float(np.mean([clean_value(model, m, key) for m in R.MACHINES]))
    return float(np.mean([float(r[key]) for r in runs if r["model"] == model and r["condition"] == cond]))


for key, label in [("auprc", "Detection AUPRC"), ("hit@100%", "Localization Hit@100%")]:
    print(f"\n=== {label}, seed 0, mean over 4 machines (in brackets: share of the clean value kept) ===")
    print(f"  {'model':<11} {'clean':>7}" + "".join(f"{c:>20}" for c in conds))
    for m in MODELS:
        clean = mean_over_machines(m, "clean", key)
        cells = []
        for c in conds:
            v = mean_over_machines(m, c, key)
            cells.append(f"{v:7.3f} ({100 * v / clean:4.0f}%)" if clean > 0 else f"{v:7.3f}")
        print(f"  {m:<11} {clean:7.3f}" + "".join(f"{x:>20}" for x in cells))

print("\n=== Does Branch A's localization lead over GDN survive? (machines where Branch A > GDN) ===")
for c in ["clean"] + conds:
    wins = 0
    for m in R.MACHINES:
        if c == "clean":
            a, g = clean_value("Branch A", m, "hit@100%"), clean_value("GDN", m, "hit@100%")
        else:
            a = next(float(r["hit@100%"]) for r in runs if r["model"] == "Branch A" and r["machine"] == m and r["condition"] == c)
            g = next(float(r["hit@100%"]) for r in runs if r["model"] == "GDN" and r["machine"] == m and r["condition"] == c)
        wins += a > g
    print(f"  {c:<13} {wins} of 4")

print("\n=== Stability across seeds (clean, logged runs; mean over machines of the std over 3 seeds) ===")
for m in ["Branch A", "Branch B", "Fusion A+B", "GDN"]:
    step, logged = CLEAN[m]
    rows = [r for r in read_runs(RESULTS_DIR / step / "runs.csv") if r["model"] == logged]
    stds = {k: np.mean([np.std([float(r[k]) for r in rows if r["machine"] == mc]) for mc in R.MACHINES])
            for k in ("auprc", "hit@100%")}
    print(f"  {m:<11} AUPRC std {stds['auprc']:.3f}   Hit@100% std {stds['hit@100%']:.3f}")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
