"""
Step 19 checks: run AFTER   python experiments/e8_official_baselines.py
then:                       python scripts/check_step19.py      (about 1-2 minutes)

[PASS]/[FAIL]  integrity: both baselines built as declared (GDN graph and scoring rules, HLSAD density
               and determinism), validation-only normalisation and thresholds, reproducible scores.
Then the final comparison table of every model in the project. Baselines are REPORTED, not gated
(step 15): beating them, or not, is stated honestly either way. Writes no files.
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import gdn as G  # noqa: E402
from src import hlsad as H  # noqa: E402
from src.complex import build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.fusion import machine_means  # noqa: E402
from src.metrics import REFERENCE_COLUMN, auprc  # noqa: E402
from src.results import RESULTS_DIR, read_runs  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
OUT = RESULTS_DIR / "step19"
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


runs = read_runs(OUT / "runs.csv")
print(f"\n=== {OUT.relative_to(RESULTS_DIR.parent)} ===")
if not runs:
    print("  [FAIL] no runs found. Run   python experiments/e8_official_baselines.py   first (about 1 hour).")
    print("\nSOME CHECKS FAILED")
    sys.exit(1)
gdn = [r for r in runs if r["model"] == "gdn"]
hls = [r for r in runs if r["model"] == "hlsad"]
check(len(gdn) == 12, f"GDN: 12 runs, 4 machines x 3 seeds (found {len(gdn)})")
check(len(hls) == 4, f"HLSAD: 4 runs, one per machine - deterministic (found {len(hls)})")
check(all(r["threshold_source"] == "validation_q0.99" for r in runs), "every threshold comes from validation (99th percentile)")
check(all(r.get(REFERENCE_COLUMN) for r in runs), "oracle F1 kept in its own reference column")
check(all((OUT / "models" / f"{r['machine']}_gdn_seed{r['seed']}.pt").exists() for r in gdn), "a saved GDN model for every run")

print("\n=== GDN built as in the official code (machine-1-1, seed 0) ===")
d = load_machine("machine-1-1")
s = build_splits(d, length=G.WIN + 1, train_stride=1)
model = G.GDN(d.n_sensors)
model.load_state_dict(torch.load(OUT / "models" / "machine-1-1_gdn_seed0.pt"))
mask = model.learned_graph()
check(bool((mask.sum(1) == G.TOPK).all()) and bool(mask.diagonal().all()),
      f"learned graph: every sensor attends to {G.TOPK - 1} others + itself (official top-k includes self)")
val_err = G.predict_errors(model, s.val_windows)
med, iqr = G.robust_stats(val_err)
saved = np.load(OUT / "scores" / "E8_machine-1-1_gdn_seed0.npz")
check(np.allclose(med, saved["median"]) and np.allclose(iqr, saved["iqr"]),
      "robust normalisation (median, IQR) comes from VALIDATION errors")
raw = (val_err - med) / (iqr + G.EPS)
check(np.allclose(np.median(raw, axis=0), 0, atol=1e-6), "normalised validation deviations have median 0 per sensor")
test_dev = G.deviation_scores(G.predict_errors(model, s.test_windows), med, iqr)
row = next(r for r in gdn if r["machine"] == "machine-1-1" and r["seed"] == "0")
check(abs(auprc(d.test_labels, test_dev.max(axis=1)) - float(row["auprc"])) < 1e-5,
      "re-scoring the saved GDN model reproduces the logged AUPRC (score = max over sensors)")
toy = G.deviation_scores(np.array([[1.], [2.], [3.], [4.], [5.]]), np.array([0.]), np.array([1. - G.EPS]))
check(np.allclose(toy[:, 0], [1, 1.5, 2, 2.5, 3.5]), "smoothing = mean of current and 3 previous steps (official before_num = 3)")

print("\n=== HLSAD built as declared (machine-1-1) ===")
s = build_splits(d)
target = build_complex(s.fit).n_edges
h_row = next(r for r in hls if r["machine"] == "machine-1-1")
theta = H.choose_theta(s.fit, target)
check(abs(theta - float(h_row["theta"])) < 1e-5, "theta recomputed from the FIT split equals the logged one")
ends = np.arange(H.WINDOW - 1, len(s.fit), 10)
c = H.window_abs_corr(s.fit, ends)
mean_edges = float(np.mean([np.triu(x >= theta, 1).sum() for x in c]))
check(abs(mean_edges - target) / target < 0.02, f"fit snapshots are as dense as the k = 3 graph ({mean_edges:.1f} vs {target} edges)")
spec = H.spectra(s.fit, ends[:50], theta)
check(np.allclose(np.linalg.norm(spec, axis=1), 1.0), "every snapshot spectrum is l2-normalised (40 values)")
series = np.concatenate([d.train, d.test])
part, _ = H.hlsad_scores(series[:len(d.train) + 300], len(d.train), theta)
check(np.allclose(part, np.load(OUT / "scores" / "E8_machine-1-1_hlsad_seed0.npz")["score"][:300]),
      "HLSAD is deterministic: recomputing the first 300 test scores gives the saved values")
check(bool(((part >= 0) & (part <= 1)).all()), "HLSAD scores lie in [0, 1] (1 - |cosine|), as in the paper")

# known-answer test: 12 synthetic sensors in 3 correlated groups; during steps 3000-3299 the groups are
# reshuffled (a pure change of correlation STRUCTURE, values stay normal). HLSAD must flag exactly that.
rng = np.random.default_rng(0)


def groups_series(length, groups):
    z = rng.normal(size=(length, 3))
    return z[:, groups] + 0.5 * rng.normal(size=(length, len(groups)))


syn = np.vstack([groups_series(3000, [0] * 4 + [1] * 4 + [2] * 4),
                 groups_series(300, [0, 1, 2] * 4), groups_series(700, [0] * 4 + [1] * 4 + [2] * 4)])
z, _ = H.hlsad_scores(syn, 2000, H.choose_theta(syn[:2000], 18))
steps = np.arange(2000, len(syn))
normal, changed = z[(steps >= 2000) & (steps < 2900)], z[(steps >= 3000) & (steps < 3300)]
check(changed.max() > 10 * max(normal.max(), 1e-6) and changed.mean() > normal.mean(),
      f"known-answer test: HLSAD flags a synthetic change of correlation structure "
      f"(max {changed.max():.3f} during the change vs {normal.max():.3f} before)")

# ------------------------------------------------------------------------------------------
print("\n=== Every model in the project (mean over seeds; test data, graded once) ===")
tables = {"Isolation Forest": [r for r in read_runs(RESULTS_DIR / "step5" / "runs.csv") if r["model"] == "isolation_forest"],
          "PCA": [r for r in read_runs(RESULTS_DIR / "step5" / "runs.csv") if r["model"] == "pca"],
          "GDN (AAAI 2021)": gdn, "HLSAD (KDD 2025)": hls,
          "Branch A": read_runs(RESULTS_DIR / "step12" / "runs.csv"),
          "Branch B": read_runs(RESULTS_DIR / "step14" / "runs.csv"),
          "Fusion A+B": read_runs(RESULTS_DIR / "step16" / "runs.csv")}
missing = [k for k, v in tables.items() if not v]
tables = {k: v for k, v in tables.items() if v}
auc = {k: machine_means(v, "auprc") for k, v in tables.items()}
hit = {k: machine_means([r for r in v if r.get("hit@100%")], "hit@100%") for k, v in tables.items()}
short = [m[-3:] for m in MACHINES]
print(f"  {'AUPRC':<18}" + "".join(f"{m:>8}" for m in short) + f"{'mean':>8}")
for k in tables:
    vals = [auc[k][m] for m in MACHINES]
    print(f"  {k:<18}" + "".join(f"{v:8.3f}" for v in vals) + f"{np.nanmean(vals) if not all(np.isnan(vals)) else float('nan'):8.3f}")
print(f"\n  {'Hit@100%':<18}" + "".join(f"{m:>8}" for m in short) + f"{'mean':>8}")
for k in tables:
    vals = [hit[k][m] for m in MACHINES]
    if all(np.isnan(vals)):
        print(f"  {k:<18}" + "   (no sensor ranking)")
        continue
    print(f"  {k:<18}" + "".join(f"{v:8.3f}" for v in vals) + f"{np.nanmean(vals):8.3f}")
if missing:
    print(f"  [INFO] not shown, results missing on this computer: {', '.join(missing)}")

if "Fusion A+B" in auc:
    fused = auc["Fusion A+B"]
    for base in ("GDN (AAAI 2021)", "HLSAD (KDD 2025)"):
        wins = sum(fused[m] > auc[base][m] for m in MACHINES)
        print(f"  Reported, not gated: Fusion A+B beats {base} in AUPRC on {wins} of 4 machines.")
best_overall = {m: max(tables, key=lambda k: -1 if np.isnan(auc[k][m]) else auc[k][m]) for m in MACHINES}
print("  Best AUPRC per machine: " + ", ".join(f"{m[-3:]} {k}" for m, k in best_overall.items()))

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
