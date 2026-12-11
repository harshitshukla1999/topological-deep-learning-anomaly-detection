"""
Experiment E11 / step 22 - final tables and figures for the report and slides (no training; ~1 minute).

Run from the project root after steps 5 to 21:
    python experiments/e11_final_results.py

Every number comes from results/*/runs.csv (or, for the dataset table, from the data); nothing is typed
by hand. Writes ONLY to results/step22/:
    tables/*.csv and tables/*.md     one file per table
    figures/*.png                    report figures (fixed, colour-blind-checked palette)
    RESULTS.md                       all tables and figures in one generated document
"""

import csv
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import summary as S  # noqa: E402
from src.results import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "step22"
missing = [s for s, ok in S.results_dirs_present().items() if not ok]
if missing:
    sys.exit(f"STOP: results missing for {missing}. Run those steps first (see README).")
(OUT / "tables").mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(parents=True, exist_ok=True)

TABLES = {
    "t1_dataset": ("Dataset (SMD, 4 machines)", S.table_dataset()),
    "t2_complex": ("Sensor complex used by Branch B (k = 3, fit split only)", S.table_complex()),
    "t3_detection_auprc": ("Detection: AUPRC (mean ± std over seeds)", S.table_metric("auprc", list(S.MODELS))),
    "t4_detection_roc_auc": ("Detection: ROC-AUC (mean ± std over seeds)", S.table_metric("roc_auc", list(S.MODELS))),
    "t5_localization_hit100": ("Localization: HitRate@100% (mean ± std over seeds)", S.table_metric("hit@100%", S.LOCALIZERS)),
    "t6_localization_hit150": ("Localization: HitRate@150% (mean ± std over seeds)", S.table_metric("hit@150%", S.LOCALIZERS)),
    "t7_day4_criteria": ("Day 4 criteria F1-F4 (declared in step 15, judged on test data)", S.table_criteria()),
    "t8_topology_tests": ("Topology tests: triangles removed (step 17) and random pairs (step 18)", S.table_topology_tests()),
    "t9_event_comparisons": ("Localization event by event (step 20, post-hoc, Hit@100%)", S.table_event_comparisons()),
    "t10_robustness_auprc": ("Robustness: detection AUPRC under degraded test data (seed 0; share of clean kept)",
                             S.table_robustness("auprc")),
    "t11_robustness_hit100": ("Robustness: localization Hit@100% under degraded test data (seed 0)",
                              S.table_robustness("hit@100%")),
    "t12_seed_stability": ("Stability across seeds (mean over machines of the std over seeds)", S.table_seed_stability()),
}
for key, (title, (cols, rows)) in TABLES.items():
    with (OUT / "tables" / f"{key}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    (OUT / "tables" / f"{key}.md").write_text(f"**{title}**\n\n{S.to_markdown(cols, rows)}\n", encoding="utf-8")
    print(f"  table  {key}")

# ------------------------------------------------------------------------------------------
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})
COLOR = dict(zip(S.MODELS, S.COLORS))
rnd, chance = S.table_reference_lines()


def grouped_bars(ax, models, key, reference, ref_label):
    groups = S.MACHINES + ["mean"]
    width = 0.8 / len(models)
    for i, name in enumerate(models):
        rs = S.runs_of(name)
        vals = [S.machine_mean(rs, m, key) for m in S.MACHINES]
        vals.append(float(np.nanmean(vals)))
        x = np.arange(len(groups)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, vals, width * 0.9, color=COLOR[name], label=name, edgecolor="white", linewidth=0.8)
    ref = [reference[m] for m in S.MACHINES] + [float(np.mean(list(reference.values())))]
    for g, r in enumerate(ref):
        ax.plot([g - 0.42, g + 0.42], [r, r], color=INK, linewidth=1.2, linestyle=(0, (3, 2)),
                label=ref_label if g == 0 else None)
    ax.set_xticks(range(len(groups)), [S.SHORT.get(g, "Mean") for g in groups])
    ax.set_ylim(0, 1)
    ax.legend(ncol=4, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))


fig, ax = plt.subplots(figsize=(7.2, 3.6))
grouped_bars(ax, list(S.MODELS), "auprc", rnd, "random detector")
ax.set_ylabel("AUPRC")
ax.set_title("Detection: AUPRC per machine (mean over seeds)", fontsize=10, color=INK, loc="left")
fig.tight_layout()
fig.savefig(OUT / "figures" / "fig1_detection_auprc.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.6))
grouped_bars(ax, S.LOCALIZERS, "hit@100%", chance, "random ranking")
ax.set_ylabel("HitRate@100%")
ax.set_title("Localization: HitRate@100% per machine (mean over seeds)", fontsize=10, color=INK, loc="left")
fig.tight_layout()
fig.savefig(OUT / "figures" / "fig2_localization_hit100.png", dpi=200)
plt.close(fig)

# fig 3: topology tests - three variants of Branch B, fused AUPRC and validation gain
cols, rows = S.table_topology_tests()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
# the three VARIANTS of Branch B get their own fixed colours in both panels (they are not models)
VARIANT = {"real complex (full)": S.COLORS[0], "no triangles": S.COLORS[1], "random pairs": S.COLORS[2]}
variants = [(name, col, VARIANT[name]) for name, col in [("real complex (full)", 5), ("no triangles", 6), ("random pairs", 7)]]
x = np.arange(len(S.MACHINES))
for i, (label, col, color) in enumerate(variants):
    axes[0].bar(x + (i - 1) * 0.27, [float(r[col]) for r in rows], 0.25, color=color, label=label, edgecolor="white")
axes[0].set_xticks(x, [S.SHORT[m] for m in S.MACHINES])
axes[0].set_title("(a) Fused detection AUPRC", fontsize=9.5, color=INK, loc="left")
axes[0].set_ylim(0, 0.6)
for i, (label, col) in enumerate([("real complex (full)", 3), ("random pairs", 4)]):
    axes[1].bar(x + (i - 0.5) * 0.36, [float(r[col].rstrip("%")) for r in rows], 0.34, color=VARIANT[label],
                edgecolor="white")
axes[1].set_xticks(x, [S.SHORT[m] for m in S.MACHINES])
axes[1].set_ylabel("% better than 'usual value'")
axes[1].set_title("(b) Branch B validation gain", fontsize=9.5, color=INK, loc="left")
axes[1].set_ylim(0, 100)
fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, fontsize=7.5, frameon=False, loc="lower center")
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "figures" / "fig3_topology_tests.png", dpi=200)
plt.close(fig)

# fig 4: robustness - share of clean performance kept
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=True)
for a, (key, title) in zip(axes, [("auprc", "(a) Detection AUPRC"), ("hit@100%", "(b) Localization Hit@100%")]):
    vals = S.robustness_values(key)
    conds = list(next(iter(vals.values())))
    for name, v in vals.items():
        a.plot(range(len(conds)), [100 * v[c] / v["clean"] for c in conds], color=COLOR[name], linewidth=2,
               marker="o", markersize=5, label=name)
    a.set_xticks(range(len(conds)), [c.replace("missing ", "miss. ") for c in conds], rotation=25, ha="right")
    a.set_title(title, fontsize=9.5, color=INK, loc="left")
    a.axhline(100, color=MUTED, linewidth=0.8)
axes[0].set_ylabel("% of clean performance kept")
axes[0].set_ylim(0, 115)
fig.legend(*axes[0].get_legend_handles_labels(), ncol=5, fontsize=7.5, frameon=False, loc="lower center")
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "figures" / "fig4_robustness.png", dpi=200)
plt.close(fig)

# fig 5: per-event localization, Branch A vs GDN (from step 20)
with (RESULTS_DIR / "step20" / "events.csv").open(newline="") as f:
    ev = list(csv.DictReader(f))
fig, ax = plt.subplots(figsize=(4.4, 4.4))
for m, color in zip(S.MACHINES, S.COLORS):
    sub = [r for r in ev if r["machine"] == m]
    ax.scatter([float(r["GDN|hit@100%"]) for r in sub], [float(r["Branch A|hit@100%"]) for r in sub],
               s=[22 + 5 * int(r["n_dims"]) for r in sub], color=color, alpha=0.8, edgecolor="white", linewidth=0.8, label=S.SHORT[m])
ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (3, 2)))
ax.set_xlim(-0.04, 1.04), ax.set_ylim(-0.04, 1.04)
ax.set_xlabel("GDN  HitRate@100%"), ax.set_ylabel("Branch A  HitRate@100%")
ax.set_title("Localization per event (above the line: Branch A better)", fontsize=9, color=INK, loc="left")
ax.legend(fontsize=7.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "figures" / "fig5_per_event_localization.png", dpi=200)
plt.close(fig)

step10_fig = RESULTS_DIR / "step10" / "complex_machine-1-1.png"
if step10_fig.exists():
    shutil.copyfile(step10_fig, OUT / "figures" / "fig0_complex_machine-1-1.png")
print("  figures written:", ", ".join(sorted(p.name for p in (OUT / "figures").glob("*.png"))))

# ------------------------------------------------------------------------------------------
doc = [f"# Final results - Topological Deep Learning for Anomaly Detection in Complex Networks",
       "",
       f"Generated on {date.today().isoformat()} by `experiments/e11_final_results.py` from `results/*/runs.csv`. "
       "Do not edit by hand: re-run the script instead.",
       ""]
for key, (title, (cols, rows)) in TABLES.items():
    doc += [f"## {title}", "", S.to_markdown(cols, rows), ""]
    if key == "t7_day4_criteria":
        doc += ["Claims allowed by these verdicts (rules declared in step 15, `src/criteria.py`):", ""]
        doc += [f"- {c}" for c in S.allowed_claims()] + [""]
doc += ["## Figures", ""]
for p in sorted((OUT / "figures").glob("*.png")):
    doc += [f"![{p.stem}](figures/{p.name})", ""]
(OUT / "RESULTS.md").write_text("\n".join(doc), encoding="utf-8")
print(f"\nWritten to {OUT}  (open RESULTS.md for everything in one place)")
print("Next: python scripts/check_step22.py")
