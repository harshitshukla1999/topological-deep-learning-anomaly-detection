"""
Step 22 - final results: every table of the report, built ONLY from the logged results/*/runs.csv files
(and, for the dataset table, from the data itself). Nothing is typed by hand, nothing is re-trained.

Each builder returns (columns, rows); experiments/e11_final_results.py writes them as CSV and Markdown.
"""

import numpy as np

from src import criteria as C
from src.results import RESULTS_DIR, read_runs

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
SHORT = {m: m.replace("machine-", "M") for m in MACHINES}
# display name: (results folder, logged model name); order = fixed colour order of the figures
MODELS = {
    "Isolation Forest": ("step5", "isolation_forest"),
    "PCA": ("step5", "pca"),
    "GDN": ("step19", "gdn"),
    "HLSAD": ("step19", "hlsad"),
    "Branch A": ("step12", "branch_a"),
    "Branch B": ("step14", "branch_b"),
    "Fusion A+B": ("step16", "fusion_a_b"),
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]   # validated, fixed order
LOCALIZERS = ["PCA", "GDN", "Branch A", "Branch B", "Fusion A+B"]


def runs_of(model: str) -> list:
    folder, logged = MODELS[model]
    return [r for r in read_runs(RESULTS_DIR / folder / "runs.csv") if r["model"] == logged]


def values(rows: list, machine: str, key: str) -> list:
    return [float(r[key]) for r in rows if r["machine"] == machine and r.get(key) not in (None, "")]


def mean_std(vals: list) -> str:
    if not vals:
        return "-"
    return f"{np.mean(vals):.3f}" if len(vals) == 1 else f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"


def machine_mean(rows: list, machine: str, key: str) -> float:
    v = values(rows, machine, key)
    return float(np.mean(v)) if v else float("nan")


# ------------------------------------------------------------------------------------------
def table_dataset():
    from src.data import load_machine
    from src.labels import load_events
    from src.localization import used_events
    cols = ["machine", "channels", "sensors kept", "train steps", "test steps", "anomaly ratio",
            "events graded", "machine-wide events"]
    rows = []
    for m in MACHINES:
        d = load_machine(m)
        ev = used_events(load_events(d))
        rows.append([m, d.raw_shape[1], d.n_sensors, len(d.train), len(d.test), f"{d.test_labels.mean():.4f}",
                     len(ev), sum(e.machine_wide for e in ev)])
    return cols, rows


def table_complex():
    b = runs_of("Branch B")
    cols = ["machine", "sensors", "edges (k = 3)", "triangles"]
    rows = []
    for m in MACHINES:
        r = next(x for x in b if x["machine"] == m)
        rows.append([m, r["n_sensors"], r["edges"], r["triangles"]])
    return cols, rows


def table_metric(key: str, models: list):
    cols = ["model", "seeds"] + [SHORT[m] for m in MACHINES] + ["mean"]
    rows = []
    for name in models:
        rs = runs_of(name)
        if not rs:
            continue
        means = [machine_mean(rs, m, key) for m in MACHINES]
        seeds = len({r["seed"] for r in rs})
        rows.append([name, seeds] + [mean_std(values(rs, m, key)) for m in MACHINES] + [f"{np.nanmean(means):.3f}"])
    return cols, rows


def table_reference_lines():
    """Random detector AUPRC (= anomaly ratio) and random-ranking Hit@100% per machine."""
    from src.data import load_machine
    from src.labels import load_events
    from src.localization import used_events
    rnd, chance = {}, {}
    for m in MACHINES:
        d = load_machine(m)
        rnd[m] = float(d.test_labels.mean())
        chance[m] = float(np.mean([e.n_dims / d.n_sensors for e in used_events(load_events(d))]))
    return rnd, chance


def criteria_verdicts():
    """F1-F4 recomputed from the logged runs with the frozen rules of src/criteria.py."""
    A, B, F = runs_of("Branch A"), runs_of("Branch B"), runs_of("Fusion A+B")
    noup = [r for r in read_runs(RESULTS_DIR / "step17" / "runs.csv") if r["model"] == "fusion_a_b_no_up"]
    rew = [r for r in read_runs(RESULTS_DIR / "step18" / "runs.csv") if r["model"] == "fusion_a_b_rewired"]
    mm = lambda rows, key: {m: machine_mean(rows, m, key) for m in MACHINES}  # noqa: E731
    fa, fb, ff = mm(A, "auprc"), mm(B, "auprc"), mm(F, "auprc")
    ha, hf = mm(A, "hit@100%"), mm(F, "hit@100%")
    fn, fr = mm(noup, "auprc"), mm(rew, "auprc")
    wins = {"F1": [ff[m] >= max(fa[m], fb[m]) for m in MACHINES],
            "F2": [hf[m] >= ha[m] - C.LOCALIZATION_TOLERANCE for m in MACHINES],
            "F3": [ff[m] > fn[m] for m in MACHINES],
            "F4": [ff[m] > fr[m] for m in MACHINES]}
    detail = {"F1": (ff, {m: max(fa[m], fb[m]) for m in MACHINES}, "fused AUPRC", "best branch"),
              "F2": (hf, ha, "fused Hit@100%", "Branch A Hit@100%"),
              "F3": (ff, fn, "fused AUPRC", "fused, no triangles"),
              "F4": (ff, fr, "fused AUPRC", "fused, rewired")}
    return wins, detail


def table_criteria():
    wins, detail = criteria_verdicts()
    cols = ["criterion", "compares"] + [SHORT[m] for m in MACHINES] + ["holds on", "verdict"]
    rows = []
    for key in ["F1", "F2", "F3", "F4"]:
        ours, ref, a, b = detail[key]
        cells = [f"{ours[m]:.3f} vs {ref[m]:.3f} {'✓' if w else '✗'}" for m, w in zip(MACHINES, wins[key])]
        rows.append([key, f"{a} vs {b}"] + cells + [f"{sum(wins[key])} of 4", "HOLDS" if C.holds(wins[key]) else "does not hold"])
    return cols, rows


def allowed_claims() -> list:
    wins, _ = criteria_verdicts()
    v = {k: C.holds(w) for k, w in wins.items()}
    out = []
    if v["F1"] and v["F3"] and v["F4"]:
        out.append(C.CLAIMS["F1 and F3 and F4"])
    elif v["F1"]:
        out.append(C.CLAIMS["F1 only"])
    if v["F2"]:
        out.append(C.CLAIMS["F2"])
    if not v["F1"] and not v["F3"]:
        out.append(C.CLAIMS["F1 and F3 fail"])
    return out


def table_topology_tests():
    b14, b17 = runs_of("Branch B"), [r for r in read_runs(RESULTS_DIR / "step17" / "runs.csv") if r["model"] == "branch_b_no_up"]
    b18 = [r for r in read_runs(RESULTS_DIR / "step18" / "runs.csv") if r["model"] == "branch_b_rewired"]
    f16 = runs_of("Fusion A+B")
    f17 = [r for r in read_runs(RESULTS_DIR / "step17" / "runs.csv") if r["model"] == "fusion_a_b_no_up"]
    f18 = [r for r in read_runs(RESULTS_DIR / "step18" / "runs.csv") if r["model"] == "fusion_a_b_rewired"]
    cols = ["machine", "B val error: full", "no triangles", "B gain vs usual: real", "rewired",
            "fused AUPRC: full", "no triangles", "rewired"]
    rows = []
    for m in MACHINES:
        rows.append([m, f"{machine_mean(b14, m, 'best_val_mse'):.4f}", f"{machine_mean(b17, m, 'best_val_mse'):.4f}",
                     f"{100 * machine_mean(b14, m, 'val_gain_over_usual'):.1f}%", f"{100 * machine_mean(b18, m, 'val_gain_over_usual'):.1f}%",
                     f"{machine_mean(f16, m, 'auprc'):.3f}", f"{machine_mean(f17, m, 'auprc'):.3f}", f"{machine_mean(f18, m, 'auprc'):.3f}"])
    return cols, rows


def table_event_comparisons():
    import csv
    path = RESULTS_DIR / "step20" / "comparisons.csv"
    with path.open(newline="") as f:
        comps = list(csv.DictReader(f))
    cols = ["events", "model", "vs", "better / equal / worse", "mean difference", "95% bootstrap CI", "Wilcoxon p"]
    rows = []
    for c in comps:
        p = float(c["wilcoxon_p"])
        rows.append([c["subset"], c["model"], c["versus"], f"{c['wins']} / {c['ties']} / {c['losses']}",
                     f"{float(c['mean_diff']):+.3f}", f"[{float(c['ci_low']):+.3f}, {float(c['ci_high']):+.3f}]",
                     "n/a" if np.isnan(p) else f"{p:.4f}"])
    return cols, rows


ROBUST_MODELS = ["Branch A", "Branch B", "Fusion A+B", "GDN", "PCA"]


def robustness_values(key: str) -> dict:
    """{model: {condition: mean over machines}} including 'clean' (seed 0, logged)."""
    from src.robustness import CONDITIONS, condition_name
    rob = read_runs(RESULTS_DIR / "step21" / "runs.csv")
    out = {}
    for name in ROBUST_MODELS:
        clean_rows = [r for r in runs_of(name) if r["seed"] == "0"]
        out[name] = {"clean": float(np.mean([machine_mean(clean_rows, m, key) for m in MACHINES]))}
        for kind, level in CONDITIONS:
            cond = condition_name(kind, level)
            out[name][cond] = float(np.mean([float(r[key]) for r in rob if r["model"] == name and r["condition"] == cond]))
    return out


def table_robustness(key: str):
    vals = robustness_values(key)
    conds = list(next(iter(vals.values())))
    cols = ["model"] + conds
    rows = []
    for name, v in vals.items():
        rows.append([name, f"{v['clean']:.3f}"] + [f"{v[c]:.3f} ({100 * v[c] / v['clean']:.0f}%)" for c in conds[1:]])
    return cols, rows


def table_seed_stability():
    cols = ["model", "AUPRC std over seeds", "Hit@100% std over seeds"]
    rows = []
    for name in ["Isolation Forest", "GDN", "Branch A", "Branch B", "Fusion A+B"]:
        rs = runs_of(name)
        s = {k: np.mean([np.std(values(rs, m, k)) for m in MACHINES]) if any(values(rs, m, k) for m in MACHINES) else None
             for k in ("auprc", "hit@100%")}
        rows.append([name, f"{s['auprc']:.3f}", "-" if s["hit@100%"] is None or name == "Isolation Forest" else f"{s['hit@100%']:.3f}"])
    return cols, rows


def to_markdown(cols, rows) -> str:
    lines = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def results_dirs_present() -> dict:
    need = ["step5", "step12", "step14", "step16", "step17", "step18", "step19", "step20", "step21"]
    return {s: (RESULTS_DIR / s).exists() for s in need}

