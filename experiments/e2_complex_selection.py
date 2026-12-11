"""
Experiment E2 (step 10) - choosing k and the minimum edge strength, using the FIT split only.

Run from the project root:
    python experiments/e2_complex_selection.py

Rule:
    1. Split each machine's fit split into two halves in time.
    2. Build the complex on each half. Stability = Jaccard overlap of the two edge sets
       (edges in both / edges in either). Triangle stability is reported too.
    3. A setting is allowed only if, on the FULL fit split of every machine,
       (i) no sensor is isolated (every sensor is covered by Branch B), and
       (ii) at least half of the edges lie in a triangle (higher-order structure is real).
    4. Choose the allowed setting with the highest mean edge stability ABOVE CHANCE over the four
       machines; on a tie (to 3 decimals) choose the smaller k, then no minimum strength.

Correction made after the first run (reported openly):
    The first version of step 4 ranked by raw edge stability and chose k = 8, the largest k tested.
    Raw Jaccard rises with density even for unrelated graphs: two random graphs with E1 and E2 of
    P possible edges share about E1*E2/P edges by chance. Stability above chance subtracts that
    expected overlap. With it the ranking reverses and k = 3 is the most stable, on edges and on
    triangles. Both rankings are logged; the first run's files are kept in
    results/step10/original_rule_run/.

Writes ONLY to results/step10/: k_selection.csv, choice.txt, complex_<machine>.png.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.complex import build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.results import RESULTS_DIR  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
KS = [3, 4, 5, 6, 7, 8]
MIN_STRENGTHS = [None, 0.1, 0.2]
OUT = RESULTS_DIR / "step10"


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def chance_jaccard(n1: int, n2: int, possible: int) -> float:
    """Expected Jaccard of two unrelated random sets of sizes n1 and n2 drawn from `possible` items."""
    shared = n1 * n2 / possible if possible else 0.0
    union = n1 + n2 - shared
    return shared / union if union > 0 else 0.0


def evaluate():
    """One row per (machine, k, min strength) with stability and structure measures."""
    rows = []
    for name in MACHINES:
        d = load_machine(name)
        fit = build_splits(d).fit
        half = len(fit) // 2
        for k in KS:
            for m in MIN_STRENGTHS:
                full = build_complex(fit, k, m)
                h1, h2 = build_complex(fit[:half], k, m), build_complex(fit[half:], k, m)
                in_tri = len(set(full.triangles.edges.ravel().tolist()))
                n = full.n_nodes
                edge_stab = jaccard({tuple(e) for e in h1.graph.edges.tolist()},
                                    {tuple(e) for e in h2.graph.edges.tolist()})
                tri_stab = jaccard({tuple(t) for t in h1.triangles.nodes.tolist()},
                                   {tuple(t) for t in h2.triangles.nodes.tolist()})
                edge_chance = chance_jaccard(h1.n_edges, h2.n_edges, n * (n - 1) // 2)
                tri_chance = chance_jaccard(h1.n_triangles, h2.n_triangles, n * (n - 1) * (n - 2) // 6)
                rows.append({
                    "machine": name, "k": k, "min_abs_corr": "none" if m is None else m,
                    "edges": full.n_edges, "triangles": full.n_triangles,
                    "isolated_sensors": int((full.graph.degrees() == 0).sum()),
                    "connected_parts": full.graph.n_components(),
                    "edges_in_triangle_share": in_tri / max(full.n_edges, 1),
                    "edge_stability": edge_stab,
                    "edge_stability_chance": edge_chance,
                    "edge_stability_above_chance": edge_stab - edge_chance,
                    "triangle_stability": tri_stab,
                    "triangle_stability_chance": tri_chance,
                    "triangle_stability_above_chance": tri_stab - tri_chance,
                })
    return rows


def select(rows):
    """Applies the fixed rule. Returns (summary rows per setting, chosen setting)."""
    summary = []
    for k in KS:
        for m in MIN_STRENGTHS:
            tag = "none" if m is None else m
            group = [r for r in rows if r["k"] == k and r["min_abs_corr"] == tag]
            summary.append({
                "k": k, "min_abs_corr": tag,
                "mean_edge_stability": float(np.mean([r["edge_stability"] for r in group])),
                "mean_edge_above_chance": float(np.mean([r["edge_stability_above_chance"] for r in group])),
                "mean_triangle_above_chance": float(np.mean([r["triangle_stability_above_chance"] for r in group])),
                "max_isolated": max(r["isolated_sensors"] for r in group),
                "min_edges_in_triangle_share": min(r["edges_in_triangle_share"] for r in group),
            })
    for row in summary:
        row["allowed"] = row["max_isolated"] == 0 and row["min_edges_in_triangle_share"] >= 0.5
    allowed = [r for r in summary if r["allowed"]]
    rank = lambda key: sorted(allowed, key=lambda r: (-round(r[key], 3), r["k"], r["min_abs_corr"] != "none"))[0]  # noqa: E731
    chosen = rank("mean_edge_above_chance")          # the rule
    first_rule = rank("mean_edge_stability")         # the first, density-biased version, logged for transparency
    return summary, chosen, first_rule


def draw(name, k, m, path):
    """Figure of one machine's complex: triangles shaded, edge width = |correlation|."""
    d = load_machine(name)
    c = build_complex(build_splits(d).fit, k, m)
    G = nx.Graph()
    G.add_nodes_from(range(c.n_nodes))
    for (i, j), w in zip(c.graph.edges.tolist(), c.graph.weight):
        G.add_edge(i, j, weight=float(w))
    pos = nx.spring_layout(G, seed=0, weight="weight")
    fig, ax = plt.subplots(figsize=(8, 8))
    for tri in c.triangles.nodes.tolist():
        ax.fill(*zip(*[pos[v] for v in tri]), color="tab:blue", alpha=0.05, linewidth=0)
    for (i, j), w, sgn in zip(c.graph.edges.tolist(), c.graph.weight, c.graph.sign):
        ax.plot(*zip(pos[i], pos[j]), color="tab:red" if sgn < 0 else "0.35",
                linewidth=0.4 + 2.2 * float(w), alpha=0.8)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=320, node_color="white", edgecolors="0.2")
    nx.draw_networkx_labels(G, pos, ax=ax, labels={i: str(int(d.kept_channels[i])) for i in range(c.n_nodes)},
                            font_size=8)
    b0, b1, b2 = c.betti_numbers()
    ax.set_title(f"{name}: sensor complex from the fit split (k = {k}, min |r| = {m or 'none'})\n"
                 f"{c.n_nodes} sensors, {c.n_edges} edges, {c.n_triangles} triangles (shaded); "
                 f"edge width = |r|, red = negative; labels = original channel (0-based)",
                 fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = evaluate()
    with (OUT / "k_selection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    summary, chosen, first_rule = select(rows)

    print(f"{'k':>2} {'min |r|':>8} {'raw edge':>9} {'edge above':>11} {'tri. above':>11} "
          f"{'max isolated':>13} {'min in-triangle':>16}  allowed")
    print(f"{'':>2} {'':>8} {'stability':>9} {'chance':>11} {'chance':>11}")
    for r in summary:
        mark = "  <- chosen" if r is chosen else ("  (first rule's pick)" if r is first_rule else "")
        print(f"{r['k']:>2} {str(r['min_abs_corr']):>8} {r['mean_edge_stability']:9.3f} "
              f"{r['mean_edge_above_chance']:+11.3f} {r['mean_triangle_above_chance']:+11.3f} "
              f"{r['max_isolated']:13d} {r['min_edges_in_triangle_share']:16.3f}  "
              f"{'yes' if r['allowed'] else 'no '}{mark}")
    m = None if chosen["min_abs_corr"] == "none" else chosen["min_abs_corr"]
    (OUT / "choice.txt").write_text(
        f"k={chosen['k']}\nmin_abs_corr={chosen['min_abs_corr']}\n"
        f"rule=highest mean edge stability above chance, no isolated sensors, >=50% edges in a triangle\n"
        f"first_rule_pick=k={first_rule['k']} (raw stability, biased toward dense graphs; not used)\n")
    for name in MACHINES:
        draw(name, chosen["k"], m, OUT / f"complex_{name}.png")
    print(f"\nChosen: k = {chosen['k']}, min |r| = {chosen['min_abs_corr']} "
          f"(edge stability {chosen['mean_edge_above_chance']:+.3f} above chance)")
    print(f"First rule (raw stability) would have picked k = {first_rule['k']}; not used, see docstring.")
    print(f"Wrote {OUT / 'k_selection.csv'}, {OUT / 'choice.txt'} and 4 figures")
