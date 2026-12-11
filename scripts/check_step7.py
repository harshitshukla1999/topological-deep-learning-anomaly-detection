"""
Step 7 checks: run with   python scripts/check_step7.py
Tests triangle finding on hand-made shapes, cross-checks against NetworkX on real machines,
and counts triangles for option A (k-nearest only) and option B (k-nearest + |r| >= 0.2).
Writes no files.
"""

import sys
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.complex import SensorGraph, build_sensor_graph, find_triangles  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
WEAK = 0.2
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


def graph_from_edges(n, edge_list):
    """A SensorGraph with the given edges (weights irrelevant here)."""
    edges = np.array(sorted((min(a, b), max(a, b)) for a, b in edge_list), dtype=np.int64)
    ones = np.ones(len(edges))
    return SensorGraph(n_nodes=n, k=1, min_abs_corr=None, edges=edges, weight=ones,
                       sign=ones.astype(int), correlation=np.eye(n))


# ============================================================================================
print("\n=== Hand-made shapes ===")
# Square with one diagonal: 0-1, 0-2, 1-2, 1-3, 2-3 -> triangles (0,1,2) and (1,2,3)
t = find_triangles(graph_from_edges(4, [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]))
check(t.nodes.tolist() == [[0, 1, 2], [1, 2, 3]], f"square + diagonal -> (0,1,2), (1,2,3) (got {t.nodes.tolist()})")
# Every pair of 4 sensors joined (K4) -> C(4,3) = 4 triangles
check(find_triangles(graph_from_edges(4, list(combinations(range(4), 2)))).n_triangles == 4,
      "4 sensors all joined -> 4 triangles")
# A ring of 5 has no three mutually joined sensors -> 0 triangles
check(find_triangles(graph_from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)])).n_triangles == 0,
      "ring of 5 -> 0 triangles")
# Edge indices: edges sorted as (0,1)=0, (0,2)=1, (1,2)=2, (1,3)=3, (2,3)=4
check(t.edges.tolist() == [[0, 1, 2], [2, 3, 4]], f"edge indices of each triangle are right (got {t.edges.tolist()})")

# ============================================================================================
print("\n=== Real machines: option A (k-nearest only) vs option B (k-nearest + |r| >= 0.2) ===")
print(f"  {'machine':<12} {'option':<8} {'edges':>5} {'triangles':>9} {'edges in a triangle':>20} "
      f"{'triangles with a weak edge':>27} {'isolated sensors':>17}")
for name in MACHINES:
    s = build_splits(load_machine(name))
    for option, threshold in [("A", None), ("B", WEAK)]:
        g = build_sensor_graph(s.fit, min_abs_corr=threshold)
        t = find_triangles(g)
        weak_edges = set(np.where(g.weight < WEAK)[0].tolist())
        with_weak = sum(bool(weak_edges & set(row)) for row in t.edges.tolist())
        covered = len(set(t.edges.ravel().tolist()))
        isolated = int((g.degrees() == 0).sum())
        print(f"  {name:<12} {option:<8} {g.n_edges:5d} {t.n_triangles:9d} "
              f"{covered:9d} ({100 * covered / max(g.n_edges, 1):5.1f}%) "
              f"{with_weak:14d} ({100 * with_weak / max(t.n_triangles, 1):5.1f}%) {isolated:17d}")

        # Independent cross-check: NetworkX's own 3-clique enumeration must agree exactly.
        G = nx.Graph()
        G.add_nodes_from(range(g.n_nodes))
        G.add_edges_from(g.edges.tolist())
        ref = sorted(tuple(sorted(c)) for c in nx.enumerate_all_cliques(G) if len(c) == 3)
        check([tuple(r) for r in t.nodes.tolist()] == ref, f"{name} {option}: same triangles as NetworkX ({len(ref)})")

        edge_set = {tuple(e) for e in g.edges.tolist()}
        ok_nodes = all(i < j < k and {(i, j), (i, k), (j, k)} <= edge_set for i, j, k in t.nodes.tolist())
        ok_index = all([tuple(g.edges[e]) for e in row] == [(i, j), (i, k), (j, k)]
                       for (i, j, k), row in zip(t.nodes.tolist(), t.edges.tolist()))
        check(ok_nodes and ok_index, f"{name} {option}: each triangle is (i<j<k), its 3 edges exist and are indexed right")
        if option == "A":
            check(covered >= 0.5 * g.n_edges, f"{name} A: at least half the edges lie in a triangle (higher-order structure is real)")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
