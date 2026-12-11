"""
Step 6 checks: run with   python scripts/check_step6.py
Tests the sensor graph (src/complex.py) on a hand-made example, then on all four machines.
Writes no files.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.complex import DEFAULT_K, build_sensor_graph, correlation_matrix, knn_graph  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


# ============================================================================================
print("\n=== Hand-made example: 4 sensors, k = 1 ===")
# Strongest partner of each sensor:  0 -> 1 (0.9),  1 -> 0 (0.9),  2 -> 3 (-0.8),  3 -> 2 (-0.8)
# Union of choices: edges (0,1) and (2,3). The negative link counts, by absolute value.
c = np.array([[1.0, 0.9, 0.1, 0.2],
              [0.9, 1.0, 0.3, 0.1],
              [0.1, 0.3, 1.0, -0.8],
              [0.2, 0.1, -0.8, 1.0]])
g = knn_graph(c, k=1)
check(g.edges.tolist() == [[0, 1], [2, 3]], f"edges = [(0,1), (2,3)] (got {g.edges.tolist()})")
check(g.sign.tolist() == [1, -1] and np.allclose(g.weight, [0.9, 0.8]), "signs (+, -) and weights (0.9, 0.8) kept")
check(g.n_components() == 2, "two separate parts: {0,1} and {2,3}")
# k = 2: 0 picks 1,3 | 1 picks 0,2 | 2 picks 3,1 | 3 picks 2,0 -> union (0,1),(0,3),(1,2),(2,3)
g2 = knn_graph(c, k=2)
check(g2.edges.tolist() == [[0, 1], [0, 3], [1, 2], [2, 3]], f"k = 2 -> 4 edges forming a ring (got {g2.edges.tolist()})")
z = np.column_stack([np.arange(10.0), np.ones(10)])              # second sensor constant
check(np.isfinite(correlation_matrix(z)).all() and correlation_matrix(z)[0, 1] == 0,
      "a sensor with no variance gets correlation 0, not NaN")

# ============================================================================================
for name in MACHINES:
    d = load_machine(name)
    s = build_splits(d)
    g = build_sensor_graph(s.fit)
    a = g.adjacency()
    deg = g.degrees()
    n = g.n_nodes
    strength = np.abs(g.correlation).copy()
    np.fill_diagonal(strength, -np.inf)
    top = [set(np.argsort(-strength[i], kind="stable")[:g.k].tolist()) for i in range(n)]
    flat_fit = np.where(s.fit.std(0) == 0)[0]

    print(f"\n=== {name} ===")
    print(f"  sensors / edges (k={g.k})  : {n} / {g.n_edges} of {n * (n - 1) // 2} possible "
          f"({100 * g.n_edges / (n * (n - 1) / 2):.1f}%)")
    print(f"  degree min / mean / max   : {deg.min()} / {deg.mean():.1f} / {deg.max()}")
    print(f"  edge |correlation|        : min {g.weight.min():.3f}, median {np.median(g.weight):.3f}")
    print(f"  negative edges            : {(g.sign < 0).sum()}")
    print(f"  connected parts           : {g.n_components()}")
    print(f"  sensors flat in fit split : {flat_fit.tolist()} (correlation 0 with all)")

    reference = np.corrcoef(s.fit, rowvar=False)
    usable = s.fit.std(0) > 0
    check(np.isfinite(g.correlation).all(), "correlation matrix has no NaN")
    check(np.allclose(g.correlation[np.ix_(usable, usable)], reference[np.ix_(usable, usable)], atol=1e-9),
          "correlation matches numpy's corrcoef on the fit split")
    check(np.all(g.edges[:, 0] < g.edges[:, 1]) and len({tuple(e) for e in g.edges}) == g.n_edges,
          "each edge stored once as (i, j) with i < j")
    check(np.array_equal(a, a.T) and np.trace(a) == 0, "graph is symmetric with no self-loops")
    check(deg.min() >= g.k, f"every sensor has at least k = {g.k} neighbours")
    check(all(top[i] <= {j for j in range(n) if a[i, j]} for i in range(n)), "each sensor is joined to all of its own top-k partners")
    check(all(j in top[i] or i in top[j] for i, j in g.edges), "every edge was chosen by at least one of its two sensors")
    check(np.array_equal(build_sensor_graph(s.fit).edges, g.edges), "building twice gives the same graph (deterministic)")
    leak = build_sensor_graph(d.test)
    changed = len({tuple(e) for e in g.edges} ^ {tuple(e) for e in leak.edges})
    print(f"  info: a graph built from TEST data would differ by {changed} edges "
          f"-> using test data would be detectable; we use the fit split only")

print(f"\nDefault k = {DEFAULT_K}")
print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
