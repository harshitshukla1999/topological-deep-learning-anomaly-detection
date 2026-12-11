"""
Step 8 checks: run with   python scripts/check_step8.py
Tests B1, B2 and the Hodge Laplacians against hand-worked matrices and known theorems,
on hand-made shapes and on all four machines (options A and B). Writes no files.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.complex import (SensorGraph, SimplicialComplex, boundary_matrices, build_complex,  # noqa: E402
                         find_triangles, scaled)
from src.data import build_splits, load_machine  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


def complex_from_edges(n, edge_list):
    edges = np.array(sorted((min(a, b), max(a, b)) for a, b in edge_list), dtype=np.int64)
    ones = np.ones(len(edges))
    g = SensorGraph(n_nodes=n, k=1, min_abs_corr=None, edges=edges, weight=ones,
                    sign=ones.astype(int), correlation=np.eye(n))
    t = find_triangles(g)
    B1, B2 = boundary_matrices(g, t)
    return SimplicialComplex(graph=g, triangles=t, B1=B1, B2=B2)


def zero_eigenvalues(m, tol=1e-8):
    return int(np.sum(np.abs(np.linalg.eigvalsh(m.astype(float))) < tol))


# ============================================================================================
print("\n=== Hand-worked matrices: square with one diagonal ===")
# Sensors 0-3. Edges (sorted): e0=(0,1) e1=(0,2) e2=(1,2) e3=(1,3) e4=(2,3)
# Triangles: t0=(0,1,2) with edges e0,e1,e2 ; t1=(1,2,3) with edges e2,e3,e4
c = complex_from_edges(4, [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)])
B1_hand = np.array([[-1, -1,  0,  0,  0],     # sensor 0 starts e0, e1
                    [ 1,  0, -1, -1,  0],     # sensor 1 ends e0, starts e2, e3
                    [ 0,  1,  1,  0, -1],     # sensor 2 ends e1, e2, starts e4
                    [ 0,  0,  0,  1,  1]])    # sensor 3 ends e3, e4
B2_hand = np.array([[ 1,  0],                 # t0: +e0 -e1 +e2
                    [-1,  0],                 # t1: +e2 -e3 +e4
                    [ 1,  1],
                    [ 0, -1],
                    [ 0,  1]])
check(np.array_equal(c.B1, B1_hand), "B1 matches the hand-worked 4 x 5 matrix")
check(np.array_equal(c.B2, B2_hand), "B2 matches the hand-worked 5 x 2 matrix")
check(not (c.B1 @ c.B2).any(), "B1 x B2 = 0 (boundary of a boundary is zero)")
A = np.zeros((4, 4), dtype=int)
for i, j in c.graph.edges:
    A[i, j] = A[j, i] = 1
check(np.array_equal(c.L0, np.diag(A.sum(1)) - A), "L0 = degree matrix - adjacency matrix (ordinary graph Laplacian)")

print("\n=== Holes counted correctly (Betti numbers b0, b1, b2) ===")
check(c.betti_numbers() == (1, 0, 0), f"filled square: 1 part, 0 holes, 0 hollow spaces (got {c.betti_numbers()})")
ring = complex_from_edges(5, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)])
check(ring.betti_numbers() == (1, 1, 0) and zero_eigenvalues(ring.L1) == 1,
      f"ring of 5: 1 hole, and L1 has exactly 1 zero eigenvalue (got {ring.betti_numbers()})")
tetra = complex_from_edges(4, list(combinations(range(4), 2)))
check(tetra.betti_numbers() == (1, 0, 1), f"4 triangles closing an empty tetrahedron: 1 hollow space (got {tetra.betti_numbers()})")
two = complex_from_edges(6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)])
check(two.betti_numbers()[0] == 2 and zero_eigenvalues(two.L0) == 2, "two separate triangles: L0 has 2 zero eigenvalues")

# ============================================================================================
print("\n=== Real machines ===")
print(f"  {'machine':<12} {'opt':<4} {'N':>3} {'E':>4} {'T':>4}   {'b0':>3} {'b1':>3} {'b2':>3}   "
      f"{'N-E+T':>6} {'b0-b1+b2':>9}")
for name in MACHINES:
    s = build_splits(load_machine(name))
    for option, threshold in [("A", None), ("B", 0.2)]:
        c = build_complex(s.fit, min_abs_corr=threshold)
        b0, b1, b2 = c.betti_numbers()
        euler = c.n_nodes - c.n_edges + c.n_triangles
        print(f"  {name:<12} {option:<4} {c.n_nodes:3d} {c.n_edges:4d} {c.n_triangles:4d}   "
              f"{b0:3d} {b1:3d} {b2:3d}   {euler:6d} {b0 - b1 + b2:9d}")
        tag = f"{name} {option}:"
        check(c.B1.shape == (c.n_nodes, c.n_edges) and c.B2.shape == (c.n_edges, c.n_triangles)
              and c.L1_down.shape == c.L1_up.shape == (c.n_edges, c.n_edges), f"{tag} matrix shapes correct")
        check(np.all((np.abs(c.B1) == 1).sum(0) == 2) and np.all(c.B1.sum(0) == 0)
              and np.all((np.abs(c.B2) == 1).sum(0) == 3), f"{tag} each edge has one start/one end; each triangle 3 edges")
        check(not (c.B1 @ c.B2).any(), f"{tag} B1 x B2 = 0")
        laps = [c.L0, c.L1_down, c.L1_up, c.L1]
        check(all(np.array_equal(m, m.T) for m in laps)
              and min(np.linalg.eigvalsh(m.astype(float)).min() for m in laps) > -1e-9,
              f"{tag} all Laplacians symmetric with no negative eigenvalues")
        in_tri = np.bincount(c.triangles.edges.ravel(), minlength=c.n_edges)
        check(np.all(np.diag(c.L1_down) == 2) and np.array_equal(np.diag(c.L1_up), in_tri),
              f"{tag} diag(L1_down) = 2; diag(L1_up) = triangles on each edge")
        check(zero_eigenvalues(c.L0) == b0 == c.graph.n_components(), f"{tag} zero eigenvalues of L0 = connected parts ({b0})")
        check(zero_eigenvalues(c.L1) == b1, f"{tag} zero eigenvalues of L1 = loops not filled by triangles ({b1})")
        check(euler == b0 - b1 + b2, f"{tag} Euler characteristic: N - E + T = b0 - b1 + b2 ({euler})")
        top = np.linalg.eigvalsh(scaled(c.L1_up)).max()
        check(abs(top - 1) < 1e-9, f"{tag} scaled L1_up has largest eigenvalue exactly 1")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
