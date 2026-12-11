"""
Step 10 checks: run AFTER   python experiments/e2_complex_selection.py
then:                       python scripts/check_step10.py

Checks the k selection: the chance correction, that the choice uses the fit split only,
that the project default matches the logged choice, and that the chosen complex is valid.
Reads results/step10/; writes no files.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.data as data_module  # noqa: E402
from src.complex import DEFAULT_K, DEFAULT_MIN_ABS_CORR, build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402
from src.results import RESULTS_DIR  # noqa: E402

spec = importlib.util.spec_from_file_location("e2", ROOT / "experiments" / "e2_complex_selection.py")
e2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e2)

OUT = RESULTS_DIR / "step10"
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


print("\n=== Chance correction ===")
# Two random halves of 100 items: expected shared 25, union 75 -> 1/3. Two full sets -> 1.
check(abs(e2.chance_jaccard(50, 50, 100) - 1 / 3) < 1e-12, "two random sets of 50 out of 100 overlap by 1/3 by chance")
check(abs(e2.chance_jaccard(100, 100, 100) - 1) < 1e-12, "two sets of all 100 items overlap completely")
check(e2.jaccard({1, 2, 3}, {2, 3, 4}) == 0.5, "Jaccard of {1,2,3} and {2,3,4} = 2/4")

print("\n=== Selection reproduces and uses the fit split only ===")
rows = e2.evaluate()
summary, chosen, first_rule = e2.select(rows)
choice = dict(line.split("=", 1) for line in (OUT / "choice.txt").read_text().splitlines())
check(int(choice["k"]) == chosen["k"] and choice["min_abs_corr"] == str(chosen["min_abs_corr"]),
      f"re-running the rule gives the logged choice (k = {chosen['k']}, min |r| = {chosen['min_abs_corr']})")
check(chosen["k"] == DEFAULT_K and (DEFAULT_MIN_ABS_CORR is None) == (chosen["min_abs_corr"] == "none"),
      f"project default in src/complex.py matches the choice (DEFAULT_K = {DEFAULT_K})")
check(chosen["allowed"], "chosen setting leaves no sensor isolated and has >= 50% of edges in triangles")
check(first_rule["k"] == 8 and "first_rule_pick=k=8" in (OUT / "choice.txt").read_text(),
      "first (raw-stability) rule's pick k = 8 is logged for transparency")
best_allowed = max(r["mean_edge_above_chance"] for r in summary if r["allowed"])
check(abs(chosen["mean_edge_above_chance"] - best_allowed) < 1e-12, "chosen setting has the highest stability above chance among allowed ones")

original_loader = e2.load_machine


def zeroed_test(name):
    d = original_loader(name)
    d.test = np.zeros_like(d.test)
    d.test_labels = np.zeros_like(d.test_labels)
    return d


e2.load_machine = zeroed_test
rows_without_test = e2.evaluate()
e2.load_machine = original_loader
check(rows_without_test == rows, "replacing all test data with zeros changes nothing (test data never used)")

print("\n=== Files ===")
check((OUT / "k_selection.csv").exists() and len((OUT / "k_selection.csv").read_text().splitlines()) == 1 + 4 * 6 * 3,
      "k_selection.csv has 72 rows (4 machines x 6 k x 3 strengths)")
check(all((OUT / f"complex_{m}.png").exists() for m in e2.MACHINES), "a complex figure for each machine")
# The first-rule run happened once, during development; its pick is recorded in choice.txt (checked above).
# Its files exist only where that run was made, so their presence is reported, not required.
kept = (OUT / "original_rule_run" / "choice.txt").exists()
print(f"  info: first-rule run files in results/step10/original_rule_run/: "
      f"{'present' if kept else 'not on this computer (that run was made during development; its pick is in choice.txt)'}")

print("\n=== The chosen complex on every machine ===")
print(f"  {'machine':<12} {'sensors':>7} {'edges':>5} {'triangles':>9} {'in a triangle':>14} {'b0':>3} {'b1':>3}")
for name in e2.MACHINES:
    c = build_complex(build_splits(load_machine(name)).fit)
    share = len(set(c.triangles.edges.ravel().tolist())) / c.n_edges
    b0, b1, _ = c.betti_numbers()
    print(f"  {name:<12} {c.n_nodes:7d} {c.n_edges:5d} {c.n_triangles:9d} {100 * share:13.1f}% {b0:3d} {b1:3d}")
    check(c.graph.k == DEFAULT_K and (c.graph.degrees() > 0).all() and not (c.B1 @ c.B2).any(),
          f"{name}: built with the chosen k, no isolated sensor, B1 x B2 = 0")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")