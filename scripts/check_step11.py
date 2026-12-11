"""
Step 11 checks: run with   python scripts/check_step11.py   (about 3 minutes)
Tests Branch A's building blocks and structure, then trains it once on machine-1-1 and checks it
learns to beat the naive "repeat the last value" forecast on validation data. Writes no files.
"""

import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.branch_a import (CONTEXT, TemporalGNN, naive_errors, normalized_adjacency,  # noqa: E402
                          sensor_errors, split_window, train_branch_a)
from src.complex import SensorGraph, build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402

all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


# ============================================================================================
print("\n=== Normalised adjacency on a hand-made path 0 - 1 - 2 ===")
# A + I = [[1,1,0],[1,1,1],[0,1,1]], degrees (2, 3, 2)
# A_hat[0,1] = 1/sqrt(2*3) = 0.4082 ; A_hat[0,0] = 1/2 ; A_hat[1,1] = 1/3 ; A_hat[0,2] = 0
g = SensorGraph(n_nodes=3, k=1, min_abs_corr=None, edges=np.array([[0, 1], [1, 2]]),
                weight=np.ones(2), sign=np.ones(2, dtype=int), correlation=np.eye(3))
a = normalized_adjacency(g).numpy()
check(np.allclose(a[0, 1], 1 / np.sqrt(6)) and np.isclose(a[0, 0], 0.5) and np.isclose(a[1, 1], 1 / 3) and a[0, 2] == 0,
      "A_hat entries match the hand-worked values (0.408, 0.5, 0.333, 0)")
check(np.allclose(a, a.T) and np.abs(np.linalg.eigvalsh(a)).max() <= 1 + 1e-6, "A_hat is symmetric with eigenvalues within [-1, 1]")

# ============================================================================================
print("\n=== Model structure (machine-1-1 graph, untrained) ===")
d = load_machine("machine-1-1")
s = build_splits(d, length=101)
c = build_complex(s.fit)
torch.manual_seed(0)
model = TemporalGNN(normalized_adjacency(c.graph)).eval()
x, y = split_window(s.val_windows.get(np.arange(8)))
with torch.no_grad():
    pred = model(x)
check(pred.shape == y.shape == (8, c.n_nodes), f"input (8, 100, {c.n_nodes}) -> prediction (8, {c.n_nodes})")
with torch.no_grad():
    model.head.weight.zero_()
    model.head.bias.zero_()
    check(torch.allclose(model(x), x[:, -1, :]), "with the head switched off, the model = naive 'repeat the last value' forecast")
check(model.context == CONTEXT and CONTEXT <= x.shape[1], f"the GRU reads the last {CONTEXT} of the {x.shape[1]} input steps")

# Locality: two graph-mixing layers -> a sensor only hears sensors at most 2 hops away.
adj = c.graph.adjacency()


def hops(src):
    dist = {src: 0}
    queue = deque([src])
    while queue:
        u = queue.popleft()
        for v in np.where(adj[u])[0]:
            if int(v) not in dist:
                dist[int(v)] = dist[u] + 1
                queue.append(int(v))
    return dist


far = [(i, j) for i in range(c.n_nodes) for j, h in hops(i).items() if h >= 3]
torch.manual_seed(0)
fresh = TemporalGNN(normalized_adjacency(c.graph)).eval()
i, j = far[0]
near = next(v for v, h in hops(i).items() if h == 1)
bumped_far, bumped_near = x.clone(), x.clone()
bumped_far[:, :, j] += 5.0
bumped_near[:, :, near] += 5.0
with torch.no_grad():
    base = fresh(x)[:, i]
    check(torch.allclose(fresh(bumped_far)[:, i], base, atol=1e-6),
          f"changing sensor {j} (3+ hops from sensor {i}) leaves sensor {i}'s prediction unchanged")
    check(not torch.allclose(fresh(bumped_near)[:, i], base, atol=1e-6),
          f"changing neighbour {near} (1 hop) does change sensor {i}'s prediction")

# ============================================================================================
print("\n=== Training on machine-1-1 (seed 0) ===")
a1, h1 = train_branch_a(c.graph, s.fit_windows, s.val_windows, seed=0, max_epochs=2, verbose=False)
a2, h2 = train_branch_a(c.graph, s.fit_windows, s.val_windows, seed=0, max_epochs=2, verbose=False)
check([r["val_loss"] for r in h1] == [r["val_loss"] for r in h2], "same seed twice -> identical losses (reproducible)")

trained, history = train_branch_a(c.graph, s.fit_windows, s.val_windows, seed=0)
best = min(r["val_loss"] for r in history)
naive = float(naive_errors(s.val_windows).mean())
print(f"  epochs run: {len(history)}  |  validation error: first epoch {history[0]['val_loss']:.4f}, "
      f"best {best:.4f}, naive forecast {naive:.4f}")
check(history[-1]["train_loss"] < history[0]["train_loss"], "training loss goes down")
check(best < history[0]["val_loss"], "validation loss improves after the first epoch")
check(best < 0.95 * naive, f"beats the naive forecast on validation by at least 5% ({100 * (1 - best / naive):.1f}% better)")
check(abs(float(sensor_errors(trained, s.val_windows).mean()) - best) < 1e-6, "the kept model is the best-validation epoch")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
