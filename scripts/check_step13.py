"""
Step 13 checks: run with   python scripts/check_step13.py   (about 3 minutes)
Tests Branch B's structure, then trains it once on machine-1-1 and checks it learns, that the
triangle term (L1_up) actually learns, and that it beats "predict each edge's usual value".
Writes no files.
"""

import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.branch_b import (LAYERS, MASK_GROUPS, SimplicialNet, edge_errors, laplacian_tensors,  # noqa: E402
                          mask_groups, precompute_signals, train_branch_b, usual_value_errors)
from src.complex import build_complex  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


# ============================================================================================
print("\n=== A fact about clique complexes, on every machine ===")
for name in MACHINES:
    c = build_complex(build_splits(load_machine(name)).fit)
    down = (c.L1_down != 0) & ~np.eye(c.n_edges, dtype=bool)
    up = (c.L1_up != 0) & ~np.eye(c.n_edges, dtype=bool)
    check(not (up & ~down).any(), f"{name}: every edge pair linked by L1_up (shared triangle) also shares a sensor")

# ============================================================================================
print("\n=== Model structure (machine-1-1, untrained) ===")
d = load_machine("machine-1-1")
s = build_splits(d)
c = build_complex(s.fit)
E = c.n_edges
fit_sig = precompute_signals(s.fit_windows, c)
val_sig = precompute_signals(s.val_windows, c)
L_down, L_up = laplacian_tensors(c)
usual = torch.tensor(fit_sig.mean(0))
torch.manual_seed(0)
net = SimplicialNet(L_down, L_up, usual).eval()
x = torch.from_numpy(val_sig[:4])
hide = torch.zeros(4, E, dtype=torch.bool)
hide[:, 0] = True
with torch.no_grad():
    base = net(x, hide)
check(base.shape == (4, E, 2), f"input (4 windows, {E} edges, 2 signals) -> prediction of the same shape")

with torch.no_grad():
    x_own = x.clone()
    x_own[:, 0, :] += 3.0
    check(torch.allclose(net(x_own, hide)[:, 0], base[:, 0]), "a hidden edge's own value is never seen (it cannot copy itself)")

# edge-to-edge distance through shared sensors
link = (c.L1_down != 0)


def edge_hops(src):
    dist, queue = {src: 0}, deque([src])
    while queue:
        u = queue.popleft()
        for v in np.where(link[u])[0]:
            if int(v) not in dist:
                dist[int(v)] = dist[u] + 1
                queue.append(int(v))
    return dist


hops = edge_hops(0)
far = [e for e, h in hops.items() if h > LAYERS]
near = [e for e, h in hops.items() if h == 1]
with torch.no_grad():
    x_far, x_near = x.clone(), x.clone()
    x_far[:, far[0], :] += 3.0
    x_near[:, near[0], :] += 3.0
    check(torch.allclose(net(x_far, hide)[:, 0], base[:, 0], atol=1e-6),
          f"changing edge {far[0]} (more than {LAYERS} steps away) leaves edge 0's prediction unchanged")
    check(not torch.allclose(net(x_near, hide)[:, 0], base[:, 0], atol=1e-6),
          f"changing neighbouring edge {near[0]} changes edge 0's prediction")

with torch.no_grad():
    for conv in net.convs:
        conv.down_w.weight.zero_()
        conv.up_w.weight.zero_()
    check(torch.allclose(net(x_near, hide)[:, 0], net(x, hide)[:, 0]), "with the L1_down and L1_up terms switched off, edges no longer see each other")

no_up = SimplicialNet(L_down, L_up, usual, use_up=False).eval()
with torch.no_grad():
    a = no_up(x, hide)
    no_up.L_up.mul_(5.0)
    check(torch.allclose(no_up(x, hide), a), "use_up=False really removes the triangle term (for the later ablation)")

groups = mask_groups(E)
check(set(np.unique(groups).tolist()) == set(range(MASK_GROUPS)) and np.bincount(groups).min() >= 1,
      f"{MASK_GROUPS} hiding groups cover every edge exactly once ({np.bincount(groups).min()}-{np.bincount(groups).max()} edges each)")

# ============================================================================================
print("\n=== Training on machine-1-1 (seed 0) ===")
_, h1, _ = train_branch_b(c, fit_sig, val_sig, seed=0, max_epochs=2, verbose=False)
_, h2, _ = train_branch_b(c, fit_sig, val_sig, seed=0, max_epochs=2, verbose=False)
check([r["val_loss"] for r in h1] == [r["val_loss"] for r in h2], "same seed twice -> identical losses (reproducible)")

torch.manual_seed(0)
initial = SimplicialNet(L_down, L_up, usual)
init_up = [conv.up_w.weight.detach().clone() for conv in initial.convs]
init_down = [conv.down_w.weight.detach().clone() for conv in initial.convs]
model, history, groups = train_branch_b(c, fit_sig, val_sig, seed=0, verbose=False)
best = min(r["val_loss"] for r in history)
bar = float(usual_value_errors(val_sig, fit_sig.mean(0)).mean())
print(f"  epochs run: {len(history)}  |  validation error: first epoch {history[0]['val_loss']:.4f}, best {best:.4f}, "
      f"'usual value' bar {bar:.4f}")
check(history[-1]["train_loss"] < history[0]["train_loss"], "training loss goes down")
check(best < 0.9 * bar, f"beats 'predict each edge's usual value' by at least 10% ({100 * (1 - best / bar):.1f}% better)")
check(abs(float(edge_errors(model, val_sig, groups).mean()) - best) < 1e-6, "the kept model is the best-validation epoch")

moved_up = sum(float((cv.up_w.weight.detach() - w0).norm()) for cv, w0 in zip(model.convs, init_up))
moved_down = sum(float((cv.down_w.weight.detach() - w0).norm()) for cv, w0 in zip(model.convs, init_down))
print(f"  weight change during training: triangle term (L1_up) {moved_up:.3f}, shared-sensor term (L1_down) {moved_down:.3f}")
check(moved_up > 0.1 * moved_down and moved_up > 0.1, "the triangle term (L1_up) actually learns (its weights move as much as a tenth of L1_down's)")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
