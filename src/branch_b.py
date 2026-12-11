"""
Step 13 - Branch B: simplicial neural network on edge signals (relations).

Question it answers: "are the PAIRS of sensors still moving together the way they normally do,
given how their neighbouring pairs are moving right now?"

Input   per window, every edge's two signals from step 9: [correlation, lead-lag]   (B, E, 2)
Task    hide ~15% of the edges and predict their signals from the visible edges around them.
        A hidden edge sees its own fit-split average (its "usual value") plus what its
        neighbouring edges are doing now; hiding stops the network from copying its input.
Score   per-edge squared error while hidden -> how surprising that sensor pair is now.

Simplicial convolution layer (the formula from the project spec):
        H' = relu( H W0  +  L1_down H W_down  +  L1_up H W_up ) + H        (residual)
    L1_down = B1^T B1 links edges that share a sensor; L1_up = B2 B2^T links edges that share a
    triangle (the higher-order term). Both are scaled to largest eigenvalue 1 (step 8, scaled()).
    Edges keep the fixed orientation i -> j (i < j) of step 8, so lead-lag is a signed flow.

Edge features fed to the network (per window, per edge):
    [visible correlation, visible lead-lag, hidden flag, usual correlation, usual lead-lag]
    (visible values are set to 0 for hidden edges; "usual" = fit-split average of that edge)

Deterministic scoring: edges are split into MASK_GROUPS fixed groups; each group is hidden once,
so every edge is predicted exactly once while hidden.

Facts worth knowing for the viva (checked in scripts/check_step13.py):
    - In a clique complex every pair of edges that shares a triangle also shares a sensor, so L1_up
      connects no NEW pairs; it gives the pairs inside filled triangles their own learned weights
      and signs. Whether that helps is tested later by switching it off (ablation).
    - With three layers, an edge's prediction depends only on edges within 3 steps of it.
"""

import copy
import time

import numpy as np
import torch
import torch.nn as nn

from src.complex import SimplicialComplex, edge_signal_batches, scaled
from src.data import WindowSet

HIDDEN = 32
LAYERS = 3
MASK_RATE = 0.15
MASK_GROUPS = 7          # about 1/0.15: each fixed group hides ~14% of the edges
NOISE = 0.05             # denoising: noise added to visible inputs during training
MAX_EPOCHS = 60         # raised from 30: validation error was still falling at epoch 30 (validation-only decision)
PATIENCE = 4


def laplacian_tensors(c: SimplicialComplex):
    """Scaled L1_down and L1_up as float32 tensors (E, E)."""
    return (torch.tensor(scaled(c.L1_down), dtype=torch.float32),
            torch.tensor(scaled(c.L1_up), dtype=torch.float32))


def precompute_signals(window_set: WindowSet, c: SimplicialComplex) -> np.ndarray:
    """(K, E, 2) edge signals for every window of a split, computed once."""
    return np.concatenate([e for _, e in edge_signal_batches(window_set, c.graph.edges, batch_size=1024)])


def mask_groups(n_edges: int, seed: int = 0) -> np.ndarray:
    """Fixed assignment of every edge to one of MASK_GROUPS groups (balanced, deterministic)."""
    rng = np.random.default_rng(seed)
    return rng.permutation(np.arange(n_edges) % MASK_GROUPS)


class SimplicialConv(nn.Module):
    """H' = relu(H W0 + L_down H W_down + L_up H W_up) + H."""

    def __init__(self, dim: int, use_up: bool = True):
        super().__init__()
        self.self_w = nn.Linear(dim, dim)
        self.down_w = nn.Linear(dim, dim, bias=False)
        self.up_w = nn.Linear(dim, dim, bias=False)
        self.use_up = use_up

    def forward(self, h, L_down, L_up):
        out = self.self_w(h) + torch.einsum("ef,bfd->bed", L_down, self.down_w(h))
        if self.use_up:
            out = out + torch.einsum("ef,bfd->bed", L_up, self.up_w(h))
        return torch.relu(out) + h


class SimplicialNet(nn.Module):
    def __init__(self, L_down: torch.Tensor, L_up: torch.Tensor, usual: torch.Tensor,
                 hidden: int = HIDDEN, layers: int = LAYERS, use_up: bool = True):
        super().__init__()
        self.register_buffer("L_down", L_down)
        self.register_buffer("L_up", L_up)
        self.register_buffer("usual", usual)                  # (E, 2) fit-split average per edge
        self.inp = nn.Linear(5, hidden)
        self.convs = nn.ModuleList([SimplicialConv(hidden, use_up) for _ in range(layers)])
        self.out = nn.Linear(hidden, 2)

    def forward(self, signals: torch.Tensor, hidden_mask: torch.Tensor) -> torch.Tensor:
        """signals (B, E, 2), hidden_mask (B, E) bool -> predicted signals (B, E, 2)."""
        visible = signals * (~hidden_mask).unsqueeze(-1)
        usual = self.usual.expand(signals.shape[0], -1, -1)
        h = self.inp(torch.cat([visible, hidden_mask.unsqueeze(-1).float(), usual], dim=-1))
        for conv in self.convs:
            h = conv(h, self.L_down, self.L_up)
        return usual + self.out(h)                             # predict the deviation from usual


def edge_errors(model: SimplicialNet, signals: np.ndarray, groups: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """(K, E) squared error per window and edge, each edge predicted while its group is hidden."""
    model.eval()
    out = np.zeros(signals.shape[:2], dtype=np.float32)
    with torch.no_grad():
        for b in range(0, len(signals), batch_size):
            x = torch.from_numpy(signals[b:b + batch_size])
            for g in range(MASK_GROUPS):
                hide = torch.from_numpy(groups == g).expand(len(x), -1)
                err = ((model(x, hide) - x) ** 2).sum(-1).numpy()
                out[b:b + len(x), groups == g] = err[:, groups == g]
    return out


def usual_value_errors(signals: np.ndarray, usual: np.ndarray) -> np.ndarray:
    """(K, E) squared error of the bar to beat: 'predict each edge's usual (fit-average) value'."""
    return ((signals - usual[None]) ** 2).sum(-1)


def train_branch_b(c: SimplicialComplex, fit_signals: np.ndarray, val_signals: np.ndarray, seed: int = 0,
                   use_up: bool = True, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
                   lr: float = 1e-3, batch_size: int = 128, verbose: bool = True):
    """Trains Branch B on fit-split edge signals; keeps the epoch with the lowest validation error.

    Validation error = mean squared error of every edge predicted while hidden (deterministic groups).
    Returns (model, history, groups).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    L_down, L_up = laplacian_tensors(c)
    usual = torch.tensor(fit_signals.mean(axis=0), dtype=torch.float32)
    model = SimplicialNet(L_down, L_up, usual, use_up=use_up)
    groups = mask_groups(c.n_edges, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state, best_val, waited, history = None, np.inf, 0, []
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        model.train()
        order = rng.permutation(len(fit_signals))
        total, count = 0.0, 0
        for b in range(0, len(order), batch_size):
            x = torch.from_numpy(fit_signals[order[b:b + batch_size]])
            hide = torch.from_numpy(rng.random(x.shape[:2]) < MASK_RATE)
            noisy = x + NOISE * torch.randn_like(x)
            err = ((model(noisy, hide) - x) ** 2).sum(-1)
            loss = (err * hide).sum() / hide.sum().clamp(min=1)          # only hidden edges count
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
        val = float(edge_errors(model, val_signals, groups).mean())
        history.append({"epoch": epoch, "train_loss": total / count, "val_loss": val,
                        "seconds": time.perf_counter() - start})
        if verbose:
            print(f"    epoch {epoch:2d}  train {total / count:.4f}  val {val:.4f}  ({history[-1]['seconds']:.1f} s)")
        if val < best_val - 1e-6:
            best_val, best_state, waited = val, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model, history, groups
