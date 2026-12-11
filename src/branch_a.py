"""
Step 11 - Branch A: temporal graph neural network (behaviour).

Question it answers: "is each sensor behaving the way it normally does, given its own recent past
and its neighbours'?"

Input   the CONTEXT (50) steps BEFORE time t, for all N sensors   (B, 50, N)
        (windows hold 100 steps for Branch B's edge signals; one-step-ahead forecasting needs less
        history, and reading 50 instead of 100 steps halves the GRU's cost)
Target  every sensor's value AT time t                            (B, N)
Score   per-sensor squared error at t -> how surprising sensor i is at t

Model, in order:
    1. each sensor value becomes a small feature vector (Linear 1 -> 16)
    2. graph mixing at every time step: each sensor averages itself with its neighbours using the
       normalised adjacency A_hat = D^-1/2 (A + I) D^-1/2 of the k = 3 sensor graph (step 6)
    3. a GRU (shared by all sensors) reads the 100 steps and keeps a summary per sensor (32 numbers)
    4. a second graph mixing of those summaries, with a residual connection
    5. a linear head predicts the CHANGE from the last observed value; prediction = last value + change
Because of 5, an untrained model behaves like "repeat the last value", so it must LEARN to beat
that naive forecast, which scripts/check_step11.py tests.

Training: fit split only, Adam, mean squared error, early stopping on the validation loss.
"""

import copy
import time

CONTEXT = 50          # past steps the GRU reads
MAX_EPOCHS = 20
PATIENCE = 3

import numpy as np
import torch
import torch.nn as nn

from src.complex import SensorGraph
from src.data import WindowSet


def normalized_adjacency(graph: SensorGraph) -> torch.Tensor:
    """A_hat = D^-1/2 (A + I) D^-1/2 as a float32 tensor (N, N)."""
    a = graph.adjacency().astype(np.float64) + np.eye(graph.n_nodes)
    d = 1.0 / np.sqrt(a.sum(axis=1))
    return torch.tensor(d[:, None] * a * d[None, :], dtype=torch.float32)


class TemporalGNN(nn.Module):
    def __init__(self, adjacency: torch.Tensor, graph_dim: int = 16, time_dim: int = 32, context: int = CONTEXT):
        super().__init__()
        self.context = context
        self.register_buffer("adj", adjacency)
        self.embed = nn.Linear(1, graph_dim)
        self.gru = nn.GRU(graph_dim, time_dim, batch_first=True)
        self.mix = nn.Linear(time_dim, time_dim)
        self.head = nn.Linear(time_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, L, N) past values -> (B, N) predicted next values (only the last `context` steps are read)."""
        x = x[:, -self.context:, :]
        B, L, N = x.shape
        h = self.embed(x.unsqueeze(-1))                                    # (B, L, N, G)
        h = torch.relu(torch.einsum("ij,bljg->blig", self.adj, h))         # graph mixing per step
        h = h.permute(0, 2, 1, 3).reshape(B * N, L, -1)                    # one sequence per sensor
        _, last = self.gru(h)                                              # (1, B*N, H)
        z = last[0].reshape(B, N, -1)
        z = z + torch.relu(torch.einsum("ij,bjh->bih", self.adj, self.mix(z)))
        return x[:, -1, :] + self.head(z).squeeze(-1)                      # last value + learned change


def split_window(w: np.ndarray):
    """A (B, L+1, N) window -> (input: first L steps, target: last step), as tensors."""
    w = torch.from_numpy(w)
    return w[:, :-1, :], w[:, -1, :]


def sensor_errors(model: TemporalGNN, windows: WindowSet, batch_size: int = 512) -> np.ndarray:
    """(K, N) squared prediction error per window (scored at the window's last step) and sensor."""
    model.eval()
    out = []
    with torch.no_grad():
        for _, w in windows.batches(batch_size):
            x, y = split_window(w)
            out.append(((model(x) - y) ** 2).numpy())
    return np.concatenate(out, axis=0)


def naive_errors(windows: WindowSet, batch_size: int = 2048) -> np.ndarray:
    """(K, N) squared error of the naive forecast 'value at t = value at t-1'."""
    out = []
    for _, w in windows.batches(batch_size):
        out.append((w[:, -1, :] - w[:, -2, :]) ** 2)
    return np.concatenate(out, axis=0)


def train_branch_a(graph: SensorGraph, fit_windows: WindowSet, val_windows: WindowSet, seed: int = 0,
                   max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE, lr: float = 1e-3, batch_size: int = 256,
                   verbose: bool = True):
    """Trains Branch A on fit windows; keeps the epoch with the lowest validation loss.

    Returns (model, history) where history is a list of dicts with epoch, train_loss, val_loss, seconds.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TemporalGNN(normalized_adjacency(graph))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state, best_val, waited, history = None, np.inf, 0, []
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        model.train()
        order = rng.permutation(len(fit_windows))
        total, count = 0.0, 0
        for b in range(0, len(order), batch_size):
            x, y = split_window(fit_windows.get(order[b:b + batch_size]))
            loss = ((model(x) - y) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
        val_loss = float(sensor_errors(model, val_windows).mean())
        history.append({"epoch": epoch, "train_loss": total / count, "val_loss": val_loss,
                        "seconds": time.perf_counter() - start})
        if verbose:
            print(f"    epoch {epoch:2d}  train {total / count:.4f}  val {val_loss:.4f}  "
                  f"({history[-1]['seconds']:.1f} s)")
        if val_loss < best_val - 1e-6:
            best_val, best_state, waited = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model, history
