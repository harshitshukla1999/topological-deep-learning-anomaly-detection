"""
Step 19 - official baseline 1: GDN, Graph Deviation Network (Deng & Hooi, AAAI 2021).

Faithful dense re-implementation of the authors' public code (github.com/d-ailin/GDN), without the
torch_geometric dependency (hard to install on Windows). With 30-38 sensors a dense N x N attention
is cheap and mathematically identical to the sparse message passing of the original.

Model (as in the official models/GDN.py and models/graph_layer.py):
    sensor embeddings v_i (d = 64), learned graph: each sensor's top-k most cosine-similar embeddings
    (self removed, then a self-loop added, exactly as remove_self_loops / add_self_loops)
    h_i = W x_i                       x_i = the last w = 5 values of sensor i, W without bias
    logit(i, j) = LeakyReLU_0.2( a_i.[h_i || v_i] + a_j.[h_j || v_j] ),  softmax over j in N(i) + {i}
    z_i = ReLU( BN( sum_j alpha_ij h_j + bias ) )
    out_i = Linear_d->1( Dropout_0.2( ReLU( BN( z_i * v_i ) ) ) )      = forecast of sensor i at t
Training (official run.sh): Adam lr 1e-3, batch 32, up to 30 epochs, MSE, early stopping on
validation loss with patience 15, training windows with stride 1.

Scoring (official evaluate.py):
    Err_i(t) = |s_i(t) - s_hat_i(t)|
    a_i(t)   = (Err_i(t) - median_i) / (IQR_i + 0.01)
    smoothed = mean of a_i over the current and 3 previous steps
    score(t) = max_i smoothed a_i(t)        (localization: rank sensors by smoothed a_i)
Declared deviations, to fit this project's protocol (README, step 19):
    - median and IQR come from VALIDATION errors; the official code computes them on the test errors
      (unlabelled, but still test data, which this project never uses for any statistic);
    - threshold = 99th percentile of validation scores, like every model here (the official code reports
      the best F1 over thresholds, which uses test labels);
    - input = this project's preprocessing (z-scores, std floor, clip), the same as for every model.
"""

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import WindowSet

WIN = 5               # sliding window (official run.sh: SLIDE_WIN=5)
DIM = 64              # embedding / hidden size (dim=64)
TOPK = 5              # learned neighbours per sensor (topk=5)
BATCH = 32
MAX_EPOCHS = 30
PATIENCE = 15         # early_stop_win = 15
LR = 1e-3
EPS = 1e-2            # epsilon in the official robust normalisation
SMOOTH = 3            # before_num = 3: mean of current + 3 previous steps


class GDN(nn.Module):
    def __init__(self, n_sensors: int, win: int = WIN, dim: int = DIM, topk: int = TOPK):
        super().__init__()
        self.n, self.topk = n_sensors, min(topk, n_sensors)
        self.embedding = nn.Embedding(n_sensors, dim)
        nn.init.kaiming_uniform_(self.embedding.weight, a=math.sqrt(5))
        self.lin = nn.Linear(win, dim, bias=False)
        self.att_i = nn.Parameter(torch.empty(dim))
        self.att_j = nn.Parameter(torch.empty(dim))
        self.att_em_i = nn.Parameter(torch.zeros(dim))
        self.att_em_j = nn.Parameter(torch.zeros(dim))
        self.gnn_bias = nn.Parameter(torch.zeros(dim))
        bound = math.sqrt(6.0 / (1 + dim))                     # glorot, as torch_geometric's inits.glorot
        nn.init.uniform_(self.att_i, -bound, bound)
        nn.init.uniform_(self.att_j, -bound, bound)
        nn.init.xavier_uniform_(self.lin.weight)
        self.bn_gnn = nn.BatchNorm1d(dim)
        self.bn_out = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(0.2)
        self.out = nn.Linear(dim, 1)

    def learned_graph(self) -> torch.Tensor:
        """(N, N) bool: mask[i, j] = j is among i's top-k cosine-similar sensors, or j == i.

        As in the official code, the top-k list INCLUDES the sensor itself (cosine 1 with itself);
        self-loops are then removed and added back once, so each sensor has k - 1 others plus itself.
        """
        w = self.embedding.weight.detach()
        cos = (w @ w.T) / (w.norm(dim=1, keepdim=True) * w.norm(dim=1, keepdim=True).T)
        top = torch.topk(cos, self.topk, dim=1).indices
        mask = torch.zeros(self.n, self.n, dtype=torch.bool)
        mask[torch.arange(self.n).unsqueeze(1), top] = True
        mask.fill_diagonal_(True)                                 # remove_self_loops + add_self_loops
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, N, w) -> forecast (B, N) of the next value of every sensor."""
        b, n, _ = x.shape
        v = self.embedding.weight                                 # (N, d)
        h = self.lin(x)                                           # (B, N, d)
        si = h @ self.att_i + (v @ self.att_em_i)                 # (B, N)  target-side term
        sj = h @ self.att_j + (v @ self.att_em_j)                 # (B, N)  source-side term
        logits = F.leaky_relu(si.unsqueeze(2) + sj.unsqueeze(1), 0.2)   # (B, N_i, N_j)
        mask = self.learned_graph().to(x.device)
        logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
        alpha = torch.softmax(logits, dim=2)
        z = alpha @ h + self.gnn_bias                             # (B, N, d)
        z = F.relu(self.bn_gnn(z.reshape(b * n, -1)).reshape(b, n, -1))
        out = z * v.unsqueeze(0)
        out = F.relu(self.bn_out(out.reshape(b * n, -1)).reshape(b, n, -1))
        return self.out(self.dropout(out)).squeeze(-1)


def split_xy(windows: np.ndarray):
    """(B, w+1, N) windows -> inputs (B, N, w) and targets (B, N)."""
    t = torch.from_numpy(windows)
    return t[:, :-1, :].permute(0, 2, 1).contiguous(), t[:, -1, :]


def predict_errors(model: GDN, ws: WindowSet, batch_size: int = 1024) -> np.ndarray:
    """(K, N) absolute forecast error |s - s_hat| for every window of a split."""
    model.eval()
    out = []
    with torch.no_grad():
        for _, w in ws.batches(batch_size):
            x, y = split_xy(w)
            out.append((model(x) - y).abs().numpy())
    return np.concatenate(out)


def train_gdn(fit_windows: WindowSet, val_windows: WindowSet, seed: int = 0, max_epochs: int = MAX_EPOCHS,
              patience: int = PATIENCE, verbose: bool = False):
    """Trains GDN on fit windows (stride 1); keeps the epoch with the lowest validation MSE."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = GDN(fit_windows.n_sensors)
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.99))
    best, best_state, waited, history = np.inf, None, 0, []
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        model.train()
        order = rng.permutation(len(fit_windows))
        total = 0.0
        for b in range(0, len(order), BATCH):
            idx = order[b:b + BATCH]
            if len(idx) < 2:                                       # BatchNorm needs more than one window
                continue
            x, y = split_xy(fit_windows.get(idx))
            loss = F.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val = float((predict_errors(model, val_windows) ** 2).mean())
        history.append({"epoch": epoch, "train_loss": total / len(order), "val_loss": val,
                        "seconds": time.perf_counter() - start})
        if verbose:
            print(f"    epoch {epoch:2d}  train {total / len(order):.4f}  val {val:.4f}  ({history[-1]['seconds']:.1f} s)")
        if val < best - 1e-7:
            best, best_state, waited = val, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def robust_stats(val_err: np.ndarray):
    """Per-sensor median and IQR of VALIDATION errors (declared deviation: official code uses test errors)."""
    q25, med, q75 = np.percentile(val_err, [25, 50, 75], axis=0)
    return med, np.abs(q75 - q25)


def deviation_scores(err: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    """(K, N) smoothed normalised deviations: official formula, mean over current + SMOOTH previous steps."""
    a = (err - med) / (iqr + EPS)
    c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), axis=0)
    k = np.arange(1, len(a) + 1)
    lo = np.maximum(0, k - SMOOTH - 1)
    return (c[k] - c[lo]) / (k - lo)[:, None]      # first steps average over the steps available
