"""
Step 21 - robustness: how do the trained models behave when the TEST data is degraded?

Fixed before any perturbed result was seen:
    conditions   noise 0.25, noise 0.5   Gaussian noise added to every test value (z-score units;
                                         0.5 = half of each sensor's training standard deviation)
                 missing 10%, missing 25% that share of sensors dead for the whole test period,
                                          imputed at their training mean (0 in z-score units)
    calibration  stays CLEAN: thresholds and normalisation are the ones set on clean validation data,
                 as in deployment (calibrated once, then faced with worse data)
    models       Branch A, Branch B, fusion (frozen rule), GDN, PCA; seed 0 of each trained model,
                 re-scored from its SAVED weights - nothing is retrained
    randomness   one fixed random draw per (machine, condition), shared by all models
Training context placed before the first test windows stays clean (it is past, known data).
"""

import numpy as np
import torch

from src import gdn as G
from src.branch_a import TemporalGNN, normalized_adjacency, sensor_errors
from src.branch_b import SimplicialNet, edge_errors, laplacian_tensors, precompute_signals
from src.data import make_test_windows

CONDITIONS = [("noise", 0.25), ("noise", 0.5), ("missing", 0.10), ("missing", 0.25)]
MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]


def condition_name(kind: str, level: float) -> str:
    return f"{kind} {level:g}" if kind == "noise" else f"missing {round(100 * level)}%"


def perturb(test: np.ndarray, kind: str, level: float, machine: str):
    """(perturbed copy of test, indices of dead sensors). Deterministic per (machine, condition)."""
    seed = 1000 * MACHINES.index(machine) + 10 * [c[0] for c in CONDITIONS].index(kind) + int(round(100 * level))
    rng = np.random.default_rng(seed)
    out = test.astype(np.float64).copy()
    dead = np.array([], dtype=np.int64)
    if kind == "noise":
        out += level * rng.normal(size=out.shape)
    elif kind == "missing":
        k = max(1, int(round(level * test.shape[1])))
        dead = np.sort(rng.choice(test.shape[1], size=k, replace=False))
        out[:, dead] = 0.0
    else:
        raise ValueError(kind)
    return out, dead


def incidence(c) -> np.ndarray:
    m = np.zeros((c.n_edges, c.graph.n_nodes), dtype=np.float32)
    for j, (a, b) in enumerate(c.graph.edges):
        m[j, a] = m[j, b] = 1.0
    return m / m.sum(axis=0)


def score_branch_a(d, c, state_path, scale, test):
    """(T,) detection and (T, N) sensor scores of a saved Branch A model on a test series."""
    model = TemporalGNN(normalized_adjacency(c.graph))
    model.load_state_dict(torch.load(state_path))
    norm = sensor_errors(model, make_test_windows(d.train, test, d.test_labels, 101)) / scale
    return norm.mean(axis=1), norm


def score_branch_b(d, c, fit_sig, state_path, scale, groups, test):
    """(T,) detection and (T, N) sensor scores of a saved Branch B model on a test series."""
    L_down, L_up = laplacian_tensors(c)
    model = SimplicialNet(L_down, L_up, torch.tensor(fit_sig.mean(0)))
    model.load_state_dict(torch.load(state_path))
    sig = precompute_signals(make_test_windows(d.train, test, d.test_labels, 100), c)
    norm = edge_errors(model, sig, groups) / scale
    return norm.mean(axis=1), norm @ incidence(c)


def score_gdn(d, state_path, med, iqr, test):
    """(T,) detection and (T, N) sensor scores of a saved GDN model on a test series."""
    model = G.GDN(d.n_sensors)
    model.load_state_dict(torch.load(state_path))
    dev = G.deviation_scores(G.predict_errors(model, make_test_windows(d.train, test, d.test_labels, G.WIN + 1)), med, iqr)
    return dev.max(axis=1), dev


def score_pca(pca, test):
    s = pca.sensor_scores(test)
    return s.sum(axis=1), s
