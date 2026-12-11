"""
Step 19 - official baseline 2: HLSAD, Hodge Laplacian-based Simplicial Anomaly Detection
(Frantzen & Schaub, KDD 2025). The published method closest to this project's idea.

HLSAD (as in the paper): for each snapshot of a time-evolving simplicial complex, compute the Hodge
Laplacians, keep the top l singular values of each, concatenate them into a spectrum vector and
normalise it (l2). Compare the current spectrum with the "typical" spectrum of a short and a long
window of previous snapshots: typical = leading left singular vector of the context matrix whose
columns are the previous normalised spectra; Z_s = 1 - |sigma(t) . typical_short|, same for the long
window, score Z(t) = max(Z_s, Z_l). Windows w_s = 5, w_l = 10 (the paper's defaults, w_l = 2 w_s).
No training; deterministic (one run per machine).

The paper does not say how to turn multivariate sensor series into complexes. Declared choices
(README, step 19), all decided on the FIT split or fixed in advance:
    snapshot at step t   = the 100-step window ending at t (same window length as Branch B)
    edges                = sensor pairs with |Pearson correlation| >= theta in that window
    theta                = set on the FIT split so that snapshots have, on average, as many edges as
                           this project's k = 3 graph (so both complexes are equally dense)
    triangles            = clique lifting (the paper's own lifting for graph data)
    Laplacians           = L0, L1_down, L1_up, L2_down with this project's signed boundary matrices,
                           top l = 10 values each -> 40 features (the paper's 'hybrid' size is 40)
    context snapshots    = the windows ending at t - 100, t - 200, ... (non-overlapping with the
                           current one); consecutive per-step windows overlap by 99%, so comparing
                           with them would hide every gradual change
Localization: HLSAD scores the whole complex, not sensors, so it gives no sensor ranking.
"""

import numpy as np

from src.complex import SensorGraph, boundary_matrices, find_triangles

WINDOW = 100         # snapshot window length (same as WINDOW_LEN for Branch B)
TOP_L = 10           # singular values kept per Laplacian
W_SHORT = 5          # short context window (snapshots)
W_LONG = 10          # long context window (snapshots)
SPACING = WINDOW     # context snapshots are one full window apart (non-overlapping)
HISTORY = W_LONG * SPACING + WINDOW - 1     # past steps needed before the first scored step


def window_abs_corr(series: np.ndarray, ends: np.ndarray, batch: int = 2048) -> np.ndarray:
    """(K, N, N) |Pearson correlation| of the WINDOW-step windows ending at `ends` (flat sensors -> 0)."""
    out = np.empty((len(ends), series.shape[1], series.shape[1]), dtype=np.float32)
    offsets = np.arange(WINDOW - 1, -1, -1)
    for b in range(0, len(ends), batch):
        w = series[ends[b:b + batch, None] - offsets[None, :]].astype(np.float64)    # (B, L, N)
        w = w - w.mean(axis=1, keepdims=True)
        sd = np.sqrt((w ** 2).mean(axis=1))                                          # (B, N)
        z = np.divide(w, sd[:, None, :], out=np.zeros_like(w), where=sd[:, None, :] > 1e-12)
        c = np.abs(np.einsum("bln,blm->bnm", z, z) / WINDOW)
        idx = np.arange(c.shape[1])
        c[:, idx, idx] = 0.0
        out[b:b + batch] = np.clip(c, 0.0, 1.0)
    return out


def choose_theta(fit: np.ndarray, target_edges: int, stride: int = 10) -> float:
    """theta on the FIT split: mean number of pairs with |r| >= theta per window = target_edges."""
    ends = np.arange(WINDOW - 1, len(fit), stride)
    c = window_abs_corr(fit, ends)
    iu = np.triu_indices(fit.shape[1], 1)
    values = c[:, iu[0], iu[1]].ravel()
    share = target_edges / len(iu[0])
    return float(np.quantile(values, 1.0 - share))


def _top(values: np.ndarray, l: int = TOP_L) -> np.ndarray:
    v = np.sort(np.clip(values, 0.0, None))[::-1][:l]
    return np.pad(v, (0, l - len(v)))                     # the paper pads with zeros


def snapshot_spectrum(abs_corr: np.ndarray, theta: float) -> np.ndarray:
    """Normalised 4 x TOP_L spectrum vector of the clique complex of one snapshot.

    L0 = B1 B1^T and L1_down = B1^T B1 share their non-zero eigenvalues, as do L1_up = B2 B2^T and
    L2_down = B2^T B2; each is still listed, as in HLSAD's concatenation over all Laplacians.
    """
    n = abs_corr.shape[0]
    i, j = np.where(np.triu(abs_corr >= theta, 1))
    edges = np.stack([i, j], axis=1).astype(np.int64)
    if len(edges) == 0:
        return np.zeros(4 * TOP_L)
    g = SensorGraph(n_nodes=n, k=0, min_abs_corr=theta, edges=edges, weight=abs_corr[i, j],
                    sign=np.ones(len(edges), dtype=np.int64), correlation=abs_corr)
    B1, B2 = boundary_matrices(g, find_triangles(g))
    s1 = np.linalg.eigvalsh((B1 @ B1.T).astype(float))                     # spectrum of L0 (= L1_down)
    s2 = (np.linalg.svd(B2.astype(float), compute_uv=False) ** 2) if B2.shape[1] else np.zeros(0)
    vec = np.concatenate([_top(s1), _top(s1), _top(s2), _top(s2)])          # L0, L1_down, L1_up, L2_down
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def spectra(series: np.ndarray, ends: np.ndarray, theta: float) -> np.ndarray:
    """(K, 4 * TOP_L) normalised spectra of the snapshots ending at `ends`."""
    out = np.empty((len(ends), 4 * TOP_L))
    for b in range(0, len(ends), 2048):
        corr = window_abs_corr(series, ends[b:b + 2048])
        for k in range(len(corr)):
            out[b + k] = snapshot_spectrum(corr[k], theta)
    return out


def _typical(context: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Leading left singular vector of the context matrix (columns = spectra), sign toward `current`."""
    u = np.linalg.svd(context, full_matrices=False)[0][:, 0]
    return u if u @ current >= 0 else -u


def hlsad_scores(series: np.ndarray, first: int, theta: float):
    """HLSAD scores for every step from `first` to the end of `series`.

    series[first - HISTORY:] must exist (the past is known: training data before validation / test).
    Returns (scores (K,), spectra of the scored steps (K, 40)).
    """
    if first < HISTORY:
        raise ValueError(f"need {HISTORY} past steps before the first scored step, got {first}")
    all_ends = np.arange(first - W_LONG * SPACING, len(series))
    spec = spectra(series, all_ends, theta)
    base = W_LONG * SPACING                      # spec index of the first scored step
    scores = np.empty(len(series) - first)
    for k in range(len(scores)):
        t = base + k
        cur = spec[t]
        z = []
        for w in (W_SHORT, W_LONG):
            ctx = spec[t - SPACING * np.arange(1, w + 1)].T          # columns = previous snapshots
            z.append(1.0 - abs(cur @ _typical(ctx, cur)))
        scores[k] = min(max(max(z), 0.0), 1.0)          # clip float noise (e.g. -1e-16) to the paper's [0, 1]
    return scores, spec[base:]
