"""
Step 9 checks: run with   python scripts/check_step9.py
Tests the edge signals (correlation and lead-lag per window) on hand-made cases with known
answers, against numpy on real windows, and for speed on a full test set. Writes no files.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.complex import build_complex, edge_signal_batches, edge_signals  # noqa: E402
from src.data import build_splits, load_machine  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
rng = np.random.default_rng(0)
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


# ============================================================================================
print("\n=== Hand-made cases (one window of 100 steps) ===")
L = 100
noise = rng.standard_normal(L + 1)
a = noise[1:]                       # sensor 0
follower = noise[:-1]               # sensor 1 = sensor 0 one step LATER: follower[t+1] = a[t]
w = np.stack([a, follower, a, -a, np.ones(L)], axis=1)[None]   # sensors 0..4
edges = np.array([[0, 1], [0, 2], [0, 3], [0, 4]])
sig = edge_signals(w, edges)[0]     # rows: edges, cols: [correlation, lead-lag]
print(f"  edge (0,1) follower : corr {sig[0, 0]:+.3f}  lead {sig[0, 1]:+.3f}")
print(f"  edge (0,2) identical: corr {sig[1, 0]:+.3f}  lead {sig[1, 1]:+.3f}")
print(f"  edge (0,3) mirror   : corr {sig[2, 0]:+.3f}  lead {sig[2, 1]:+.3f}")
check(sig[0, 1] > 0.4, "sensor 1 copies sensor 0 one step later -> lead-lag clearly positive (0 leads)")
check(abs(sig[0, 0]) < 0.3, "...while plain correlation stays near 0 (white noise vs its own shift)")
check(abs(sig[1, 0] - 1) < 1e-6 and abs(sig[1, 1]) < 1e-6, "identical sensors -> correlation 1, lead-lag 0")
check(abs(sig[2, 0] + 1) < 1e-6, "mirror-image sensor -> correlation -1")
check(np.all(sig[3] == 0) and np.isfinite(sig).all(), "flat sensor -> both signals 0, no NaN")
flipped = edge_signals(w, np.array([[1, 0]]))[0, 0]
check(abs(flipped[0] - sig[0, 0]) < 1e-6 and abs(flipped[1] + sig[0, 1]) < 1e-6,
      "reversing the edge keeps correlation and flips the sign of lead-lag")

# ============================================================================================
for name in MACHINES:
    d = load_machine(name)
    s = build_splits(d)
    c = build_complex(s.fit)
    E = c.n_edges
    print(f"\n=== {name} ({E} edges) ===")

    idx = rng.integers(0, len(s.test_windows), 5)
    wins = s.test_windows.get(idx)
    sig = edge_signals(wins, c.graph.edges)
    ok = True
    for b in range(len(idx)):
        with np.errstate(invalid="ignore", divide="ignore"):   # numpy's reference divides by 0 on flat sensors
            ref = np.nan_to_num(np.corrcoef(wins[b].astype(np.float64), rowvar=False))
        ok &= np.allclose(sig[b, :, 0], ref[c.graph.edges[:, 0], c.graph.edges[:, 1]], atol=1e-5)
    check(ok, "correlation matches numpy's corrcoef on 5 random test windows")
    check(sig.shape == (5, E, 2) and sig.dtype == np.float32, f"output shape (windows, {E} edges, 2 signals), float32")

    start = time.perf_counter()
    count, lo, hi, finite = 0, np.inf, -np.inf, True
    normal_sum, normal_n, anom_sum, anom_n = 0.0, 0, 0.0, 0
    profile = np.concatenate([e for _, e in edge_signal_batches(s.fit_windows, c.graph.edges)]).mean(0)
    for widx, e in edge_signal_batches(s.test_windows, c.graph.edges, batch_size=1024):
        count += len(widx)
        lo, hi = min(lo, e.min()), max(hi, e.max())
        finite &= bool(np.isfinite(e).all())
        dev = np.abs(e[:, :, 0] - profile[:, 0]).mean(1)       # how far correlations moved from normal
        lab = s.test_windows.labels[widx] == 1
        normal_sum += dev[~lab].sum(); normal_n += (~lab).sum()
        anom_sum += dev[lab].sum(); anom_n += lab.sum()
    seconds = time.perf_counter() - start
    print(f"  all {count} test windows in {seconds:.1f} s ({1000 * seconds / count:.2f} ms per window)")
    print(f"  info: mean shift of edge correlations from normal: normal windows {normal_sum / normal_n:.3f}, "
          f"anomalous windows {anom_sum / anom_n:.3f}")
    check(count == len(d.test) and finite, "every test window processed, no NaN")
    check(lo >= -1 and hi <= 1, f"all values within [-1, 1] (min {lo:.3f}, max {hi:.3f})")
    check(1000 * seconds / count < 5, "fast enough: under 5 ms per window")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
