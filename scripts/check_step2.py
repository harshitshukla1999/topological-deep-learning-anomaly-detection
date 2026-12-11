"""
Step 2 checks: run with   python scripts/check_step2.py
Tests the chronological split and the sliding windows. All must pass before step 3.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import TRAIN_STRIDE, VAL_FRACTION, WINDOW_LEN, build_splits, load_machine  # noqa: E402

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
L = WINDOW_LEN
rng = np.random.default_rng(0)
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


for name in MACHINES:
    d = load_machine(name)
    s = build_splits(d)
    fw, vw, tw = s.fit_windows, s.val_windows, s.test_windows

    print(f"\n=== {name} ===")
    print(f"  training period          : {len(d.train)} steps")
    print(f"  fit / validation         : {len(s.fit)} / {len(s.val)} steps (boundary at {s.boundary})")
    print(f"  fit windows (stride {TRAIN_STRIDE:>2})   : {len(fw)}")
    print(f"  val windows (stride  1)   : {len(vw)}")
    print(f"  test windows (stride 1)  : {len(tw)} (one per test step)")
    print(f"  one batch of 512 windows : {fw.get(np.arange(min(512, len(fw)))).shape}, float32")

    # --- Split ---------------------------------------------------------------------------
    check(len(s.fit) + len(s.val) == len(d.train), "fit + validation = whole training period")
    check(s.boundary == int(round(len(d.train) * (1 - VAL_FRACTION))), "validation is the last 20%")
    check(np.array_equal(s.fit, d.train[:s.boundary]) and np.array_equal(s.val, d.train[s.boundary:]),
          "split keeps time order (fit before validation, nothing shuffled)")

    # --- Fit and validation windows ------------------------------------------------------
    check(fw.series is s.fit and vw.series is s.val, "fit windows use fit data only, val windows val data only")
    check(fw.end[0] == L - 1 and fw.end[-1] == len(s.fit) - 1, "fit windows start at step 99 and reach the last step")
    gaps = np.diff(fw.end)
    check(np.all(gaps[:-1] == TRAIN_STRIDE) and 0 < gaps[-1] <= TRAIN_STRIDE, f"fit windows are {TRAIN_STRIDE} steps apart")
    check(len(vw) == len(s.val) - L + 1, "one validation window per step after the first 99")

    # --- Test windows ----------------------------------------------------------------------
    check(len(tw) == len(d.test) and np.array_equal(tw.end, np.arange(len(d.test))), "every test step gets exactly one window")
    check(np.array_equal(tw.labels, d.test_labels), "test window labels = test labels, in order")
    w0 = tw.get(0)[0]
    check(np.allclose(w0[:-1], d.train[-(L - 1):]) and np.allclose(w0[-1], d.test[0]),
          "first test window = last 99 training steps + first test step")
    k = len(d.test) - 1
    check(np.allclose(tw.get(k)[0], d.test[k - L + 1:k + 1]), "last test window = last 100 test steps")

    # --- Content: random windows match the series exactly ---------------------------------
    ok = True
    for ws, series in [(fw, s.fit), (vw, s.val)]:
        for i in rng.integers(0, len(ws), 20):
            e = ws.end[i]
            ok &= np.allclose(ws.get(i)[0], series[e - L + 1:e + 1])
    for i in rng.integers(L, len(d.test), 20):
        ok &= np.allclose(tw.get(i)[0], d.test[i - L + 1:i + 1])
    check(ok, "60 random windows match the data exactly")

    # --- Batching ----------------------------------------------------------------------------
    total = sum(len(idx) for idx, _ in tw.batches(4096))
    check(total == len(tw), "batches cover every test window exactly once")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
