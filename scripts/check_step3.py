"""
Step 3 checks: run with   python scripts/check_step3.py
Tests the interpretation labels against test_label on every machine.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import DEFAULT_ROOT, load_machine  # noqa: E402
from src.labels import (event_of_step, label_segments, load_events,  # noqa: E402
                        read_interpretation_file)

MACHINES = ["machine-1-1", "machine-1-2", "machine-2-1", "machine-3-1"]
all_ok = True


def check(condition: bool, message: str):
    global all_ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    all_ok = all_ok and bool(condition)


for name in MACHINES:
    d = load_machine(name)
    rows = read_interpretation_file(DEFAULT_ROOT / "interpretation_label" / f"{name}.txt")
    events = load_events(d)
    segments = label_segments(d.test_labels)

    print(f"\n=== {name} ({d.n_sensors} kept sensors) ===")
    print(f"  {'#':>2} {'interpretation':>13} {'test_label':>13} {'Δstart':>6} {'Δend':>5} "
          f"{'sensors':>7} {'dropped':>7}  note")
    for ev in events:
        seg = ev.segment
        ds = ev.start - seg[0] if seg else None
        de = ev.end - seg[1] if seg else None
        note = "machine-wide" if ev.machine_wide else ""
        print(f"  {ev.index:>2} {ev.start:>6}-{ev.end:<6} {seg[0]:>6}-{seg[1]:<6} {ds:>6} {de:>5} "
              f"{ev.n_dims:>7} {len(ev.dropped_dims):>7}  {note}")

    # 1-based or 0-based? Count listed sensors that we dropped under each reading.
    raw = sorted({v for _, _, dims in rows for v in dims})
    dropped = set(d.dropped_channels.tolist())
    hits_1based = sum(v - 1 in dropped for _, _, dims in rows for v in dims)
    hits_0based = sum(v in dropped for _, _, dims in rows for v in dims)
    print(f"  listed sensors that we dropped: {hits_1based} if 1-based, {hits_0based} if 0-based")

    check(min(raw) >= 1 and max(raw) <= 38, "all sensor numbers are between 1 and 38 (no 0, so 1-based)")
    check(hits_1based <= hits_0based, "1-based reading fits the dropped channels at least as well")
    check(all(ev.segment is not None for ev in events), "every interpretation event overlaps a test_label segment")
    check(len(events) == len(segments) and len({ev.segment for ev in events}) == len(segments),
          f"one event per test_label segment ({len(events)} events, {len(segments)} segments)")
    check(all(abs(ev.start - ev.segment[0]) <= 1 for ev in events), "event starts match segment starts (within 1 step)")
    agree = [ev.agrees_with_test_label for ev in events]
    for ev in events:
        if not ev.agrees_with_test_label:
            print(f"  note: event {ev.index} range {ev.start}-{ev.last_step} differs from test_label "
                  f"{ev.segment[0]}-{ev.segment[1]} (test_label is used for detection)")
    check(sum(agree) >= len(events) - 1, f"exclusive-end reading matches test_label exactly on {sum(agree)}/{len(events)} events")
    check(all(ev.n_dims > 0 for ev in events), "every event keeps at least one rankable sensor")
    owner = event_of_step(events, len(d.test))
    check(int((owner >= 0).sum()) == int(d.test_labels.sum()), "every anomalous test step belongs to exactly one event")
    check(np.all(d.test_labels[owner >= 0] == 1), "no normal test step is assigned to an event")

print("\nALL CHECKS PASSED" if all_ok else "\nSOME CHECKS FAILED")
