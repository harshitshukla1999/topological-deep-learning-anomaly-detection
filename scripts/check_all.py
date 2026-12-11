"""
Final audit: runs every check script (steps 1 to 22) in order and prints one summary.

    python scripts/check_all.py               # all checks (about 15-20 minutes: steps 11 and 13 train once)
    python scripts/check_all.py --quick       # skips the two checks that train a model (11 and 13)

It only CHECKS: it re-runs no experiment and writes no files. To reproduce everything from scratch,
run the experiments in the order listed in README.md (several hours), then this audit.
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUICK = "--quick" in sys.argv
TRAINS = {11, 13}

results = []
steps = sorted(int(p.stem.replace("check_step", "")) for p in (ROOT / "scripts").glob("check_step*.py"))
for n in steps:
    if QUICK and n in TRAINS:
        results.append((n, "SKIPPED (trains a model; run without --quick)", 0.0))
        continue
    print(f"--- step {n:2d} ...", flush=True)
    start = time.perf_counter()
    # Windows gives piped output the old cp1252 encoding, which cannot print characters such as the
    # "Δ" in check_step3's table; force UTF-8 so a check never fails just because of how it is printed.
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / f"check_step{n}.py")], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    out = proc.stdout + proc.stderr
    if "ALL CHECKS PASSED" in out and proc.returncode == 0:
        status = "PASSED"
    else:
        fails = [line.strip() for line in out.splitlines() if "[FAIL]" in line or "Error" in line]
        status = "FAILED: " + (fails[0] if fails else f"exit code {proc.returncode}")
    results.append((n, status, time.perf_counter() - start))

print("\n=== Final audit ===")
for n, status, sec in results:
    print(f"  step {n:2d}  {status:<70} {sec:6.1f} s")
failed = [n for n, s, _ in results if s.startswith("FAILED")]
print(f"\n{len([r for r in results if r[1] == 'PASSED'])} passed, {len(failed)} failed, "
      f"{len([r for r in results if r[1].startswith('SKIPPED')])} skipped")
print("ALL STEPS PASSED" if not failed else f"FAILED STEPS: {failed} - run each with python scripts/check_stepN.py for details")
sys.exit(1 if failed else 0)