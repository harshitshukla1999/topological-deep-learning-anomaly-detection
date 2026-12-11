"""
Results logging: every run of every model is appended as one row to results/runs.csv.

Rule for the report and slides: every number shown must come from this file, never typed by hand.
Re-running an experiment replaces its earlier rows (same experiment, machine, model and seed),
so the file never holds stale duplicates.
"""

import csv
from datetime import datetime
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"
KEY = ("experiment", "machine", "model", "seed")


def log_run(row: dict, path: Path = RUNS_CSV) -> None:
    """Appends (or replaces) one run. Values are rounded to 6 decimals; columns grow as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           **{k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}}
    rows = []
    if path.exists():
        with path.open(newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if tuple(str(r.get(k)) for k in KEY) != tuple(str(row.get(k)) for k in KEY)]
    rows.append({k: str(v) for k, v in row.items()})
    columns = []
    for r in rows:
        columns += [c for c in r if c not in columns]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_runs(path: Path = RUNS_CSV) -> list:
    """All logged runs as a list of dicts (strings)."""
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))
