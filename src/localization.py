"""
Step 20 - localization analysis: per-event results instead of one average per machine.

Uses exactly the step 4 definitions (src/metrics.py: rank_sensors, hit_rate, precision_at_k) on the
SAVED sensor scores of steps 5, 12, 14, 16 and 19. Nothing is trained or tuned here.

Status of this step, stated plainly: it is a descriptive, post-hoc analysis. The models and the
aggregate localization results were fixed and seen before it was written, so its statistics describe
those results in more detail; they are not new pre-declared tests.
"""

import numpy as np
from scipy.stats import wilcoxon

from src.metrics import hit_rate, precision_at_k, rank_sensors

BOOTSTRAP = 10_000
BOOT_SEED = 0


def used_events(events: list) -> list:
    """The events localization is graded on (same filter as metrics.localization_report)."""
    return [ev for ev in events if ev.segment is not None and ev.dims]


def per_event(sensor_scores: np.ndarray, events: list) -> list:
    """One dict per graded event: hit@100%, hit@150%, p@1, p@3 for these sensor scores."""
    rows = []
    for ev in used_events(events):
        ranking = rank_sensors(sensor_scores, ev.segment[0], ev.segment[1])
        rows.append({"hit@100%": hit_rate(ranking, ev.dims, 100), "hit@150%": hit_rate(ranking, ev.dims, 150),
                     "p@1": precision_at_k(ranking, ev.dims, 1), "p@3": precision_at_k(ranking, ev.dims, 3)})
    return rows


def paired_comparison(a: np.ndarray, b: np.ndarray) -> dict:
    """Event-by-event comparison of two models' scores (a - b): counts, mean, bootstrap CI, Wilcoxon p."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = a - b
    rng = np.random.default_rng(BOOT_SEED)
    boots = diff[rng.integers(0, len(diff), size=(BOOTSTRAP, len(diff)))].mean(axis=1)
    nonzero = diff[np.abs(diff) > 1e-12]
    p = float(wilcoxon(nonzero).pvalue) if len(nonzero) >= 6 else float("nan")
    return {"n_events": len(diff), "wins": int((diff > 1e-12).sum()), "ties": int((np.abs(diff) <= 1e-12).sum()),
            "losses": int((diff < -1e-12).sum()), "mean_diff": float(diff.mean()),
            "ci_low": float(np.percentile(boots, 2.5)), "ci_high": float(np.percentile(boots, 97.5)),
            "wilcoxon_p": p}
