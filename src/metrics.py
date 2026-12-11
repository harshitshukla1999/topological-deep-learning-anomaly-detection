"""
Step 4 - Metrics: how every model in the project is graded.

Two questions, two groups of metrics.

DETECTION - "did the model flag the right time steps?"
    Input: one anomaly score per test step + the 0/1 test labels.
    - AUPRC (main metric): area under the precision-recall curve. Needs no threshold and stays
      honest when anomalies are rare. A random detector scores about the anomaly ratio
      (0.0946 on machine-1-1), so always compare against that, not against 0.
    - ROC-AUC: chance that a random anomalous step scores above a random normal one (random = 0.5).
    - Precision, recall, F1 at a FIXED threshold chosen on validation data (never on test labels).
    - Point-adjusted F1: the convention in many SMD papers. If ANY step of a true anomaly segment
      is flagged, the WHOLE segment counts as detected. It inflates scores, so it is always
      reported next to the plain (point-wise) F1 and labelled as point-adjusted.

REFERENCE ONLY (never a model result, never a deployable performance number)
    - ref_oracle_best_f1_uses_test_labels: the highest F1 over ALL thresholds, i.e. a threshold
      picked by looking at the test labels. A real system can never do this, because test labels
      do not exist at deployment time. Many papers report it, so it is logged in its own column,
      computed by its own function (reference_metrics), and kept OUT of detection_report.
      Every model is evaluated with the threshold set on validation data (detection_report).
      Why the gap matters: SMD's test period drifts from the training period (machine-3-1: some
      sensors sit ~1.8 std higher while labelled normal), so a validation threshold over-alerts
      on test; an oracle threshold hides that.

LOCALIZATION - "did the model point at the right sensors?"
    Input: one score per sensor per test step + the anomaly events from src/labels.py.
    For each event, a sensor's score is averaged over the event's test_label segment, and sensors
    are ranked. The ranking is compared with the event's labelled sensors.
    - Precision@k: share of the top-k sensors that are labelled.
    - Recall@k: share of the labelled sensors found in the top k.
    - HitRate@P%: the SMD / OmniAnomaly localization metric. For an event with G labelled sensors,
      take the top floor(P% x G) sensors; HitRate = labelled sensors among them / G.
      Reported at 100% and 150%, as in the OmniAnomaly paper.
    All are averaged over events, with and without machine-wide events (see src/labels.py).
"""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

# ---------------------------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------------------------


def _check_inputs(labels: np.ndarray, scores: np.ndarray):
    labels = np.asarray(labels).astype(int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    if labels.shape != scores.shape:
        raise ValueError(f"labels {labels.shape} and scores {scores.shape} differ in length")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinite values")
    if labels.min() == labels.max():
        raise ValueError("labels contain only one class; AUPRC/ROC-AUC are undefined")
    return labels, scores


def auprc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve (average precision). Higher scores = more anomalous."""
    labels, scores = _check_inputs(labels, scores)
    return float(average_precision_score(labels, scores))


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve. 0.5 = random ranking, 1.0 = perfect ranking."""
    labels, scores = _check_inputs(labels, scores)
    return float(roc_auc_score(labels, scores))


def precision_recall_f1(labels: np.ndarray, predictions: np.ndarray) -> dict:
    """Point-wise precision, recall and F1 for 0/1 predictions."""
    y = np.asarray(labels).astype(bool).ravel()
    p = np.asarray(predictions).astype(bool).ravel()
    tp = int(np.sum(y & p))
    fp = int(np.sum(~y & p))
    fn = int(np.sum(y & ~p))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def point_adjust(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Point adjustment: if any step of a true anomaly segment is predicted, predict the whole segment."""
    y = np.asarray(labels).astype(int).ravel()
    adjusted = np.asarray(predictions).astype(bool).ravel().copy()
    padded = np.concatenate([[0], y, [0]])
    change = np.diff(padded)
    for start, stop in zip(np.where(change == 1)[0], np.where(change == -1)[0]):
        if adjusted[start:stop].any():
            adjusted[start:stop] = True
    return adjusted


def best_f1_oracle(labels: np.ndarray, scores: np.ndarray) -> float:
    """Highest point-wise F1 over all thresholds.

    Uses the TEST LABELS to pick the threshold: a reference figure for comparison with published
    work only. Never a model result, never used to set or tune any threshold in this project.
    """
    labels, scores = _check_inputs(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0)
    return float(f1.max())


def threshold_from_validation(validation_scores: np.ndarray, quantile: float = 0.99) -> float:
    """Alert threshold = a high quantile of the scores on (unlabelled, mostly normal) validation data."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1")
    return float(np.quantile(np.asarray(validation_scores, dtype=float), quantile))


def detection_report(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """All detection metrics for one model on one machine, with the threshold fixed beforehand.

    `threshold` must come from validation data (threshold_from_validation). Test labels are used
    here only to grade predictions already made with that threshold. No oracle figure is included.
    """
    labels, scores = _check_inputs(labels, scores)
    predictions = scores > threshold
    plain = precision_recall_f1(labels, predictions)
    adjusted = precision_recall_f1(labels, point_adjust(labels, predictions))
    return {
        "auprc": auprc(labels, scores),
        "roc_auc": roc_auc(labels, scores),
        "anomaly_ratio": float(labels.mean()),      # = AUPRC of a random detector
        "threshold": float(threshold),
        "alert_ratio": float(predictions.mean()),
        "precision": plain["precision"],
        "recall": plain["recall"],
        "f1": plain["f1"],
        "pa_precision": adjusted["precision"],
        "pa_recall": adjusted["recall"],
        "pa_f1": adjusted["f1"],
    }


REFERENCE_COLUMN = "ref_oracle_best_f1_uses_test_labels"


def reference_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Reference-only figures, kept apart from detection_report. Column names say they use test labels."""
    return {REFERENCE_COLUMN: best_f1_oracle(labels, scores)}


# ---------------------------------------------------------------------------------------------
# Localization
# ---------------------------------------------------------------------------------------------


def rank_sensors(sensor_scores: np.ndarray, start: int, end: int) -> np.ndarray:
    """Sensors ordered from most to least anomalous, using the mean score over steps start..end (inclusive)."""
    mean_scores = np.asarray(sensor_scores, dtype=float)[start:end + 1].mean(axis=0)
    return np.argsort(-mean_scores, kind="stable")


def precision_at_k(ranking: np.ndarray, truth: list, k: int) -> float:
    """Share of the top-k ranked sensors that are labelled as involved."""
    return len(set(ranking[:k].tolist()) & set(truth)) / k


def recall_at_k(ranking: np.ndarray, truth: list, k: int) -> float:
    """Share of the labelled sensors that appear in the top k."""
    return len(set(ranking[:k].tolist()) & set(truth)) / len(truth)


def hit_rate(ranking: np.ndarray, truth: list, percent: float) -> float:
    """HitRate@P% (OmniAnomaly): top floor(P% x G) sensors, share of the G labelled ones among them."""
    g = len(truth)
    top = max(1, int(np.floor(percent / 100 * g)))
    return len(set(ranking[:top].tolist()) & set(truth)) / g


def localization_report(sensor_scores: np.ndarray, events: list, ks=(1, 3, 5),
                        percents=(100, 150), include_machine_wide: bool = True) -> dict:
    """Localization metrics averaged over events.

    sensor_scores: (T_test, N) per-sensor anomaly scores, higher = more anomalous.
    events: AnomalyEvent list from src.labels.load_events (uses .segment and .dims).
    """
    sensor_scores = np.asarray(sensor_scores, dtype=float)
    used = [ev for ev in events if ev.segment is not None and ev.dims
            and (include_machine_wide or not ev.machine_wide)]
    if not used:
        raise ValueError("no events to evaluate")
    rows = []
    for ev in used:
        ranking = rank_sensors(sensor_scores, ev.segment[0], ev.segment[1])
        row = {f"p@{k}": precision_at_k(ranking, ev.dims, k) for k in ks}
        row.update({f"r@{k}": recall_at_k(ranking, ev.dims, k) for k in ks})
        row.update({f"hit@{p}%": hit_rate(ranking, ev.dims, p) for p in percents})
        rows.append(row)
    report = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    report["n_events"] = len(used)
    return report
