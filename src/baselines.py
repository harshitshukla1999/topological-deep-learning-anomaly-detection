"""
Step 5 - Classical baselines: Isolation Forest and PCA reconstruction.

They answer "is deep learning needed at all?" and they test the whole pipeline (steps 1-4):
if they cannot beat random scores, something upstream is broken.

Both follow the same protocol as every later model:
    fit        -> learn "normal" on the fit split (first 80% of training data)
    validation -> score the validation split, set the alert threshold there
    test       -> score every test step once; labels are only used afterwards, for metrics

Isolation Forest (detection only)
    Each window is summarised per sensor by mean, std, min, max and last value (5 x N features).
    The forest isolates unusual windows with few random splits; fewer splits = more anomalous.
    It gives one score per window, so it cannot rank sensors.

PCA reconstruction (detection + localization)
    PCA learns the main directions of normal sensor behaviour on the fit split, keeping enough
    components to explain 95% of the variance. Each time step is projected onto them and rebuilt.
    Per-sensor squared error = how badly that sensor fits the normal pattern -> localization.
    Sum over sensors = detection score. It scores single time steps, so it ignores time order.
"""

import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from src.data import WindowSet

# ---------------------------------------------------------------------------------------------
# Isolation Forest on window statistics
# ---------------------------------------------------------------------------------------------


def window_features(ws: WindowSet, batch_size: int = 2048) -> np.ndarray:
    """(K, 5N) features per window: mean, std, min, max and last value of every sensor."""
    parts = []
    for _, w in ws.batches(batch_size):                       # w: (B, L, N)
        parts.append(np.concatenate([w.mean(1), w.std(1), w.min(1), w.max(1), w[:, -1]], axis=1))
    return np.concatenate(parts, axis=0)


class IsolationForestBaseline:
    name = "isolation_forest"
    gives_sensor_scores = False

    def __init__(self, n_estimators: int = 200, seed: int = 0):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)

    def fit(self, fit_windows: WindowSet):
        self.model.fit(window_features(fit_windows))
        return self

    def score(self, windows: WindowSet) -> np.ndarray:
        """One score per window; higher = more anomalous (sklearn's score_samples is negated)."""
        return -self.model.score_samples(window_features(windows))


# ---------------------------------------------------------------------------------------------
# PCA reconstruction
# ---------------------------------------------------------------------------------------------


class PCABaseline:
    name = "pca"
    gives_sensor_scores = True

    def __init__(self, variance: float = 0.95):
        self.model = PCA(n_components=variance, svd_solver="full")

    def fit(self, fit_series: np.ndarray):
        self.model.fit(fit_series)
        return self

    @property
    def n_components(self) -> int:
        return int(self.model.n_components_)

    def sensor_scores(self, series: np.ndarray) -> np.ndarray:
        """(T, N) squared reconstruction error per sensor and time step."""
        rebuilt = self.model.inverse_transform(self.model.transform(series))
        return (series - rebuilt) ** 2

    def score(self, series: np.ndarray) -> np.ndarray:
        """(T,) detection score: total reconstruction error over all sensors."""
        return self.sensor_scores(series).sum(axis=1)


class Timer:
    """Measures wall-clock seconds for a block: `with Timer() as t: ...; t.seconds`."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
