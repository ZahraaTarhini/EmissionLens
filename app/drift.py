import threading
from collections import deque

import pandas as pd

from common.config import DRIFT_EVERY, DRIFT_WINDOW, FEATURES
from common.profile import drift_scores


class DriftMonitor:
    """Last 500 predictions; recompute every 100; reset on model change."""

    def __init__(self, window: int = DRIFT_WINDOW, every: int = DRIFT_EVERY):
        self.window, self.every = window, every
        self.profile: dict | None = None
        self.rows: deque = deque(maxlen=window)
        self.since = 0
        self.scores: dict[str, float] = {}
        self.value = 0.0
        self._lock = threading.Lock()

    def reset(self, profile: dict | None) -> None:
        with self._lock:
            self.profile, self.rows, self.since = profile, deque(maxlen=self.window), 0
            self.scores, self.value = {}, 0.0

    def add(self, row: dict) -> float | None:
        """Returns the new drift value when it was recomputed, else None."""
        with self._lock:
            if self.profile is None:
                return None
            self.rows.append({f: row[f] for f in FEATURES})
            self.since += 1
            if self.since < self.every:
                return None
            self.since = 0
            self.scores = drift_scores(self.profile, pd.DataFrame(list(self.rows)))
            self.value = max(self.scores.values())
            return self.value
