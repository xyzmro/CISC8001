"""Split-conformal calibration of the alarm thresholds.

Only successful (nominal) rollouts are used, exactly as the proposal requires:
no failure data is ever collected for calibration.  Two levels are supported

``step``      threshold on the per-step score distribution -> distribution-free
              bound on the *per-step* false-alarm rate
``episode``   threshold on the distribution of episode-level statistics
              ``max_t s_t`` -> bound on the *episode-level* false-alarm rate

The finite-sample correction uses ``ceil((n + 1) * (1 - alpha)) / n`` as the
quantile level, the standard split-conformal choice.
"""

from typing import Dict, List, Optional

import numpy as np


def conformal_quantile_level(n: int, alpha: float) -> float:
    """Split-conformal quantile level for ``n`` calibration samples."""
    if n <= 0:
        raise ValueError("need at least one calibration sample")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    return float(level)  # > 1 means the finite-sample threshold must be +infinity


class SplitConformal:
    """Threshold calibration for a set of scalar score streams."""

    def __init__(self, alpha: float = 0.1, level: str = "step"):
        self.alpha = float(alpha)
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie strictly between zero and one")
        self.level = level if level in ("step", "episode", "both") else "step"
        self.thresholds: Dict[str, Dict[str, float]] = {}

    # ------------------------------------------------------------------- fit
    def fit(self, nominal_scores: Dict[str, List[np.ndarray]]) -> "SplitConformal":
        """``nominal_scores``: signal name -> list of per-step score arrays."""
        for name, streams in nominal_scores.items():
            streams = [np.asarray(s, dtype=np.float64).ravel() for s in streams]
            if not streams or any(not s.size or not np.isfinite(s).all() for s in streams):
                raise ValueError("calibration requires nonempty, finite score streams")
            pooled = np.concatenate(streams)
            per_episode = np.array([s.max() for s in streams])
            entry = {}
            if self.level in ("step", "both"):
                entry["step"] = self._quantile(pooled)
            if self.level in ("episode", "both"):
                entry["episode"] = self._quantile(per_episode)
            self.thresholds[name] = entry
        return self

    def _quantile(self, scores: np.ndarray) -> float:
        scores = np.sort(np.asarray(scores, dtype=np.float64))
        if not scores.size or not np.isfinite(scores).all():
            raise ValueError("calibration scores must be nonempty and finite")
        rank = int(np.ceil((scores.size + 1) * (1.0 - self.alpha)))
        return float("inf") if rank > scores.size else float(scores[rank - 1])

    # ---------------------------------------------------------------- alarms
    def threshold(self, name: str, level: Optional[str] = None) -> float:
        level = level or ("episode" if self.level == "episode" else "step")
        entry = self.thresholds[name]
        return float(entry.get(level, entry.get("step")))

    def alarm_step(
        self,
        name: str,
        scores: np.ndarray,
        level: Optional[str] = None,
        window: int = 1,
    ) -> Optional[int]:
        """First step at which the (optionally smoothed) score exceeds the threshold.

        ``window > 1`` averages the last ``window`` scores before comparing, which
        is the practical fix for the multiple-testing inflation of the per-step
        false-alarm rate (a single noisy spike no longer fires an alarm).
        """
        thr = self.threshold(name, level)
        s = np.asarray(scores, dtype=np.float64).ravel()
        if window and int(window) > 1:
            if s.size < int(window):
                return None
            kernel = np.ones(int(window)) / float(window)
            smooth = np.convolve(s, kernel, mode="valid")
            offset = int(window) - 1
            hits = np.nonzero(smooth > thr)[0]
            return int(hits[0] + offset) if hits.size else None
        hits = np.nonzero(s > thr)[0]
        return int(hits[0]) if hits.size else None

    def alarm_mask(
        self, name: str, scores: np.ndarray, level=None, window: int = 1
    ) -> np.ndarray:
        thr = self.threshold(name, level)
        s = np.asarray(scores, dtype=np.float64)
        if window and int(window) > 1:
            if s.size < int(window):
                return np.zeros_like(s, dtype=bool)
            kernel = np.ones(int(window)) / float(window)
            smooth = np.convolve(s, kernel, mode="valid")
            mask = np.zeros_like(s, dtype=bool)
            mask[int(window) - 1 :] = smooth > thr
            return mask
        return s > thr

    def to_dict(self) -> Dict[str, Dict[str, Optional[float]]]:
        """JSON-safe thresholds: null denotes +infinity (insufficient calibration)."""
        return {k: {level: value if np.isfinite(value) else None
                    for level, value in v.items()} for k, v in self.thresholds.items()}


def lead_time(alarm_step: Optional[int], onset_step: int, length: int) -> Optional[int]:
    """Steps between the alarm and the ground-truth failure onset.

    Positive = alarm fired *before* the last task-relevant object motion.
    Episodes without an alarm return ``None``.
    """
    if alarm_step is None:
        return None
    onset = int(min(onset_step, length - 1))
    return int(onset - int(alarm_step))
