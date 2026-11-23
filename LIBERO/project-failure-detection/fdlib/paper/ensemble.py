"""Ensemble and oracle reference detectors for Tables 2 and 3.

``los_ensemble_scores``   leave-one-shift-out logistic ensemble: for the evaluated
                          shift family the weights are fitted on *the other* families
                          (nominal successes as negative, their failures as positive),
                          so no label of the evaluated shift is ever used.
``oracle_scores``          reference detector that *knows* the shift family: a linear
                          discriminant fitted inside the cell with leave-one-episode-out
                          cross-fitting (no episode scores itself).
``concat_features``        the per-episode feature matrix of the five signals.

Both operate on episode-level features in log space, which is where these signals are
additive; the logistic fit is a plain ridge-regularised IRLS in numpy so the analysis has
no sklearn dependency.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

#: the five signal names in table order
SIGNALS: Tuple[str, ...] = (
    "action_disagreement",
    "temporal_inconsistency",
    "obs_density",
    "time_state_density",
    "multimodal_anomaly",
)


def concat_features(ep_scores: Dict[str, np.ndarray]) -> np.ndarray:
    """``(n_episodes, n_signals)`` matrix of episode-level signal scores."""
    cols = [np.log(np.asarray(ep_scores[s], dtype=np.float64).ravel() + 1e-9) for s in SIGNALS]
    return np.stack(cols, axis=1)


def _standardise(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True) + 1e-9
    return mu, sd


def fit_logreg(
    x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 100
) -> Optional[Dict[str, np.ndarray]]:
    """Ridge logistic regression by IRLS; ``None`` when only one class is present."""
    y = np.asarray(y, dtype=np.float64).ravel()
    if y.size == 0 or len(np.unique(y)) < 2:
        return None
    mu, sd = _standardise(x)
    z = (x - mu) / sd
    z = np.concatenate([z, np.ones((z.shape[0], 1))], axis=1)
    w = np.zeros(z.shape[1])
    ridge = l2 * np.eye(z.shape[1])
    ridge[-1, -1] = 0.0  # do not penalise the bias
    for _ in range(int(iters)):
        p = 1.0 / (1.0 + np.exp(-np.clip(z @ w, -40, 40)))
        grad = z.T @ (p - y) + ridge @ w
        hess = (z * (p * (1.0 - p))[:, None]).T @ z + ridge
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return {"mu": mu.ravel(), "sd": sd.ravel(), "w": w}


def predict_logreg(model: Dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Logit of the failure probability (only the ranking matters downstream)."""
    z = (x - model["mu"]) / model["sd"]
    z = np.concatenate([z, np.ones((z.shape[0], 1))], axis=1)
    return z @ model["w"]


def los_ensemble_scores(
    features: np.ndarray, labels: np.ndarray, groups: Sequence[str], eval_group: str
) -> Optional[np.ndarray]:
    """Leave-one-shift-out ensemble score for the episodes of ``eval_group``."""
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    groups = np.asarray(groups)
    is_eval = groups == eval_group
    train = (~is_eval) & (groups != "nominal") | ((~is_eval) & (labels == 0))
    # negatives: every nominal episode that did not fail (in the training folds);
    # positives: failures of the other shift families
    train = (~is_eval) & ((labels == 0) | (groups != "nominal"))
    if labels[train].sum() == 0 or (labels[train] == 0).sum() == 0:
        return None
    model = fit_logreg(features[train], labels[train])
    if model is None:
        return None
    return predict_logreg(model, features[is_eval])


def oracle_scores(features: np.ndarray, labels: np.ndarray) -> Optional[np.ndarray]:
    """Leave-one-episode-out linear discriminant inside one shift cell (upper bound).

    The ridge penalty is deliberately strong: with a handful of failures per cell an
    unregularised fit would be pure noise and the ``oracle`` row would stop being an
    upper bound (it is a *reference* detector, not a tuned one).
    """
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    n = features.shape[0]
    if n < 4 or labels.sum() == 0 or labels.sum() == n:
        return None
    out = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        model = fit_logreg(features[mask], labels[mask], l2=10.0)
        if model is None:
            return None
        out[i] = predict_logreg(model, features[i : i + 1])[0]
    return out


def zscore_against_cal(
    features: np.ndarray, cal_mask: np.ndarray
) -> np.ndarray:
    """Standardise each signal by its successful-nominal mean/std (for reporting)."""
    mu = features[cal_mask].mean(axis=0, keepdims=True)
    sd = features[cal_mask].std(axis=0, keepdims=True) + 1e-9
    return (features - mu) / sd
