"""Signal fitting, conformal calibration, metrics and ablations for one run.

One "run" is a ``(policy, suite, seed)`` triple produced by :mod:`fdlib.paper.collect`.
Everything the five tables need is derived here **from the cached raw descriptors**, so
thresholds, ensembling, aggregations, calibration sizes, onset definitions and the
density model / time-bin ablations are all offline recomputations — no re-simulation.

Artefacts per run
-----------------
``runs/analysis/<tag>/<policy>__<suite>__seed<k>.npz``
    per-step scores of the five signals for every episode (object arrays) + labels
``runs/analysis/<tag>/<policy>__<suite>__seed<k>.json``
    per-cell AUROC / conformal / lead-time numbers, thresholds, n's and config
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fdlib import metrics
from fdlib.config import SignalConfig, VisualConfig
from fdlib.conformal import SplitConformal, lead_time
from fdlib.paper.ensemble import (
    SIGNALS,
    concat_features,
    fit_logreg,
    oracle_scores,
    predict_logreg,
)
from fdlib.paper.protocol import Protocol
from fdlib.rollouts import Episode, load_episode
from fdlib.scoring import SignalScorer, stack_raw

#: onset definition -> Episode attribute (Table 4 default first)
ONSETS = {
    "last_contact": "onset_contact",
    "progress_stall": "onset_stall",
    "fixed_T50": "onset_fixed",
}


@dataclass
class RunData:
    """Everything loaded back from disk for one run."""

    policy: str
    suite: str
    seed: int
    manifest: Dict
    episodes: List[Episode]
    metas: List[Dict]

    @property
    def success(self) -> np.ndarray:
        return np.array([e.success for e in self.episodes], dtype=bool)

    @property
    def shifts(self) -> np.ndarray:
        return np.array([m["shift"] for m in self.metas])

    @property
    def splits(self) -> np.ndarray:
        return np.array([m.get("split", "?") for m in self.metas])


def load_run(proto: Protocol, policy: str, suite: str, seed: int, tag: Optional[str] = None) -> Optional[RunData]:
    """Load the manifest and every episode of one run (``None`` if missing)."""
    run_dir = proto.run_dir(policy, suite, seed, tag)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise ValueError(f"refusing incomplete collection: {manifest_path}")
    episodes, metas = [], []
    for row in manifest.get("episodes", []):
        path = run_dir / row["npz"]
        if not path.exists():
            raise FileNotFoundError(f"manifest episode is missing: {path}")
        ep = load_episode(path)
        ep.meta.update({k: v for k, v in row.items() if k not in ep.meta})
        episodes.append(ep)
        metas.append(ep.meta)
    return RunData(policy, suite, seed, manifest, episodes, metas)


# ------------------------------------------------------------------- scoring
def cal_indices(run: RunData) -> List[int]:
    """Explicit calibration split only; legacy unsplit runs require recollection."""
    return [
        i
        for i, m in enumerate(run.metas)
        if m.get("split") == "cal" and m["shift"] == "nominal" and run.episodes[i].success
    ]


def fit_indices(run: RunData) -> List[int]:
    return [i for i, m in enumerate(run.metas)
            if m.get("split") == "fit" and m["shift"] == "nominal" and run.episodes[i].success]


def validate_splits(run: RunData) -> None:
    """Prevent leakage through repeated initial states, even under another shift."""
    seen = {}
    for m in run.metas:
        split = m.get("split")
        if split not in ("fit", "cal", "eval", "tune"):
            continue
        key = (m.get("suite", run.suite), m.get("task_id"), m.get("init_id"))
        previous = seen.setdefault(key, split)
        if previous != split:
            raise ValueError(f"initial state {key} occurs in both {previous} and {split}")


def holdout_nominal(run: RunData) -> List[int]:
    """Held-out successful nominal episodes (the FPR_nom denominator)."""
    idx = [
        i
        for i, m in enumerate(run.metas)
        if m["shift"] == "nominal"
        and m.get("split") == "eval"
        and run.episodes[i].success
    ]
    return idx


def score_run(
    run: RunData,
    proto: Protocol,
    density: Optional[str] = None,
    time_bins: Optional[int] = None,
    device: str = "cuda:0",
) -> Dict:
    """Fit on successful fit episodes; reserve cal for threshold calibration only."""
    validate_splits(run)
    fit, cal = fit_indices(run), cal_indices(run)
    if not fit or not cal:
        raise RuntimeError(
            f"{run.policy}/{run.suite}/seed{run.seed}: need successful nominal episodes "
            "in separate fit and cal splits; recollect with protocol_version=2"
        )
    n_cal_available = len(cal)
    if proto.name == "paper_baselines" and len(cal) > 100:
        cal = np.random.default_rng(run.seed).permutation(cal)[:100].tolist()
    cfg = SignalConfig(
        knn_k=proto.knn_k,
        density=density or proto.density,
        time_bins=int(proto.time_bins if time_bins is None else time_bins),
        visual=VisualConfig(extractor=proto.encoder, device=device),
    )
    scorer = SignalScorer(cfg, device=device)
    scorer.fit(stack_raw([run.episodes[i].raw for i in fit]))
    per_step = [scorer.score_episode(e.raw) for e in run.episodes]
    ep_max = {s: np.array([float(np.max(ps[s])) for ps in per_step]) for s in SIGNALS}
    ep_mean = {s: np.array([float(np.mean(ps[s])) for ps in per_step]) for s in SIGNALS}
    return {
        "fit": fit,
        "cal": cal,
        "holdout": holdout_nominal(run),
        "per_step": per_step,
        "ep_max": ep_max,
        "ep_mean": ep_mean,
        "density": cfg.density,
        "time_bins": cfg.time_bins,
        "scorer": scorer,
        "n_cal_available": n_cal_available,
    }


def _cell_auroc(scores: np.ndarray, idx: Sequence[int], labels: np.ndarray, seed: int, n_boot=500):
    idx = list(idx)
    y = labels[idx]
    if y.sum() == 0 or (y == 0).sum() == 0:
        return float("nan"), (float("nan"), float("nan")), float("nan")
    s = np.asarray([scores[i] for i in idx])
    if n_boot:
        point, lo, hi = metrics.bootstrap_metric_ci(s, y, metrics.auroc, n_boot=n_boot, seed=seed)
    else:
        point, lo, hi = metrics.auroc(s, y), float("nan"), float("nan")
    return point, (lo, hi), metrics.auprc(s, y)


def _concat_log_stream(ps: Dict[str, np.ndarray], model: Dict[str, np.ndarray]) -> np.ndarray:
    """Apply a fitted logistic model to the per-step log-signal vector."""
    t = min(len(v) for v in ps.values())
    cols = np.stack(
        [np.log(np.asarray(ps[s], dtype=np.float64)[:t] + 1e-9) for s in SIGNALS], axis=1
    )
    z = (cols - model["mu"]) / model["sd"]
    return z @ model["w"][: len(SIGNALS)] + model["w"][-1]


def _frac(flags: Sequence[bool]) -> float:
    return float(np.mean(flags)) if len(flags) else float("nan")


def evaluate(
    run: RunData,
    scores: Dict,
    proto: Protocol,
    alpha: float = 0.05,
    aggregation: str = "max",
    alarm_window: int = 5,
    level: str = "episode",
    n_boot: int = 500,
) -> Dict:
    """Per-shift and pooled detection metrics for the five signals, Ens. and oracle."""
    per_step = scores["per_step"]
    cal, hold = list(scores["cal"]), list(scores["holdout"])
    ep_score = scores["ep_max"] if aggregation == "max" else scores["ep_mean"]
    reduce = np.max if aggregation == "max" else np.mean
    labels = np.array([0 if e.success else 1 for e in run.episodes])
    n = labels.size
    conf = SplitConformal(alpha, "both").fit(
        {s: [per_step[i][s] for i in cal] for s in SIGNALS}
    )
    alarms = {
        s: [conf.alarm_step(s, ps[s], level=level, window=alarm_window) for ps in per_step]
        for s in SIGNALS
    }
    alarms_raw = {
        s: [conf.alarm_step(s, ps[s], level="step", window=1) for ps in per_step]
        for s in SIGNALS
    }
    features = concat_features(ep_score)  # episode level, used to fit the ensemble

    def _lead(ep_idx: int, alarm: Optional[int], onset_name: str) -> Optional[int]:
        if alarm is None:
            return None
        attr = ONSETS[onset_name]
        onset = int(getattr(run.episodes[ep_idx], attr, run.episodes[ep_idx].onset))
        return int(onset - int(alarm))

    report = {
        "policy": run.policy,
        "suite": run.suite,
        "seed": int(run.seed),
        "alpha": float(alpha),
        "aggregation": aggregation,
        "alarm_window": int(alarm_window),
        "level": level,
        "n_cal": len(cal),
        "n_cal_available": scores.get("n_cal_available", len(cal)),
        "n_fit": len(scores["fit"]),
        "protocol_version": 2,
        "detector_training": "successful_nominal_fit_only",
        "supervised_baselines_enabled": proto.include_supervised_baselines,
        "threshold_null_means": "positive_infinity_insufficient_calibration",
        "onset_labels": "simulation_motion_proxies_not_verified_failure_times",
        "n_holdout": len(hold),
        "thresholds": conf.to_dict(),
        "density": scores["density"],
        "time_bins": scores["time_bins"],
        "cells": {},
    }
    for shift in proto.applicable_shifts(run.policy):
        idx = [
            i for i in range(n) if run.shifts[i] == shift and run.splits[i] == "eval"
        ]
        pos = [i for i in idx if labels[i] == 1]
        succ = [i for i in idx if labels[i] == 0]
        neg = hold + succ
        cell = {"n_fail": len(pos), "n_succ": len(succ), "n_neg": len(neg), "signals": {}}
        for s in SIGNALS:
            au, ci, ap = _cell_auroc(ep_score[s], pos + neg, labels, run.seed, n_boot)
            leads = {
                name: [
                    v for v in (_lead(i, alarms[s][i], name) for i in pos) if v is not None
                ]
                for name in ONSETS
            }
            cell["signals"][s] = {
                "auroc": au,
                "auroc_ci": [ci[0], ci[1]],
                "auprc": ap,
                "early_detection_rate": {
                    name: _frac([(_lead(i, alarms[s][i], name) or 0) > 0 for i in pos])
                    for name in ONSETS
                },
                "tpr": _frac([alarms[s][i] is not None for i in pos]),
                "fpr_nom": _frac([alarms[s][i] is not None for i in hold]),
                "fpr_shift": _frac([alarms[s][i] is not None for i in succ]),
                "tpr_stepwise": _frac([alarms_raw[s][i] is not None for i in pos]),
                "fpr_nom_stepwise": _frac([alarms_raw[s][i] is not None for i in hold]),
                "lead_median": {
                    k: (float(np.median(v)) if v else None) for k, v in leads.items()
                },
                "lead_times": leads,
                "alarm_step": [alarms[s][i] for i in idx],
            }

        # ---- leave-one-shift-out ensemble --------------------------------
        other_fail = [
            i
            for i in range(n)
            if run.shifts[i] not in ("nominal", shift)
            and run.splits[i] == "eval"
            and labels[i] == 1
        ]
        model = None
        fit = list(scores["fit"])
        if proto.include_supervised_baselines and other_fail and fit:
            model = fit_logreg(
                features[fit + other_fail],
                np.array([0] * len(fit) + [1] * len(other_fail)),
            )
        if model is not None:
            streams = [_concat_log_stream(ps, model) for ps in per_step]
            ens_ep = np.array([float(reduce(st)) for st in streams])
            ens_conf = SplitConformal(alpha, level).fit({"ens": [streams[i] for i in cal]})
            ens_alarms = [
                ens_conf.alarm_step("ens", st, level=level, window=alarm_window)
                for st in streams
            ]
            au, ci, ap = _cell_auroc(ens_ep, pos + neg, labels, run.seed, n_boot)
            leads = [
                v for v in (_lead(i, ens_alarms[i], "last_contact") for i in pos) if v is not None
            ]
            cell["ensemble"] = {
                "training_scope": "supervised_leave_one_shift_out_reference",
                "auroc": au,
                "auroc_ci": [ci[0], ci[1]],
                "auprc": ap,
                "tpr": _frac([ens_alarms[i] is not None for i in pos]),
                "fpr_nom": _frac([ens_alarms[i] is not None for i in hold]),
                "fpr_shift": _frac([ens_alarms[i] is not None for i in succ]),
                "threshold": ens_conf.to_dict()["ens"][level],
                "n_train_fail": len(other_fail),
                "trained_on": [
                    s for s in proto.applicable_shifts(run.policy) if s != shift
                ],
                "weights": [float(v) for v in model["w"]],
                "lead_median": {"last_contact": float(np.median(leads)) if leads else None},
                "lead_times": {"last_contact": leads},
                "early_detection_rate": {"last_contact": sum(v > 0 for v in leads) / len(pos)
                                         if pos else float("nan")},
                "alarm_step": [ens_alarms[i] for i in idx],
            }
        else:
            cell["ensemble"] = None

        # ---- oracle-shift reference detector -------------------------------
        # Definition: the *selection* oracle — if you knew which shift family you were
        # in, you could pick the signal that works best on it.  By construction this is an
        # upper bound for any single-signal detector (and it is selected on the evaluated
        # cell, so it is optimistic; that is the point of a reference detector).
        best_sig, best_val = None, None
        for s in SIGNALS:
            v = cell["signals"][s]["auroc"]
            if v is not None and np.isfinite(v) and (best_val is None or v > best_val):
                best_sig, best_val = s, float(v)
        cell["oracle"] = best_val
        cell["oracle_signal"] = best_sig
        cell["oracle_scope"] = "posthoc_test_label_selection_not_a_deployable_detector"
        report["cells"][shift] = cell

    # full per-episode bookkeeping (figures and Table 4 need it)
    report["labels"] = labels.tolist()
    report["alarms"] = {s: alarms[s] for s in SIGNALS}
    report["episodes"] = [
        {
            "shift": m["shift"],
            "split": m.get("split", "?"),
            "success": bool(e.success),
            "length": int(e.length),
            "n_samples": int(m.get("n_samples", 0)),
            "init_id": int(m.get("init_id", -1)),
            "task_id": int(m.get("task_id", -1)),
            "magnitude": float(m.get("magnitude", 0.0)),
            "onset": int(e.onset),
            "onset_contact": int(e.onset_contact),
            "onset_stall": int(e.onset_stall),
            "onset_fixed": int(e.onset_fixed),
            "final_progress": float(e.progress[-1]) if e.progress.size else 0.0,
            "timing_ms": m.get("timing_ms", {}),
        }
        for e, m in zip(run.episodes, run.metas)
    ]
    return report


# ------------------------------------------------------------------- persist
def save_run_analysis(
    proto: Protocol,
    run: RunData,
    scores: Dict,
    report: Dict,
    tag: Optional[str] = None,
) -> Path:
    """Write the per-run ``.npz`` (per-step streams) and ``.json`` (all numbers)."""
    path = proto.analysis_path(run.policy, run.suite, run.seed, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels": np.array(report["labels"], dtype=np.int32),
        "shift": np.array([e["shift"] for e in report["episodes"]]),
        "split": np.array([e["split"] for e in report["episodes"]]),
    }
    for s in SIGNALS:
        streams = [np.asarray(ps[s], dtype=np.float32) for ps in scores["per_step"]]
        payload[f"flat__{s}"] = np.concatenate(streams) if streams else np.zeros(0, np.float32)
        payload[f"lens__{s}"] = np.array([len(x) for x in streams], dtype=np.int32)
        payload[f"epmax__{s}"] = np.asarray(scores["ep_max"][s], dtype=np.float32)
        payload[f"epmean__{s}"] = np.asarray(scores["ep_mean"][s], dtype=np.float32)
        payload[f"alarm__{s}"] = np.array(
            [-1 if a is None else int(a) for a in report["alarms"][s]], dtype=np.int32
        )
    np.savez_compressed(path, **payload)
    path.with_suffix(".json").write_text(json.dumps(report, indent=1, default=float))
    return path


def analyze_run(
    proto: Protocol,
    policy: str,
    suite: str,
    seed: int,
    tag: Optional[str] = None,
    alpha: Optional[float] = None,
    aggregation: str = "max",
    device: str = "cuda:0",
    save: bool = True,
) -> Optional[Dict]:
    """Score + evaluate one run; optionally persist the artefacts."""
    run = load_run(proto, policy, suite, seed, tag)
    if run is None:
        return None
    scores = score_run(run, proto, device=device)
    report = evaluate(
        run,
        scores,
        proto,
        alpha=float(alpha if alpha is not None else proto.alpha),
        aggregation=aggregation,
        alarm_window=proto.alarm_window,
    )
    if save:
        save_run_analysis(proto, run, scores, report, tag)
    return report


def analyze_all(
    proto: Protocol,
    policies: Optional[Sequence[str]] = None,
    suites: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    tag: Optional[str] = None,
    alpha: Optional[float] = None,
    device: str = "cuda:0",
    skip_existing: bool = False,
) -> List[Dict]:
    """Analyse every collected run of the protocol."""
    policies = list(policies or proto.policies)
    suites = list(suites or proto.suites)
    seeds = list(seeds or proto.seeds)
    reports = []
    for policy in policies:
        for suite in suites:
            for seed in seeds:
                path = proto.analysis_path(policy, suite, seed, tag)
                if skip_existing and path.with_suffix(".json").exists():
                    reports.append(json.loads(path.with_suffix(".json").read_text()))
                    continue
                print(f"[analyze] {policy}/{suite}/seed{seed}")
                try:
                    rep = analyze_run(proto, policy, suite, seed, tag, alpha, device=device)
                except Exception as exc:
                    print(f"  [error] {type(exc).__name__}: {exc}")
                    continue
                if rep is not None:
                    n_f = sum(c["n_fail"] for c in rep["cells"].values())
                    print(
                        f"  cal={rep['n_cal']} holdout={rep['n_holdout']} "
                        f"failures="
                        + ", ".join(f"{k}:{v['n_fail']}" for k, v in rep["cells"].items())
                    )
                    reports.append(rep)
    return reports


# ------------------------------------------------------------------ ablation
def _avg(rep: Dict, key: str) -> float:
    """Mean of a per-cell per-signal quantity over signals and shifts."""
    vals = []
    for cell in rep["cells"].values():
        for s in SIGNALS:
            v = cell["signals"][s].get(key)
            if v is not None and np.isfinite(v):
                vals.append(float(v))
    return float(np.mean(vals)) if vals else float("nan")


def _avg_ensemble(rep: Dict, key: str) -> float:
    vals = [
        float(c["ensemble"][key])
        for c in rep["cells"].values()
        if c.get("ensemble") and c["ensemble"].get(key) is not None
    ]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def ablate_run(
    proto: Protocol, policy: str, suite: str, seed: int, device: str = "cuda:0"
) -> Optional[List[Dict]]:
    """Seven-factor ablation of Table 5 on the cached descriptors of one run."""
    run = load_run(proto, policy, suite, seed)
    if run is None:
        return None
    cache: Dict[Tuple[str, int], Dict] = {}
    from functools import partial
    evaluate_ablation = partial(evaluate, n_boot=0)

    def _scores(density: Optional[str] = None, time_bins: Optional[int] = None) -> Dict:
        key = (density or proto.density, int(proto.time_bins if time_bins is None else time_bins))
        if key not in cache:
            cache[key] = score_run(run, proto, density=key[0], time_bins=key[1], device=device)
        return cache[key]

    rows: List[Dict] = []

    def _add(factor: str, setting: str, rep: Dict, default: bool = False):
        leads = [
            c["signals"][s]["lead_median"]["last_contact"]
            for c in rep["cells"].values()
            for s in SIGNALS
            if c["signals"][s]["lead_median"].get("last_contact") is not None
        ]
        rows.append(
            {
                "factor": factor,
                "setting": setting,
                "default": bool(default),
                "auroc": _avg(rep, "auroc"),
                "target_signal_auroc": (float(np.nanmean([
                    c["signals"][{"density": "obs_density", "time_bins": "time_state_density",
                                   "samples": "action_disagreement"}[factor]]["auroc"]
                    for c in rep["cells"].values()]))
                    if factor in ("density", "time_bins", "samples") else float("nan")),
                "auroc_ensemble": _avg_ensemble(rep, "auroc"),
                "fpr_nom": _avg(rep, "fpr_nom"),
                "tpr": _avg(rep, "tpr"),
                "lead": float(np.mean(leads)) if leads else float("nan"),
            }
        )

    base = _scores()
    rep_base = evaluate_ablation(run, base, proto, alpha=proto.alpha, alarm_window=proto.alarm_window)
    # This ablation changes only the monitoring sample budget, never the executed
    # trajectory. All nested draws were recorded during real rollout collection.
    for k in (2, 4, 8, 16):
        if not all(f"act_std_k{k}" in ep.raw for ep in run.episodes):
            continue
        import copy
        scorer = copy.copy(base["scorer"])
        raws = [{**ep.raw, "act_std": ep.raw[f"act_std_k{k}"]} for ep in run.episodes]
        fitted = np.concatenate([
            scorer._mm_features(raws[i], (base["per_step"][i]["obs_density"],
                                         base["per_step"][i]["time_state_density"]))
            for i in base["fit"]])
        scorer.mm_mean, scorer.mm_std = fitted.mean(0), fitted.std(0) + 1e-4
        per_step = []
        for raw, old in zip(raws, base["per_step"]):
            features = scorer._mm_features(raw, (old["obs_density"], old["time_state_density"]))
            mm = (((features - scorer.mm_mean) / scorer.mm_std) ** 2).mean(1)
            per_step.append({**old, "action_disagreement": raw["act_std"], "multimodal_anomaly": mm})
        rescored = {**base, "per_step": per_step,
                    "ep_max": {s: np.array([ps[s].max() for ps in per_step]) for s in SIGNALS},
                    "ep_mean": {s: np.array([ps[s].mean() for ps in per_step]) for s in SIGNALS}}
        rep = evaluate_ablation(run, rescored, proto, alpha=proto.alpha, alarm_window=proto.alarm_window)
        _add("samples", str(k), rep, default=(k == proto.n_samples))
    _add("density", proto.density, rep_base, default=True)
    for density in ("knn", "gaussian", "mahalanobis"):
        if density == proto.density:
            continue
        rep = evaluate_ablation(run, _scores(density=density), proto, alpha=proto.alpha,
                       alarm_window=proto.alarm_window)
        _add("density", density, rep)
    for j in (1, 5, 10):
        rep = evaluate_ablation(run, _scores(time_bins=j), proto, alpha=proto.alpha,
                       alarm_window=proto.alarm_window)
        _add("time_bins", str(j), rep, default=(j == proto.time_bins))
    for agg in ("max", "mean"):
        rep = evaluate_ablation(run, base, proto, alpha=proto.alpha, aggregation=agg,
                       alarm_window=proto.alarm_window)
        _add("aggregation", agg, rep, default=(agg == "max"))
    for n_cal in (25, 50, 100):
        if len(base["cal"]) < n_cal:
            continue  # do not label a reused small sample as an n=25/50/100 experiment
        trimmed = dict(base)
        trimmed["cal"] = np.random.default_rng(seed).permutation(base["cal"])[:n_cal].tolist()
        rep = evaluate_ablation(run, trimmed, proto, alpha=proto.alpha,
                       alarm_window=proto.alarm_window)
        _add("n_cal", str(n_cal), rep, default=(n_cal == len(base["cal"])))
    for alpha in (0.01, 0.05, 0.10):
        rep = evaluate_ablation(run, base, proto, alpha=alpha, alarm_window=proto.alarm_window)
        _add("alpha", f"{alpha:.2f}", rep, default=abs(alpha - proto.alpha) < 1e-9)
    # onset definitions only change the lead time, not the AUROC
    for name in ONSETS:
        leads = [
            lead
            for c in rep_base["cells"].values()
            for s in SIGNALS
            for lead in c["signals"][s]["lead_times"].get(name, [])
        ]
        setting = name
        rows.append(
            {
                "factor": "onset",
                "setting": setting,
                "default": name == "last_contact",
                "auroc": float("nan"),
                "auroc_ensemble": float("nan"),
                "fpr_nom": float("nan"),
                "tpr": float("nan"),
                "lead": float(np.median(leads)) if leads else float("nan"),
                "lead_times": leads,
            }
        )
    for row in rows:
        row.update(suite=suite, seed=int(seed), n_cal_available=base["n_cal_available"])
    return rows


def ablate_all(
    proto: Protocol,
    policies: Optional[Sequence[str]] = None,
    suites: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    tag: Optional[str] = None,
    device: str = "cuda:0",
) -> Dict[str, List[Dict]]:
    """Run the ablation for every collected run; returns ``{policy: rows}``."""
    out: Dict[str, List[Dict]] = {}
    for policy in list(policies or proto.policies):
        for suite in list(suites or proto.suites):
            for seed in list(seeds or proto.seeds):
                print(f"[ablate] {policy}/{suite}/seed{seed}")
                try:
                    rows = ablate_run(proto, policy, suite, seed, device=device)
                except Exception as exc:
                    print(f"  [error] {type(exc).__name__}: {exc}")
                    continue
                if rows:
                    out.setdefault(policy, []).extend(rows)
    path = Path(proto.aggregate_dir) / "ablation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"[ablate] -> {path}")
    return out


# ------------------------------------------------------------------------ cli
def main(argv=None):
    import argparse

    from fdlib.paper.protocol import get_preset

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", default="local", choices=["smoke", "local", "paper"])
    p.add_argument("--policies", nargs="+", default=None)
    p.add_argument("--suites", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out-root", default=None)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--ablate", action="store_true", help="also run Table 5 ablations")
    args = p.parse_args(argv)

    proto = get_preset(args.preset)
    if args.tag:
        proto.tag = args.tag
    if args.out_root:
        proto.out_root = args.out_root
    reports = analyze_all(
        proto,
        policies=args.policies,
        suites=args.suites,
        seeds=args.seeds,
        tag=args.tag,
        alpha=args.alpha,
        device=args.device,
        skip_existing=args.skip_existing,
    )
    print(f"[analyze] {len(reports)} runs analysed")
    if args.ablate:
        ablate_all(
            proto,
            policies=args.policies,
            suites=args.suites,
            seeds=args.seeds,
            tag=args.tag,
            device=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




