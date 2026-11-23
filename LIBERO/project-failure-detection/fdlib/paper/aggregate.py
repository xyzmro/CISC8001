"""Pool the per-run analyses over seeds and suites into table-ready numbers.

The five tables of the paper are rendered from ``runs/aggregate/<tag>/table*.json``;
this module is the only place where "averaged over three suites and three seeds" is
implemented, so every table shares one definition of averaging:

* a **run** is one ``(policy, suite, seed)`` analysis file;
* rates (success, FPR, TPR, %early) are computed per run and then averaged over runs
  (equal weight per suite, as the captions say), with the pooled episode count ``n``
  reported alongside so the reader can see how thin a cell is;
* AUROC is additionally pooled over episodes across runs to produce the bootstrap CI
  quoted in the appendix, and both numbers are stored.
"""

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from fdlib import metrics
from fdlib.paper.ensemble import SIGNALS
from fdlib.paper.protocol import Protocol

#: rows of Table 2 in order
TABLE2_ROWS: List[str] = list(SIGNALS) + ["ensemble", "oracle"]

#: column order of every table (layout / occlusion / paraphrase / appearance)
SHIFT_ORDER: List[str] = ["object_layout", "occlusion", "paraphrase", "appearance"]


# ------------------------------------------------------------------- loading
def load_reports(proto: Protocol, tag: Optional[str] = None) -> List[Dict]:
    """Every per-run analysis json of ``(tag, *policies*, *suites*, *seeds*)``."""
    root = proto.root / "analysis" / (tag or proto.tag)
    if not root.exists():
        return []
    reports = []
    for path in sorted(root.glob("*.json")):
        if path.name.startswith("ablation"):
            continue
        try:
            rep = json.loads(path.read_text())
            if (rep.get("policy") in proto.policies and rep.get("suite") in proto.suites
                    and rep.get("seed") in proto.seeds):
                reports.append(rep)
        except Exception:
            continue
    return reports


def load_npz(proto: Protocol, policy: str, suite: str, seed: int, tag=None) -> Optional[Dict]:
    path = proto.analysis_path(policy, suite, seed, tag).with_suffix(".npz")
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def _mean(values: Iterable[float]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else None


def _std(values: Iterable[float]) -> Optional[float]:
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.std(vals)) if len(vals) > 1 else None


def _seed_cluster_ci(groups: Dict[int, List[float]]) -> Optional[List[float]]:
    """Bootstrap the macro mean over rollout seeds, retaining their suite groups."""
    if len(groups) < 2:
        return None
    values = [groups[seed] for seed in sorted(groups)]
    sums = np.array([sum(v) for v in values])
    counts = np.array([len(v) for v in values])
    draws = np.random.default_rng(20261116).integers(0, len(values), size=(2000, len(values)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return np.quantile(means, [.025, .975]).tolist()


def wilson_ci(k: int, n: int, z: float = 1.96) -> Optional[List[float]]:
    """Wilson score interval of a binomial proportion."""
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(p * (1 - p), 0.0) / n + z * z / (4 * n * n)) / denom
    return [max(centre - half, 0.0), min(centre + half, 1.0)]


def _by_policy(reports: Sequence[Dict]) -> Dict[str, List[Dict]]:
    grouped: Dict[str, List[Dict]] = {}
    for rep in reports:
        grouped.setdefault(rep["policy"], []).append(rep)
    return grouped


def load_manifests(proto: Protocol, tag: Optional[str] = None) -> List[Dict]:
    """Every ``manifest.json`` under ``runs/episodes/<tag>/`` (severity curves live here)."""
    root = proto.root / "episodes" / (tag or proto.tag)
    if not root.exists():
        return []
    out = []
    for path in sorted(root.glob("*/*/seed*/manifest.json")):
        try:
            manifest = json.loads(path.read_text())
            if (manifest.get("policy") in proto.policies and manifest.get("suite") in proto.suites
                    and manifest.get("seed") in proto.seeds):
                out.append(manifest)
        except Exception:
            continue
    return out


# --------------------------------------------------------------- Table 1
def build_tab1(proto: Protocol, reports: Sequence[Dict], tag: Optional[str] = None) -> Dict:
    """Success rate per (policy, condition), averaged over runs + severity tuning data.

    Success rates come from the **collection manifests**, not from the analysis files:
    a policy that solves nothing on a suite has no analysis (the signals cannot be
    fitted on zero successful episodes) but its 0% success *must* still appear in the
    table.  This is the difference between "no measurement" and "a measured zero".
    """
    conditions = ["nominal"] + SHIFT_ORDER
    out: Dict = {
        "table": "tab:nominal",
        "conditions": conditions,
        "policies": [],
        "cells": {},
        "severity": {},
        "status": {},
    }
    manifests = load_manifests(proto, tag)
    sources: List[Dict] = []
    for manifest in manifests:
        sources.append(
            {
                "policy": manifest["policy"],
                "suite": manifest["suite"],
                "seed": manifest.get("seed"),
                "episodes": manifest.get("episodes", []),
            }
        )
    if not sources:  # fall back to the analysis files
        sources = [
            {
                "policy": rep["policy"],
                "suite": rep["suite"],
                "seed": rep["seed"],
                "episodes": rep["episodes"],
            }
            for rep in reports
        ]
    for policy, reps in _by_policy(sources).items():
        out["policies"].append(policy)
        cells = {}
        for cond in conditions:
            per_run, k_tot, n_tot, by_suite = [], 0, 0, {}
            for rep in reps:
                eps = [
                    e
                    for e in rep["episodes"]
                    if (
                        # Version 2 fixes split IDs before outcomes. Evaluate nominal
                        # competence on the same held-out states used under shifts.
                        (
                            e["shift"] == "nominal"
                            and e["split"] == "eval"
                        )
                        if cond == "nominal"
                        else (e["shift"] == cond and e["split"] == "eval")
                    )
                ]
                if not eps:
                    continue
                k = int(sum(bool(e["success"]) for e in eps))
                n = len(eps)
                per_run.append(k / n)
                k_tot += k
                n_tot += n
                by_suite.setdefault(rep["suite"], []).append(k / n)
            cells[cond] = {
                "mean": (100.0 * _mean(per_run)) if per_run else None,
                "std": (
                    100.0 * s
                    if per_run and (s := _std(per_run)) is not None
                    else None
                ),
                "n": n_tot,
                "k": k_tot,
                "ci": (
                    [100.0 * v for v in wilson_ci(k_tot, n_tot)] if n_tot else None
                ),
                "n_runs": len(per_run),
                "by_suite": {
                    s: 100.0 * float(np.mean(v)) for s, v in by_suite.items() if v
                },
            }
        out["cells"][policy] = cells
    # severity tuning curves (one per policy x shift family)
    for manifest in load_manifests(proto, tag):
        policy = manifest["policy"]
        for cell in manifest.get("cells", []):
            for shift, curve in (cell.get("severity_curve") or {}).items():
                entry = out["severity"].setdefault(policy, {}).setdefault(
                    shift, {"magnitudes": curve["magnitudes"], "success": [], "runs": 0}
                )
                entry["success"].append(curve["success"])
                entry["runs"] += 1
    for policy, shifts in out["severity"].items():
        for shift, entry in shifts.items():
            arr = np.array(entry["success"], dtype=np.float64)
            entry["success"] = arr.mean(axis=0).tolist() if arr.size else []
    for policy in proto.policies:
        out["status"][policy] = "ok" if policy in out["cells"] else "missing"
    return out


# --------------------------------------------------------------- Table 2
def build_tab2(proto: Protocol, reports: Sequence[Dict], tag: Optional[str] = None) -> Dict:
    """AUROC per (policy, row, shift) + Avg. + pooled bootstrap CIs."""
    out: Dict = {
        "table": "tab:auroc",
        "rows": TABLE2_ROWS,
        "policies": [],
        "cells": {},
        "avg": {},
        "n": {},
        "ci": {},
        "status": {},
    }
    for policy, reps in _by_policy(reports).items():
        out["policies"].append(policy)
        shifts = [
            s
            for s in SHIFT_ORDER
            if any(s in rep["cells"] for rep in reps)
        ]
        cells, cis, counts, avg = {}, {}, {}, {}
        for row in TABLE2_ROWS:
            cells[row] = {}
            cis[row] = {}
            counts[row] = {}
            for shift in shifts:
                vals, ci_vals, n_fail, n_neg = [], [], 0, 0
                by_seed = {}
                for rep in reps:
                    cell = rep["cells"].get(shift)
                    if not cell:
                        continue
                    n_fail += cell.get("n_fail", 0)
                    n_neg += cell.get("n_neg", 0)
                    if row in ("ensemble", "oracle"):
                        v = (cell.get(row) or {}).get("auroc") if row == "ensemble" else cell.get(row)
                        if v is not None and np.isfinite(v):
                            vals.append(float(v))
                    else:
                        sig = cell["signals"].get(row, {})
                        v = sig.get("auroc")
                        if v is not None and np.isfinite(v):
                            vals.append(float(v))
                            if sig.get("auroc_ci"):
                                ci_vals.append(sig["auroc_ci"])
                    if v is not None and np.isfinite(v):
                        by_seed.setdefault(int(rep["seed"]), []).append(float(v))
                cells[row][shift] = _mean(vals)
                cis[row][shift] = _seed_cluster_ci(by_seed)
                counts[row][shift] = {"n_fail": n_fail, "n_neg": n_neg}
            avg[row] = _mean(cells[row].values())
        out["cells"][policy] = cells
        out["ci"][policy] = cis
        out["n"][policy] = counts
        out["avg"][policy] = avg
    out["shifts"] = [
        s
        for s in SHIFT_ORDER
        if any(
            s in rowdict
            for policy_cells in out["cells"].values()
            for rowdict in policy_cells.values()
        )
    ]
    for policy in proto.policies:
        out["status"][policy] = "ok" if policy in out["cells"] else "missing"
    out["ci_method"] = "percentile bootstrap over rollout-seed clusters; suites fixed; 2000 draws"
    return out


# --------------------------------------------------------------- Table 3
def build_tab3(proto: Protocol, reports: Sequence[Dict]) -> Dict:
    """FPR_nom / FPR_shift / TPR at the conformal operating point, best/worst/Ens."""
    out: Dict = {"table": "tab:conformal", "alpha": None, "policies": {}, "status": {}}
    for policy, reps in _by_policy(reports).items():
        shifts = [s for s in SHIFT_ORDER if any(s in rep["cells"] for rep in reps)]
        alpha = reps[0].get("alpha")
        per_signal = {s: {} for s in SIGNALS}
        for shift in shifts:
            for s in SIGNALS:
                acc = {"tpr": [], "fpr_nom": [], "fpr_shift": [], "fpr_nom_stepwise": []}
                for rep in reps:
                    cell = rep["cells"].get(shift)
                    if not cell:
                        continue
                    sig = cell["signals"].get(s)
                    if not sig:
                        continue
                    for key in acc:
                        v = sig.get(key)
                        if v is not None and np.isfinite(v):
                            acc[key].append(float(v))
                per_signal[s][shift] = {k: _mean(v) for k, v in acc.items()}
        summary = {
            s: {
                k: _mean([v[k] for v in per_signal[s].values() if v.get(k) is not None])
                for k in ("tpr", "fpr_nom", "fpr_shift", "fpr_nom_stepwise")
            }
            for s in SIGNALS
            if per_signal[s]
        }
        if not summary:
            continue
        ranked = sorted(
            summary,
            key=lambda s: (
                -(summary[s]["tpr"] if summary[s]["tpr"] is not None else -1.0),
                (summary[s]["fpr_nom"] if summary[s]["fpr_nom"] is not None else 1.0),
            ),
        )
        ens = {"tpr": [], "fpr_nom": [], "fpr_shift": []}
        for rep in reps:
            for shift in shifts:
                cell = rep["cells"].get(shift)
                if not cell or not cell.get("ensemble"):
                    continue
                for key in ens:
                    v = cell["ensemble"].get(key)
                    if v is not None and np.isfinite(v):
                        ens[key].append(float(v))
        out["policies"][policy] = {
            "best_single": {"signal": ranked[0], **summary[ranked[0]]},
            "worst_single": {"signal": ranked[-1], **summary[ranked[-1]]},
            "ensemble": {k: _mean(v) for k, v in ens.items()},
            "per_signal": summary,
            "per_signal_per_shift": per_signal,
            "n_runs": len(reps),
        }
        out["alpha"] = alpha
    for policy in proto.policies:
        out["status"][policy] = "ok" if policy in out["policies"] else "missing"
    return out


# --------------------------------------------------------------- Table 4
def build_tab4(proto: Protocol, reports: Sequence[Dict]) -> Dict:
    """Lead time (median Δ, %early) pooled over shifts for every policy x signal."""
    out: Dict = {"table": "tab:lead", "policies": {}, "status": {}}
    onsets = ["last_contact", "progress_stall", "fixed_T50"]
    for policy, reps in _by_policy(reports).items():
        entry: Dict = {"signals": {}, "ensemble": {}, "n_fail": 0}
        for row in SIGNALS:
            entry["signals"][row] = {}
            for onset in onsets:
                deltas, n_fail, n_alarm = [], 0, 0
                for rep in reps:
                    for shift, cell in rep["cells"].items():
                        n_fail += cell.get("n_fail", 0)
                        lead = cell["signals"][row]["lead_times"].get(onset) or []
                        deltas.extend(float(v) for v in lead)
                        n_alarm += len(lead)
                entry["signals"][row][onset] = {
                    "median": float(np.median(deltas)) if deltas else None,
                    "iqr": (
                        [
                            float(np.percentile(deltas, 25)),
                            float(np.percentile(deltas, 75)),
                        ]
                        if deltas
                        else None
                    ),
                    "mean": float(np.mean(deltas)) if deltas else None,
                    "early": (sum(1 for d in deltas if d > 0) / n_fail) if n_fail else None,
                    "detected": n_alarm,
                    "n_fail": n_fail,
                    "miss": (1.0 - n_alarm / n_fail) if n_fail else None,
                    "lead_times": deltas,
                }
        ens_medians, ens_fail, ens_det, ens_leads = [], 0, 0, []
        for rep in reps:
            for shift, cell in rep["cells"].items():
                ens = cell.get("ensemble")
                if not ens:
                    continue
                med = (ens.get("lead_median") or {}).get("last_contact")
                if med is not None:
                    ens_medians.append(float(med))
                ens_leads.extend((ens.get("lead_times") or {}).get("last_contact") or [])
                ens_fail += int(cell.get("n_fail", 0))
                tpr = ens.get("tpr")
                if tpr is not None and np.isfinite(tpr):
                    ens_det += int(round(cell.get("n_fail", 0) * float(tpr)))
        entry["ensemble"] = {
            "median_of_medians": float(np.median(ens_leads)) if ens_leads else None,
            "median": float(np.median(ens_leads)) if ens_leads else None,
            "n_fail": ens_fail,
            "detected": ens_det,
            "tpr": (ens_det / ens_fail) if ens_fail else None,
            "early": (sum(d > 0 for d in ens_leads) / ens_fail) if ens_fail else None,
            "lead_times": ens_leads,
        }
        out["policies"][policy] = entry
    for policy in proto.policies:
        out["status"][policy] = "ok" if policy in out["policies"] else "missing"
    return out


# --------------------------------------------------------------- Table 5
def sweep_samples(
    proto: Protocol,
    ks: Sequence[int],
    policies: Optional[Sequence[str]] = None,
    base_tag: Optional[str] = None,
) -> Dict:
    """AUROC of the sample-dependent signals as a function of ``K`` (Table 5 row (a)).

    ``K`` is a *collection*-time parameter (it changes how many chunks are decoded per
    control step, hence the executed trajectory), so it cannot be ablated offline like
    the density model or the time bins.  The collector therefore stores each ``K`` under
    its own tag ``<base>-K<k>``; this function reads those analyses back and averages the
    multimodal-anomaly and ensemble AUROCs over the shift families, which is exactly the
    quantity row (a) of Table 5 reports.  Result goes to
    ``runs/aggregate/<tag>/samples_k.json`` and is merged by :func:`build_tab5`.
    """
    base = base_tag or proto.tag
    out: Dict[str, Dict] = {}
    for policy in list(policies or proto.policies):
        entry: Dict[str, Dict] = {}
        for k in ks:
            tag = f"{base}-K{int(k)}"
            reports = [
                rep
                for rep in load_reports(proto, tag)
                if rep.get("policy") == policy
            ]
            per_shift: Dict[str, Dict[str, List[float]]] = {}
            for rep in reports:
                for shift, cell in (rep.get("cells") or {}).items():
                    slot = per_shift.setdefault(shift, {"sig": [], "ens": []})
                    sig = ((cell.get("signals") or {}).get("multimodal_anomaly") or {}).get(
                        "auroc"
                    )
                    ens = (cell.get("ensemble") or {}).get("auroc")
                    if sig is not None and np.isfinite(sig):
                        slot["sig"].append(float(sig))
                    if ens is not None and np.isfinite(ens):
                        slot["ens"].append(float(ens))
            if not per_shift:
                continue
            entry[str(int(k))] = {
                "n_runs": len(reports),
                "auroc": _mean(
                    [np.mean(v["sig"]) for v in per_shift.values() if v["sig"]]
                ),
                "auroc_ensemble": _mean(
                    [np.mean(v["ens"]) for v in per_shift.values() if v["ens"]]
                ),
                "per_shift": {s: _mean(v["sig"]) for s, v in per_shift.items()},
            }
        if entry:
            out[policy] = entry
    path = proto.aggregate_dir / "samples_k.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))
    for policy, per_k in out.items():
        summary = ", ".join(
            f"K={k}:{v['auroc']:.2f}" if v["auroc"] is not None else f"K={k}:-"
            for k, v in sorted(per_k.items(), key=lambda kv: int(kv[0]))
        )
        print(f"[sweep-k] {policy}: {summary}")
    print(f"[sweep-k] -> {path}")
    return out


def _merge_samples_k(proto: Protocol, out: Dict) -> None:
    """Fold ``samples_k.json`` into the Table 5 payload as factor ``samples``."""
    path = proto.aggregate_dir / "samples_k.json"
    if not path.exists():
        return
    sweep = json.loads(path.read_text())
    default_k = str(int(proto.n_samples))
    for policy, per_k in sweep.items():
        rows = []
        for k, item in sorted(per_k.items(), key=lambda kv: int(kv[0])):
            rows.append(
                {
                    "setting": str(k),
                    "default": str(k) == default_k,
                    "n_runs": item.get("n_runs"),
                    "auroc": item.get("auroc"),
                    "auroc_std": None,
                    "auroc_ensemble": item.get("auroc_ensemble"),
                    "fpr_nom": None,
                    "tpr": None,
                    "lead": None,
                }
            )
        if rows:
            out["policies"].setdefault(policy, {})["samples"] = rows


def build_tab5(proto: Protocol, tag: Optional[str] = None) -> Dict:
    """Average the per-run ablation rows into ``{policy: {factor: [settings]}}``."""
    path = proto.aggregate_dir / "ablation.json"
    out: Dict = {"table": "tab:ablation", "policies": {}, "status": {}}
    raw = json.loads(path.read_text()) if path.exists() else {}
    for policy, rows in raw.items():
        grouped: Dict[str, Dict[str, List[Dict]]] = {}
        for row in rows:
            grouped.setdefault(row["factor"], {}).setdefault(row["setting"], []).append(row)
        factors = {}
        for factor, settings in grouped.items():
            factors[factor] = []
            for setting, items in settings.items():
                factors[factor].append(
                    {
                        "setting": setting,
                        "default": bool(items[0]["default"]),
                        "n_runs": len(items),
                        "auroc": _mean(i["auroc"] for i in items),
                        "auroc_std": _std(i["auroc"] for i in items),
                        "auroc_ensemble": _mean(i["auroc_ensemble"] for i in items),
                        "fpr_nom": _mean(i["fpr_nom"] for i in items),
                        "tpr": _mean(i["tpr"] for i in items),
                        "lead": (float(np.median([v for i in items for v in i.get("lead_times", [])]))
                                 if any(i.get("lead_times") for i in items)
                                 else _mean(i["lead"] for i in items)),
                    }
                )
        out["policies"][policy] = factors
    _merge_samples_k(proto, out)
    for policy in proto.policies:
        out["status"][policy] = "ok" if policy in out["policies"] else "missing"
    return out


# ------------------------------------------------------------------- driver
def aggregate_all(proto: Protocol, tag: Optional[str] = None) -> Dict[str, Dict]:
    """Build all five tables' numbers and write them to ``runs/aggregate/<tag>``."""
    tag = tag or proto.tag
    reports = load_reports(proto, tag)
    if not reports:
        raise RuntimeError(
            f"no analysis under {proto.root / 'analysis' / tag}; run `cli analyze` first"
        )
    tables = {
        "table1": build_tab1(proto, reports, tag),
        "table2": build_tab2(proto, reports, tag),
        "table3": build_tab3(proto, reports),
        "table4": build_tab4(proto, reports),
        "table5": build_tab5(proto, tag),
    }
    out_dir = proto.root / "aggregate" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in tables.items():
        payload["experiment"] = {
            "protocol": proto.to_dict(),
            "n_runs": len(reports),
            "actual_successful_fit_counts": [r.get("n_fit") for r in reports],
            "actual_successful_cal_counts": [r.get("n_cal") for r in reports],
            "supervised_ensemble": "optional reference using failure labels",
            "oracle": "posthoc selection using evaluation labels",
            "runtime": {r["policy"] + "/" + r["suite"] + "/" + str(r["seed"]):
                        [e.get("timing_ms", {}) for e in r.get("episodes", [])
                         if e.get("split") == "eval"] for r in reports},
        }
        (out_dir / f"{name}.json").write_text(json.dumps(payload, indent=1, default=float))
    (out_dir / "meta.json").write_text(
        json.dumps(
            {
                "protocol": proto.to_dict(),
                "tag": tag,
                "n_runs": len(reports),
                "policies": sorted({r["policy"] for r in reports}),
                "suites": sorted({r["suite"] for r in reports}),
                "seeds": sorted({int(r["seed"]) for r in reports}),
                "alpha": reports[0].get("alpha"),
                "n_cal": [int(r["n_cal"]) for r in reports],
            },
            indent=1,
            default=float,
        )
    )
    print(f"[aggregate] {len(reports)} runs -> {out_dir}")
    for name, payload in tables.items():
        status = payload.get("status", {})
        print(f"  {name}: " + ", ".join(f"{k}={v}" for k, v in status.items()))
    return tables


# ------------------------------------------------------------------------ cli
def main(argv=None):
    import argparse

    from fdlib.paper.protocol import get_preset

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", default="local", choices=["smoke", "local", "paper"])
    p.add_argument("--tag", default=None)
    p.add_argument("--out-root", default=None)
    args = p.parse_args(argv)
    proto = get_preset(args.preset)
    if args.tag:
        proto.tag = args.tag
    if args.out_root:
        proto.out_root = args.out_root
    aggregate_all(proto, args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




