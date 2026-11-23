"""Visualisation of the five tables (one figure set per ``paper/tab*`` directory).

Every figure is drawn from ``runs/aggregate/<tag>/table*.json`` only, so the numbers in
the figures and in the LaTeX tables cannot disagree: they are the same JSON.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SIGNAL_COLORS = {
    "action_disagreement": "#1f77b4",
    "temporal_inconsistency": "#ff7f0e",
    "obs_density": "#2ca02c",
    "time_state_density": "#d62728",
    "multimodal_anomaly": "#9467bd",
    "ensemble": "#111111",
}
SHIFT_LABELS = {
    "object_layout": "Layout",
    "occlusion": "Occlusion",
    "paraphrase": "Paraphrase",
    "appearance": "Appearance",
    "nominal": "Nominal",
}
POLICY_LABELS = {"dp": "DP", "fm": "FM", "smolvla": "SmolVLA", "knn": "kNN-BC"}


def _style() -> None:
    for name in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid", "ggplot"):
        try:
            plt.style.use(name)
            return
        except Exception:
            continue


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------- Table 1
def fig_table1(table: Dict, out_dir) -> List[Path]:
    """Success-rate bars (+CI, 30-70% band) and severity tuning curves."""
    _style()
    out_dir = Path(out_dir)
    paths: List[Path] = []
    conditions = table.get("conditions") or []
    policies = [p for p in table.get("cells", {}) if p]
    if not conditions or not policies:
        return paths
    fig, ax = plt.subplots(figsize=(1.6 * len(conditions) + 2, 3.4))
    width = 0.8 / max(len(policies), 1)
    for i, policy in enumerate(policies):
        cells = table["cells"][policy]
        xs, ys, errs = [], [], []
        for j, cond in enumerate(conditions):
            cell = cells.get(cond) or {}
            if cell.get("mean") is None:
                continue
            xs.append(j + (i - (len(policies) - 1) / 2) * width)
            ys.append(cell["mean"])
            ci = cell.get("ci") or [cell["mean"], cell["mean"]]
            errs.append([cell["mean"] - ci[0], ci[1] - cell["mean"]])
        if xs:
            errs = np.array(errs).T
            ax.bar(xs, ys, width=width, yerr=errs, capsize=2,
                   label=POLICY_LABELS.get(policy, policy))
    ax.axhspan(30, 70, color="tab:green", alpha=0.10, label="30-70% band")
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([SHIFT_LABELS.get(c, c) for c in conditions], rotation=20)
    ax.set_ylabel("success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Success rate per condition (mean over suites and seeds)")
    ax.legend(fontsize=8, ncol=2)
    paths.append(_save(fig, out_dir / "fig1a_success_bars.png"))

    severity = table.get("severity") or {}
    if severity:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for policy, curves in severity.items():
            for shift, entry in curves.items():
                mags, succ = entry.get("magnitudes") or [], entry.get("success") or []
                if not mags or not succ:
                    continue
                ax.plot(mags, [100 * s for s in succ], marker="o", ms=3,
                        label=f"{POLICY_LABELS.get(policy, policy)}/{SHIFT_LABELS.get(shift, shift)}")
        ax.axhspan(30, 70, color="tab:green", alpha=0.10)
        ax.set_xlabel("shift severity (magnitude)")
        ax.set_ylabel("success rate (%)")
        ax.set_title("Severity tuning: the working point is picked inside the band")
        ax.legend(fontsize=6, ncol=2)
        paths.append(_save(fig, out_dir / "fig1b_severity_curve.png"))

    if len(policies) > 1:
        fig, axes = plt.subplots(1, len(policies), figsize=(3.4 * len(policies), 2.9),
                                 sharey=True, squeeze=False)
        for ax, policy in zip(axes[0], policies):
            cells = table["cells"][policy]
            suites = sorted({s for c in cells.values() for s in (c.get("by_suite") or {})})
            for suite in suites:
                ys = [cells[c]["by_suite"].get(suite) for c in conditions if cells.get(c)]
                ax.plot(range(len(ys)), ys, marker="o", ms=3, label=suite)
            ax.set_title(POLICY_LABELS.get(policy, policy), fontsize=9)
            ax.set_xticks(range(len(conditions)))
            ax.set_xticklabels([SHIFT_LABELS.get(c, c)[:6] for c in conditions], rotation=45, fontsize=7)
            ax.set_ylabel("success (%)")
            ax.legend(fontsize=6)
        paths.append(_save(fig, out_dir / "fig1c_per_suite.png"))
    return paths


# --------------------------------------------------------------------- Table 2
def fig_table2(table: Dict, out_dir) -> List[Path]:
    """Per-policy AUROC heatmaps, the Avg. bars and the Ens.-vs-oracle gap."""
    _style()
    out_dir = Path(out_dir)
    paths: List[Path] = []
    shifts = table.get("shifts") or []
    rows = [r for r in (table.get("rows") or []) if r]
    for policy, cells in (table.get("cells") or {}).items():
        mat = np.full((len(rows), len(shifts)), np.nan)
        for i, row in enumerate(rows):
            for j, shift in enumerate(shifts):
                v = (cells.get(row) or {}).get(shift)
                if v is not None:
                    mat[i, j] = float(v)
        if np.all(~np.isfinite(mat)):
            continue
        fig, ax = plt.subplots(figsize=(1.5 * len(shifts) + 2.4, 0.55 * len(rows) + 1.6))
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.4, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(shifts)))
        ax.set_xticklabels([SHIFT_LABELS.get(s, s) for s in shifts], rotation=20)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(["ensemble (supervised)" if r == "ensemble" else r.replace("_", " ")[:26]
                            for r in rows], fontsize=8)
        for i in range(len(rows)):
            for j in range(len(shifts)):
                if np.isfinite(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        ax.set_title(f"AUROC — {POLICY_LABELS.get(policy, policy)}")
        paths.append(_save(fig, out_dir / f"fig2a_heatmap_{policy}.png"))

    policies = list((table.get("cells") or {}).keys())
    if policies:
        fig, ax = plt.subplots(figsize=(1.1 * len(rows) + 2, 3.2))
        width = 0.8 / max(len(policies), 1)
        for i, policy in enumerate(policies):
            vals = [table["avg"].get(policy, {}).get(r) for r in rows]
            xs = [j + (i - (len(policies) - 1) / 2) * width for j in range(len(rows))]
            ax.bar([x for x, v in zip(xs, vals) if v is not None],
                   [v for v in vals if v is not None], width=width,
                   label=POLICY_LABELS.get(policy, policy))
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels(["ensemble\n(supervised)" if r == "ensemble" else r.replace("_", "\n")[:20]
                            for r in rows], fontsize=7, rotation=30)
        ax.set_ylabel("AUROC (Avg. over shifts)")
        ax.set_ylim(0.3, 1.02)
        ax.legend(fontsize=8)
        paths.append(_save(fig, out_dir / "fig2b_avg_bars.png"))

        fig, ax = plt.subplots(figsize=(1.3 * len(shifts) + 2, 3.0))
        width = 0.8 / max(len(policies), 1)
        for i, policy in enumerate(policies):
            cells = table["cells"][policy]
            ens = [cells.get("ensemble", {}).get(s) for s in shifts]
            ora = [cells.get("oracle", {}).get(s) for s in shifts]
            xs = [j + (i - (len(policies) - 1) / 2) * width for j in range(len(shifts))]
            ax.plot(xs, [v if v is not None else np.nan for v in ens], "o-", ms=4,
                    color=SIGNAL_COLORS["ensemble"],
                    label=f"{POLICY_LABELS.get(policy, policy)} Ens. (supervised)")
            ax.plot(xs, [v if v is not None else np.nan for v in ora], "s--", ms=4,
                    alpha=0.7, label=f"{POLICY_LABELS.get(policy, policy)} Oracle")
        ax.set_xticks(range(len(shifts)))
        ax.set_xticklabels([SHIFT_LABELS.get(s, s) for s in shifts], rotation=20)
        ax.set_ylabel("AUROC")
        ax.set_ylim(0.4, 1.02)
        ax.legend(fontsize=6, ncol=2)
        ax.set_title("Supervised ensemble vs post-hoc selection oracle")
        paths.append(_save(fig, out_dir / "fig2c_ens_vs_oracle.png"))
    return paths


# --------------------------------------------------------------------- Table 3
def fig_table3(table: Dict, out_dir) -> List[Path]:
    """Realised FPR/TPR at the conformal point, per signal and per policy."""
    _style()
    out_dir = Path(out_dir)
    paths: List[Path] = []
    policies = [p for p in (table.get("policies") or {}) if p]
    if not policies:
        return paths
    signals = [s for s in SIGNAL_COLORS if s != "ensemble"]
    alpha = table.get("alpha")
    fig, axes = plt.subplots(1, len(policies), figsize=(3.6 * len(policies), 3.2),
                             sharey=True, squeeze=False)
    for ax, policy in zip(axes[0], policies):
        per = table["policies"][policy].get("per_signal") or {}
        xs = np.arange(len(signals))
        fpr = [per.get(s, {}).get("fpr_nom") for s in signals]
        tpr = [per.get(s, {}).get("tpr") for s in signals]
        ax.bar(xs - 0.2, [v if v is not None else np.nan for v in fpr], 0.4,
               label=r"FPR$_{nom}$", color="tab:red", alpha=0.7)
        ax.bar(xs + 0.2, [v if v is not None else np.nan for v in tpr], 0.4, label="TPR",
               color="tab:blue", alpha=0.7)
        if isinstance(alpha, (int, float)):
            ax.axhline(alpha, color="k", ls="--", lw=0.9, label=r"$\alpha$")
        ax.set_xticks(xs)
        ax.set_xticklabels([s[:6] for s in signals], rotation=45, fontsize=7)
        ax.set_title(POLICY_LABELS.get(policy, policy), fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=6)
    axes[0][0].set_ylabel("rate")
    paths.append(_save(fig, out_dir / "fig3a_fpr_tpr_bars.png"))

    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    for policy in policies:
        per = table["policies"][policy].get("per_signal") or {}
        xs = [(per.get(s, {}).get("fpr_nom") or np.nan) for s in signals]
        ys = [(per.get(s, {}).get("tpr") or np.nan) for s in signals]
        ax.scatter(xs, ys, s=24, label=POLICY_LABELS.get(policy, policy))
        for x, y, s in zip(xs, ys, signals):
            if np.isfinite(x) and np.isfinite(y):
                ax.annotate(s[:4], (x, y), fontsize=5, alpha=0.7)
    if isinstance(alpha, (int, float)):
        ax.axvline(alpha, color="k", ls="--", lw=0.9)
    ax.set_xlabel(r"FPR$_{nom}$ (target $\leq\alpha$)")
    ax.set_ylabel("TPR")
    ax.set_title("Conformal operating point per signal")
    ax.legend(fontsize=7)
    paths.append(_save(fig, out_dir / "fig3b_fpr_vs_tpr.png"))
    return paths


# --------------------------------------------------------------------- Table 4
def fig_table4(table: Dict, out_dir) -> List[Path]:
    """Lead-time distributions and the early/late/missed breakdown."""
    _style()
    out_dir = Path(out_dir)
    paths: List[Path] = []
    policies = [p for p in (table.get("policies") or {}) if p]
    if not policies:
        return paths
    signals = [s for s in SIGNAL_COLORS if s != "ensemble"]
    fig, axes = plt.subplots(1, len(policies), figsize=(3.6 * len(policies), 3.0),
                             sharey=True, squeeze=False)
    for ax, policy in zip(axes[0], policies):
        entry = table["policies"][policy]
        data = [
            (entry.get("signals") or {}).get(s, {}).get("last_contact", {}).get("lead_times") or []
            for s in signals
        ]
        if any(d for d in data):
            ax.boxplot(data, showfliers=False)
            ax.set_xticks(range(1, len(signals) + 1))
            ax.set_xticklabels([s[:6] for s in signals])
            ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_title(POLICY_LABELS.get(policy, policy), fontsize=9)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    axes[0][0].set_ylabel(r"lead time $\Delta$ (control steps)")
    paths.append(_save(fig, out_dir / "fig4a_lead_distributions.png"))

    fig, ax = plt.subplots(figsize=(1.2 * len(signals) + 1.5, 3.0))
    width = 0.8 / max(len(policies), 1)
    for i, policy in enumerate(policies):
        entry = table["policies"][policy]
        early = [
            (entry.get("signals") or {}).get(s, {}).get("last_contact", {}).get("early")
            for s in signals
        ]
        xs = [j + (i - (len(policies) - 1) / 2) * width for j in range(len(signals))]
        ax.bar([x for x, v in zip(xs, early) if v is not None],
               [100 * v for v in early if v is not None], width=width,
               label=POLICY_LABELS.get(policy, policy))
    ax.set_xticks(range(len(signals)))
    ax.set_xticklabels([s[:6] for s in signals], rotation=45, fontsize=7)
    ax.set_ylabel(r"\%early (detected before onset)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=7)
    paths.append(_save(fig, out_dir / "fig4b_early_bars.png"))
    return paths


# --------------------------------------------------------------------- Table 5
def fig_table5(table: Dict, out_dir) -> List[Path]:
    """One panel per ablation factor: AUROC (or Δ) vs the settings."""
    _style()
    out_dir = Path(out_dir)
    paths: List[Path] = []
    policies = [p for p in (table.get("policies") or {}) if p]
    if not policies:
        return paths
    plan = [
        ("samples", "fig5a_samples_k.png", "samples $K$"),
        ("density", "fig5b_density_model.png", "density model"),
        ("time_bins", "fig5c_time_bins.png", "time bins $J$"),
        ("aggregation", "fig5d_aggregation.png", "aggregation"),
        ("onset", "fig5e_onset.png", "onset definition (median Δ)"),
        ("n_cal", "fig5f_calib_size.png", "calibration size $n$"),
        ("alpha", "fig5g_alpha.png", r"$\alpha$"),
    ]
    for factor, fname, label in plan:
        settings = []
        for policy in policies:
            for item in (table["policies"][policy] or {}).get(factor, []):
                if item["setting"] not in settings:
                    settings.append(item["setting"])
        if not settings:
            continue
        fig, ax = plt.subplots(figsize=(max(3.2, 0.9 * len(settings) + 1.6), 3.0))
        width = 0.8 / max(len(policies), 1)
        for i, policy in enumerate(policies):
            items = {it["setting"]: it for it in (table["policies"][policy] or {}).get(factor, [])}
            xs = [j + (i - (len(policies) - 1) / 2) * width for j in range(len(settings))]
            if factor == "onset":
                ys = [items.get(s, {}).get("lead") for s in settings]
                ylabel = r"median $\Delta$ (steps)"
            elif factor == "alpha":
                ys = [items.get(s, {}).get("tpr") for s in settings]
                ylabel = "TPR"
            else:
                ys = [items.get(s, {}).get("auroc") for s in settings]
                ylabel = "AUROC"
            ax.bar([x for x, v in zip(xs, ys) if v is not None],
                   [v for v, vv in zip(ys, ys) if v is not None], width=width,
                   label=POLICY_LABELS.get(policy, policy))
        ax.set_xticks(range(len(settings)))
        ax.set_xticklabels(settings, fontsize=8)
        ax.set_xlabel(label)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7)
        paths.append(_save(fig, out_dir / fname))
    return paths


# --------------------------------------------------------------------- driver
PAPER_DIR = Path(__file__).resolve().parents[2] / "paper"
TABLE_DIRS = {
    "table1": PAPER_DIR / "tab1_success_rate",
    "table2": PAPER_DIR / "tab2_auroc",
    "table3": PAPER_DIR / "tab3_conformal",
    "table4": PAPER_DIR / "tab4_lead_time",
    "table5": PAPER_DIR / "tab5_ablation",
}
FIGURES = {
    "table1": fig_table1,
    "table2": fig_table2,
    "table3": fig_table3,
    "table4": fig_table4,
    "table5": fig_table5,
}


def render_all_figures(tables: Dict[str, Dict], paper_dir=None) -> Dict[str, List[str]]:
    """Draw every figure into its ``paper/tab*`` directory."""
    from pathlib import Path as _Path

    base = _Path(paper_dir) if paper_dir else PAPER_DIR
    dirs = {k: base / v.name for k, v in TABLE_DIRS.items()}
    out: Dict[str, List[str]] = {}
    errors = []
    for name, renderer in FIGURES.items():
        payload = tables.get(name) or {}
        target = dirs[name] / "figures"
        try:
            paths = renderer(payload, target) if payload else []
        except Exception as exc:  # a broken figure must not lose the tables
            print(f"  [figure error] {name}: {type(exc).__name__}: {exc}")
            errors.append(f"{name}: {exc}")
            paths = []
        out[name] = [str(p) for p in paths]
        for path in paths:
            print(f"  figure -> {path}")
    if errors:
        raise RuntimeError("Tables were saved, but figure generation failed: " + "; ".join(errors))
    return out



