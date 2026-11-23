"""LaTeX rendering of the five tables — the skeletons are the paper's, verbatim.

Every function takes the JSON produced by :mod:`fdlib.paper.aggregate` and returns a
complete ``table`` environment.  A missing number is always rendered ``-``; ``n/a`` is
only emitted where the protocol says the cell cannot exist (paraphrase for the
language-free policies).  Bold marks the best signal per column inside a policy block,
computed from the numbers in the table itself, not hard-coded.
"""

from typing import Dict, List, Optional, Sequence

SIGNAL_LABELS = {
    "action_disagreement": "(a) Sample disagreement",
    "temporal_inconsistency": "(b) Temporal inconsistency",
    "obs_density": "(c) Obs.-embedding density",
    "time_state_density": "(d) Time-cond.\\ density",
    "multimodal_anomaly": "(e) Multimodal anomaly",
    "ensemble": "Ens. (sup.)",
    "oracle": "Oracle-shift",
}
SHIFT_LABELS = {
    "object_layout": "Layout",
    "occlusion": "Occlusion",
    "paraphrase": "Paraphrase",
    "appearance": "Appearance",
    "nominal": "Nominal",
}
#: short headers used by Table 1 (the paper's column names)
SHIFT_SHORT = {
    "nominal": "Nominal",
    "object_layout": "Layout",
    "occlusion": "Occl.",
    "paraphrase": "Para.",
    "appearance": "Appear.",
}
SIGNAL_SHORT = {
    "action_disagreement": "disagreement",
    "temporal_inconsistency": "temporal",
    "obs_density": "obs-density",
    "time_state_density": "time-state",
    "multimodal_anomaly": "multimodal",
}
POLICY_LABELS = {"dp": "DP", "fm": "FM", "smolvla": "SmolVLA", "knn": "kNN-BC"}
POLICY_ORDER = ["dp", "knn", "smolvla", "fm"]
#: the four columns of Table 2, in the paper's order
SHIFT_COLUMNS = ["object_layout", "occlusion", "paraphrase", "appearance"]


def _num(x, nd: int = 2) -> str:
    if x is None:
        return "-"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    if v != v:  # NaN
        return "-"
    return f"{v:.{nd}f}"


def _int(x) -> str:
    if x is None:
        return "-"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "-"
    if v != v:
        return "-"
    return f"{v:+.0f}"


def _policies(table: Dict) -> List[str]:
    present = set(table.get("cells", {}) or {}) | set(table.get("status", {}))
    if isinstance(table.get("policies"), dict):
        present |= set(table["policies"])
    order = [p for p in POLICY_ORDER if p in present]
    order += [p for p in sorted(present) if p not in POLICY_ORDER]
    return order or ["dp", "knn", "smolvla"]


# --------------------------------------------------------------------- Table 1
def tab1(table: Dict) -> str:
    """``tab:nominal`` — success rates (%) per policy and condition."""
    policies = _policies(table)
    conditions = table.get("conditions") or [
        "nominal",
        "object_layout",
        "occlusion",
        "paraphrase",
        "appearance",
    ]
    head = " & ".join(SHIFT_SHORT.get(c, c) for c in conditions)
    lines = [
        r"\begin{table}[tb]",
        r"  \caption{Nominal and shifted success rates (\%) per policy, averaged over the",
        r"  suites and seeds present in the run metadata. Severity is fixed unless tuning is enabled;",
        r"  the achieved success rates are reported without assuming a target band. Paraphrase is VLA-only.}",
        r"  \label{tab:nominal}",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{l%s}" % ("c" * len(conditions)),
        r"    \toprule",
        f"    Policy & {head} \\\\",
        r"    \midrule",
    ]
    for policy in policies:
        cells = table.get("cells", {}).get(policy, {})
        row = [POLICY_LABELS.get(policy, policy)]
        for cond in conditions:
            if cond == "paraphrase" and policy not in ("smolvla", "vla"):
                row.append("n/a")
                continue
            cell = cells.get(cond) or {}
            val = cell.get("mean")
            if val is None:
                row.append("-")
            else:
                text = f"{val:.1f}"
                if cell.get("std"):
                    text += rf"\,$\pm${cell['std']:.1f}"
                row.append(text)
        lines.append("    " + " & ".join(row) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# --------------------------------------------------------------------- Table 2
def tab2(table: Dict) -> str:
    """``tab:auroc`` — AUROC per (policy, signal, shift) with Avg., Ens. and oracle."""
    policies = _policies(table)
    # the paper's table always has the four shift columns; `n/a` marks the families the
    # policy cannot be exposed to (they are *dropped* in the aggregate JSON)
    shifts = list(dict.fromkeys(
        list(SHIFT_COLUMNS) + [s for s in (table.get("shifts") or []) if s]
    ))
    rows = table.get("rows") or [
        "action_disagreement",
        "temporal_inconsistency",
        "obs_density",
        "time_state_density",
        "multimodal_anomaly",
        "ensemble",
        "oracle",
    ]
    lines = [
        r"\begin{table*}[tb]",
        r"  \caption{Episode-level failure-prediction AUROC (mean over available runs; 95\% bootstrap CIs",
        r"  in \cref{app:full}) for every (policy, signal, shift) cell. ``Avg.'' averages over the",
        r"  shift families that apply to the policy. Bold marks the best signal per column within",
        r"  each policy block. Ens. (sup.) is an optional supervised leave-one-shift-out reference",
        r"  using failure labels; Oracle-shift is post-hoc selection using evaluation labels.}",
        r"  \label{tab:auroc}",
        r"  \centering",
        r"  \small",
        r"  \begin{tabular}{ll%s}" % ("c" * (len(shifts) + 1)),
        r"    \toprule",
        "    Policy & Signal & "
        + " & ".join(SHIFT_LABELS.get(s, s) for s in shifts)
        + r" & Avg. \\",
        r"    \midrule",
    ]
    for pi, policy in enumerate(policies):
        cells = table.get("cells", {}).get(policy, {})
        avg = table.get("avg", {}).get(policy, {})
        best = {}
        for shift in shifts:
            cand = {}
            for row in rows:
                if row in ("ensemble", "oracle"):
                    continue
                v = cells.get(row, {}).get(shift)
                if v is not None and v == v:
                    cand[row] = float(v)
            if cand:
                best[shift] = max(cand, key=lambda k: cand[k])
        for row in rows:
            label = SIGNAL_LABELS.get(row, row)
            vals = []
            for shift in shifts:
                if (
                    shift == "paraphrase"
                    and policy not in ("smolvla", "vla")
                ):
                    vals.append("n/a")
                    continue
                text = _num(cells.get(row, {}).get(shift))
                if best.get(shift) == row and text != "-":
                    text = rf"\textbf{{{text}}}"
                vals.append(text)
            vals.append(_num(avg.get(row)))
            prefix = (
                rf"    \multirow{{{len(rows)}}}{{*}}{{{POLICY_LABELS.get(policy, policy)}}}"
                if row == rows[0]
                else "    "
            )
            lines.append(prefix + rf" & {label} & " + " & ".join(vals) + r" \\")
        if pi < len(policies) - 1:
            lines.append(r"    \midrule")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"]
    return "\n".join(lines)


# --------------------------------------------------------------------- Table 3
def tab3(table: Dict) -> str:
    """``tab:conformal`` — FPR_nom / FPR_shift / TPR at the conformal operating point."""
    policies = _policies(table)
    alpha = table.get("alpha")
    alpha_txt = f"{alpha:.2f}" if isinstance(alpha, (int, float)) else r"\alpha"
    lines = [
        r"\begin{table}[tb]",
        rf"  \caption{{Conformal alarms at $\alpha={alpha_txt}$, averaged over shifts. "
        r"FPR$_{\text{nom}}$ is",
        r"  measured on held-out nominal successes; the nominal bound requires exchangeable episodes;",
        r"  FPR$_{\text{shift}}$ on shifted successes (no guarantee). TPR is measured on shifted",
        r"  failures.}",
        r"  \label{tab:conformal}",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{3.5pt}",
        r"  \begin{tabular}{llccc}",
        r"    \toprule",
        r"    Policy & Signal & FPR$_{\text{nom}}$ & FPR$_{\text{shift}}$ & TPR \\",
        r"    \midrule",
    ]
    for pi, policy in enumerate(policies):
        entry = table.get("policies", {}).get(policy)
        if not entry:
            lines.append(
                rf"    \multirow{{3}}{{*}}{{{POLICY_LABELS.get(policy, policy)}}}"
                r" & best single & - & - & - \\"
            )
            lines.append(r"                        & worst single& - & - & - \\")
            lines.append(r"                        & Ens. (sup.) & - & - & - \\")
        else:
            best, worst, ens = entry["best_single"], entry["worst_single"], entry["ensemble"]
            lines.append(
                rf"    \multirow{{3}}{{*}}{{{POLICY_LABELS.get(policy, policy)}}}"
                rf" & best single ({SIGNAL_SHORT.get(best.get('signal'), best.get('signal', '-'))}) & "
                rf"{_num(best.get('fpr_nom'))} & {_num(best.get('fpr_shift'))} & {_num(best.get('tpr'))} \\"
            )
            lines.append(
                rf"                        & worst single ({SIGNAL_SHORT.get(worst.get('signal'), worst.get('signal', '-'))})& "
                rf"{_num(worst.get('fpr_nom'))} & {_num(worst.get('fpr_shift'))} & {_num(worst.get('tpr'))} \\"
            )
            lines.append(
                rf"                        & Ens. (sup.) & "
                rf"{_num(ens.get('fpr_nom'))} & {_num(ens.get('fpr_shift'))} & {_num(ens.get('tpr'))} \\"
            )
        if pi < len(policies) - 1:
            lines.append(r"    \midrule")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# --------------------------------------------------------------------- Table 4
def tab4(table: Dict) -> str:
    """``tab:lead`` — median lead time Δ and %early, pooled over shifts."""
    policies = _policies(table)
    rows = [
        "action_disagreement",
        "temporal_inconsistency",
        "obs_density",
        "time_state_density",
        "multimodal_anomaly",
        "ensemble",
    ]
    labels = {
        "action_disagreement": "(a)",
        "temporal_inconsistency": "(b)",
        "obs_density": "(c)",
        "time_state_density": "(d)",
        "multimodal_anomaly": "(e)",
        "ensemble": "Ens. (sup.)",
    }
    cmid = "".join(
        rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(policies))
    )
    lines = [
        r"\begin{table}[tb]",
        r"  \caption{Lead time at $\alpha=0.05$, pooled over shifts: median $\Delta$ in control",
        r"  steps and percentage of failures detected before onset (\%early).}",
        r"  \label{tab:lead}",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{tabular}{l%s}" % ("cc" * len(policies)),
        r"    \toprule",
        "     & "
        + " & ".join(rf"\multicolumn{{2}}{{c}}{{{POLICY_LABELS.get(p, p)}}}" for p in policies)
        + r" \\",
        "    " + cmid,
        r"    Signal & " + " & ".join([r"med.\ $\Delta$ & \%early"] * len(policies)) + r" \\",
        r"    \midrule",
    ]
    for row in rows:
        cells = []
        for policy in policies:
            entry = table.get("policies", {}).get(policy) or {}
            if row == "ensemble":
                ens = entry.get("ensemble") or {}
                med, early = ens.get("median_of_medians"), ens.get("early")
            else:
                block = (entry.get("signals") or {}).get(row, {}).get("last_contact") or {}
                med, early = block.get("median"), block.get("early")
            cells.append(_int(med))
            cells.append("-" if early is None else f"{100 * float(early):.0f}")
        lines.append(f"    {labels[row]} & " + " & ".join(cells) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# --------------------------------------------------------------------- Table 5
FACTOR_ROWS = [
    ("samples", "(a) samples $K$"),
    ("density", "(c) density model"),
    ("time_bins", "(d) time bins $J$"),
    ("aggregation", "Aggregation"),
    ("onset", "Onset $t^\\star$"),
    ("n_cal", "Calib.\\ size $n$"),
    ("alpha", r"$\alpha$ (FPR / TPR)"),
]


def tab5(table: Dict) -> str:
    """``tab:ablation`` — seven-factor ablation, default marked with a dagger."""
    policies = _policies(table)
    lines = [
        r"\begin{table}[tb]",
        r"  \caption{Ablations, reported as AUROC averaged over shifts and suites. Defaults are",
        r"  marked $\dagger$. Rows for the onset definition report median lead time $\Delta$, and",
        r"  rows for the conformal level $\alpha$ report realised FPR$_{\text{nom}}$ / TPR,",
        r"  instead of AUROC.}",
        r"  \label{tab:ablation}",
        r"  \centering",
        r"  \small",
        r"  \setlength{\tabcolsep}{4pt}",
        r"  \begin{tabular}{ll%s}" % ("c" * len(policies)),
        r"    \toprule",
        "    Factor & Setting & "
        + " & ".join(POLICY_LABELS.get(p, p) for p in policies)
        + r" \\",
        r"    \midrule",
    ]
    for fi, (factor, label) in enumerate(FACTOR_ROWS):
        settings: Dict[str, Dict[str, Dict]] = {}
        for policy in policies:
            for item in (table.get("policies", {}).get(policy) or {}).get(factor, []):
                settings.setdefault(item["setting"], {})[policy] = item
        if not settings:
            continue
        first = True
        for setting, by_policy in settings.items():
            values = []
            for policy in policies:
                item = by_policy.get(policy)
                if item is None:
                    values.append("-")
                elif factor == "onset":
                    values.append(_int(item.get("lead")))
                elif factor == "alpha":
                    values.append(f"{_num(item.get('fpr_nom'))} / {_num(item.get('tpr'))}")
                else:
                    values.append(_num(item.get("auroc")))
            is_default = any(bool(i.get("default")) for i in by_policy.values())
            setting_txt = setting + (r"$^\dagger$" if is_default else "")
            prefix = (
                rf"    \multirow{{{len(settings)}}}{{*}}{{{label}}}" if first else "    "
            )
            lines.append(prefix + f" & {setting_txt} & " + " & ".join(values) + r" \\")
            first = False
        if fi < len(FACTOR_ROWS) - 1:
            lines.append(r"    \midrule")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


# --------------------------------------------------------------------- driver
RENDERERS = {"table1": tab1, "table2": tab2, "table3": tab3, "table4": tab4, "table5": tab5}


def render_all(tables: Dict[str, Dict], out_dir=None) -> Dict[str, str]:
    """Render the five tables; writes ``tableN.tex`` only when ``out_dir`` is given."""
    from pathlib import Path

    rendered = {}
    for name, renderer in RENDERERS.items():
        payload = tables.get(name) or {}
        text = renderer(payload) if payload else "% (no data)\n"
        rendered[name] = text
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, text in rendered.items():
            (out_dir / f"{name}.tex").write_text(text + "\n")
    return rendered



