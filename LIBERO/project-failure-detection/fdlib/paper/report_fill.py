"""Fill ONLY SmolVLA table entries in the supplied report, preserving other cells.

Publishing requires all selected real suite/seed runs and their analyses. No smoke run,
synthetic test, guessed baseline, or incomplete collection can populate the paper.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from fdlib.paper.aggregate import load_manifests, load_reports
from fdlib.paper.protocol import get_preset
from fdlib.paper.scope import active_seeds
from fdlib.paper.tables import render_all, _num, _int, SIGNAL_LABELS, SHIFT_COLUMNS

TABLE_RE = re.compile(r"\\begin\{(table\*?)\}.*?\\end\{\1\}", re.S)
LABELS = {"tab:nominal": "table1", "tab:auroc": "table2", "tab:conformal": "table3",
          "tab:lead": "table4", "tab:ablation": "table5"}


def smol_block(table):
    start = re.search(r"^[ \t]*\\multirow\{\d+\}\{\*\}\{SmolVLA\}", table, re.M)
    if not start:
        raise ValueError("rendered SmolVLA block is missing")
    end = re.search(r"^[ \t]*\\(?:midrule|bottomrule)", table[start.end():], re.M)
    return table[start.start():start.end() + end.start()].strip("\n")


def replace_block(table, block, per_signal=None):
    start = re.search(r"^[ \t]*\\multirow\{\d+\}\{\*\}\{SmolVLA\}", table, re.M)
    if start:
        end = re.search(r"^[ \t]*\\(?:midrule|bottomrule)", table[start.end():], re.M)
        stop = start.end() + end.start()
        values = [row_parts(line)[0][2:] for line in block.splitlines() if "&" in line and r"\\" in line]
        aliases = {"disagreement": "action_disagreement", "temporal": "temporal_inconsistency",
                   "obs-density": "obs_density", "time-state": "time_state_density",
                   "multimodal": "multimodal_anomaly"}
        lines, index = [], 0
        for line in table[start.start():stop].splitlines(keepends=True):
            if "&" in line and r"\\" in line:
                parts, _ = row_parts(line)
                replacement = values[index]
                named = re.search(r"\((disagreement|temporal|obs-density|time-state|multimodal)\)", parts[1])
                if named and per_signal is not None:
                    item = per_signal[aliases[named[1]]]
                    replacement = [_num(item[key]) for key in ("fpr_nom", "fpr_shift", "tpr")]
                line = update_row(line, dict(enumerate(replacement, start=2)))
                index += 1
            lines.append(line)
        if index != len(values):
            raise ValueError("existing SmolVLA rows do not match the result schema")
        return table[:start.start()] + "".join(lines) + table[stop:]
    return table.replace(r"    \bottomrule", "    \\midrule\n" + block + "\n    \\bottomrule")


def row_parts(line):
    body, tail = line.rsplit(r"\\", 1)
    return [part.strip() for part in body.split("&")], tail


def row_line(parts, tail=""):
    return "    " + " & ".join(parts) + r" \\" + tail


def update_row(line, replacements=None, append=()):
    """Change selected cell contents without rewriting other cells or whitespace."""
    body, tail = line.rsplit(r"\\", 1)
    cells = body.split("&")
    for index, value in (replacements or {}).items():
        old = cells[index]
        leading = re.match(r"\s*", old).group()
        trailing = re.search(r"\s*$", old).group()
        value = re.sub(r"\\textbf\{([^{}]+)\}", r"\1", value)
        if re.fullmatch(r"\\textbf\{[^{}]+\}", old.strip()):
            value = r"\textbf{" + value + "}"
        cells[index] = leading + value + trailing
    body = "&".join(cells)
    for value in append:
        body += "& " + value + " "
    return body + r"\\" + tail


def extend_columns(table, n):
    return re.sub(r"(\\begin\{tabular\}\{)([lc]+)(\})",
                  lambda m: m[1] + m[2] + "c" * n + m[3], table, count=1)


def fill_lead(table, payload):
    header = next(line for line in table.splitlines() if r"\multicolumn{2}" in line)
    policies = re.findall(r"\\multicolumn\{2\}\{c\}\{([^}]+)\}", header)
    adding = "SmolVLA" not in policies
    index = len(policies) if adding else policies.index("SmolVLA")
    if adding:
        table = extend_columns(table, 2)
    signals = ["action_disagreement", "temporal_inconsistency", "obs_density",
               "time_state_density", "multimodal_anomaly", "ensemble"]
    keys = dict(zip(["(a)", "(b)", "(c)", "(d)", "(e)", "Ens."], signals))
    entry = payload["policies"]["smolvla"]
    lines = []
    for line in table.splitlines():
        if adding and r"\cmidrule" in line:
            line += rf"\cmidrule(lr){{{2 + 2 * index}-{3 + 2 * index}}}"
        if "&" in line and r"\\" in line:
            parts, tail = row_parts(line)
            if adding and r"\multicolumn{2}" in line:
                line = update_row(line, append=[r"\multicolumn{2}{c}{SmolVLA}"])
            elif adding and parts[0] == "Signal":
                line = update_row(line, append=[r"med.\ $\Delta$", r"\%early"])
            else:
                key = next((key for key in keys if parts[0].startswith(key)), None)
                if key:
                    name = keys[key]
                    cell = entry["ensemble"] if name == "ensemble" else entry["signals"][name]["last_contact"]
                    values = [_int(cell.get("median")),
                              "-" if cell.get("early") is None else f"{100 * cell['early']:.0f}"]
                    if adding:
                        line = update_row(line, append=values)
                    else:
                        line = update_row(line, dict(enumerate(values, start=1 + 2 * index)))
        lines.append(line)
    return "\n".join(lines)


def factor_name(line):
    if "samples" in line:
        return "samples"
    if "density model" in line:
        return "density"
    if "time bins" in line:
        return "time_bins"
    if "Aggregation" in line:
        return "aggregation"
    if "Onset" in line:
        return "onset"
    if "Calib." in line:
        return "n_cal"
    if r"\alpha" in line:
        return "alpha"
    raise ValueError(f"unrecognised ablation factor: {line}")


def setting_name(setting, factor):
    setting = setting.replace("$k$", "k").replace("$T-50$", "T50")
    setting = re.sub(r"\$.*?\$", "", setting).replace(r"\_", "_").strip().lower()
    compact = re.sub(r"[^a-z0-9.]", "", setting)
    aliases = {"kNN".lower(): "knn", "mahalanobis": "mahalanobis", "gaussian": "gaussian",
               "runningmax": "max", "runningmean": "mean", "lastcontact": "last_contact",
               "progressstall": "progress_stall", "fixedt50steps": "fixed_T50",
               "fixedt50": "fixed_T50", "1notime": "1"}
    return aliases.get(compact, compact)


def fill_auprc(table, reports):
    import numpy as np
    numbers = {}
    for signal in list(SIGNAL_LABELS)[:6]:
        values = []
        for shift in SHIFT_COLUMNS:
            items = []
            for report in reports:
                cell = report["cells"].get(shift, {})
                item = cell.get("ensemble") if signal == "ensemble" else cell.get("signals", {}).get(signal)
                value = (item or {}).get("auprc")
                if value is not None and np.isfinite(value):
                    items.append(value)
            values.append(float(np.mean(items)) if items else None)
        mean = float(np.mean([v for v in values if v is not None])) if any(v is not None for v in values) else None
        numbers[signal] = [_num(v) for v in values + [mean]]
    lines = []
    for line in table.splitlines():
        if re.match(r"\s*SmolVLA\s*&", line):
            parts, _ = row_parts(line)
            if "(a)--(e)" in parts[1]:
                # The original row names all six signals; keep that row and place
                # the six corresponding numbers in each cell in the same order.
                values = [r"\shortstack{" + r" \\ ".join(row[i] for row in numbers.values()) + "}"
                          for i in range(len(SHIFT_COLUMNS) + 1)]
            else:
                signal = next(key for key in numbers if SIGNAL_LABELS[key] == parts[1]
                              or (key == "ensemble" and parts[1].startswith("Ens.")))
                values = numbers[signal]
            line = update_row(line, dict(enumerate(values, start=2)))
        lines.append(line)
    return "\n".join(lines)


def fill_last_column(table, replacements):
    lines = []
    for line in table.splitlines():
        if "&" in line and r"\\" in line:
            parts, tail = row_parts(line)
            key = next((key for key in replacements if parts[0].startswith(key)), None)
            if key:
                line = update_row(line, {len(parts) - 1: replacements[key]})
        lines.append(line)
    return "\n".join(lines)


def fill_ablation(table, payload):
    header = next(line for line in table.splitlines() if "Factor & Setting" in line)
    columns, _ = row_parts(header)
    adding = "SmolVLA" not in columns
    index = len(columns) if adding else columns.index("SmolVLA")
    if adding:
        table = extend_columns(table, 1)
    rows = {(factor, item["setting"]): item
            for factor, items in payload["policies"]["smolvla"].items() for item in items}
    factor, lines = None, []
    for line in table.splitlines():
        if r"\multirow" in line:
            factor = factor_name(line)
        if "&" in line and r"\\" in line:
            parts, tail = row_parts(line)
            if parts[0] == "Factor":
                if adding:
                    line = update_row(line, append=["SmolVLA"])
            elif factor is not None:
                setting = setting_name(parts[1], factor)
                item = rows.get((factor, setting), {})
                if factor == "onset":
                    value = _int(item.get("lead"))
                elif factor == "alpha":
                    value = f"{_num(item.get('fpr_nom'))} / {_num(item.get('tpr'))}"
                else:
                    value = _num(item.get("auroc"))
                if adding:
                    line = update_row(line, append=[value])
                else:
                    line = update_row(line, {index: value})
        lines.append(line)
    return "\n".join(lines)


def fill_table(table, name, tables, rendered):
    if name == "table1":
        replacement = next(line for line in rendered[name].splitlines() if re.match(r"\s*SmolVLA\s*&", line))
        if re.search(r"^\s*SmolVLA\s*&[^\n]*", table, re.M):
            values = row_parts(replacement)[0][1:]
            return re.sub(r"^[ \t]*SmolVLA\s*&[^\n]*",
                          lambda match: update_row(match.group(), dict(enumerate(values, start=1))),
                          table, flags=re.M)
        return table.replace(r"    \bottomrule", replacement + "\n    \\bottomrule")
    if name in ("table2", "table3"):
        block = smol_block(rendered[name])
        block = re.sub(r"\\textbf\{([^{}]+)\}", r"\1", block)
        if name == "table3":
            block = re.sub(r"((?:best|worst) single) \([^)]+\)", r"\1", block)
        if "Ens. (sup.)" not in table:
            block = block.replace("Ens. (sup.)", "Ens.")
        per_signal = tables[name]["policies"]["smolvla"].get("per_signal") if name == "table3" else None
        return replace_block(table, block, per_signal)
    if name == "table4":
        return fill_lead(table, tables[name])
    if name == "table5":
        return fill_ablation(table, tables[name])
    raise ValueError(name)


def publish(root, report_dir, seeds=None):
    root, report_dir = Path(root).resolve(), Path(report_dir).resolve()
    seeds = active_seeds(root, seeds)
    proto = get_preset("paper_baselines", out_root=str(root), policies=["smolvla"], seeds=seeds)
    manifests, reports = load_manifests(proto), load_reports(proto)
    expected = {(suite, seed) for suite in proto.suites for seed in proto.seeds}
    if {(r["suite"], r["seed"]) for r in reports} != expected:
        raise RuntimeError(f"all 3 suites x {len(seeds)} selected seeds must be analysed before filling the paper")
    if ({(m["suite"], m["seed"]) for m in manifests} != expected
            or any(m.get("status") != "complete" or len(m.get("episodes", [])) != 920
                                  for m in manifests)):
        raise RuntimeError(f"all {920 * len(expected)} selected real SmolVLA episodes must be complete before publication")
    if any(r["n_cal"] < 19 for r in reports):
        raise RuntimeError("at least one run lacks enough successful calibration episodes for alpha=.05")
    tables = {f"table{i}": json.loads((proto.aggregate_dir / f"table{i}.json").read_text())
              for i in range(1, 6)}
    for name, payload in tables.items():
        if payload.get("status", {}).get("smolvla") != "ok":
            raise RuntimeError(f"SmolVLA {name} is not complete")
        experiment = payload.get("experiment", {})
        recorded = experiment.get("protocol", {})
        if (recorded.get("seeds") != seeds or experiment.get("n_runs") != len(expected)
                or set(recorded.get("suites", [])) != set(proto.suites)):
            raise RuntimeError(f"SmolVLA {name} was aggregated from a different run selection")
    rendered = render_all(tables)
    from fdlib.paper.profile_smolvla import profile
    timing = profile(proto)["mean_ms"]
    timing_rows = dict(zip(["Policy forward", "(a)", "(b)", "(c)", "(d)", "(e)"],
                          [_num(timing[key]) for key in ["policy_forward", "action_disagreement",
                           "temporal_inconsistency", "obs_density", "time_state_density", "multimodal_anomaly"]]))
    edits, count = [], 0
    for path in sorted((report_dir / "sections").glob("*.tex")):
        original = path.read_text()

        def replace(match):
            nonlocal count
            table = match.group()
            label = re.search(r"\\label\{([^}]+)\}", table)
            if label and label[1] in LABELS:
                count += 1
                return fill_table(table, LABELS[label[1]], tables, rendered)
            if label and label[1] == "tab:app-auprc":
                return fill_auprc(table, reports)
            if label and label[1] == "tab:cost":
                return fill_last_column(table, timing_rows)
            if label and label[1] == "tab:app-policy":
                return fill_last_column(table, {"Prediction horizon": "8", "Execution horizon": "1",
                                               "Sampling steps": "10", "Seeds": str(len(seeds))})
            if label and label[1] == "tab:app-shifts":
                return fill_last_column(table, {key: "0.50" for key in
                                               ["Layout", "Occlusion", "Paraphrase", "Appearance"]})
            return table

        updated = TABLE_RE.sub(replace, original)
        if updated != original:
            edits.append((path, original, updated))
    if count != 20:
        raise RuntimeError(f"expected 20 corresponding tables including 21--25; found {count}")
    backup = root / "report_before_filling"
    backup.mkdir(exist_ok=True)
    audit = {"tables_filled": count, "files": [], "source_runs": [
        {"suite": r["suite"], "seed": r["seed"], "n_fit": r["n_fit"], "n_cal": r["n_cal"]}
        for r in reports]}
    for path, original, updated in edits:
        shutil.copy2(path, backup / path.name)
        temporary = path.with_suffix(".tex.tmp")
        temporary.write_text(updated)
        temporary.replace(path)
        audit["files"].append({"path": str(path),
                               "before_sha256": hashlib.sha256(original.encode()).hexdigest(),
                               "after_sha256": hashlib.sha256(updated.encode()).hexdigest()})
    (root / "report_fill_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"Filled SmolVLA in {count} report tables, including Tables 21--25.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()
    publish(args.root, args.report_dir, args.seeds)


if __name__ == "__main__":
    main()
