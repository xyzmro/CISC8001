"""Synthetic parser and statistics regression checks; never publish test numbers."""
from pathlib import Path
import importlib.util
import json
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fdlib.features import DensityScorer
from fdlib.paper.report_fill import (TABLE_RE, LABELS, fill_table, row_parts, setting_name,
                                   publish, update_row, fill_auprc)
from fdlib.paper.scope import active_seeds
from fdlib.paper.tables import render_all, SHIFT_COLUMNS
from fdlib.scoring import SIGNALS


def fixture_tables():
    status = {"smolvla": "ok"}
    cell = {"mean": 17.3, "std": 0.0}
    signal_rows = list(SIGNALS) + ["ensemble", "oracle"]
    base = {"signal": SIGNALS[0], "fpr_nom": .04, "fpr_shift": .1, "tpr": .8}
    factors = {"samples": ["2", "4", "8", "16"], "density": ["knn", "gaussian", "mahalanobis"],
               "time_bins": ["1", "5", "10"], "aggregation": ["max", "mean"],
               "onset": ["last_contact", "progress_stall", "fixed_T50"],
               "n_cal": ["25", "50", "100"], "alpha": ["0.01", "0.05", "0.10"]}
    return {
        "table1": {"status": status, "cells": {"smolvla": {s: cell for s in ["nominal"] + SHIFT_COLUMNS}}},
        "table2": {"status": status, "cells": {"smolvla": {s: {h: .61 for h in SHIFT_COLUMNS} for s in signal_rows}},
                   "avg": {"smolvla": {s: .61 for s in signal_rows}}},
        "table3": {"status": status, "alpha": .05, "policies": {"smolvla": {
            "best_single": base, "worst_single": base, "ensemble": base}}},
        "table4": {"status": status, "policies": {"smolvla": {
            "signals": {s: {"last_contact": {"median": 13, "early": .25}} for s in SIGNALS},
            "ensemble": {"median": -5, "median_of_medians": -5, "early": .1}}}},
        "table5": {"status": status, "policies": {"smolvla": {
            factor: [{"setting": value, "default": False, "auroc": .62,
                      "lead": 9, "fpr_nom": .04, "tpr": .8} for value in values]
            for factor, values in factors.items()}}},
    }


def baseline_rows(table, kind):
    """Drop SmolVLA columns and compare all other data cells, including DP/kNN."""
    lines = table.splitlines()
    if kind == "table4":
        head = next(line for line in lines if r"\multicolumn{2}" in line)
        names = re.findall(r"\\multicolumn\{2\}\{c\}\{([^}]+)\}", head)
        remove = [1 + 2 * names.index("SmolVLA"), 2 + 2 * names.index("SmolVLA")] if "SmolVLA" in names else []
        match = lambda parts: parts[0].startswith(("(a)", "(b)", "(c)", "(d)", "(e)", "Ens."))
    else:
        names, _ = row_parts(next(line for line in lines if "Factor & Setting" in line))
        remove = [names.index("SmolVLA")] if "SmolVLA" in names else []
        match = lambda parts: parts[0] != "Factor"
    result = []
    for line in lines:
        if "&" not in line or r"\\" not in line:
            continue
        parts, _ = row_parts(line)
        if match(parts):
            result.append([value for i, value in enumerate(parts) if i not in remove])
    return result


class ReportFillTests(unittest.TestCase):
    def test_numeric_edit_preserves_labels_spacing_and_existing_bold(self):
        before = r"      & (a) Sample disagreement   & - & \textbf{1.00} \\" + "\n"
        after = update_row(before, {2: r"\textbf{0.87}", 3: "0.90"})
        self.assertEqual(after, before.replace(" & - & ", " & 0.87 & ").replace("1.00", "0.90"))

    def test_original_named_signal_gets_its_own_numbers_without_renaming(self):
        tables = fixture_tables()
        tables["table3"]["policies"]["smolvla"]["per_signal"] = {
            "action_disagreement": {"fpr_nom": .01, "fpr_shift": .02, "tpr": .38},
            "multimodal_anomaly": {"fpr_nom": .03, "fpr_shift": .08, "tpr": .92},
        }
        original = (r"    \multirow{3}{*}{SmolVLA} & best single (disagreement) & - & - & - \\" + "\n"
                    + r"                        & worst single (multimodal)& - & - & - \\" + "\n"
                    + r"                        & Ens. (sup.) & - & - & - \\" + "\n"
                    + r"    \bottomrule")
        result = fill_table(original, "table3", tables, render_all(tables))
        self.assertIn("best single (disagreement) & 0.01 & 0.02 & 0.38", result)
        self.assertIn("worst single (multimodal)& 0.03 & 0.08 & 0.92", result)
        self.assertEqual(fill_table(result, "table3", tables, render_all(tables)), result)

    def test_grouped_auprc_keeps_original_single_row_and_signal_label(self):
        signals = list(SIGNALS) + ["ensemble"]
        cell = {"signals": {signal: {"auprc": .1 * (i + 1)} for i, signal in enumerate(SIGNALS)},
                "ensemble": {"auprc": .6}}
        reports = [{"cells": {shift: cell for shift in SHIFT_COLUMNS}}]
        original = r"    SmolVLA & (a)--(e), Ens. & - & - & - & - & - \\"
        result = fill_auprc(original, reports)
        self.assertTrue(result.startswith("    SmolVLA & (a)--(e), Ens. & "))
        self.assertEqual(len(result.splitlines()), 1)
        self.assertEqual(result.count(r"\shortstack{0.10 \\ 0.20 \\ 0.30 \\ 0.40 \\ 0.50 \\ 0.60}"), 5)
        self.assertEqual(fill_auprc(result, reports), result)

    def test_all_twenty_corresponding_tables_preserve_other_policy_cells(self):
        workspace = Path(__file__).resolve().parents[3]
        tables = fixture_tables()
        rendered = render_all(tables)
        count = 0
        for path in (workspace / "CISC8001_Final_Report/sections").glob("*.tex"):
            for match in TABLE_RE.finditer(path.read_text()):
                before = match.group()
                label = re.search(r"\\label\{([^}]+)\}", before)
                if not label or label[1] not in LABELS:
                    continue
                kind = LABELS[label[1]]
                after = fill_table(before, kind, tables, rendered)
                self.assertIn("SmolVLA", after)
                self.assertEqual(before[:before.index(r"\begin{tabular}")],
                                 after[:after.index(r"\begin{tabular}")])
                if kind in ("table4", "table5"):
                    self.assertEqual(baseline_rows(before, kind), baseline_rows(after, kind))
                else:
                    for line in before.splitlines():
                        if re.search(r"(?:DP|kNN-BC|FM)\s*&", line) or re.search(r"\{(?:DP|kNN-BC|FM)\}", line):
                            self.assertIn(line.strip(), after)
                self.assertEqual(fill_table(after, kind, tables, rendered), after)
                count += 1
        self.assertEqual(count, 20)

    def test_partial_experiment_cannot_overwrite_paper(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "all 3 suites"):
                publish(folder, folder)

    def test_math_in_ablation_setting_names(self):
        self.assertEqual(setting_name(r"$k$-NN$^\dagger$", "density"), "knn")
        self.assertEqual(setting_name("fixed $T-50$ steps", "onset"), "fixed_T50")

    def test_selected_run_publication_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "active_scope.json").write_text(json.dumps({"seeds": [0]}))
            reports = [{"suite": suite, "seed": 0, "n_cal": 100} for suite in
                       ("libero_spatial", "libero_object", "libero_goal")]
            manifests = [{**r, "status": "complete", "episodes": [{}] * 920} for r in reports]
            directory = root / "aggregate/paper_baselines"
            directory.mkdir(parents=True)
            for i in range(1, 6):
                (directory / f"table{i}.json").write_text(json.dumps({"status": {}}))
            with patch("fdlib.paper.report_fill.load_reports", return_value=reports), \
                    patch("fdlib.paper.report_fill.load_manifests", return_value=manifests):
                # Three completed suite runs pass coverage; missing aggregate values
                # still prevent any source edit.
                with self.assertRaisesRegex(RuntimeError, "table1 is not complete"):
                    publish(root, root)
                (directory / "table1.json").write_text(json.dumps({"status": {"smolvla": "ok"},
                    "experiment": {"protocol": {"seeds": [0, 1, 2]}, "n_runs": 9}}))
                with self.assertRaisesRegex(RuntimeError, "different run selection"):
                    publish(root, root)
                manifests[-1]["episodes"].pop()
                with self.assertRaisesRegex(RuntimeError, "2760 selected real"):
                    publish(root, root)


def paper_script(name):
    path = Path(__file__).resolve().parents[1] / "paper" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ActiveScopeTests(unittest.TestCase):
    def test_resume_selects_seed_without_changing_original_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "active_scope.json").write_text(json.dumps({"seeds": [0]}))
            runner = paper_script("run_report_study")
            with patch("fdlib.paper.collect.collect_all", return_value=[{"status": "complete"}]) as collect, \
                    patch("fdlib.paper.experiment.prepare_libero_paths"):
                runner.worker(SimpleNamespace(root=folder, policy="smolvla", suite="libero_object"))
            self.assertEqual(collect.call_args.kwargs["seeds"], [0])
            self.assertEqual(collect.call_args.args[0].seeds, [0, 1, 2])

    def test_status_excludes_saved_unused_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "active_scope.json").write_text(json.dumps({"seeds": [0]}))
            for seed in (0, 1):
                directory = root / "episodes/paper_baselines/smolvla/libero_spatial" / f"seed{seed}"
                directory.mkdir(parents=True)
                np.savez(directory / "episode.npz", actions=np.zeros((2, 7)), success=True,
                         meta_json=json.dumps({"suite": "libero_spatial", "split": "fit",
                                               "shift": "nominal", "policy_info": {"monitor_samples": 16}}))
            result = paper_script("study_status").status(root)
            self.assertEqual(result["planned_episodes"], 2760)
            self.assertEqual(result["saved_episodes"], 1)
            self.assertEqual(result["excluded_saved_episodes"], 1)

    def test_suite_completion_requires_only_selected_seeds(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "active_scope.json").write_text(json.dumps({"seeds": [0]}))
            directory = root / "episodes/paper_baselines/smolvla/libero_spatial/seed0"
            directory.mkdir(parents=True)
            manifest = {"status": "complete", "episodes": [{}] * 920}
            (directory / "manifest.json").write_text(json.dumps(manifest))
            self.assertTrue(paper_script("finish_smolvla_report").suite_complete(root, "libero_spatial"))
            (root / "active_scope.json").write_text(json.dumps({"seeds": [0, 1]}))
            self.assertFalse(paper_script("finish_smolvla_report").suite_complete(root, "libero_spatial"))

    def test_scope_rejects_invalid_selection(self):
        for seeds in ([], [0, 0], [-1], ["0"], [True]):
            with self.assertRaises(ValueError):
                active_seeds("/nonexistent", seeds)


class DensityBatchTests(unittest.TestCase):
    def test_batched_density_agrees_with_scalar_queries(self):
        rng = np.random.default_rng(4)
        bank = rng.normal(size=(100, 5)).astype(np.float32)
        queries = rng.normal(size=(13, 5)).astype(np.float32)
        times = np.linspace(0, 1, 100).astype(np.float32)
        query_times = np.repeat([.15, .55, .95], [4, 4, 5]).astype(np.float32)
        for mode in ("knn", "gaussian", "mahalanobis"):
            scorer = DensityScorer(mode, 3, "cpu")
            scorer.fit(bank, times)
            expected = np.array([scorer.score(q, float(t)) for q, t in zip(queries, query_times)])
            actual = scorer.score_many(queries, query_times, batch_size=3)
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
