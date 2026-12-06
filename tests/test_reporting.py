"""Aggregation across seeds, and report generation from synthetic runs.

No training happens here: the point is that a suite of already-computed run JSONs
turns into correct tables, so reporting can be trusted once real runs land.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from hybridseednet.training.ablation import ABLATION_VARIANTS, summarise
from hybridseednet.training.experiment import aggregate_runs
from hybridseednet.training.reporting import (
    load_run_jsons,
    suite_dataframe,
    write_per_class_report,
    write_suite_report,
)


def make_run(model: str, seed: int, macro_f1: float, accuracy: float | None = None):
    return {
        "model": model,
        "seed": seed,
        "params_m": 4.872,
        "best_epoch": 12,
        "best_val_macro_f1": macro_f1 + 0.02,
        "train_seconds": 1200.0,
        "metrics": {
            "accuracy": macro_f1 if accuracy is None else accuracy,
            "macro_f1": macro_f1,
            "macro_recall": macro_f1 - 0.01,
            "macro_precision": macro_f1 + 0.01,
            "balanced_accuracy": macro_f1,
            "weighted_f1": macro_f1 + 0.02,
            "per_class": {
                "a": {"precision": 0.9, "recall": 0.8, "f1": 0.85, "support": 10},
                "b": {"precision": 0.7, "recall": 0.6, "f1": 0.65, "support": 5},
            },
            "confusion_matrix": [[8, 2], [3, 2]],
            "n_samples": 15,
        },
    }


class TestAggregateRuns(unittest.TestCase):
    def test_mean_and_std_over_seeds(self):
        runs = [make_run("m", 42, 0.80), make_run("m", 1337, 0.84)]
        rows = aggregate_runs(runs)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["model"], "m")
        self.assertEqual(row["n_runs"], 2)
        self.assertAlmostEqual(row["macro_f1"], 0.82)
        self.assertAlmostEqual(row["macro_f1_std"], 0.0282842712474619, places=9)

    def test_single_seed_std_is_zero_not_nan(self):
        rows = aggregate_runs([make_run("m", 42, 0.8)])
        self.assertEqual(rows[0]["macro_f1_std"], 0.0)

    def test_models_are_separated(self):
        runs = [make_run("a", 42, 0.8), make_run("b", 42, 0.7)]
        rows = {r["model"]: r for r in aggregate_runs(runs)}
        self.assertAlmostEqual(rows["a"]["macro_f1"], 0.8)
        self.assertAlmostEqual(rows["b"]["macro_f1"], 0.7)

    def test_empty_input_returns_empty(self):
        self.assertEqual(aggregate_runs([]), [])

    def test_aggregate_keys_match_the_report_columns(self):
        """A naming mismatch here is what makes a report silently come out empty."""
        from hybridseednet.training.reporting import SUITE_COLUMNS

        row = aggregate_runs([make_run("m", 42, 0.8)])[0]
        available = {c for c in SUITE_COLUMNS if c in row}
        # Only the optional metrics may be absent.
        self.assertTrue(
            {"model", "params_m", "n_runs", "accuracy", "macro_f1", "macro_recall"}
            <= available,
            f"aggregate_runs is missing {sorted({'model', 'params_m', 'n_runs', 'accuracy', 'macro_f1', 'macro_recall'} - available)}",
        )


class TestSuiteDataframe(unittest.TestCase):
    def test_sorted_by_macro_f1_not_accuracy(self):
        suite = {"models": ["weak_acc", "strong_macro"], "seeds": [42], "n_runs": 2,
                 "results": aggregate_runs([make_run("weak_acc", 42, 0.60, accuracy=0.95),
                                            make_run("strong_macro", 42, 0.80, accuracy=0.70)])}
        df = suite_dataframe(suite)
        self.assertEqual(df.iloc[0]["model"], "strong_macro")

    def test_has_every_reported_column(self):
        suite = {"models": ["m"], "seeds": [42], "n_runs": 1,
                 "results": aggregate_runs([make_run("m", 42, 0.8)])}
        df = suite_dataframe(suite)
        for col in ("model", "params_m", "n_runs", "macro_f1", "macro_f1_std"):
            self.assertIn(col, df.columns)

    def test_no_column_is_left_empty(self):
        """Regression: a name mismatch once made every cell read NA."""
        suite = {"models": ["m"], "seeds": [42], "n_runs": 1,
                 "results": aggregate_runs([make_run("m", 42, 0.8)])}
        df = suite_dataframe(suite)
        for col in ("accuracy", "macro_f1", "macro_recall", "params_m"):
            self.assertFalse(df[col].isna().all(), f"column {col} is entirely NA")


class TestReportWriting(unittest.TestCase):
    def test_writes_csv_and_markdown(self):
        suite = {"models": ["m"], "seeds": [42, 1337], "n_runs": 2,
                 "results": aggregate_runs([make_run("m", 42, 0.8), make_run("m", 1337, 0.82)])}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            csv_path = write_suite_report(suite, out)
            self.assertTrue(csv_path.exists())
            md = (out / "suite_results.md").read_text(encoding="utf-8")
            self.assertIn("| model |", md)
            self.assertIn("m", md)
            self.assertIn("macro-F1", md)

    def test_markdown_states_that_small_gaps_are_not_wins(self):
        suite = {"models": ["m"], "seeds": [42], "n_runs": 1,
                 "results": aggregate_runs([make_run("m", 42, 0.8)])}
        with tempfile.TemporaryDirectory() as tmp:
            write_suite_report(suite, Path(tmp))
            md = (Path(tmp) / "suite_results.md").read_text(encoding="utf-8")
            self.assertIn("not", md.lower())
            self.assertIn("std", md.lower())

    def test_per_class_report_is_long_format(self):
        runs = [make_run("m", 42, 0.8), make_run("m", 1337, 0.82)]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = write_per_class_report(runs, out)
            df = pd.read_csv(path)
            self.assertEqual(len(df), 4)  # 2 runs x 2 classes, metrics as columns
            self.assertEqual(set(df["class"]), {"a", "b"})
            self.assertEqual(set(df["seed"]), {42, 1337})
            self.assertEqual(
                {"model", "seed", "class", "precision", "recall", "f1", "support"},
                set(df.columns),
            )
            self.assertTrue((out / "per_class_summary.csv").exists())

    def test_load_run_jsons_skips_malformed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "a.json").write_text(json.dumps(make_run("m", 42, 0.8)), encoding="utf-8")
            (out / "b.json").write_text("{ not json", encoding="utf-8")
            (out / "c.json").write_text(json.dumps({"unrelated": True}), encoding="utf-8")
            runs = load_run_jsons(out)
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["model"], "m")


class TestAblationSummary(unittest.TestCase):
    def test_every_axis_is_covered_by_a_variant(self):
        for axis in ("use_multi_tap", "use_texture_stream", "use_global_branch",
                     "use_gated_fusion", "use_cbam", "use_mish", "use_dual_head"):
            self.assertIn(f"no_{axis[4:]}", ABLATION_VARIANTS)
        self.assertIn("no_label_smoothing", ABLATION_VARIANTS)

    def test_each_axis_variant_toggles_exactly_one_flag(self):
        for name, overrides in ABLATION_VARIANTS.items():
            if name in ("full", "v1_equivalent"):
                continue
            with self.subTest(variant=name):
                self.assertEqual(len(overrides), 1, f"{name} changes {len(overrides)} flags")

    def test_full_variant_changes_nothing(self):
        self.assertEqual(ABLATION_VARIANTS["full"], {})

    def test_summary_computes_delta_against_full(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            for seed, full_f1 in ((42, 0.90), (1337, 0.92)):
                (run_dir / f"full_seed{seed}.json").write_text(
                    json.dumps({"variant": "full", "seed": seed, "macro_f1": full_f1,
                                "accuracy": full_f1, "params_m": 4.9}), encoding="utf-8")
                (run_dir / f"no_cbam_seed{seed}.json").write_text(
                    json.dumps({"variant": "no_cbam", "seed": seed, "macro_f1": full_f1 - 0.05,
                                "accuracy": full_f1, "params_m": 4.9}), encoding="utf-8")

            summary = summarise(run_dir, [42, 1337], {42: 0.90, 1337: 0.92})
            by_variant = {r["variant"]: r for r in summary["variants"]}
            self.assertAlmostEqual(by_variant["no_cbam"]["delta_vs_full_mean"], -0.05)
            self.assertEqual(by_variant["no_cbam"]["n_seeds"], 2)
            # `full` is its own baseline, so its delta is exactly zero.
            self.assertAlmostEqual(by_variant["full"]["delta_vs_full_mean"], 0.0)

    def test_variants_with_no_runs_are_omitted(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            summary = summarise(Path(tmp), [42], {42: 0.9})
            self.assertEqual(summary["variants"], [])


if __name__ == "__main__":
    unittest.main()
