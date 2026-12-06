"""Metric correctness, with sklearn as the reference implementation.

The headline metric is macro-F1, so these tests pin it against sklearn directly
rather than against a hand-computed example.
"""
from __future__ import annotations

import unittest

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from hybridseednet.training.metrics import compute_metrics

CLASSES = ("a", "b", "c")


def perfect_case():
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    return y_true, y_true.copy()


def one_class_never_predicted():
    # Class 2 is present but the model never predicts it.
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0])
    return y_true, y_pred


class TestComputeMetrics(unittest.TestCase):
    def test_macro_f1_matches_sklearn(self):
        y_true, y_pred = one_class_never_predicted()
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, bootstrap_iterations=0)
        expected = f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)
        self.assertAlmostEqual(m["macro_f1"], expected, places=12)

    def test_weighted_f1_matches_sklearn(self):
        y_true, y_pred = one_class_never_predicted()
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, bootstrap_iterations=0)
        expected = f1_score(y_true, y_pred, average="weighted", labels=[0, 1, 2], zero_division=0)
        self.assertAlmostEqual(m["weighted_f1"], expected, places=12)

    def test_balanced_accuracy_matches_sklearn(self):
        y_true, y_pred = one_class_never_predicted()
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, bootstrap_iterations=0)
        self.assertAlmostEqual(
            m["balanced_accuracy"], balanced_accuracy_score(y_true, y_pred), places=12
        )

    def test_perfect_prediction_scores_one(self):
        y_true, y_pred = perfect_case()
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, bootstrap_iterations=0)
        for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall",
                    "balanced_accuracy", "weighted_f1"):
            self.assertAlmostEqual(m[key], 1.0, places=12, msg=key)

    def test_macro_f1_is_penalised_for_a_dead_class(self):
        """The whole reason macro-F1 is the headline: accuracy hides this."""
        y_true, y_pred = one_class_never_predicted()
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, bootstrap_iterations=0)
        self.assertLess(m["macro_f1"], m["accuracy"])
        self.assertEqual(m["per_class"]["c"]["recall"], 0.0)
        self.assertEqual(m["per_class"]["c"]["support"], 3)

    def test_per_class_table_covers_every_named_class(self):
        y_true, y_pred = one_class_never_predicted()
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, bootstrap_iterations=0)
        self.assertEqual(set(m["per_class"]), set(CLASSES))

    def test_class_absent_from_test_is_flagged_not_silently_scored(self):
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        m = compute_metrics(y_true, y_pred, class_names=("a", "b", "c"),
                            bootstrap_iterations=0)
        self.assertIn("absent_from_test", m)
        self.assertIn("c", m["absent_from_test"])
        self.assertIn("macro_f1_caveat", m)
        self.assertEqual(m["per_class"]["c"]["support"], 0)

    def test_confusion_matrix_shape_and_total(self):
        y_true, y_pred = one_class_never_predicted()
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, bootstrap_iterations=0)
        cm = np.array(m["confusion_matrix"])
        self.assertEqual(cm.shape, (3, 3))
        self.assertEqual(cm.sum(), len(y_true))

    def test_class_names_outside_the_data_do_not_shift_the_labels(self):
        """Passing extra names must not renumber the classes present."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        m = compute_metrics(y_true, y_pred, class_names=("a", "b", "c", "d"),
                            bootstrap_iterations=0)
        self.assertEqual(m["per_class"]["a"]["support"], 2)
        self.assertEqual(m["per_class"]["b"]["support"], 2)


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.y_true = rng.integers(0, 3, 60)
        self.y_pred = np.where(rng.random(60) < 0.75, self.y_true,
                               rng.integers(0, 3, 60))

    def test_bootstrap_brackets_the_point_estimate(self):
        m = compute_metrics(self.y_true, self.y_pred, class_names=CLASSES,
                            bootstrap_iterations=200)
        ci = m["bootstrap_ci"]["macro_f1"]
        self.assertLessEqual(ci["ci_low"], m["macro_f1"])
        self.assertGreaterEqual(ci["ci_high"], m["macro_f1"])

    def test_bootstrap_is_reproducible(self):
        a = compute_metrics(self.y_true, self.y_pred, class_names=CLASSES,
                            bootstrap_iterations=100)
        b = compute_metrics(self.y_true, self.y_pred, class_names=CLASSES,
                            bootstrap_iterations=100)
        self.assertEqual(a["bootstrap_ci"], b["bootstrap_ci"])

    def test_zero_iterations_omits_the_interval(self):
        m = compute_metrics(self.y_true, self.y_pred, class_names=CLASSES,
                            bootstrap_iterations=0)
        self.assertNotIn("bootstrap_ci", m)

    def test_more_bootstrap_iterations_narrow_the_interval(self):
        few = compute_metrics(self.y_true, self.y_pred, class_names=CLASSES,
                              bootstrap_iterations=100)["bootstrap_ci"]["macro_f1"]
        many = compute_metrics(self.y_true, self.y_pred, class_names=CLASSES,
                               bootstrap_iterations=800)["bootstrap_ci"]["macro_f1"]
        self.assertLessEqual(many["ci_high"] - many["ci_low"],
                             few["ci_high"] - few["ci_low"] + 1e-9)


class TestOptionalScoreMetrics(unittest.TestCase):
    def test_roc_auc_is_omitted_without_scores(self):
        y_true, y_pred = perfect_case()
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, bootstrap_iterations=0)
        self.assertNotIn("roc_auc_macro", m)

    def test_roc_auc_is_computed_when_scores_are_given(self):
        y_true, y_pred = perfect_case()
        y_score = np.full((len(y_true), 3), 0.1)
        y_score[np.arange(len(y_true)), y_true] = 0.8  # valid probabilities
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, y_score=y_score,
                            bootstrap_iterations=0)
        self.assertIn("roc_auc_macro", m)
        self.assertGreater(m["roc_auc_macro"], 0.5)

    def test_non_probability_scores_are_reported_not_crashed_on(self):
        """Non-normalised scores must surface as a note, not a raw sklearn traceback."""
        y_true, y_pred = perfect_case()
        y_score = np.random.default_rng(0).normal(size=(len(y_true), 3))
        m = compute_metrics(y_true, y_pred, class_names=CLASSES, y_score=y_score,
                            bootstrap_iterations=0)
        self.assertIn("roc_auc_error", m)
        self.assertNotIn("roc_auc_macro", m)


class TestFormatting(unittest.TestCase):
    def _row(self, model, acc, f1, params=1.0, ci=None):
        return {
            "model": model, "accuracy": acc, "macro_f1": f1, "macro_recall": f1,
            "params_m": params, "bootstrap_ci": {"macro_f1": ci} if ci else {},
        }

    def test_comparison_table_lists_every_model(self):
        from hybridseednet.training.metrics import format_comparison_table

        table = format_comparison_table([
            self._row("hybridseednet_v2", 0.9, 0.85, 4.9),
            self._row("resnet18", 0.8, 0.70, 11.2),
        ])
        self.assertIn("hybridseednet_v2", table)
        self.assertIn("resnet18", table)
        self.assertIn("85.00%", table)
        self.assertIn("70.00%", table)

    def test_comparison_table_sorts_by_the_requested_metric(self):
        from hybridseednet.training.metrics import format_comparison_table

        table = format_comparison_table([
            self._row("low", 0.99, 0.10),
            self._row("high", 0.60, 0.90),
        ])
        self.assertLess(table.index("high"), table.index("low"))

    def test_comparison_table_shows_a_confidence_interval_when_present(self):
        from hybridseednet.training.metrics import format_comparison_table

        table = format_comparison_table([
            self._row("m", 0.9, 0.85, ci={"ci_low": 0.80, "ci_high": 0.90, "std": 0.03}),
        ])
        self.assertIn("[80.0, 90.0]", table)

    def test_comparison_table_tolerates_missing_keys(self):
        from hybridseednet.training.metrics import format_comparison_table

        table = format_comparison_table([{"model": "bare"}])
        self.assertIn("bare", table)
        self.assertIn("nan", table)


if __name__ == "__main__":
    unittest.main()
