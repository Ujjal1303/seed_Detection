"""Cleaning invariants: missing files, exact duplicates, and conflicting labels."""
from __future__ import annotations

import unittest

from hybridseednet.data.cleaning import CleaningReport, clean_dataset

from fixtures import make_dataset, make_row


class TestCleanDataset(unittest.TestCase):
    def test_missing_files_are_excluded_but_reported(self):
        rows = make_dataset(n_per_class=5, exists=True)
        rows[3] = make_row(3, rows[3].class_name, exists=False)
        rows[7] = make_row(7, rows[7].class_name, exists=False)

        report = clean_dataset(rows)

        self.assertEqual(len(report.missing_rows), 2)
        self.assertEqual(len(report.usable_rows), len(rows) - 2)
        self.assertNotIn(3, {r.index for r in report.usable_rows})

    def test_no_usable_rows_is_reported_not_crashed(self):
        rows = [make_row(i, "alpha", exists=False) for i in range(4)]
        report = clean_dataset(rows)
        self.assertEqual(report.usable_rows, [])

    def test_exact_duplicates_dropped_by_content_hash(self):
        rows = make_dataset(n_per_class=4)
        # Two byte-identical copies of row 0, the second mislabelled.
        clone = make_row(len(rows), "beta", content_hash=rows[0].content_hash)
        rows.append(clone)

        report = clean_dataset(rows, duplicate_policy="drop")

        self.assertEqual(len(report.usable_rows), len(rows) - 1)
        self.assertEqual(len(report.duplicate_rows), 1)
        self.assertNotIn(clone.index, {r.index for r in report.usable_rows})

    def test_conflicting_label_duplicates_are_flagged(self):
        rows = make_dataset(n_per_class=4)
        clone = make_row(len(rows), "beta", content_hash=rows[0].content_hash)
        rows.append(clone)

        report = clean_dataset(rows, duplicate_policy="drop")

        self.assertTrue(
            report.duplicate_conflicts,
            "identical content under two different labels must be reported as a conflict",
        )
        conflict = report.duplicate_conflicts[0]
        self.assertEqual(sorted(conflict["conflicting_labels"].split(" | ")), ["alpha", "beta"])

    def test_same_label_duplicates_are_not_a_conflict(self):
        rows = make_dataset(n_per_class=4)
        clone = make_row(len(rows), rows[0].class_name, content_hash=rows[0].content_hash)
        rows.append(clone)

        report = clean_dataset(rows, duplicate_policy="drop")

        self.assertEqual(len(report.duplicate_rows), 1)
        self.assertEqual(report.duplicate_conflicts, [],
                         "a duplicate under the same label is redundancy, not a label conflict")

    def test_keep_all_policy_retains_every_copy(self):
        rows = make_dataset(n_per_class=4)
        clone = make_row(len(rows), "beta", content_hash=rows[0].content_hash)
        rows.append(clone)

        report = clean_dataset(rows, duplicate_policy="keep_all")

        self.assertEqual(len(report.usable_rows), len(rows))
        # ``duplicate_rows`` records what the drop policy removed, so it stays
        # empty here; the conflict is still reported because it is a data problem,
        # not a policy outcome.
        self.assertEqual(report.duplicate_rows, [])
        self.assertTrue(report.duplicate_conflicts)

    def test_error_policy_raises_on_conflict(self):
        rows = make_dataset(n_per_class=4)
        rows.append(make_row(len(rows), "beta", content_hash=rows[0].content_hash))
        with self.assertRaises(ValueError):
            clean_dataset(rows, duplicate_policy="error")

    def test_invalid_policy_raises(self):
        with self.assertRaises(ValueError):
            clean_dataset(make_dataset(n_per_class=2), duplicate_policy="explode")


class TestIndexMappingRegression(unittest.TestCase):
    """Row indices have gaps after cleaning; positions must not be confused with them.

    This is the bug that made ``legacy_random_split`` train on a different set of
    files than it reported, so it gets a dedicated regression test.
    """

    def test_indices_are_sparse_after_cleaning(self):
        rows = [make_row(i, "alpha" if i % 2 == 0 else "beta", exists=(i % 5 != 0))
                for i in range(20)]
        report = clean_dataset(rows)

        indices = [r.index for r in report.usable_rows]
        self.assertEqual(indices, sorted(indices))
        self.assertEqual(len(indices), 16)
        self.assertNotEqual(len(indices), max(indices) + 1, "fixture must leave gaps")

    def test_splits_carry_original_indices(self):
        from hybridseednet.data.splits import legacy_random_split

        rows = [make_row(i, "alpha" if i % 2 == 0 else "beta", exists=(i % 5 != 0))
                for i in range(40)]
        kept = clean_dataset(rows).usable_rows
        result = legacy_random_split(kept, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)

        self.assertEqual(set(result.assignment), {r.index for r in kept})
        for row in kept:
            self.assertIn(result.assignment[row.index], {"train", "val", "test"})


if __name__ == "__main__":
    unittest.main()
