"""Split invariants: determinism, group integrity, and zero near-duplicate leakage.

These are the properties the whole result depends on. A regression here silently
inflates every downstream number, so they are tested on synthetic data where the
expected answer is known exactly.
"""
from __future__ import annotations

import unittest

import numpy as np

from hybridseednet.data.splits import (
    audit_leakage,
    coalesce_near_duplicate_groups,
    detect_frame_groups,
    find_near_duplicate_group_pairs,
    hamming_to_array,
    legacy_random_split,
    merge_similar_groups,
    stratified_group_split,
)

from fixtures import distinct_hashes, make_dataset, make_row


def groups_of_size(rows, size):
    return {r.index: f"g{r.index // size}" for r in rows}


class TestHamming(unittest.TestCase):
    def test_identical_hashes_are_distance_zero(self):
        a = np.array([0, 1, 2], dtype=np.uint64)
        self.assertEqual(int(hamming_to_array(a, a)[0]), 0)
        self.assertTrue((hamming_to_array(a, a) == 0).all())

    def test_single_bit_flip_is_distance_one(self):
        base = np.uint64(0)
        flipped = np.uint64(1)
        self.assertEqual(int(hamming_to_array(np.array([flipped], dtype=np.uint64), base)[0]), 1)

    def test_distance_is_symmetric(self):
        a = np.array([0b1011, 0b0110], dtype=np.uint64)
        b = np.array([0b1110, 0b0000], dtype=np.uint64)
        self.assertTrue((hamming_to_array(a, b) == hamming_to_array(b, a)).all())


class TestGrouping(unittest.TestCase):
    def test_detect_frame_groups_splits_on_a_gap(self):
        rows = [
            make_row(0, "alpha", frame=10),
            make_row(1, "alpha", frame=11),   # gap 1 -> same burst
            make_row(2, "alpha", frame=500),  # gap 489 -> new burst
        ]
        groups = detect_frame_groups(rows, max_frame_gap=1)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_wider_gap_produces_fewer_groups(self):
        rows = [make_row(i, "alpha", frame=i * 3) for i in range(30)]
        narrow = detect_frame_groups(rows, max_frame_gap=1)
        wide = detect_frame_groups(rows, max_frame_gap=4)
        self.assertGreater(len(set(narrow.values())), len(set(wide.values())))

    def test_near_duplicate_frames_join_the_same_group(self):
        rows = make_dataset(n_per_class=6)
        groups = {r.index: f"f{r.frame_index}" for r in rows}
        hashes = distinct_hashes(rows)
        target = rows[0]
        hashes[rows[3].index] = np.uint64(int(hashes[target.index]) ^ 0b1)

        merged = merge_similar_groups(rows, groups, hashes, merge_distance=4)

        self.assertEqual(
            merged[rows[3].index], merged[target.index],
            "a pHash distance of 1 must land in the same group",
        )

    def test_distant_hashes_stay_separate(self):
        rows = make_dataset(n_per_class=6)
        groups = {r.index: f"f{r.frame_index}" for r in rows}
        hashes = distinct_hashes(rows)

        merged = merge_similar_groups(rows, groups, hashes, merge_distance=4)

        self.assertEqual(merged, groups)

    def test_near_duplicate_group_pairs_are_found(self):
        rows = make_dataset(n_per_class=4)
        groups = {r.index: f"g{r.index // 2}" for r in rows}
        a, b = rows[0], rows[2]
        hashes = distinct_hashes(rows)
        hashes[b.index] = np.uint64(int(hashes[a.index]) ^ 0b1)

        pairs = find_near_duplicate_group_pairs(rows, groups, hashes, distance=4)

        self.assertIn((groups[a.index], groups[b.index]), pairs)

    def test_coalescing_never_clips_a_group_edge(self):
        """Two groups joined by a near-duplicate must both move to one side."""
        rows = make_dataset(n_per_class=4)
        groups = {r.index: f"g{r.index // 2}" for r in rows}
        a, b = rows[0], rows[2]  # different groups, adjacent indices
        hashes = distinct_hashes(rows)
        hashes[b.index] = np.uint64(int(hashes[a.index]) ^ 0b1)

        merged = coalesce_near_duplicate_groups(rows, groups, hashes, distance=4)

        self.assertEqual(merged[a.index], merged[b.index])
        # And the whole original group came along, not just the one image.
        self.assertEqual(merged[rows[1].index], merged[rows[3].index])
        self.assertEqual(merged[rows[0].index], merged[rows[2].index])


class TestStratifiedGroupSplit(unittest.TestCase):
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}

    def _split(self, rows, seed=42, **kwargs):
        return stratified_group_split(
            rows, groups_of_size(rows, 4), self.ratios, seed=seed,
            sa_steps=4000, sa_restarts=3, **kwargs
        )

    def test_no_group_is_split_across_partitions(self):
        rows = make_dataset(n_per_class=20)
        groups = groups_of_size(rows, 4)
        result = self._split(rows)

        seen: dict[str, set] = {}
        for row in rows:
            seen.setdefault(groups[row.index], set()).add(result.assignment[row.index])
        offenders = {g: v for g, v in seen.items() if len(v) > 1}
        self.assertEqual(offenders, {}, f"groups split across partitions: {offenders}")

    def test_every_image_is_assigned_exactly_once(self):
        rows = make_dataset(n_per_class=15)
        result = self._split(rows)
        self.assertEqual(set(result.assignment), {r.index for r in rows})
        total = sum(result.counts.values())
        self.assertEqual(total, len(rows))

    def test_deterministic_for_a_fixed_seed(self):
        rows = make_dataset(n_per_class=15)
        first = self._split(rows, seed=7)
        second = self._split(rows, seed=7)
        self.assertEqual(first.assignment, second.assignment)

    def test_different_seeds_can_move_the_split(self):
        rows = make_dataset(n_per_class=25)
        a = self._split(rows, seed=1)
        b = self._split(rows, seed=2)
        self.assertNotEqual(a.assignment, b.assignment)

    def test_every_class_appears_in_every_split(self):
        rows = make_dataset(n_per_class=20)
        result = self._split(rows)
        for split in ("train", "val", "test"):
            present = {
                r.class_name for r in rows if result.assignment[r.index] == split
            }
            self.assertEqual(present, {"alpha", "beta"}, f"{split} lost a class")

    def test_group_larger_than_target_split_goes_whole(self):
        """A single indivisible group cannot be spread across splits."""
        rows = make_dataset(n_per_class=10)
        big = {r.index: ("one_big_group" if r.index < 8 else f"g{r.index}") for r in rows}
        result = stratified_group_split(
            rows, big, self.ratios, seed=3, sa_steps=3000, sa_restarts=2
        )
        self.assertEqual(len({result.assignment[r.index] for r in rows if r.index < 8}), 1)

    def test_audit_passes_for_the_generated_split(self):
        rows = make_dataset(n_per_class=20)
        groups = groups_of_size(rows, 4)
        result = self._split(rows)
        hashes = distinct_hashes(rows)

        audit = audit_leakage(rows, result.assignment, groups, hashes, leak_distance=4)

        self.assertEqual(audit["groups_crossing_partitions"], 0)
        self.assertEqual(audit["cross_split_near_duplicate_pairs"], 0)
        self.assertTrue(audit["passed"])

    def test_audit_catches_a_deliberately_leaky_split(self):
        """A split that puts near-duplicates on both sides must be reported."""
        rows = make_dataset(n_per_class=8)
        hashes = distinct_hashes(rows)
        a, b = rows[0], rows[1]
        hashes[b.index] = np.uint64(int(hashes[a.index]) ^ 0b1)
        # Everything in train except b, which is a near-duplicate of a.
        leaky = {r.index: "test" if r.index == b.index else "train" for r in rows}

        audit = audit_leakage(rows, leaky, None, hashes, leak_distance=4)

        self.assertGreaterEqual(audit["cross_split_near_duplicate_pairs"], 1)
        self.assertFalse(audit["passed"])

    def test_audit_flags_a_group_straddling_two_splits(self):
        rows = make_dataset(n_per_class=8)
        groups = groups_of_size(rows, 4)
        # rows[0] and rows[1] share group "g0"; put one in train and one in test.
        assignment = {r.index: "train" for r in rows}
        assignment[rows[0].index] = "train"
        assignment[rows[1].index] = "test"

        audit = audit_leakage(rows, assignment, groups, None, leak_distance=4)

        self.assertEqual(audit["groups_crossing_partitions"], 1)
        self.assertFalse(audit["passed"])

    def test_audit_reports_the_observed_margin(self):
        """A clean split should report a min distance well above the threshold."""
        rows = make_dataset(n_per_class=10)
        result = self._split(rows)
        hashes = distinct_hashes(rows)

        audit = audit_leakage(rows, result.assignment, None, hashes, leak_distance=4)

        if audit["min_cross_split_hamming"] is not None:
            self.assertGreater(audit["min_cross_split_hamming"], 4)


class TestLegacySplit(unittest.TestCase):
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}

    def test_reproducible_for_a_fixed_seed(self):
        rows = make_dataset(n_per_class=20)
        a = legacy_random_split(rows, self.ratios, seed=42)
        b = legacy_random_split(rows, self.ratios, seed=42)
        self.assertEqual(a.assignment, b.assignment)

    def test_class_proportions_are_respected(self):
        rows = make_dataset(n_per_class=20)
        result = legacy_random_split(rows, self.ratios, seed=42)
        n = len(rows)
        self.assertAlmostEqual(result.counts["train"] / n, 0.8, delta=0.02)
        self.assertAlmostEqual(result.counts["test"] / n, 0.1, delta=0.02)


class TestSourceStructureAudit(unittest.TestCase):
    """The confound check that reframes every result on this dataset."""

    def _audit(self, rows):
        from hybridseednet.data.preprocess import audit_source_structure

        return audit_source_structure(rows)

    def test_detects_one_directory_per_class(self):
        rows = make_dataset(n_per_class=5, n_videos=1)
        structure = self._audit(rows)
        self.assertTrue(structure["class_is_confounded_with_source"])
        self.assertEqual(structure["n_source_directories"], 2)

    def test_not_flagged_when_classes_span_videos(self):
        rows = make_dataset(n_per_class=5, n_videos=2)
        structure = self._audit(rows)
        self.assertFalse(structure["class_is_confounded_with_source"])
        self.assertEqual(structure["n_source_directories"], 4)

    def test_mixed_directory_counts_are_not_called_pure(self):
        rows = make_dataset(n_per_class=4, n_videos=1)
        # Move one row into a shared directory holding both classes.
        rows.append(make_row(999, "alpha", directory="mixed"))
        rows.append(make_row(1000, "beta", directory="mixed"))
        structure = self._audit(rows)
        self.assertFalse(structure["class_is_confounded_with_source"])


if __name__ == "__main__":
    unittest.main()
