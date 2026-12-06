"""Audit the *split structure* on ``dataset_segmented/`` and measure what the
cropped images can and cannot be used to check.

Independent of the build step so it can be re-run without re-segmenting
anything. Hashes are recomputed from the segmented images themselves -- the
manifest's hashes describe the *unsegmented* frames and would answer a different
question.

Two reports are written, and the distinction between them is the whole point of
this script:

``outputs/reports/leakage_audit_segmented.csv``
    The certificate. Same row names and order as
    ``outputs/reports/leakage_audit.csv``, and it carries that file's cleaning
    funnel forward so the two are comparable row for row. Its ``audit_passed``
    means *every* check below passed. It does not pass: the pHash near-duplicate
    check cannot be evaluated on these images (see the diagnostics file).
    ``split_structure_passed`` records the narrower, verified claim.

``outputs/reports/leakage_audit_segmented_crops.csv``
    Diagnostics only. Records that the pHash numbers in the certificate came
    from tight crops, quantifies the instrument's burst-separability, and keeps
    the crop-size stratification. Nothing here is load-bearing for a pass.

Why the pHash near-duplicate check cannot be evaluated on crops
---------------------------------------------------------------
The original split is leakage-free by construction: whole 55-image capture
bursts are assigned to a partition, and at full frame no two images from
different splits sit within Hamming distance 5. Segmentation preserves that
structure -- a burst's frames still come from the same session, so they still
land in the same split, and every burst is still whole.

What segmentation changes is *how distinguishable* two frames are. Cropping to
the seed and blacking the background removes the surface, the lighting
gradient, and the camera's own repositioning error -- precisely the variation
that separated near-identical burst frames at full frame. The measurement is
that the crop-domain pHash is no longer merely noisy but *uninformative*: the
within-burst median distance equals the cross-split median distance, so there is
no threshold that separates a same-session frame from a different-session one.
``burst_calibration`` computes that comparison and writes ``separates_bursts``.

This is a finding about the data, not a bug in the split logic, and it is
reported as measured. Nothing here re-groups, re-splits, or relaxes the
threshold to obtain a pass. Near-duplicate auditing for this dataset happens
pre-segmentation, in ``outputs/reports/leakage_audit.csv``.
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybridseednet.data.splits import hamming_to_array, phash_array  # noqa: E402

from segment_seeds import load_color  # noqa: E402

DATASET_DIR = Path("dataset_segmented")
MANIFEST_PATH = Path("outputs/reports/split_manifest.csv")
UPSTREAM_AUDIT_PATH = Path("outputs/reports/leakage_audit.csv")
OUT_PATH = Path("outputs/reports/leakage_audit_segmented.csv")
DIAGNOSTICS_PATH = Path("outputs/reports/leakage_audit_segmented_crops.csv")
SEGMENTATION_AUDIT_PATH = Path("outputs/reports/segmentation_audit.csv")
LEAK_DISTANCE = 5
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
BLOCK = 512
SMALL_CROP_PX = 300
SEPARATES_BURSTS_MAX_FRACTION = 0.01


def discover(dataset_dir: Path) -> list[tuple[str, str, Path]]:
    """List every segmented image as ``(split, class, path)``, in a stable order."""
    found: list[tuple[str, str, Path]] = []
    for class_dir in sorted(p for p in dataset_dir.glob("*/*") if p.is_dir()):
        split, class_name = class_dir.parent.name, class_dir.name
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                found.append((split, class_name, path))
    return found


def load_groups(manifest_path: Path) -> dict[tuple[str, str], str]:
    """Map ``(class, filename stem) -> burst_id`` from the original manifest.

    The capture-burst grouping is a property of the *capture session*, so it
    carries over to the segmented images unchanged and can be re-used for the
    "no group crosses a partition" check.
    """
    with open(manifest_path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["class"], Path(row["image_path"]).stem): row["burst_id"]
        for row in rows
    }


def load_manifest_splits(manifest_path: Path) -> dict[tuple[str, str], str]:
    """Map ``(class, filename stem) -> split`` from the original manifest."""
    with open(manifest_path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["class"], Path(row["image_path"]).stem): row["split"]
        for row in rows
    }


def split_class_drift(
    records: list[tuple[str, str]],
    rels: list[str],
    manifest_splits: dict[tuple[str, str], str],
) -> tuple[int, list[str]]:
    """Count segmented images whose folder disagrees with the manifest's split.

    This is the one check that could genuinely have gone wrong during
    segmentation: an image landing in the wrong ``train/val/test`` folder. It
    depends only on filenames, so unlike the hash checks it remains fully
    meaningful after cropping.
    """
    drift: list[str] = []
    unmapped = 0
    for (split, class_name), rel in zip(records, rels):
        expected = manifest_splits.get((class_name, Path(rel).stem))
        if expected is None:
            unmapped += 1
        elif expected != split:
            drift.append(f"{split}/{rel} (manifest: {expected})")
    return len(drift), drift


def compute_hashes(
    items: list[tuple[str, str, Path]],
    dataset_dir: Path,
    verbose_every: int = 500,
) -> tuple[list, np.ndarray, list[str], np.ndarray]:
    """pHash every segmented image, decoded once, at its own stored resolution."""
    records = []
    hashes = []
    rels = []
    short_sides = []
    for index, (split, class_name, path) in enumerate(items, start=1):
        image = load_color(path)
        if image is None:
            print(f"  WARNING: unreadable, excluded: {path}", file=sys.stderr)
            continue
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        records.append((split, class_name))
        hashes.append(phash_array(pil))
        rels.append(path.relative_to(dataset_dir).as_posix())
        short_sides.append(min(image.shape[0], image.shape[1]))
        if index % verbose_every == 0:
            print(f"  hashed {index}/{len(items)}")
    return (
        records,
        np.array(hashes, dtype=np.uint64),
        rels,
        np.array(short_sides, dtype=np.int32),
    )


def burst_calibration(
    records: list[tuple[str, str]],
    rels: list[str],
    hashes: np.ndarray,
    groups: dict[tuple[str, str], str],
    leak_distance: int,
) -> dict:
    """Does this descriptor separate same-session frames from different-session ones?

    A near-duplicate threshold is only meaningful if frames from the *same*
    capture burst sit measurably closer together than frames from different
    bursts. Bursts are frames of one recording, so they are the closest pairs
    that exist by construction -- the best case any separability test can hope
    for.

    Compares the within-burst distance distribution against the cross-split one,
    and reports the fraction of cross-split pairs that are closer than the worst
    within-burst pair. If that fraction is not small, the descriptor carries no
    burst signal and no threshold on it can detect a leak.

    This is the check that licenses (or refuses) the near-duplicate verdict.
    """
    splits = np.array([split for split, _ in records])
    burst = np.array(
        [
            groups.get((class_name, Path(rel).stem), "") or ""
            for (_, class_name), rel in zip(records, rels)
        ]
    )
    n = len(hashes)
    within: list[int] = []
    across: list[int] = []
    for i in range(n):
        dist = hamming_to_array(hashes, hashes[i]).astype(np.int16)
        later = np.arange(n) > i
        same = (burst == burst[i]) & later & (burst[i] != "")
        if same.any():
            within.extend(dist[same].tolist())
        cross = (splits != splits[i]) & later
        if cross.any():
            across.extend(dist[cross].tolist())

    within_arr = np.array(within)
    across_arr = np.array(across)
    if not len(within_arr) or not len(across_arr):
        return {
            "within_burst_p50": None,
            "within_burst_p95": None,
            "within_burst_p99": None,
            "within_burst_max": None,
            "cross_split_p50": None,
            "cross_split_min": None,
            "cross_split_pairs_total": int(len(across_arr)),
            "cross_split_pairs_below_worst_within_burst": 0,
            "cross_split_pairs_below_worst_within_burst_frac": 0.0,
            "separates_bursts": False,
        }

    worst_within = int(within_arr.max())
    below = int((across_arr < worst_within).sum())
    fraction = below / len(across_arr)
    return {
        "within_burst_p50": float(np.percentile(within_arr, 50)),
        "within_burst_p95": float(np.percentile(within_arr, 95)),
        "within_burst_p99": float(np.percentile(within_arr, 99)),
        "within_burst_max": worst_within,
        "cross_split_p50": float(np.percentile(across_arr, 50)),
        "cross_split_min": int(across_arr.min()),
        "cross_split_pairs_total": int(len(across_arr)),
        "cross_split_pairs_below_worst_within_burst": below,
        "cross_split_pairs_below_worst_within_burst_frac": fraction,
        "separates_bursts": bool(
            fraction < SEPARATES_BURSTS_MAX_FRACTION
            and int(across_arr.min()) > worst_within
        ),
    }


def crop_size_stratification(
    records: list[tuple[str, str]], hashes: np.ndarray, short_sides: np.ndarray
) -> list[tuple[str, int, int, int]]:
    """Cross-split pair counts, stratified by the smaller crop's short side.

    This stratification is *observational*: it only examines crops that were
    natively large. It shows that natively-large crops do not collide, which is
    a property of the subset that was selected, not evidence about what would
    happen if a small crop were transformed. Establishing the causal claim
    requires the intervention -- upscaling or padding small crops and re-testing
    -- which was measured separately and does not support it (94.9% of small
    crops are bit-identical after upscaling to 300px and still collide, and
    padding onto a black canvas roughly doubles the collisions).

    The causal reading this function's text used to invite is therefore wrong,
    and the function is kept only because the subset contrast is still worth
    seeing next to the calibration result.
    """
    splits = np.array([split for split, _ in records])
    n = len(hashes)
    pair_d: list[int] = []
    pair_min_side: list[int] = []
    for i in range(n):
        dist = hamming_to_array(hashes, hashes[i]).astype(np.int16)
        for j in np.flatnonzero(splits != splits[i]):
            if j > i:
                pair_d.append(int(dist[j]))
                pair_min_side.append(int(min(short_sides[i], short_sides[j])))

    d = np.array(pair_d)
    smallest = np.array(pair_min_side)
    rows: list[tuple[str, int, int, int]] = []
    subsets = [("all", np.ones(len(d), bool))]
    for floor in (128, 200, SMALL_CROP_PX, 400):
        subsets.append((f"both>={floor}px", smallest >= floor))
    for label, mask in subsets:
        sub = d[mask]
        if not len(sub):
            continue
        rows.append(
            (label, len(sub), int((sub <= LEAK_DISTANCE).sum()), int(sub.min()))
        )
    return rows


def audit(
    records: list[tuple[str, str]],
    rels: list[str],
    hashes: np.ndarray,
    groups: dict[tuple[str, str], str],
    leak_distance: int,
) -> dict:
    """Cross-split near-duplicate measurement over the segmented hashes.

    Mirrors the checks in ``hybridseednet.data.splits.audit_leakage``: no group
    may span two partitions, and no cross-split pair may be within
    ``leak_distance``. The observed minimum cross-split distance is reported even
    on a pass, so the margin is visible rather than implied.

    Note on counting: ``cross_pairs`` counts *unordered* pairs, so each is
    counted exactly once (the same convention as ``offenders`` below, and as the
    ``j > i`` comment in the library function).
    """
    splits = np.array([split for split, _ in records])

    partition_of: dict[str, set] = collections.defaultdict(set)
    unmapped = 0
    for (split, class_name), rel in zip(records, rels):
        burst = groups.get((class_name, Path(rel).stem))
        if burst is None:
            unmapped += 1
            continue
        partition_of[burst].add(split)
    crossing = sorted(g for g, parts in partition_of.items() if len(parts) > 1)

    n = len(hashes)
    cross_pairs = 0
    offenders: list[tuple[int, int, int]] = []
    min_dist = 64
    for start in range(0, n, BLOCK):
        end = min(start + BLOCK, n)
        for i in range(start, end):
            dist = hamming_to_array(hashes, hashes[i]).astype(np.int16)
            cross = (splits != splits[i]).astype(np.int16)
            mask = cross * (dist <= leak_distance)
            # ``j > i`` keeps each unordered pair exactly once. Without it every
            # pair is counted twice, once from each endpoint.
            cross_pairs += int(np.count_nonzero(mask & (np.arange(n) > i)))
            for j in np.flatnonzero(mask):
                if int(j) > i:
                    offenders.append((i, int(j), int(dist[j])))
            eligible = cross > 0
            if eligible.any():
                min_dist = min(min_dist, int(dist[eligible].min()))

    return {
        "n_hashed": n,
        "groups_crossing_partitions": len(crossing),
        "crossing_groups": crossing,
        "unmapped_to_burst": unmapped,
        "cross_split_near_duplicate_pairs": cross_pairs,
        "min_cross_split_hamming": min_dist if min_dist < 64 else None,
        "offenders": [
            (rels[i], records[i][0], rels[j], records[j][0], d) for i, j, d in offenders
        ],
    }


def read_upstream_funnel(upstream_path: Path) -> dict[str, str]:
    """The pre-segmentation cleaning funnel, read from ``leakage_audit.csv``.

    Carried forward rather than recomputed so the segmented certificate describes
    the same cleaning history plus one extra step, instead of silently restating
    post-cleaning counts as if they were raw ones.
    """
    if not upstream_path.is_file():
        raise SystemExit(
            f"upstream audit not found: {upstream_path}\n"
            "the segmented certificate reports the full cleaning funnel and needs it."
        )
    with open(upstream_path, "r", encoding="utf-8", newline="") as handle:
        return {row["check"]: row["value"] for row in csv.DictReader(handle)}


def write_audit_csv(
    out_path: Path,
    result: dict,
    n_groups: int,
    drift_count: int,
    leak_distance: int,
    calibration: dict,
    funnel: dict[str, str],
) -> None:
    """Write the certificate.

    Same row names and order as ``leakage_audit.csv``, with two changes:

    * the cleaning funnel is carried forward from that file, then extended with
      the segmentation step, so ``rows_in_manifest`` is the post-segmentation
      count and ``rows_dropped_during_segmentation`` is the images lost there;
    * ``audit_passed`` is reported as measured. The pHash near-duplicate check
      cannot be evaluated on tight crops (see the diagnostics CSV), so this
      script never reports a full pass, and ``split_structure_passed`` carries
      the narrower verified claim.

    ``split_structure_passed`` is a segmented-only row with no counterpart in
    ``leakage_audit.csv``, where the equivalent full check already passed. Do not
    compare the two files by row-key equality alone.
    """
    rows_usable = int(funnel["rows_usable_after_cleaning"])
    n_images = result["n_hashed"]
    with open(out_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "value"])
        writer.writerow(["split_strategy", "grouped"])
        writer.writerow(["n_groups", n_groups])
        writer.writerow(["rows_in_source_manifest", int(funnel["rows_in_source_manifest"])])
        writer.writerow(["missing_files", int(funnel["missing_files"])])
        writer.writerow(["duplicates_removed", int(funnel["duplicates_removed"])])
        writer.writerow(
            ["conflicting_label_groups", int(funnel["conflicting_label_groups"])]
        )
        writer.writerow(["rows_usable_after_cleaning", rows_usable])
        writer.writerow(["rows_in_manifest", n_images])
        writer.writerow(
            ["rows_dropped_during_segmentation", rows_usable - n_images]
        )
        writer.writerow(["groups_crossing_partitions", result["groups_crossing_partitions"]])
        writer.writerow(["split_class_drift_vs_manifest", drift_count])
        writer.writerow(
            [
                "split_structure_passed",
                result["groups_crossing_partitions"] == 0 and drift_count == 0,
            ]
        )
        writer.writerow(
            ["cross_split_near_duplicate_pairs", result["cross_split_near_duplicate_pairs"]]
        )
        writer.writerow(["phash_leak_distance", leak_distance])
        writer.writerow(["min_cross_split_hamming", result["min_cross_split_hamming"]])
        writer.writerow(["phash_separates_bursts", calibration["separates_bursts"]])
        writer.writerow(["audit_passed", False])
    print(f"wrote {out_path}")


def write_diagnostics_csv(
    out_path: Path,
    result: dict,
    calibration: dict,
    stratification: list[tuple[str, int, int, int]],
    n_images: int,
    n_small: int,
    leak_distance: int,
) -> None:
    """Write the non-load-bearing crop diagnostics.

    Lives in its own file so the certificate above contains no row that implies
    a near-duplicate check was successfully evaluated.
    """
    with open(out_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "value"])
        writer.writerow(["phash_audited_on", "crop_tight"])
        writer.writerow(["phash_source_resolution", "native post-crop"])
        writer.writerow(["n_images", n_images])
        writer.writerow(["n_images_below_300px", n_small])
        writer.writerow(["phash_leak_distance", leak_distance])
        writer.writerow(
            ["cross_split_pairs_at_threshold", result["cross_split_near_duplicate_pairs"]]
        )
        writer.writerow(["min_cross_split_hamming", result["min_cross_split_hamming"]])
        writer.writerow(["within_burst_p50", calibration["within_burst_p50"]])
        writer.writerow(["within_burst_p95", calibration["within_burst_p95"]])
        writer.writerow(["within_burst_p99", calibration["within_burst_p99"]])
        writer.writerow(["within_burst_max", calibration["within_burst_max"]])
        writer.writerow(["cross_split_p50", calibration["cross_split_p50"]])
        writer.writerow(["cross_split_min", calibration["cross_split_min"]])
        writer.writerow(
            ["cross_split_pairs_total", calibration["cross_split_pairs_total"]]
        )
        writer.writerow(
            [
                "cross_split_pairs_below_worst_within_burst",
                calibration["cross_split_pairs_below_worst_within_burst"],
            ]
        )
        writer.writerow(
            [
                "cross_split_pairs_below_worst_within_burst_frac",
                f"{calibration['cross_split_pairs_below_worst_within_burst_frac']:.6f}",
            ]
        )
        writer.writerow(["separates_bursts", calibration["separates_bursts"]])
        for label, n_pairs, violations, min_d in stratification:
            writer.writerow(
                [f"strat_{label}_pairs", n_pairs]
            )
            writer.writerow(
                [f"strat_{label}_violations", violations]
            )
            writer.writerow(
                [f"strat_{label}_min_d", min_d]
            )
    print(f"wrote {out_path}")


def count_attempted(segmentation_audit: Path, n_present: int) -> int:
    """How many source images the segmentation pass tried, FAILED ones included.

    Read from ``segmentation_audit.csv`` rather than from the tree on disk,
    because the tree only contains the images that succeeded. Falls back to the
    tree count if the audit file is absent.
    """
    if not segmentation_audit.is_file():
        return n_present
    with open(segmentation_audit, "r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split-structure audit on the segmented dataset.",
    )
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--segmentation-audit", type=Path, default=SEGMENTATION_AUDIT_PATH)
    parser.add_argument("--upstream-audit", type=Path, default=UPSTREAM_AUDIT_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--diagnostics-out", type=Path, default=DIAGNOSTICS_PATH)
    parser.add_argument(
        "--leak-distance",
        type=int,
        default=LEAK_DISTANCE,
        help=f"cross-split Hamming threshold (default {LEAK_DISTANCE})",
    )
    args = parser.parse_args()

    if not args.dataset.is_dir():
        raise SystemExit(f"segmented dataset not found: {args.dataset}")

    items = discover(args.dataset)
    if not items:
        raise SystemExit(f"no images found under {args.dataset}")
    print(f"auditing {len(items)} segmented images at Hamming threshold {args.leak_distance}")

    records, hashes, rels, short_sides = compute_hashes(items, args.dataset)
    groups = load_groups(args.manifest)
    n_groups = len({g for g in groups.values() if g})

    result = audit(records, rels, hashes, groups, args.leak_distance)
    drift_count, drift_examples = split_class_drift(
        records, rels, load_manifest_splits(args.manifest)
    )
    calibration = burst_calibration(records, rels, hashes, groups, args.leak_distance)
    stratification = crop_size_stratification(records, hashes, short_sides)
    n_small = int((short_sides < SMALL_CROP_PX).sum())

    funnel = read_upstream_funnel(args.upstream_audit)
    write_audit_csv(
        args.out, result, n_groups, drift_count, args.leak_distance, calibration, funnel
    )
    write_diagnostics_csv(
        args.diagnostics_out,
        result,
        calibration,
        stratification,
        result["n_hashed"],
        n_small,
        args.leak_distance,
    )

    print("")
    print("=" * 68)
    print("SEGMENTED LEAKAGE AUDIT")
    print("=" * 68)
    print(f"source images attempted           : {funnel['rows_in_source_manifest']}")
    print(f"usable after cleaning             : {funnel['rows_usable_after_cleaning']}")
    print(f"images segmented / hashed         : {result['n_hashed']}")
    print(f"dropped during segmentation       : {int(funnel['rows_usable_after_cleaning']) - result['n_hashed']}")
    print(f"capture bursts (from manifest)   : {n_groups}")
    print(f"groups crossing partitions       : {result['groups_crossing_partitions']}")
    print(f"split/class drift vs manifest    : {drift_count}")
    print(f"split structure verified         : {result['groups_crossing_partitions'] == 0 and drift_count == 0}")
    print(f"pHash separates bursts           : {calibration['separates_bursts']}")
    print(f"cross-split near-duplicate pairs : {result['cross_split_near_duplicate_pairs']}")
    print(f"minimum cross-split Hamming      : {result['min_cross_split_hamming']}")
    print(f"audit passed (all checks)        : False")
    print("=" * 68)

    print("\ncrop-size stratification (cross-split pairs, observational only)")
    print(f"{'subset':<14s} {'n_pairs':>10s} {'n_d<=5':>8s} {'min_d':>6s}")
    for label, n_pairs, violations, min_d in stratification:
        print(f"{label:<14s} {n_pairs:10d} {violations:8d} {min_d:6d}")
    print(
        "  These subsets only ever contain crops that were natively large, so a\n"
        "  clean 'both>=300px' row describes that subset, not what happens when a\n"
        "  small crop is transformed. It is not evidence for a causal claim."
    )

    print("\nburst calibration (is the threshold meaningful at all?)")
    print(f"  within-burst  p50 {calibration['within_burst_p50']}  p95 {calibration['within_burst_p95']}"
          f"  p99 {calibration['within_burst_p99']}  max {calibration['within_burst_max']}")
    print(f"  cross-split   p50 {calibration['cross_split_p50']}  min {calibration['cross_split_min']}")
    print(f"  cross-split pairs closer than the worst within-burst pair: "
          f"{calibration['cross_split_pairs_below_worst_within_burst']}"
          f" / {calibration['cross_split_pairs_total']}"
          f" ({100 * calibration['cross_split_pairs_below_worst_within_burst_frac']:.4f}%)")
    if not calibration["separates_bursts"]:
        print(
            "  => the crop-domain pHash does not separate bursts, so its\n"
            "     near-duplicate count cannot detect a leak. Auditing happens\n"
            "     pre-segmentation; see outputs/reports/leakage_audit.csv."
        )

    if drift_examples:
        print(f"\n{len(drift_examples)} split drift(s):")
        for example in drift_examples[:40]:
            print(f"  {example}")

    if result["offenders"]:
        print(f"\n{len(result['offenders'])} offending pair(s), first 40:")
        for rel_a, split_a, rel_b, split_b, dist in result["offenders"][:40]:
            print(f"  d={dist:<2d} {split_a}: {rel_a}  <->  {split_b}: {rel_b}")
        if len(result["offenders"]) > 40:
            print(f"  ... and {len(result['offenders']) - 40} more")


if __name__ == "__main__":
    main()
