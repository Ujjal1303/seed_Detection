"""Dataset preparation pipeline: audit -> clean -> perceptual-hash -> group
construction -> leakage-free split -> materialise an ImageFolder tree.

    dataset_processed/{train,val,test}/<class_name>/*.jpg

Stages
------
1. **Audit**   read ``dataset.csv``, verify every referenced file exists, and
               fingerprint its contents (MD5).
2. **Clean**   drop files referenced by the manifest but absent on disk; resolve
               byte-identical duplicates that carry contradictory labels.
3. **Hash**    compute a 64-bit DCT perceptual hash per retained image.
4. **Group**   build capture-burst groups from the camera frame counter, then
               merge groups linked by near-duplicate perceptual hashes.
5. **Split**   assign whole groups to train/val/test with per-(split, class)
               deficit balancing, so no near-duplicate can straddle a boundary.
6. **Audit**   hard-fail if any group is split or any cross-split pair is within
               the perceptual-hash leak threshold.
7. **Write**   convert to JPEG and materialise the folder tree, then persist an
               auditable manifest plus reports.

Run via::

    hsn-preprocess --config configs/default.yaml

Switch to the historical (leaky) row-level protocol for a controlled
before/after comparison with::

    hsn-preprocess --config configs/default.yaml --legacy-split
    # or: hsn-preprocess --config configs/legacy_random.yaml
    # or: hsn-preprocess --config configs/default.yaml --set data.split_strategy=legacy_random
"""
from __future__ import annotations

import argparse
import collections
import shutil
import sys
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from hybridseednet.data.cleaning import (
    CleaningReport,
    build_rows,
    clean_dataset,
    read_manifest,
    write_reports,
)
from hybridseednet.data.preprocess_images import convert_to_jpg
from hybridseednet.data.splits import (
    LeakageError,
    audit_leakage,
    coalesce_near_duplicate_groups,
    detect_frame_groups,
    legacy_random_split,
    merge_similar_groups,
    phash_array,
    stratified_group_split,
    write_manifest,
)
from hybridseednet.utils.config import load_config
from hybridseednet.utils.logging_setup import setup_logging
from hybridseednet.utils.seed import set_seed

HEIF_OK = False
RAWPY_OK = False
try:  # pragma: no cover - optional dependencies
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_OK = True
except ImportError:  # pragma: no cover
    pass

try:  # pragma: no cover - optional dependencies
    import rawpy

    RAWPY_OK = True
except ImportError:  # pragma: no cover
    pass


def compute_perceptual_hashes(rows, logger) -> dict:
    """Decode each source image once and store its 64-bit pHash."""
    hashes: dict[int, int] = {}
    logger.info(f"Computing perceptual hashes for {len(rows)} images ...")
    t0 = time.time()
    failures = 0
    for row in tqdm(rows, desc="pHash", unit="img"):
        try:
            with Image.open(row.source_path) as img:
                hashes[row.index] = int(phash_array(img))
        except Exception as exc:  # unreadable image -> treat as missing
            failures += 1
            logger.warning(f"Could not hash {row.relative_path}: {exc}")
    logger.info(f"pHash stage finished in {time.time() - t0:.1f}s ({failures} failures)")
    return hashes


def run_preprocess(cfg) -> dict:
    """Execute the full preparation pipeline. Returns a summary dict."""
    logger = setup_logging(cfg.logging.output_dir, cfg.logging.log_file, name="preprocess")
    set_seed(cfg.seed)

    input_csv = Path(cfg.data.raw_csv)
    input_dir = Path(cfg.data.raw_dir)
    output_dir = Path(cfg.data.processed_dir)
    reports_dir = Path(cfg.logging.output_dir) / "reports"
    ratios = dict(cfg.data.splits)
    strategy = cfg.data.split_strategy

    if not input_csv.exists():
        logger.error(f"CSV not found: {input_csv}")
        sys.exit(1)

    logger.info("=" * 70)
    logger.info("STAGE 1/7  Audit")
    logger.info("=" * 70)
    manifest_rows = read_manifest(input_csv)
    rows = build_rows(manifest_rows, input_dir, check_exists=True, hash_files=True, logger=logger)
    logger.info(f"Manifest rows: {len(rows)}  |  found on disk: {sum(r.exists for r in rows)}")

    logger.info("=" * 70)
    logger.info("STAGE 2/7  Clean")
    logger.info("=" * 70)
    report: CleaningReport = clean_dataset(
        rows, duplicate_policy=cfg.data.cleaning.duplicate_policy, logger=logger
    )
    write_reports(report, reports_dir)
    kept = report.usable_rows
    logger.info(f"Retained {len(kept)} images for preparation")
    if not kept:
        logger.error("No usable images after cleaning — aborting.")
        sys.exit(1)

    class_names = sorted({r.class_name for r in kept})
    logger.info(f"Classes ({len(class_names)}): {class_names}")
    structure = audit_source_structure(kept)
    log_source_structure(structure, logger)

    logger.info("=" * 70)
    logger.info("STAGE 3/7  Perceptual hashing")
    logger.info("=" * 70)
    logger.info(f"HEIF support: {HEIF_OK} | rawpy support: {RAWPY_OK}")
    hashes = compute_perceptual_hashes(kept, logger)
    kept = [r for r in kept if r.index in hashes]
    logger.info(f"{len(kept)} images survived hashing")

    logger.info("=" * 70)
    logger.info("STAGE 4/7  Group construction")
    logger.info("=" * 70)
    frame_groups = detect_frame_groups(kept, max_frame_gap=cfg.data.grouping.max_frame_gap)
    n_frame_groups = len(set(frame_groups.values()))
    logger.info(f"Frame bursts: {n_frame_groups}")

    logger.info("=" * 70)
    logger.info(f"STAGE 5/7  Split  (strategy={strategy})")
    logger.info("=" * 70)
    if strategy == "legacy_random":
        result = legacy_random_split(kept, ratios, seed=cfg.seed)
        groups = frame_groups
    elif strategy == "grouped":
        base_groups = merge_similar_groups(
            kept,
            frame_groups,
            hashes,
            merge_distance=cfg.data.grouping.phash_merge_distance,
            max_attach_per_group=cfg.data.grouping.max_phash_merged_group,
            max_moves=cfg.data.grouping.max_phash_moves_per_image,
            passes=cfg.data.grouping.phash_merge_passes,
            logger=logger,
        )
        # Second half of the leakage defence: collapse any residual cross-group
        # near-duplicate link into a super-group, so no split can separate it.
        groups = coalesce_near_duplicate_groups(
            kept,
            base_groups,
            hashes,
            distance=cfg.data.grouping.phash_merge_distance,
            logger=logger,
        )
        logger.info(
            f"Grouping: {n_frame_groups} frame bursts -> "
            f"{len(set(base_groups.values()))} pHash-merged -> "
            f"{len(set(groups.values()))} indivisible super-groups"
        )
        if len(set(groups.values())) < 10:
            logger.warning(
                f"Only {len(set(groups.values()))} groups available. A group-aware split over "
                "this few groups cannot balance 8 classes; consider raising "
                "data.grouping.max_frame_gap or lowering phash_merge_distance."
            )
        result = stratified_group_split(
            kept,
            groups,
            ratios,
            seed=cfg.seed,
            sa_steps=cfg.data.grouping.split_sa_steps,
            sa_restarts=cfg.data.grouping.split_sa_restarts,
            sa_temp_start=cfg.data.grouping.split_sa_temp_start,
            sa_temp_end=cfg.data.grouping.split_sa_temp_end,
            forbidden_group_pairs=[],
            leak_weight=0.0,
        )
    else:
        raise ValueError(
            f"data.split_strategy must be 'grouped' or 'legacy_random', got {strategy!r}"
        )

    logger.info(f"Balance cost after {result.restarts} restarts: {result.balance_cost:.3f}")
    n_groups = len(set(groups.values()))
    logger.info(f"Indivisible groups: {n_groups}")

    logger.info(f"Split sizes: {result.counts}")
    logger.info("Per-class counts:")
    for split_name in ("train", "val", "test"):
        for cn in class_names:
            logger.info(f"  {split_name}/{cn}: {result.class_coverage.get(split_name, {}).get(cn, 0)}")
    for warning in result.warnings:
        logger.warning(warning)

    logger.info("=" * 70)
    logger.info("STAGE 6/7  Leakage audit")
    logger.info("=" * 70)
    audit = audit_leakage(
        kept,
        result.assignment,
        groups if strategy == "grouped" else None,
        hashes,
        leak_distance=cfg.data.leaking.phash_leak_distance,
    )
    logger.info(f"Groups crossing partitions          : {audit['groups_crossing_partitions']}")
    logger.info(f"Cross-split near-duplicate pairs     : {audit['cross_split_near_duplicate_pairs']}")
    logger.info(f"Minimum cross-split Hamming distance : {audit['min_cross_split_hamming']}")
    for note in audit["notes"]:
        logger.info(f"  note: {note}")

    if cfg.data.leaking.fail_on_leak and not audit["passed"]:
        # Persist the offending pairs *before* raising: stage 7 never runs on a
        # failed audit, so this is the only surviving evidence of what leaked.
        offenders = audit.get("offending_pairs") or []
        if offenders:
            import csv

            with open(
                reports_dir / "leak_pairs.csv", "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.writer(handle)
                writer.writerow(["path_a", "split_a", "path_b", "hamming_distance"])
                for path_a, split_a, path_b, distance in offenders:
                    writer.writerow([path_a, split_a, path_b, distance])
            logger.error(f"Wrote {len(offenders)} offending pair(s) to {reports_dir / 'leak_pairs.csv'}")

        logger.error("=" * 70)
        logger.error("LEAKAGE AUDIT FAILED — refusing to write a contaminated split.")
        for note in audit["notes"]:
            logger.error(f"  {note}")
        logger.error(
            f"  groups crossing partitions: {audit['groups_crossing_partitions']}  "
            f"min cross-split Hamming: {audit['min_cross_split_hamming']}"
        )
        logger.error("=" * 70)
        # Raise, do not sys.exit: sys.exit cannot be caught, so a caller or CI
        # harness could not fall back to a different strategy.
        raise LeakageError(
            f"leakage audit failed: "
            f"{audit['cross_split_near_duplicate_pairs']} cross-split near-duplicate "
            f"pair(s) at pHash distance <= {audit['leak_distance_threshold']}, "
            f"{audit['groups_crossing_partitions']} group(s) straddling partitions. "
            f"See {reports_dir / 'leak_pairs.csv'}."
        )

    logger.info("=" * 70)
    logger.info("STAGE 7/7  Materialise")
    logger.info("=" * 70)
    if output_dir.exists():
        logger.info(f"Clearing existing {output_dir}/ ...")
        shutil.rmtree(output_dir)

    converted, failed = 0, 0
    materialised: list = []
    failures: list[tuple[str, str]] = []
    for row in tqdm(kept, desc="convert", unit="img"):
        split_name = result.assignment[row.index]
        out_dir = output_dir / split_name / row.class_name
        out_dir.mkdir(parents=True, exist_ok=True)
        img = convert_to_jpg(row.source_path, logger)
        if img is None:
            failed += 1
            failures.append((row.image_name, "decode failed"))
            continue
        img.save(out_dir / f"{row.stem}.jpg", "JPEG", quality=95)
        materialised.append(row)
        converted += 1

    logger.info(f"Converted {converted} images, {failed} failures -> {output_dir.resolve()}")

    # The manifest and the split report must describe what is actually on disk, not
    # what was intended: a decode failure would otherwise leave the manifest
    # claiming an image the training run can never load.
    actual_coverage: dict[str, dict[str, int]] = {}
    actual_counts: dict[str, int] = {}
    for row in materialised:
        s = result.assignment[row.index]
        actual_counts[s] = actual_counts.get(s, 0) + 1
        actual_coverage.setdefault(s, {})
        actual_coverage[s][row.class_name] = actual_coverage[s].get(row.class_name, 0) + 1

    if failed:
        logger.warning(
            f"{failed} image(s) failed to convert and are excluded from the manifest. "
            "Reported split sizes below are post-conversion, not planned."
        )
        with open(reports_dir / "conversion_failures.csv", "w", encoding="utf-8", newline="") as fh:
            import csv

            writer = csv.writer(fh)
            writer.writerow(["filename", "reason"])
            writer.writerows(failures)

    write_manifest(
        materialised,
        result.assignment,
        groups,
        hashes,
        reports_dir / "split_manifest.csv",
    )
    _verify_materialised(output_dir, actual_coverage, class_names, logger)
    _write_split_report(
        reports_dir,
        class_names,
        result,
        audit,
        report,
        n_groups,
        strategy,
        actual_coverage,
        len(materialised),
        len(kept),
        logger,
    )
    logger.info(f"Reports written to {reports_dir}")
    logger.info(f"DONE. Configure training with: --set data.split_strategy={strategy}")
    return {
        "classes": class_names,
        "counts": actual_counts,
        "audit": audit,
        "converted": converted,
        "failed": failed,
    }


def _verify_materialised(output_dir: Path, actual_coverage, class_names: list[str], logger) -> None:
    """Re-count what is actually on disk and compare against what was manifested."""
    mismatched = 0
    for split_name in ("train", "val", "test"):
        for cn in class_names:
            d = output_dir / split_name / cn
            n = len(list(d.glob("*.jpg"))) if d.exists() else 0
            expected = actual_coverage.get(split_name, {}).get(cn, 0)
            if n != expected:
                mismatched += 1
                logger.warning(
                    f"Materialised count mismatch {split_name}/{cn}: "
                    f"on disk {n} vs manifest {expected}"
                )
    if not mismatched:
        logger.info("Materialised tree matches the manifest exactly.")


def audit_source_structure(rows) -> dict:
    """Measure how many independent source captures the dataset actually contains.

    This matters more than any model choice. ``class_name`` is derived from the
    image's parent directory, so "one class" and "one recording session" are the
    same thing in this dataset. If each class has exactly one source directory,
    then the 3303 images are ~3303 frames of **8** videos, and any train/val/test
    split — however carefully leakage-controlled — draws all three partitions from
    the same video for every class.

    Consequences that must be stated before any result is reported:
      * the effective sample size is the number of videos, not the number of
        images, so confidence intervals on a per-image metric are far too narrow;
      * a model can reach high accuracy by identifying the recording (background,
        table, lighting, camera) rather than the seed's license or quality;
      * the numbers measure within-video discrimination, not generalisation to
        new seeds, photographers or capture sessions.
    """
    by_dir: dict[str, "collections.Counter"] = collections.defaultdict(collections.Counter)
    frames: dict[str, list[int]] = collections.defaultdict(list)
    for row in rows:
        directory = str(row.source_path.parent)
        by_dir[directory][row.class_name] += 1
        if row.frame_index is not None:
            frames[directory].append(row.frame_index)

    n_dirs = len(by_dir)
    pure = {d: c.most_common(1)[0][0] for d, c in by_dir.items() if len(c) == 1}
    classes = {r.class_name for r in rows}
    per_class_dirs: dict[str, set] = collections.defaultdict(set)
    for directory, class_name in pure.items():
        per_class_dirs[class_name].add(directory)

    return {
        "n_images": len(rows),
        "n_classes": len(classes),
        "n_source_directories": n_dirs,
        "n_pure_directories": len(pure),
        "min_directories_per_class": min((len(v) for v in per_class_dirs.values()), default=0),
        "class_is_confounded_with_source": len(per_class_dirs) == len(classes)
        and all(len(v) == 1 for v in per_class_dirs.values()),
        "frame_span": {
            d: [min(frames[d]), max(frames[d])] for d in sorted(frames) if frames[d]
        },
        "images_per_directory": {
            d: sum(c.values()) for d, c in sorted(by_dir.items())
        },
    }


def log_source_structure(structure: dict, logger) -> None:
    logger.info("=" * 70)
    logger.info("Source structure")
    logger.info("=" * 70)
    logger.info(
        f"{structure['n_images']} images / {structure['n_classes']} classes / "
        f"{structure['n_source_directories']} source directories"
    )
    if structure["class_is_confounded_with_source"]:
        logger.warning(
            "CLASS IS PERFECTLY CONFOUNDED WITH SOURCE VIDEO. Each class comes from "
            "exactly one directory, so all train/val/test images of a class are frames "
            "of the same recording. Treat any accuracy on this split as within-video "
            "discrimination, NOT as evidence of generalisation to new seeds, videos or "
            "photographers, and treat the effective sample size as "
            f"{structure['n_source_directories']} rather than {structure['n_images']}."
        )
    else:
        logger.info(
            "Classes span multiple source directories, so a video-disjoint split is "
            "achievable. Prefer one that keeps directories split across partitions."
        )


def _write_split_report(
    reports_dir,
    class_names,
    result,
    audit,
    cleaning,
    n_groups,
    strategy,
    actual_coverage,
    rows_in_manifest,
    n_usable,
    logger,
):
    import csv

    with open(reports_dir / "split_summary.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "class", "n_images"])
        for split_name in ("train", "val", "test"):
            for cn in class_names:
                writer.writerow(
                    [split_name, cn, actual_coverage.get(split_name, {}).get(cn, 0)]
                )
            writer.writerow(
                [split_name, "TOTAL", sum(actual_coverage.get(split_name, {}).values())]
            )

    # The row counts are deliberately reported as a funnel rather than a single
    # number: "rows_in_manifest" used to report the *pre-dedup* manifest size,
    # which made the audit file disagree with the manifest actually written.
    with open(reports_dir / "leakage_audit.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "value"])
        writer.writerow(["split_strategy", strategy])
        writer.writerow(["n_groups", n_groups])
        writer.writerow(["rows_in_source_manifest", cleaning.total_rows])
        writer.writerow(["missing_files", len(cleaning.missing_rows)])
        writer.writerow(["duplicates_removed", len(cleaning.duplicate_rows)])
        writer.writerow(["conflicting_label_groups", len(cleaning.duplicate_conflicts)])
        writer.writerow(["rows_usable_after_cleaning", n_usable])
        writer.writerow(["rows_in_manifest", rows_in_manifest])
        writer.writerow(["rows_dropped_during_conversion", n_usable - rows_in_manifest])
        writer.writerow(["groups_crossing_partitions", audit["groups_crossing_partitions"]])
        writer.writerow(
            ["cross_split_near_duplicate_pairs", audit["cross_split_near_duplicate_pairs"]]
        )
        writer.writerow(
            ["phash_leak_distance", audit["leak_distance_threshold"]]
        )
        writer.writerow(["min_cross_split_hamming", audit["min_cross_split_hamming"]])
        writer.writerow(["audit_passed", audit["passed"]])

    with open(reports_dir / "split_warnings.txt", "w", encoding="utf-8") as handle:
        for warning in result.warnings:
            handle.write(warning + "\n")
        for note in audit["notes"]:
            handle.write(note + "\n")

    logger.info(
        f"Row funnel: {cleaning.total_rows} in source manifest -> {n_usable} usable "
        f"-> {rows_in_manifest} materialised "
        f"({n_usable - rows_in_manifest} failed conversion)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="HybridSeedNet dataset preparation")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--legacy-split",
        action="store_true",
        help="Use the original row-level stratified random split. Leaky by "
        "construction; for quantifying the cost of leakage only, never for a "
        "reported result. Overrides data.split_strategy.",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override config value: key.path=value (repeatable)",
    )
    args = parser.parse_args()

    overrides = list(args.overrides)
    if args.legacy_split:
        # Appended last so the flag wins over an explicit --set for the same key.
        if "data.split_strategy=legacy_random" not in overrides:
            overrides.append("data.split_strategy=legacy_random")
    cfg = load_config(args.config, overrides=overrides)
    run_preprocess(cfg)


if __name__ == "__main__":
    main()
