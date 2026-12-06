"""Build ``dataset_segmented/`` from ``dataset_processed/``.

A separate track from the training pipeline. ``dataset_processed/`` is opened
read-only and is never written to; every output image lands under the new
``dataset_segmented/`` root.

Split discipline
----------------
The segmentation step does not get a vote on which images are train, val, or
test. Folder structure and filenames are mirrored exactly, so an image's split
is inherited from where it already sits, and the manifest is only read to label
the audit CSV. The script asserts that the tree and the manifest describe the
same 1:1 mapping before writing anything, and aborts with the offending rows
named if they ever disagree -- a silent mismatch here would mean the audit
columns describe a different dataset than the one on disk.

Failed images are recorded, not dropped. Every source image produces exactly one
audit row whether it segmented or not.
"""
from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from segment_seeds import (  # noqa: E402
    FAILURE_STATUSES,
    STATUS_OK,
    SegmentResult,
    segment_one,
    write_image,
)

SOURCE_DIR = Path("dataset_processed")
OUTPUT_DIR = Path("dataset_segmented")
MANIFEST_PATH = Path("outputs/reports/split_manifest.csv")
AUDIT_PATH = Path("outputs/reports/segmentation_audit.csv")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
AUDIT_COLUMNS = ("path", "split", "class", "status", "area_frac", "otsu_threshold")


def discover(source_dir: Path) -> list[tuple[str, str, Path]]:
    """List every image as ``(split, class, path)``, in a stable order."""
    found: list[tuple[str, str, Path]] = []
    for class_dir in sorted(p for p in source_dir.glob("*/*") if p.is_dir()):
        split, class_name = class_dir.parent.name, class_dir.name
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                found.append((split, class_name, path))
    return found


def load_manifest(manifest_path: Path) -> dict[tuple[str, str], str]:
    """Map ``(class, filename stem) -> split`` from the existing split manifest."""
    with open(manifest_path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    mapping: dict[tuple[str, str], str] = {}
    for row in rows:
        key = (row["class"], Path(row["image_path"]).stem)
        if key in mapping:
            raise SystemExit(f"duplicate manifest key {key} in {manifest_path}")
        mapping[key] = row["split"]
    return mapping


def verify_against_manifest(
    items: list[tuple[str, str, Path]],
    manifest: dict[tuple[str, str], str],
) -> list[str]:
    """Check the tree and the manifest agree. Returns human-readable problems."""
    problems: list[str] = []
    tree_keys = {(cls, path.stem) for _, cls, path in items}
    for key in sorted(tree_keys - set(manifest)):
        problems.append(f"in tree but not in manifest: {key[0]}/{key[1]}")
    for key in sorted(set(manifest) - tree_keys):
        problems.append(f"in manifest but not in tree: {key[0]}/{key[1]}")
    for split, class_name, path in items:
        recorded = manifest.get((class_name, path.stem))
        if recorded is not None and recorded != split:
            problems.append(
                f"split disagreement: {class_name}/{path.stem} "
                f"tree={split} manifest={recorded}"
            )
    return problems


def process_one(
    split: str, class_name: str, path: Path, source_dir: Path, output_dir: Path
) -> SegmentResult:
    """Segment one image and, on success, write it to the mirrored output path."""
    result = segment_one(path)
    if result.ok:
        relative = path.relative_to(source_dir)
        write_image(output_dir / relative, result.image)
    return result


def summarise(rows: list[dict]) -> str:
    """Print the total / OK / FAILED counts and the per-class FAILED breakdown."""
    total = len(rows)
    ok_rows = [r for r in rows if r["status"] == STATUS_OK]
    failed = [r for r in rows if r["status"] in FAILURE_STATUSES]

    per_class_total: collections.Counter = collections.Counter()
    per_class_failed: collections.Counter = collections.Counter()
    per_class_reasons: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    for row in rows:
        per_class_total[row["class"]] += 1
        if row["status"] in FAILURE_STATUSES:
            per_class_failed[row["class"]] += 1
            per_class_reasons[row["class"]][row["status"]] += 1

    lines = [
        "",
        "=" * 68,
        "SEGMENTATION SUMMARY",
        "=" * 68,
        f"total images : {total}",
        f"OK           : {len(ok_rows)}",
        f"FAILED       : {len(failed)}",
        "",
        f"{'class':32s} {'total':>6s} {'ok':>6s} {'FAILED':>7s}  breakdown",
    ]
    for class_name in sorted(per_class_total):
        reasons = per_class_reasons.get(class_name)
        detail = ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())) if reasons else "-"
        lines.append(
            f"{class_name:32s} {per_class_total[class_name]:6d} "
            f"{per_class_total[class_name] - per_class_failed[class_name]:6d} "
            f"{per_class_failed[class_name]:7d}  {detail}"
        )
    lines.append("=" * 68)

    if ok_rows:
        fracs = sorted(float(r["area_frac"]) for r in ok_rows if r["area_frac"])
        median = fracs[len(fracs) // 2]
        lines.append(f"area_frac over OK images: min={fracs[0]:.4f} median={median:.4f} max={fracs[-1]:.4f}")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Segment every image in dataset_processed into dataset_segmented.",
    )
    parser.add_argument("--source", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--audit", type=Path, default=AUDIT_PATH)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="process only the first N images (0 = all); for spot checks",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="segment and report, but write no images and no audit CSV",
    )
    args = parser.parse_args()

    if not args.source.is_dir():
        raise SystemExit(f"source dataset not found: {args.source}")

    items = discover(args.source)
    if not items:
        raise SystemExit(f"no images found under {args.source}")

    # Verify the *whole* tree against the manifest before honouring --limit, so a
    # spot-check run can never pass by not looking at the images it skipped.
    manifest = load_manifest(args.manifest)
    problems = verify_against_manifest(items, manifest)
    if problems:
        print("REFUSING TO RUN: source tree and split manifest disagree.", file=sys.stderr)
        for line in problems[:40]:
            print(f"  {line}", file=sys.stderr)
        if len(problems) > 40:
            print(f"  ... and {len(problems) - 40} more", file=sys.stderr)
        raise SystemExit(1)

    total_available = len(items)
    if args.limit:
        items = items[: args.limit]
        print(f"--limit {args.limit}: processing a slice of {total_available} images")

    print(
        f"segmenting {len(items)} images from {args.source} "
        f"-> {'(dry run) ' if args.dry_run else ''}{args.output}"
    )

    rows: list[dict] = []
    written = 0
    for index, (split, class_name, path) in enumerate(items, start=1):
        relative = path.relative_to(args.source).as_posix()
        if args.dry_run:
            result = segment_one(path)
        else:
            result = process_one(split, class_name, path, args.source, args.output)
            written += int(result.ok)
        rows.append(result.audit_row(relative, split, class_name))
        if index % 250 == 0:
            print(f"  {index}/{len(items)}")

    if not args.dry_run:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        with open(args.audit, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(AUDIT_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.audit}")

    print(summarise(rows))
    if not args.dry_run:
        print(f"images written: {written} -> {args.output}")


if __name__ == "__main__":
    main()
