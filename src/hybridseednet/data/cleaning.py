"""Dataset cleaning: file-existence audit, exact-duplicate detection, and
exact-duplicate removal with contradictory-label resolution.

Why this module exists
----------------------
Inspection of the raw manifest (`dataset/dataset.csv`) revealed two defects that
invalidate a naive random split:

1. **Missing sources.**  A small number of CSV rows reference image files that
   do not exist on disk.  Silently skipping them *after* the split has been
   computed skews the realised class balance per split.

2. **Byte-identical images carrying contradictory labels.**  The camera reused
   the same filename across different class folders (e.g. ``IMG_2884.JPG``
   exists under both ``License\\Kumra\\Bad`` and ``License\\Usta\\Bad``).  Those
   files are byte-for-byte identical, so the same pixels are stored under two
   different class labels.  A network trained on this is explicitly asked to
   map one image to two answers, and — worse — the two rows can be assigned to
   different splits, placing the *same file* in both train and test.

Neither defect is guessable from the file tree alone; both are detected here and
recorded in a machine-readable report so the decision is auditable.

Policy (config-driven via ``data.cleaning``)
--------------------------------------------
``duplicate_policy: drop``
    Keep the first occurrence of each content hash, drop every later occurrence,
    and record the conflicting label(s) in the dedup report.
``duplicate_policy: keep_all``
    Keep every file (each in its own labelled folder) and merely report the
    conflict.  This preserves the historical sample count but leaves the
    contradictory-label noise in place.

All functions here are pure/read-only with respect to the source dataset; they
return structured results that ``preprocess.py`` then acts upon.
"""
from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Camera filenames in this dataset look like IMG_1234 / IMG_1234-1 (a manually
# copied variant).  We extract the leading integer so that capture order can be
# recovered; the optional suffix is kept so variants of one frame stay together.
_FRAME_NUM_RE = re.compile(r"(\d+)")

_HASH_CHUNK = 1 << 20  # 1 MiB


def file_md5(path: Path) -> str:
    """Stream a file through MD5 and return the hex digest.

    MD5 is used purely as a *content-identity* fingerprint for deduplication
    within this dataset.  It is not used for any security purpose.
    """
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_index(name: str) -> int | None:
    """Extract the camera frame number from a filename stem, if present.

    ``IMG_2884`` -> ``2884``;  ``IMG_3426-1`` -> ``3426``;  ``photo`` -> ``None``.
    """
    match = _FRAME_NUM_RE.search(name)
    return int(match.group(1)) if match else None


def make_class_name(row: dict) -> str:
    """Build the class folder name from manifest fields, e.g. ``License_Kumra_Bad``."""
    return f"{row['license_type']}_{row['crop_type']}_{row['quality']}"


@dataclass
class DatasetRow:
    """One manifest row, enriched with the facts needed for cleaning/splitting."""

    index: int
    image_name: str
    relative_path: str
    class_name: str
    source_path: Path
    exists: bool = False
    content_hash: str | None = None
    frame_index: int | None = None

    @property
    def stem(self) -> str:
        return Path(self.relative_path).stem


@dataclass
class CleaningReport:
    """Outcome of the cleaning pass, serialised to ``reports/`` by the caller."""

    total_rows: int = 0
    missing_rows: list[DatasetRow] = field(default_factory=list)
    duplicate_rows: list[DatasetRow] = field(default_factory=list)
    duplicate_conflicts: list[dict] = field(default_factory=list)
    kept_rows: list[DatasetRow] = field(default_factory=list)

    @property
    def usable_rows(self) -> list[DatasetRow]:
        return self.kept_rows

    def summary(self) -> str:
        return (
            f"rows={self.total_rows} "
            f"missing={len(self.missing_rows)} "
            f"duplicates_removed={len(self.duplicate_rows)} "
            f"usable={len(self.kept_rows)}"
        )


def read_manifest(csv_path: Path) -> list[dict]:
    """Read the raw manifest CSV into a list of dicts."""
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_rows(
    manifest_rows: Iterable[dict],
    raw_dir: Path,
    check_exists: bool = True,
    hash_files: bool = True,
    logger=None,
) -> list[DatasetRow]:
    """Turn raw manifest dicts into :class:`DatasetRow`, annotating each with
    existence, content hash, and camera frame index."""
    rows: list[DatasetRow] = []
    for i, raw in enumerate(manifest_rows):
        relative_path = raw["relative_path"]
        source_path = raw_dir / relative_path
        exists = source_path.is_file() if check_exists else True

        content_hash = None
        if exists and hash_files:
            try:
                content_hash = file_md5(source_path)
            except OSError as exc:  # unreadable file counts as missing
                if logger:
                    logger.warning(f"Unreadable {relative_path}: {exc}")
                exists = False

        rows.append(
            DatasetRow(
                index=i,
                image_name=raw.get("image_name", Path(relative_path).name),
                relative_path=relative_path,
                class_name=make_class_name(raw),
                source_path=source_path,
                exists=exists,
                content_hash=content_hash,
                frame_index=frame_index(Path(relative_path).stem),
            )
        )
    return rows


def clean_dataset(
    rows: list[DatasetRow],
    duplicate_policy: str = "drop",
    logger=None,
) -> CleaningReport:
    """Apply the missing-file and exact-duplicate policies.

    Parameters
    ----------
    duplicate_policy:
        ``"drop"``     keep one copy per content hash, drop the rest (default).
        ``"keep_all"`` retain every file, only report the conflict.
        ``"error"``    raise on any duplicate — useful in CI.
    """
    if duplicate_policy not in {"drop", "keep_all", "error"}:
        raise ValueError(
            f"duplicate_policy must be one of drop/keep_all/error, got {duplicate_policy!r}"
        )

    report = CleaningReport(total_rows=len(rows))

    usable = [row for row in rows if row.exists]
    report.missing_rows = [row for row in rows if not row.exists]

    # Group existing rows by content hash. Rows without a hash (hashing disabled)
    # are passed through untouched.
    by_hash: dict[str, list[DatasetRow]] = defaultdict(list)
    unhashable: list[DatasetRow] = []
    for row in usable:
        if row.content_hash is None:
            unhashable.append(row)
        else:
            by_hash[row.content_hash].append(row)

    for content_hash, group in by_hash.items():
        if len(group) == 1:
            report.kept_rows.append(group[0])
            continue

        # A content hash seen under more than one label is a genuine label
        # conflict — no deterministic rule can recover the intended label.
        labels = sorted({row.class_name for row in group})
        if len(labels) > 1:
            report.duplicate_conflicts.append(
                {
                    "content_hash": content_hash,
                    "image_names": " | ".join(sorted({r.image_name for r in group})),
                    "relative_paths": " | ".join(sorted(r.relative_path for r in group)),
                    "conflicting_labels": " | ".join(labels),
                    "num_copies": len(group),
                }
            )

        if duplicate_policy == "error":
            raise ValueError(
                f"Exact duplicate detected for hash {content_hash} across labels {labels}"
            )

        if duplicate_policy == "drop":
            keeper = group[0]
            dropped = group[1:]
            report.kept_rows.append(keeper)
            report.duplicate_rows.extend(dropped)
        else:  # keep_all
            report.kept_rows.extend(group)

    report.kept_rows.extend(unhashable)
    report.kept_rows.sort(key=lambda r: r.index)

    if logger:
        logger.info(f"Cleaning summary: {report.summary()}")
        if report.missing_rows:
            logger.info(f"  missing source files ({len(report.missing_rows)}):")
            for row in report.missing_rows:
                logger.info(f"    {row.relative_path}")
        if report.duplicate_conflicts:
            logger.info(
                f"  byte-identical files with conflicting labels "
                f"({len(report.duplicate_conflicts)} groups):"
            )
            for conflict in report.duplicate_conflicts[:10]:
                logger.info(
                    f"    {conflict['image_names']}: "
                    f"{conflict['conflicting_labels']} ({conflict['num_copies']} copies)"
                )
            if len(report.duplicate_conflicts) > 10:
                logger.info(f"    ... and {len(report.duplicate_conflicts) - 10} more")
        if report.duplicate_rows:
            logger.info(f"  duplicate copies removed: {len(report.duplicate_rows)}")

    return report


def write_reports(report: CleaningReport, reports_dir: Path) -> None:
    """Persist the cleaning audit trail next to the dataset."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    with open(reports_dir / "missing_files.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["manifest_index", "image_name", "relative_path", "label", "reason"])
        for row in report.missing_rows:
            writer.writerow([row.index, row.image_name, row.relative_path, row.class_name, "file_not_found"])

    with open(reports_dir / "dedup_report.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "content_hash",
                "action",
                "manifest_index",
                "image_name",
                "relative_path",
                "label",
                "conflict_group_id",
            ]
        )
        group_ids = {c["content_hash"]: i for i, c in enumerate(report.duplicate_conflicts)}
        for row in report.duplicate_rows:
            writer.writerow(
                [
                    row.content_hash,
                    "dropped_duplicate",
                    row.index,
                    row.image_name,
                    row.relative_path,
                    row.class_name,
                    group_ids.get(row.content_hash, ""),
                ]
            )
        for conflict in report.duplicate_conflicts:
            writer.writerow(
                [
                    conflict["content_hash"],
                    "conflicting_labels_detected",
                    "",
                    conflict["image_names"],
                    conflict["relative_paths"],
                    conflict["conflicting_labels"],
                    group_ids[conflict["content_hash"]],
                ]
            )
