"""Read-only quality and duplicate audit of the raw ``dataset/`` tree.

Two reports, no deletions, no modifications:

``outputs/reports/raw_image_quality_report.csv``
    One row per raw image file (plus reconciliation rows for images that
    ``dataset.csv`` references but that are absent from disk), carrying decode
    status, exposure/blur metrics, EXIF presence, MD5, pHash, frame index and
    burst membership. Quality problems are *flags on a row*, never a reason to
    drop a file: the decision to keep or reject belongs to a human reading
    this report.

``outputs/reports/raw_duplicate_report.csv``
    One row per member of every flagged duplicate relationship: byte-identical
    groups, pixel-identical-but-differently-encoded groups, same stem in more
    than one class folder, content spanning multiple class labels, near-duplicate
    pHash pairs, and capture-burst membership. Every row carries
    ``auto_removed=False``. Connected components at Hamming <= 4 are known to
    percolate on this dataset (see ``docs/DATASET.md`` section 3), so a pHash
    row is a *review bucket*, not a verdict.

Why metrics are flags and not filters
-------------------------------------
The 8 classes are 8 videos (``docs/DATASET.md`` section 1), so a dark or blurry
frame is still a frame of a class, and silently discarding it would change the
class priors and the burst structure that the grouped split depends on. The
audit therefore measures and reports; exclusion happens only in the verified
label pipeline, after a human has seen the image.

Decoding reuses ``hybridseednet.data.preprocess_images.convert_to_jpg`` so the
audit sees exactly the pixels the preprocessing pipeline would see (HEIC via
pillow-heif, DNG via rawpy with camera white balance). Per-file results are
cached in ``outputs/reports/.raw_audit_cache.jsonl`` keyed by path+size+mtime,
so an interrupted run resumes instead of re-decoding 121 RAW files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybridseednet.data.cleaning import DatasetRow, frame_index  # noqa: E402
from hybridseednet.data.preprocess_images import convert_to_jpg  # noqa: E402
from hybridseednet.data.splits import (  # noqa: E402
    detect_frame_groups,
    hamming_to_array,
    phash_array,
)

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
RAW_DIR = Path("dataset")
RAW_CSV = RAW_DIR / "dataset.csv"
QUALITY_OUT = Path("outputs/reports/raw_image_quality_report.csv")
DUP_OUT = Path("outputs/reports/raw_duplicate_report.csv")
CACHE_PATH = Path("outputs/reports/.raw_audit_cache.jsonl")

RAW_SUFFIXES = (".jpg", ".jpeg", ".heic", ".dng")

#: Metrics are computed on a copy downscaled to this longest edge: the blur
#: score is scale-dependent, so it must be measured at a fixed scale for the
#: flag to mean the same thing on a 4032px frame and a 640px one.
WORK_MAX_DIM = 1024
BLUR_MIN_VARIANCE = 150.0
DARK_MEAN_MAX = 40.0
BRIGHT_MEAN_MIN = 215.0
CLIPPED_FRAC_MAX = 0.30

#: pHash review thresholds. 4 is the split's near-duplicate distance; 8 is
#: reported as a looser bucket only.
NEAR_STRONG = 4
NEAR_LOOSE = 8

DUP_COLUMNS = (
    "dup_group_id",
    "dup_type",
    "group_size",
    "member_path",
    "other_members",
    "phash_distance",
    "burst_id",
    "in_dataset_csv",
    "review_action",
    "recommended_action",
    "auto_removed",
)

QUALITY_COLUMNS = (
    "path",
    "filename",
    "format",
    "size_bytes",
    "source_dir",
    "class_folder",
    "in_dataset_csv",
    "file_present",
    "decode_ok",
    "width",
    "height",
    "mean_luma",
    "clipped_shadow_frac",
    "clipped_highlight_frac",
    "laplacian_var",
    "blur_flag",
    "dark_flag",
    "overexposed_flag",
    "exif_present",
    "exif_datetime",
    "exif_camera",
    "metadata_status",
    "md5",
    "pixel_md5",
    "phash",
    "frame_index",
    "burst_id",
    "duplicate_status",
    "status",
    "notes",
)

STATUS_OK = "ok"
STATUS_UNREADABLE = "unreadable"
STATUS_MISSING = "missing_from_disk"


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class RawRecord:
    """One raw file's measured facts. Cached fields survive a resume."""

    path: str  # relative to the raw dir, forward slashes
    filename: str
    format: str
    size_bytes: int
    mtime: float
    source_dir: str
    class_folder: str
    in_dataset_csv: bool
    file_present: bool = True
    decode_ok: bool = False
    width: int = 0
    height: int = 0
    mean_luma: float = 0.0
    clipped_shadow_frac: float = 0.0
    clipped_highlight_frac: float = 0.0
    laplacian_var: float = 0.0
    exif_present: bool = False
    exif_datetime: str = ""
    exif_camera: str = ""
    metadata_status: str = ""
    md5: str = ""
    pixel_md5: str = ""
    phash: int = 0
    frame_index: int | None = None
    # filled after the decode pass
    burst_id: str = ""
    duplicate_status: str = "unique"
    status: str = ""
    notes: str = ""


# --------------------------------------------------------------------------- #
# Discovery and decoding
# --------------------------------------------------------------------------- #
def load_csv_stems(csv_path: Path) -> set[str]:
    """Lowercase stems referenced by ``dataset.csv`` (the label source of truth)."""
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        return {
            row["image_name"].rsplit(".", 1)[0].lower()
            for row in csv.DictReader(handle)
        }


def load_csv_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def discover(raw_dir: Path, csv_stems: set[str]) -> list[RawRecord]:
    """Every image file under ``raw_dir``, in a stable order."""
    records: list[RawRecord] = []
    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in RAW_SUFFIXES:
            continue
        rel = path.relative_to(raw_dir).as_posix()
        parts = path.relative_to(raw_dir).parts
        source_dir = "/".join(parts[:-1])
        class_folder = "_".join(parts[:-1]) if len(parts) >= 4 else source_dir.replace("/", "_")
        stat = path.stat()
        records.append(
            RawRecord(
                path=rel,
                filename=path.name,
                format=path.suffix.lower().lstrip("."),
                size_bytes=stat.st_size,
                mtime=stat.st_mtime,
                source_dir=source_dir,
                class_folder=class_folder,
                in_dataset_csv=path.stem.lower() in csv_stems,
            )
        )
    return records


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def measure(record: RawRecord, raw_dir: Path) -> None:
    """Decode one file and fill every metric field. Never raises."""
    try:
        _measure_inner(record, raw_dir)
    except Exception as exc:  # noqa: BLE001 - one odd file must not kill the audit
        record.decode_ok = False
        record.status = STATUS_UNREADABLE
        record.notes = f"unexpected error: {type(exc).__name__}: {exc}"


def _measure_inner(record: RawRecord, raw_dir: Path) -> None:
    path = raw_dir / record.path
    try:
        if path.stat().st_size == 0:
            record.status = STATUS_UNREADABLE
            record.notes = "zero-byte file"
            return
        record.md5 = md5_file(path)
    except OSError as exc:
        record.status = STATUS_UNREADABLE
        record.notes = f"cannot stat/read: {exc}"
        return

    image = convert_to_jpg(path)
    if image is None:
        record.status = STATUS_UNREADABLE
        record.notes = "decoder returned no image"
        return

    record.decode_ok = True
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    record.width, record.height = int(array.shape[1]), int(array.shape[0])
    record.pixel_md5 = hashlib.md5(array.tobytes()).hexdigest()

    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    record.mean_luma = float(gray.mean())
    record.clipped_shadow_frac = float((gray <= 2).mean())
    record.clipped_highlight_frac = float((gray >= 253).mean())

    # Fixed-scale blur score: downscale to WORK_MAX_DIM, then variance of the
    # Laplacian. A defocused frame has little high-frequency energy, so the
    # variance collapses; a sharp one does not.
    scale = WORK_MAX_DIM / max(record.width, record.height)
    if scale < 1.0:
        small = cv2.resize(
            gray,
            (max(1, int(round(record.width * scale))), max(1, int(round(record.height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray
    record.laplacian_var = float(cv2.Laplacian(small, cv2.CV_64F).var())

    record.phash = int(phash_array(image))

    exif = image.getexif()
    record.exif_present = bool(exif and len(exif) > 0)
    if record.exif_present:
        datetime_value = exif.get(36867) or exif.get(306) or ""
        make = str(exif.get(271) or "")
        model = str(exif.get(272) or "")
        record.exif_datetime = str(datetime_value)
        record.exif_camera = f"{make} {model}".strip()
    if record.format == "dng":
        # rawpy parsed the RAW metadata successfully or the decode would have
        # failed; DNG files usually carry no PIL EXIF block, so a missing one
        # is not "missing metadata" here.
        record.metadata_status = "ok" if record.exif_datetime else "raw_decoded"
    elif record.exif_present and record.exif_datetime:
        record.metadata_status = "ok"
    elif record.exif_present:
        record.metadata_status = "partial"
    else:
        record.metadata_status = "missing"

    record.frame_index = frame_index(Path(record.filename).stem)
    record.status = STATUS_OK


# --------------------------------------------------------------------------- #
# Cache (resume support)
# --------------------------------------------------------------------------- #
def load_cache(cache_path: Path) -> dict[str, dict]:
    """path -> cached record dict, keyed by path; validated by size+mtime."""
    if not cache_path.is_file():
        return {}
    cached: dict[str, dict] = {}
    with open(cache_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            cached[row["path"]] = row
    return cached


def cache_valid(cached: dict, record: RawRecord) -> bool:
    return (
        cached.get("path") == record.path
        and int(cached.get("size_bytes", -1)) == record.size_bytes
        and abs(float(cached.get("mtime", 0.0)) - record.mtime) < 1e-6
        and cached.get("status") in (STATUS_OK, STATUS_UNREADABLE)
    )


# --------------------------------------------------------------------------- #
# Quality flags
# --------------------------------------------------------------------------- #
def apply_flags(record: RawRecord) -> None:
    if not record.file_present:
        return
    flags: list[str] = []
    if not record.decode_ok:
        # Keep the decoder's specific reason already sitting in ``notes``.
        reason = record.notes
        record.notes = f"{reason};unreadable" if reason else "unreadable"
        return
    else:
        if record.laplacian_var < BLUR_MIN_VARIANCE:
            flags.append("blur_review")
        if record.mean_luma < DARK_MEAN_MAX:
            flags.append("dark")
        if record.mean_luma > BRIGHT_MEAN_MIN or record.clipped_highlight_frac >= CLIPPED_FRAC_MAX:
            flags.append("overexposed")
        if record.clipped_shadow_frac >= CLIPPED_FRAC_MAX:
            flags.append("clipped_shadows")
        if record.metadata_status in ("missing", "partial"):
            flags.append(f"metadata_{record.metadata_status}")
        if not record.in_dataset_csv:
            flags.append("not_in_dataset_csv")
    record.notes = ";".join(flags) if flags else record.notes


# --------------------------------------------------------------------------- #
# Duplicate analysis
# --------------------------------------------------------------------------- #
class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _group_id(prefix: str, counter: int) -> str:
    return f"{prefix}{counter:04d}"


def analyse_duplicates(records: list[RawRecord]) -> list[dict]:
    """Build one dup-report row per member of every flagged relationship."""
    rows: list[dict] = []
    index_of = {r.path: i for i, r in enumerate(records)}
    decodable = [i for i, r in enumerate(records) if r.file_present and r.decode_ok]

    by_byte: dict[str, list[int]] = defaultdict(list)
    by_pixel: dict[str, list[int]] = defaultdict(list)
    by_stem: dict[str, list[int]] = defaultdict(list)
    for i in decodable:
        r = records[i]
        by_byte[r.md5].append(i)
        by_pixel[r.pixel_md5].append(i)
        by_stem[Path(r.filename).stem.lower()].append(i)

    def emit(group_id: str, dup_type: str, members: list[int], distance: str,
             recommended: str, other_text: str | None = None) -> None:
        size = len(members)
        for pos, i in enumerate(members):
            r = records[i]
            others = (
                other_text
                if other_text is not None
                else ";".join(records[j].path for j in members if j != i)
            )
            rows.append(
                {
                    "dup_group_id": group_id,
                    "dup_type": dup_type,
                    "group_size": size,
                    "member_path": r.path,
                    "other_members": others,
                    "phash_distance": distance,
                    "burst_id": r.burst_id,
                    "in_dataset_csv": str(r.in_dataset_csv),
                    "review_action": "flagged",
                    "recommended_action": recommended,
                    "auto_removed": "False",
                }
            )

    # Byte-identical: literally the same file content twice.
    n = 0
    for members in by_byte.values():
        if len(members) > 1:
            n += 1
            same_class = len({records[i].class_folder for i in members}) == 1
            emit(
                _group_id("EX", n),
                "exact_byte",
                members,
                "",
                "keep_one_drop_rest" if same_class else "review_conflict",
            )

    # Pixel-identical but byte-different: same picture, re-encoded or another
    # format. Byte-identical groups are already reported above, so only emit
    # groups that contain more than one distinct byte hash.
    n = 0
    for members in by_pixel.values():
        if len(members) > 1 and len({records[i].md5 for i in members}) > 1:
            n += 1
            formats = {records[i].format for i in members}
            emit(
                _group_id("PX", n),
                "cross_format" if len(formats) > 1 else "exact_pixel",
                members,
                "",
                "review_cross_format" if len(formats) > 1 else "keep_one_drop_rest",
            )

    # Same camera frame (stem) stored more than once.
    n = 0
    for members in by_stem.values():
        if len(members) > 1:
            n += 1
            emit(
                _group_id("ST", n),
                "same_stem",
                members,
                "",
                "review_same_frame",
            )

    # Content that sits under more than one class label. This is the
    # conflicting-identity case the labeler must resolve; never auto-picked.
    n = 0
    for members in by_pixel.values():
        if len(members) > 1 and len({records[i].class_folder for i in members}) > 1:
            n += 1
            emit(
                _group_id("CC", n),
                "cross_class",
                members,
                "",
                "review_conflict",
            )

    # Near-duplicate pHash pairs, blocked over the decoded subset.
    if len(decodable) >= 2:
        hashes = np.array([np.uint64(records[i].phash) for i in decodable], dtype=np.uint64)
        pairs_strong: list[tuple[int, int, int]] = []
        pairs_loose: list[tuple[int, int, int]] = []
        for a in range(len(decodable)):
            dist = hamming_to_array(hashes, hashes[a])
            for b in np.flatnonzero(dist <= NEAR_LOOSE):
                b = int(b)
                if b <= a:
                    continue
                d = int(dist[b])
                if d <= NEAR_STRONG:
                    pairs_strong.append((a, b, d))
                else:
                    pairs_loose.append((a, b, d))

        uf_strong = _UnionFind(len(decodable))
        for a, b, _ in pairs_strong:
            uf_strong.union(a, b)
        root_strong = [uf_strong.find(a) for a in range(len(decodable))]

        uf_loose = _UnionFind(len(decodable))
        for a, b, _ in pairs_strong + pairs_loose:
            uf_loose.union(a, b)
        root_loose = [uf_loose.find(a) for a in range(len(decodable))]

        for a, b, d in pairs_strong:
            emit(
                _group_id("N4", root_strong[a]),
                "near_phash_d4",
                [decodable[a], decodable[b]],
                str(d),
                "review_near_dup",
            )
        for a, b, d in pairs_loose:
            emit(
                _group_id("N8", root_loose[a]),
                "near_phash_d8",
                [decodable[a], decodable[b]],
                str(d),
                "review_near_dup_loose",
            )

    # Capture bursts: every decoded image, grouped by consecutive frame number.
    burst_members: dict[str, list[int]] = defaultdict(list)
    for i in decodable:
        if records[i].burst_id:
            burst_members[records[i].burst_id].append(i)
    for burst_id, members in sorted(burst_members.items()):
        frames = [records[i].frame_index for i in members if records[i].frame_index is not None]
        summary = (
            f"{len(members) - 1} others in burst"
            + (f" (frames {min(frames):05d}-{max(frames):05d})" if frames else "")
        )
        for i in members:
            r = records[i]
            rows.append(
                {
                    "dup_group_id": burst_id,
                    "dup_type": "capture_burst",
                    "group_size": len(members),
                    "member_path": r.path,
                    "other_members": summary,
                    "phash_distance": "",
                    "burst_id": r.burst_id,
                    "in_dataset_csv": str(r.in_dataset_csv),
                    "review_action": "informational",
                    "recommended_action": "keep_together_in_split",
                    "auto_removed": "False",
                }
            )

    # Per-image duplicate_status rollup for the quality report.
    status_by_path: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["dup_type"] == "capture_burst":
            continue
        status_by_path[row["member_path"]].add(row["dup_type"])
    for record in records:
        kinds = status_by_path.get(record.path)
        record.duplicate_status = ";".join(sorted(kinds)) if kinds else "unique"
        if record.file_present and not record.decode_ok:
            record.duplicate_status = "n/a"

    return rows


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_quality_csv(path: Path, records: list[RawRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(QUALITY_COLUMNS))
        writer.writeheader()
        for record in records:
            row = asdict(record)
            row.pop("mtime", None)
            row["blur_flag"] = (
                "review" if record.decode_ok and record.laplacian_var < BLUR_MIN_VARIANCE else ""
            )
            row["dark_flag"] = (
                "review" if record.decode_ok and record.mean_luma < DARK_MEAN_MAX else ""
            )
            row["overexposed_flag"] = (
                "review"
                if record.decode_ok
                and (record.mean_luma > BRIGHT_MEAN_MIN or record.clipped_highlight_frac >= CLIPPED_FRAC_MAX)
                else ""
            )
            row["file_present"] = str(record.file_present)
            row["decode_ok"] = str(record.decode_ok)
            row["exif_present"] = str(record.exif_present)
            row["in_dataset_csv"] = str(record.in_dataset_csv)
            row["frame_index"] = "" if record.frame_index is None else record.frame_index
            writer.writerow({k: row.get(k, "") for k in QUALITY_COLUMNS})
    print(f"wrote {path}")


def write_dup_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DUP_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def summarise(records: list[RawRecord], dup_rows: list[dict]) -> str:
    present = [r for r in records if r.file_present]
    decoded = [r for r in present if r.decode_ok]
    unreadable = [r for r in present if not r.decode_ok]
    missing = [r for r in records if not r.file_present]
    unlabelled = [r for r in present if not r.in_dataset_csv]

    def count(pred) -> int:
        return sum(1 for r in decoded if pred(r))

    dup_types: dict[str, int] = defaultdict(int)
    for row in dup_rows:
        dup_types[row["dup_type"]] += 1

    lines = [
        "",
        "=" * 68,
        "RAW DATASET AUDIT",
        "=" * 68,
        f"raw files found        : {len(present)}",
        f"decode OK              : {len(decoded)}",
        f"unreadable             : {len(unreadable)}",
        f"missing from disk (csv): {len(missing)}",
        f"not in dataset.csv     : {len(unlabelled)}",
        f"blur_review flags      : {count(lambda r: r.laplacian_var < BLUR_MIN_VARIANCE)}",
        f"dark flags             : {count(lambda r: r.mean_luma < DARK_MEAN_MAX)}",
        f"overexposed flags      : {count(lambda r: r.mean_luma > BRIGHT_MEAN_MIN or r.clipped_highlight_frac >= CLIPPED_FRAC_MAX)}",
        f"metadata missing/partial: {count(lambda r: r.metadata_status in ('missing', 'partial'))}",
        "",
        "duplicate findings (rows, all flagged, none removed):",
    ]
    for kind in sorted(dup_types):
        lines.append(f"  {kind:20s}: {dup_types[kind]}")
    if unreadable:
        lines.append("\nunreadable files:")
        for record in unreadable[:20]:
            lines.append(f"  {record.path}  ({record.notes})")
    lines.append("=" * 68)
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
# Progress + cache helpers (thread pool safe)
# --------------------------------------------------------------------------- #
def _write_cache_line(cache_handle, record: RawRecord) -> None:
    if cache_handle:
        cache_handle.write(json.dumps(asdict(record)) + "\n")
        cache_handle.flush()


def _report_progress(position: int, total: int, started: float) -> None:
    if position % 250 == 0 or position == total:
        elapsed = time.time() - started
        rate = position / elapsed if elapsed else 0.0
        remaining = (total - position) / rate if rate else 0.0
        print(f"  measured {position}/{total}  ({elapsed:.0f}s elapsed, ~{remaining:.0f}s left)")


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only quality and duplicate audit of dataset/.",
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--csv", type=Path, default=RAW_CSV)
    parser.add_argument("--quality-out", type=Path, default=QUALITY_OUT)
    parser.add_argument("--dup-out", type=Path, default=DUP_OUT)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    parser.add_argument("--limit", type=int, default=0, help="only the first N files (0 = all)")
    parser.add_argument("--no-cache", action="store_true", help="ignore and do not write the cache")
    parser.add_argument("--workers", type=int, default=8, help="decode threads (0 = sequential)")
    args = parser.parse_args()

    if not args.raw_dir.is_dir():
        raise SystemExit(f"raw dataset not found: {args.raw_dir}")
    if not args.csv.is_file():
        raise SystemExit(f"dataset.csv not found: {args.csv}")

    csv_rows = load_csv_rows(args.csv)
    csv_stems = {row["image_name"].rsplit(".", 1)[0].lower() for row in csv_rows}
    records = discover(args.raw_dir, csv_stems)
    print(f"discovered {len(records)} raw image files under {args.raw_dir}")

    # Reconciliation rows: images dataset.csv references but disk does not have.
    present_stems = {Path(r.filename).stem.lower() for r in records}
    for row in csv_rows:
        stem = row["image_name"].rsplit(".", 1)[0].lower()
        if stem in present_stems:
            continue
        rel = row["relative_path"].replace("\\", "/")
        records.append(
            RawRecord(
                path=rel,
                filename=Path(rel).name,
                format=Path(rel).suffix.lower().lstrip("."),
                size_bytes=0,
                mtime=0.0,
                source_dir=str(Path(rel).parent).replace("\\", "/"),
                class_folder="_".join(Path(rel).parts[:3]),
                in_dataset_csv=True,
                file_present=False,
                frame_index=frame_index(Path(rel).stem),
                status=STATUS_MISSING,
                notes="referenced by dataset.csv but absent from disk",
            )
        )

    if args.limit:
        measured = [r for r in records if r.file_present][: args.limit]
        allowed = {r.path for r in measured}
        before = len(records)
        records = [r for r in records if not r.file_present or r.path in allowed]
        print(f"--limit {args.limit}: measuring {len(measured)} of {before} rows")

    cached = {} if args.no_cache else load_cache(args.cache)
    cache_handle = None
    if not args.no_cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        cache_handle = open(args.cache, "a", encoding="utf-8")

    try:
        todo = [r for r in records if r.file_present and not cache_valid(cached.get(r.path, {}), r)]
        if cached:
            print(f"cache: {len(records) - len(todo)} files reused, {len(todo)} to measure")
        started = time.time()
        if args.workers <= 1:
            for position, record in enumerate(todo, start=1):
                measure(record, args.raw_dir)
                _write_cache_line(cache_handle, record)
                _report_progress(position, len(todo), started)
        else:
            print(f"decoding with {args.workers} threads")
            write_lock = threading.Lock()
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(measure, record, args.raw_dir): record for record in todo}
                for position, future in enumerate(as_completed(futures), start=1):
                    future.result()  # measure() never raises; belt and braces
                    with write_lock:
                        _write_cache_line(cache_handle, futures[future])
                    _report_progress(position, len(todo), started)
        if cache_handle:
            cache_handle.flush()
    finally:
        if cache_handle:
            cache_handle.close()

    # Adopt cached measurements for files whose decode we skipped this run.
    for record in records:
        if not record.file_present or record.status or record.decode_ok:
            continue
        row = cached.get(record.path)
        if row and cache_valid(row, record):
            for key in RawRecord.__dataclass_fields__:
                if key in ("burst_id", "duplicate_status"):
                    continue  # recomputed below from this run's analysis
                setattr(record, key, row.get(key, getattr(record, key)))

    # Bursts over every file present on disk, so split planning can reuse them.
    burst_rows = [
        DatasetRow(
            index=i,
            image_name=record.filename,
            relative_path=record.path,
            class_name=record.class_folder,
            source_path=args.raw_dir / record.path,
            exists=True,
            content_hash=record.pixel_md5 or record.md5,
            frame_index=record.frame_index,
        )
        for i, record in enumerate(records)
        if record.file_present
    ]
    bursts = detect_frame_groups(burst_rows, max_frame_gap=1)
    index_of = {record.path: i for i, record in enumerate(records)}
    for record in records:
        if not record.file_present:
            continue
        record.burst_id = bursts.get(index_of[record.path], "")
        if record.status == "":
            record.status = STATUS_OK
        apply_flags(record)

    dup_rows = analyse_duplicates(records)
    write_quality_csv(args.quality_out, records)
    write_dup_csv(args.dup_out, dup_rows)
    print(summarise(records, dup_rows))


if __name__ == "__main__":
    main()
