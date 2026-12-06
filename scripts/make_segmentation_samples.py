"""Before/after comparison sheets for visual QC of the segmentation.

Five source images, one per class where the class has enough frames, rendered as
a before | mask | after triptych so the failure modes are visible:

- seed cut out but the bounding box clips a tip
- mask that has taken the shadow or the table edge instead of the seed
- several seeds correctly rejected as a failed area fraction (no "after" panel)

Selection is deterministic -- the class list is fixed and the frame is taken at
an evenly spaced offset within the class -- so re-running produces the same five
pairs and the set can be compared across parameter changes.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from segment_seeds import (  # noqa: E402
    MAX_DIM,
    load_color,
    make_preview,
    resize_to_max_dim,
    segment_one,
    write_image,
)

SOURCE_DIR = Path("dataset_processed")
SEGMENTED_DIR = Path("dataset_segmented")
AUDIT_PATH = Path("outputs/reports/segmentation_audit.csv")
OUT_DIR = Path("outputs/figures/segmentation_samples")

# One per class, spread over both license types, both quality grades, and the
# class with the largest median area fraction (Unlicense_Kumra_Bad), which is the
# one most likely to sit near the 0.5 ceiling.
SAMPLE_CLASSES = (
    "License_Kumra_Good",
    "License_Kumra_Bad",
    "License_Usta_Good",
    "License_Usta_Bad",
    "Unlicense_Kumra_Bad",
)

TILE_HEIGHT = 520
BANNER = 64


def pick_source(dataset_dir: Path, class_name: str, split: str = "train") -> Path:
    """Evenly spaced pick within the class, so the sample is not the first frame."""
    files = sorted(
        p
        for p in (dataset_dir / split / class_name).iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not files:
        raise SystemExit(f"no images in {dataset_dir / split / class_name}")
    return files[(len(files) // 4) * 2 % len(files)]


def load_audit_stats(audit_path: Path) -> dict[str, dict]:
    """Look up the recorded status/area_frac/otsu for each audited path."""
    if not audit_path.is_file():
        return {}
    with open(audit_path, "r", encoding="utf-8", newline="") as handle:
        return {row["path"]: row for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render before/after segmentation samples for visual QC.",
    )
    parser.add_argument("--source", type=Path, default=SOURCE_DIR)
    parser.add_argument("--segmented", type=Path, default=SEGMENTED_DIR)
    parser.add_argument("--audit", type=Path, default=AUDIT_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--classes", nargs="*", default=list(SAMPLE_CLASSES))
    args = parser.parse_args()

    stats = load_audit_stats(args.audit)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"writing samples to {args.out}")

    for class_name in args.classes:
        source_path = pick_source(args.source, class_name)
        result = segment_one(source_path)
        source_image = load_color(source_path)
        if source_image is None:
            print(f"  SKIP {class_name}: unreadable {source_path}")
            continue

        relative = source_path.relative_to(args.source).as_posix()
        stats_row = stats.get(relative, {})
        sheet = make_preview(result, resize_to_max_dim(source_image, MAX_DIM), TILE_HEIGHT)

        banner = np.full((BANNER, sheet.shape[1], 3), 25, dtype=np.uint8)
        header = (
            f"{class_name}   |   {relative}   |   split={relative.split('/')[0]}"
        )
        detail = (
            f"status={stats_row.get('status', result.status)}"
            f"   area_frac={stats_row.get('area_frac', '')}"
            f"   otsu={stats_row.get('otsu_threshold', '')}"
        )
        for i, text in enumerate((header, detail)):
            cv2.putText(
                banner, text[:150], (12, 26 + i * 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA,
            )

        combined = np.vstack([banner, sheet])
        name = f"{class_name}__{source_path.stem}.png"
        write_image(args.out / name, combined)
        print(f"  {name}  <- {relative}  [{result.status}]")

    print("")


if __name__ == "__main__":
    main()
