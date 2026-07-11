"""Dataset preprocessing: convert raw images (HEIC/DNG/etc.) to JPG and build
an 80/10/10 stratified train/val/test split as an ImageFolder-compatible tree.

    dataset_processed/{train,val,test}/<class_name>/*.jpg

Run via:
    hsn-preprocess --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from hybridseednet.utils.config import load_config
from hybridseednet.utils.logging_setup import setup_logging
from hybridseednet.utils.seed import set_seed

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_OK = True
except ImportError:
    HEIF_OK = False

try:
    import rawpy

    RAWPY_OK = True
except ImportError:
    RAWPY_OK = False


def is_jpeg_header(path: Path) -> bool:
    """Check a file's magic bytes for a JPEG signature, regardless of extension."""
    try:
        with open(path, "rb") as f:
            header = f.read(4)
        return header[:2] == b"\xff\xd8"
    except Exception:
        return False


def convert_to_jpg(src_path: Path, logger) -> Image.Image | None:
    """Read any supported image format and return a PIL RGB Image, or None on failure."""
    ext = src_path.suffix.lower()

    if ext in (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".dng"):
        if ext == ".dng" and not is_jpeg_header(src_path):
            if not RAWPY_OK:
                logger.error(f"rawpy not installed, cannot read {src_path.name}")
                return None
            try:
                with rawpy.imread(str(src_path)) as raw:
                    rgb = raw.postprocess(use_camera_wb=True, half_size=False)
                return Image.fromarray(rgb)
            except Exception as e:
                logger.warning(f"Could not read raw DNG {src_path.name}: {e}")
                return None
        try:
            return Image.open(src_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Could not read {src_path.name}: {e}")
            return None

    if ext == ".heic":
        if not HEIF_OK:
            logger.error(f"pillow-heif not installed, cannot read {src_path.name}")
            return None
        try:
            return Image.open(src_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Could not read HEIC {src_path.name}: {e}")
            return None

    logger.warning(f"Unsupported format: {src_path.name}")
    return None


def make_class_name(row: dict) -> str:
    """Build class folder name from CSV labels, e.g. License_Kumra_Bad."""
    return f"{row['license_type']}_{row['crop_type']}_{row['quality']}"


def run_preprocess(cfg) -> list[str]:
    """Execute the full preprocessing pipeline. Returns the sorted list of class names."""
    logger = setup_logging(cfg.logging.output_dir, name="preprocess")
    set_seed(cfg.seed)

    input_csv = Path(cfg.data.raw_csv)
    input_dir = Path(cfg.data.raw_dir)
    output_dir = Path(cfg.data.processed_dir)
    splits_cfg = cfg.data.splits

    if not input_csv.exists():
        logger.error(f"CSV not found: {input_csv}")
        sys.exit(1)

    rows = []
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    logger.info(f"CSV rows      : {len(rows)}")
    logger.info(f"HEIF support  : {HEIF_OK}")
    logger.info(f"rawpy support : {RAWPY_OK}")

    class_names = sorted(set(make_class_name(r) for r in rows))
    logger.info(f"Classes ({len(class_names)}):")
    for cn in class_names:
        count = sum(1 for r in rows if make_class_name(r) == cn)
        logger.info(f"  {cn}: {count}")

    labels = [make_class_name(r) for r in rows]
    indices = np.arange(len(rows))

    idx_train, idx_temp, lbl_train, lbl_temp = train_test_split(
        indices, labels, test_size=1.0 - splits_cfg.train, stratify=labels, random_state=cfg.seed
    )
    relative_test_size = splits_cfg.test / (splits_cfg.val + splits_cfg.test)
    idx_val, idx_test, _, _ = train_test_split(
        idx_temp, lbl_temp, test_size=relative_test_size, stratify=lbl_temp, random_state=cfg.seed
    )

    splits = {"train": idx_train, "val": idx_val, "test": idx_test}
    logger.info("Split sizes:")
    for name, idxs in splits.items():
        logger.info(f"  {name}: {len(idxs)}")

    if output_dir.exists():
        logger.info(f"Clearing existing {output_dir}/ ...")
        shutil.rmtree(output_dir)

    total_converted, total_failed = 0, 0
    for split_name, idxs in splits.items():
        logger.info(f"Processing {split_name}/ ...")
        for idx in idxs:
            row = rows[idx]
            class_name = make_class_name(row)
            src_path = input_dir / row["relative_path"]

            out_dir = output_dir / split_name / class_name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{src_path.stem}.jpg"

            img = convert_to_jpg(src_path, logger)
            if img is not None:
                img.save(out_path, "JPEG", quality=95)
                total_converted += 1
            else:
                total_failed += 1

    logger.info(f"DONE — converted={total_converted}, failed={total_failed}, output={output_dir.resolve()}")

    logger.info("Per-class counts:")
    for split_name in ["train", "val", "test"]:
        split_dir = output_dir / split_name
        for cn in class_names:
            cn_dir = split_dir / cn
            n = len(list(cn_dir.glob("*.jpg"))) if cn_dir.exists() else 0
            logger.info(f"  {split_name}/{cn}: {n}")

    logger.info(f"Update config data.class_names to: {class_names}")
    return class_names


def main() -> None:
    parser = argparse.ArgumentParser(description="HybridSeedNet dataset preprocessing")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                         help="Override config value: key.path=value (repeatable)")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.overrides)
    run_preprocess(cfg)


if __name__ == "__main__":
    main()
