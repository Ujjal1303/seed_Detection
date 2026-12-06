"""Build the manual labeling queue, contact sheets, and instructions.

Reads (never writes):
    outputs/reports/raw_image_quality_report.csv   per-file audit metrics
    dataset/dataset.csv                            existing verified labels

Writes:
    outputs/reports/manual_labeling_queue.csv      one row per item to review
    outputs/reports/labeling_instructions.txt      column glossary + review rules
    outputs/figures/labeling_sheets/unlabeled/     24 thumbnails per sheet
    outputs/figures/labeling_sheets/conflicts/     12 label-conflict pairs per sheet
    outputs/figures/labeling_sheets/quality_review/  blur-flagged images + unreadable list

Queue composition (2,077 rows):
    1,817  unlabeled decodable files            label_status=pending
      190  unlabeled zero-byte files            label_status=blocked_unreadable
        70  conflicting-label stems (one row)   label_status=pending

Model suggestions come from best.pth and are ADVISORY ONLY: they are never
written into manual_label, and a human must decide every label. Nothing outside
outputs/ is created or modified; raw images are opened read-only.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybridseednet.data.preprocess_images import convert_to_jpg  # noqa: E402
from hybridseednet.data.datasets import build_transforms  # noqa: E402
from hybridseednet.models.factory import build_model  # noqa: E402
from hybridseednet.utils.config import load_config  # noqa: E402
from hybridseednet.utils.seed import get_device  # noqa: E402

# --------------------------------------------------------------------------- #
PROJECT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT / "dataset"
QUALITY_OUT = PROJECT / "outputs" / "reports" / "raw_image_quality_report.csv"
QUEUE_OUT = PROJECT / "outputs" / "reports" / "manual_labeling_queue.csv"
INSTR_OUT = PROJECT / "outputs" / "reports" / "labeling_instructions.txt"
SHEETS_DIR = PROJECT / "outputs" / "figures" / "labeling_sheets"
CONFIG_PATH = PROJECT / "configs" / "default.yaml"
CKPT_PATH = PROJECT / "outputs" / "clean_split_v2" / "checkpoints" / "hybridseednet_v2_seed42" / "best.pth"

CLASS_NAMES = [
    "License_Kumra_Bad",
    "License_Kumra_Good",
    "License_Usta_Bad",
    "License_Usta_Good",
    "Unlicense_Kumra_Bad",
    "Unlicense_Kumra_Good",
    "Unlicense_Usta_Bad",
    "Unlicense_Usta_Good",
]
LOW_CONF_THRESHOLD = 0.60

# Contact-sheet geometry.
THUMB_W, THUMB_H = 300, 225
CELL_PAD = 10
CAPTION_H = 40
HEADER_H = 40
UNLABELED_GRID = (6, 4)   # 24 thumbs / sheet
CONFLICT_GRID = (3, 4)    # 12 pairs / sheet
QUALITY_GRID = (6, 4)     # 24 thumbs / sheet

QUEUE_COLUMNS = [
    "queue_id",
    "row_type",
    "image_name",
    "relative_path",
    "alternate_relative_path",
    "candidate_class_from_folder",
    "candidate_class_alternate",
    "existing_csv_label",
    "burst_id",
    "quality_flags",
    "model_suggestion",
    "model_confidence",
    "model_suggestion_alternate",
    "low_confidence",
    "manual_label",
    "reviewer_notes",
    "label_status",
]


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def load_quality(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_csv_label_rows(path: Path) -> dict[str, dict]:
    """stem -> dataset.csv row (first occurrence wins, mirroring the pipeline)."""
    out: dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out.setdefault(Path(row["image_name"]).stem.lower(), row)
    return out


# --------------------------------------------------------------------------- #
# Queue construction
# --------------------------------------------------------------------------- #
def class_folder_of(rel_path: str) -> str:
    return "_".join(Path(rel_path).parts[:3])


def csv_label_style(row: dict) -> str:
    """dataset.csv row -> folder-style class name (License_Kumra_Bad)."""
    if "relative_path" in row and row["relative_path"]:
        return class_folder_of(row["relative_path"].replace("\\", "/"))
    return f"{row['license_type']}_{row['crop_type']}_{row['quality']}"


def quality_flags_of(record: dict) -> str:
    notes = [n for n in record["notes"].split(";") if n and n != "not_in_dataset_csv"]
    return ";".join(notes)


def build_queue_rows(quality: list[dict], csv_rows: dict[str, dict]) -> list[dict]:
    by_path = {r["path"]: r for r in quality}
    present = [r for r in quality if r["file_present"] == "True"]

    # --- conflicting stems: >1 present file sharing one stem --------------- #
    stems: dict[str, list[dict]] = {}
    for record in present:
        stems.setdefault(Path(record["filename"]).stem.lower(), []).append(record)
    conflicts = {s: files for s, files in stems.items() if len(files) > 1}

    rows: list[dict] = []

    # --- 1. unlabeled decodable ------------------------------------------- #
    unlabeled_ok = sorted(
        (r for r in present if r["in_dataset_csv"] != "True" and r["status"] == "ok"
         and Path(r["filename"]).stem.lower() not in conflicts),
        key=lambda r: (r["class_folder"], r["filename"]),
    )
    for record in unlabeled_ok:
        rows.append({
            "row_type": "unlabeled",
            "image_name": record["filename"],
            "relative_path": record["path"],
            "alternate_relative_path": "",
            "candidate_class_from_folder": record["class_folder"],
            "candidate_class_alternate": "",
            "existing_csv_label": "",
            "burst_id": record["burst_id"],
            "quality_flags": quality_flags_of(record),
            "label_status": "pending",
            "_decode": True,
        })

    # --- 2. conflicts: one row per stem, csv's file listed first ----------- #
    for stem in sorted(conflicts):
        files = sorted(conflicts[stem], key=lambda r: r["path"])
        csv_row = csv_rows.get(stem)
        if csv_row is not None:
            csv_rel = csv_row["relative_path"].replace("\\", "/")
            files.sort(key=lambda r: 0 if r["path"] == csv_rel else 1)
        primary, alternate = files[0], files[1]
        rows.append({
            "row_type": "conflict",
            "image_name": primary["filename"],
            "relative_path": primary["path"],
            "alternate_relative_path": alternate["path"],
            "candidate_class_from_folder": primary["class_folder"],
            "candidate_class_alternate": alternate["class_folder"],
            "existing_csv_label": csv_label_style(csv_row) if csv_row else "",
            "burst_id": primary["burst_id"],
            "quality_flags": quality_flags_of(primary),
            "label_status": "pending",
            "_decode": True,
        })

    # --- 3. unlabeled zero-byte / undecodable ----------------------------- #
    blocked = sorted(
        (r for r in present if r["in_dataset_csv"] != "True" and r["status"] != "ok"
         and Path(r["filename"]).stem.lower() not in conflicts),
        key=lambda r: (r["class_folder"], r["filename"]),
    )
    for record in blocked:
        rows.append({
            "row_type": "blocked_unreadable",
            "image_name": record["filename"],
            "relative_path": record["path"],
            "alternate_relative_path": "",
            "candidate_class_from_folder": record["class_folder"],
            "candidate_class_alternate": "",
            "existing_csv_label": "",
            "burst_id": record["burst_id"],
            "quality_flags": quality_flags_of(record) or "unreadable",
            "label_status": "blocked_unreadable",
            "_decode": False,
        })

    # Sanity: every conflict stem must have produced exactly one row.
    found = sum(1 for r in rows if r["row_type"] == "conflict")
    assert found == len(conflicts), f"conflict rows {found} != conflict stems {len(conflicts)}"
    return rows


# --------------------------------------------------------------------------- #
# Model suggestions (advisory only)
# --------------------------------------------------------------------------- #
def load_model_and_transform():
    cfg = load_config(str(CONFIG_PATH))
    device = get_device(cfg.training.device)
    checkpoint = torch.load(str(CKPT_PATH), map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    model_name = checkpoint.get("model_name") or cfg.model.name
    model = build_model(cfg, num_classes=len(class_names), model_name=model_name)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device).eval()
    _, val_transform = build_transforms(cfg)
    return model, class_names, val_transform, device


@torch.no_grad()
def infer_batches(
    paths: list[str],
    model,
    class_names: list[str],
    transform,
    device,
    batch_size: int = 64,
    workers: int = 8,
) -> dict[str, tuple[str, float]]:
    """Decode each path once, thumbnailed for sheets, batched for inference.

    Returns path -> (suggested_class, confidence).
    """
    def process(rel: str):
        image = convert_to_jpg(RAW_DIR / rel)
        if image is None:
            return rel, None, None
        thumb = make_thumb(image)
        tensor = transform(image)
        return rel, thumb, tensor

    suggestions: dict[str, tuple[str, float]] = {}
    thumbs: dict[str, Image.Image] = {}
    batch: list[tuple[str, torch.Tensor]] = []
    done = 0

    def flush():
        if not batch:
            return
        items = [t for _, t in batch]
        probs = torch.softmax(model(torch.stack(items).to(device)), dim=1).cpu()
        for (rel, _), row in zip(batch, probs):
            idx = int(row.argmax())
            suggestions[rel] = (class_names[idx], float(row[idx]))
        batch.clear()

    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, rel) for rel in paths]
        for future in as_completed(futures):
            rel, thumb, tensor = future.result()
            done += 1
            if thumb is not None:
                thumbs[rel] = thumb
            if tensor is not None:
                batch.append((rel, tensor))
                if len(batch) >= batch_size:
                    flush()
            if done % 250 == 0 or done == len(paths):
                elapsed = time.time() - started
                rate = done / elapsed if elapsed else 0.0
                left = (len(paths) - done) / rate if rate else 0.0
                print(f"  decoded {done}/{len(paths)}  ({elapsed:.0f}s elapsed, ~{left:.0f}s left)")
    flush()
    # Stash thumbs on the function object so the sheet writers can reuse them.
    infer_batches.last_thumbs = thumbs
    return suggestions


# --------------------------------------------------------------------------- #
# Contact sheets
# --------------------------------------------------------------------------- #
def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("arial.ttf", "segoeui.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)
        except OSError:
            continue
    return ImageFont.load_default()


FONT_CAPTION = None  # set in main


def make_thumb(image: Image.Image) -> Image.Image:
    """Letterbox `image` onto a THUMB_W x THUMB_H white canvas."""
    image = image.convert("RGB")
    scale = min(THUMB_W / image.width, THUMB_H / image.height)
    new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    resized = image.resize(new_size, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (THUMB_W, THUMB_H), (255, 255, 255))
    canvas.paste(resized, ((THUMB_W - new_size[0]) // 2, (THUMB_H - new_size[1]) // 2))
    return canvas


def truncate(text: str, limit: int = 34) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def sheet_canvas(title: str, cols: int, rows: int, cell_w: int) -> Image.Image:
    width = cols * cell_w + (cols + 1) * CELL_PAD
    height = HEADER_H + rows * (THUMB_H + CAPTION_H + CELL_PAD) + CELL_PAD
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((CELL_PAD, 12), title, fill=(0, 0, 0), font=FONT_CAPTION)
    return canvas


def paste_thumb(canvas: Image.Image, thumb: Image.Image, col: int, row: int,
                cell_w: int, caption_lines: list[str]) -> None:
    x = CELL_PAD + col * (cell_w + CELL_PAD)
    y = HEADER_H + CELL_PAD + row * (THUMB_H + CAPTION_H + CELL_PAD)
    canvas.paste(thumb, (x, y))
    draw = ImageDraw.Draw(canvas)
    for i, line in enumerate(caption_lines[:2]):
        draw.text((x, y + THUMB_H + 4 + i * 18), line, fill=(20, 20, 20), font=FONT_CAPTION)


def save_sheets(items: list[dict], out_dir: Path, prefix: str, grid: tuple[int, int],
                cell_w: int, caption_fn, title_fn) -> int:
    """Render `items` into sheets of grid size. Returns sheets written."""
    cols, rows = grid
    per_sheet = cols * rows
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for start in range(0, len(items), per_sheet):
        chunk = items[start:start + per_sheet]
        index = start // per_sheet + 1
        total = (len(items) + per_sheet - 1) // per_sheet
        canvas = sheet_canvas(title_fn(index, total, len(chunk)), cols, rows, cell_w)
        for i, item in enumerate(chunk):
            paste_thumb(
                canvas,
                item["thumb"],
                i % cols,
                i // cols,
                cell_w,
                caption_fn(item),
            )
        path = out_dir / f"{prefix}_{index:02d}.jpg"
        canvas.save(path, quality=88)
        written += 1
    return written


# --------------------------------------------------------------------------- #
# Writers
# --------------------------------------------------------------------------- #
def write_queue(rows: list[dict], suggestions: dict[str, tuple[str, float]],
                alt_suggestions: dict[str, tuple[str, float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUEUE_COLUMNS)
        writer.writeheader()
        for i, row in enumerate(rows, start=1):
            sug = suggestions.get(row["relative_path"], ("", 0.0))
            alt = alt_suggestions.get(row.get("alternate_relative_path") or "", None)
            conf = sug[1] if sug[0] else None
            writer.writerow({
                "queue_id": f"Q{i:04d}",
                "row_type": row["row_type"],
                "image_name": row["image_name"],
                "relative_path": row["relative_path"],
                "alternate_relative_path": row["alternate_relative_path"],
                "candidate_class_from_folder": row["candidate_class_from_folder"],
                "candidate_class_alternate": row["candidate_class_alternate"],
                "existing_csv_label": row["existing_csv_label"],
                "burst_id": row["burst_id"],
                "quality_flags": row["quality_flags"],
                "model_suggestion": sug[0],
                "model_confidence": f"{conf:.3f}" if conf is not None else "",
                "model_suggestion_alternate": alt[0] if alt else "",
                "low_confidence": ("True" if conf is not None and conf < LOW_CONF_THRESHOLD
                                   else ("False" if conf is not None else "")),
                "manual_label": "",
                "reviewer_notes": "",
                "label_status": row["label_status"],
            })


def write_instructions(rows: list[dict], n_sheets: dict[str, int]) -> None:
    n_unlabeled = sum(1 for r in rows if r["row_type"] == "unlabeled")
    n_conflict = sum(1 for r in rows if r["row_type"] == "conflict")
    n_blocked = sum(1 for r in rows if r["row_type"] == "blocked_unreadable")
    text = f"""MANUAL LABELING INSTRUCTIONS - HybridSeedNet dataset expansion
======================================================================
Queue file : outputs/reports/manual_labeling_queue.csv
Sheets dir : outputs/figures/labeling_sheets/

WHAT IS IN THE QUEUE ({len(rows)} rows)
  {n_unlabeled}  unlabeled     label_status=pending             new images, no label yet
  {n_conflict}  conflict      label_status=pending             same image bytes in two class folders
  {n_blocked}  blocked       label_status=blocked_unreadable  zero-byte files, cannot be viewed

COLUMNS
  queue_id, row_type            identifiers; row_type is one of the three above
  image_name, relative_path     the file (relative to dataset/)
  alternate_relative_path       conflict only: the second copy of the same image
  candidate_class_from_folder   class implied by the folder the file sits in
  candidate_class_alternate     conflict only: class implied by the other folder
  existing_csv_label            conflict only: what dataset.csv currently says
  burst_id                      capture burst (keep burst mates together)
  quality_flags                 audit flags (blur_review, metadata_missing, ...)
  model_suggestion              ADVISORY ONLY - checkpoint prediction, never a label
  model_confidence              model max probability 0-1
  low_confidence                True when model confidence < {LOW_CONF_THRESHOLD}
  model_suggestion_alternate    conflict only: same opinion for the second copy
                                (the copies are byte-identical, so the values match)
  manual_label                  YOU fill this: one of the 8 class names below
  reviewer_notes                YOU fill this: why you chose it, or why you skipped
  label_status                  set to labeled when manual_label is filled, or skip

THE 8 CLASS NAMES (folder-style, exactly these strings)
{chr(10).join("  " + c for c in CLASS_NAMES)}

HOW TO REVIEW
  1. Open the contact sheets in outputs/figures/labeling_sheets/:
       unlabeled/       {n_sheets.get('unlabeled', 0)} sheets, 24 images each, grouped by class folder
       conflicts/       {n_sheets.get('conflicts', 0)} sheets, 12 pairs each (both copies side by side)
       quality_review/  {n_sheets.get('quality_review', 0)} sheets of blur-flagged images + unreadable_files.txt
     Each thumbnail shows: filename, then "model: <class> <confidence>".
     A trailing "?" means low confidence (< {LOW_CONF_THRESHOLD}) - trust your own eyes more there.
  2. For every pending row: look at the image, pick the correct class, write it
     into manual_label, set label_status=labeled. If the image cannot be judged,
     leave manual_label empty, explain in reviewer_notes, set label_status=skip.
  3. Conflict rows: the two paths are byte-identical copies in different class
     folders. Decide which single class the image belongs to (or that both are
     wrong), write it in manual_label, and note in reviewer_notes which folder
     should keep it. existing_csv_label shows what dataset.csv says today.
  4. blocked_unreadable rows: the files are 0 bytes on disk. Do not label them.
     They stay blocked; the Phase 4 decision handles exclusion.

HARD RULES
  - Never guess. An empty manual_label with a reason beats a wrong label.
  - model_suggestion is advisory only; never copy it without looking at the image.
  - Do not rename, move, or modify any image or any file outside outputs/.
  - Do not edit dataset.csv; verified labels are applied later by the pipeline.
"""
    INSTR_OUT.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- #
def main() -> None:
    global FONT_CAPTION
    parser = argparse.ArgumentParser(description="Build labeling queue + contact sheets (read-only inputs)")
    parser.add_argument("--quality", type=Path, default=QUALITY_OUT)
    parser.add_argument("--csv", type=Path, default=RAW_DIR / "dataset.csv")
    parser.add_argument("--queue-out", type=Path, default=QUEUE_OUT)
    parser.add_argument("--sheets-dir", type=Path, default=SHEETS_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-sheets", action="store_true", help="queue CSV only")
    parser.add_argument("--no-model", action="store_true", help="skip model suggestions")
    args = parser.parse_args()

    if not args.quality.is_file():
        raise SystemExit(f"quality report missing: {args.quality} (run audit_raw_dataset.py first)")
    if not args.csv.is_file():
        raise SystemExit(f"dataset.csv missing: {args.csv}")

    FONT_CAPTION = load_font(15)

    quality = load_quality(args.quality)
    csv_rows = load_csv_label_rows(args.csv)
    rows = build_queue_rows(quality, csv_rows)
    print(f"queue rows: {len(rows)}  "
          f"(unlabeled={sum(1 for r in rows if r['row_type'] == 'unlabeled')}, "
          f"conflict={sum(1 for r in rows if r['row_type'] == 'conflict')}, "
          f"blocked={sum(1 for r in rows if r['row_type'] == 'blocked_unreadable')})")

    # --- model suggestions + thumbnails in one decode pass ----------------- #
    suggestions: dict[str, tuple[str, float]] = {}
    alt_suggestions: dict[str, tuple[str, float]] = {}
    thumbs: dict[str, Image.Image] = {}
    if not args.no_model:
        decode_paths = sorted({r["relative_path"] for r in rows if r["_decode"]})
        alt_paths = sorted({r["alternate_relative_path"] for r in rows
                            if r["row_type"] == "conflict" and r["alternate_relative_path"]})
        all_paths = sorted(set(decode_paths) | set(alt_paths))
        print(f"loading checkpoint {CKPT_PATH.name} ...")
        model, class_names, transform, device = load_model_and_transform()
        print(f"inferring + decoding {len(all_paths)} images on {device} ...")
        suggestions = infer_batches(all_paths, model, class_names, transform, device,
                                    workers=args.workers)
        thumbs = getattr(infer_batches, "last_thumbs", {})
        # Alternate suggestions (only meaningful when the two files differ).
        alt_suggestions = {p: suggestions[p] for p in alt_paths if p in suggestions}
        print(f"suggestions: {len(suggestions)} images, "
              f"low-confidence: {sum(1 for _, c in suggestions.values() if c < LOW_CONF_THRESHOLD)}")
    elif not args.no_sheets:
        decode_paths = sorted({r["relative_path"] for r in rows if r["_decode"]}
                              | {r["alternate_relative_path"] for r in rows
                                 if r["row_type"] == "conflict" and r["alternate_relative_path"]})
        print(f"--no-model: decoding {len(decode_paths)} images for sheets only ...")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(convert_to_jpg, RAW_DIR / p): p for p in decode_paths}
            for i, future in enumerate(as_completed(futures), 1):
                image = future.result()
                if image is not None:
                    thumbs[futures[future]] = make_thumb(image)
                if i % 250 == 0 or i == len(decode_paths):
                    print(f"  decoded {i}/{len(decode_paths)}")

    write_queue(rows, suggestions, alt_suggestions, args.queue_out)
    print(f"wrote {args.queue_out}")

    # --- contact sheets ---------------------------------------------------- #
    n_sheets = {"unlabeled": 0, "conflicts": 0, "quality_review": 0}
    if not args.no_sheets:
        # Unlabeled, grouped per folder.
        unlabeled = [r for r in rows if r["row_type"] == "unlabeled" and r["relative_path"] in thumbs]
        by_folder: dict[str, list[dict]] = {}
        for r in unlabeled:
            by_folder.setdefault(r["candidate_class_from_folder"], []).append(r)
        for folder in sorted(by_folder):
            items = [_sheet_item(r, thumbs, suggestions) for r in by_folder[folder]]
            n_sheets["unlabeled"] += save_sheets(
                items, args.sheets_dir / "unlabeled", folder,
                UNLABELED_GRID, THUMB_W + CELL_PAD,
                caption_fn=lambda it: [
                    truncate(it["image_name"]),
                    f"model: {truncate(it['sug'], 26)} {it['conf']:.2f}" + (" ?" if it["low"] else ""),
                ],
                title_fn=lambda i, t, n: f"unlabeled / {folder} - sheet {i}/{t} ({n} images)",
            )

        # Conflicts: both copies side by side.
        conflicts = [r for r in rows if r["row_type"] == "conflict"
                     and r["relative_path"] in thumbs
                     and r["alternate_relative_path"] in thumbs]
        conflict_items = []
        for r in conflicts:
            conflict_items.append({
                "image_name": r["image_name"],
                "thumb": thumbs[r["relative_path"]],
                "alt_thumb": thumbs[r["alternate_relative_path"]],
                "path": r["relative_path"],
                "alt_path": r["alternate_relative_path"],
                "folder": r["candidate_class_from_folder"],
                "alt_folder": r["candidate_class_alternate"],
                "sug": suggestions.get(r["relative_path"], ("", 0.0))[0],
                "conf": suggestions.get(r["relative_path"], ("", 0.0))[1],
                "low": r["relative_path"] in suggestions
                       and suggestions[r["relative_path"]][1] < LOW_CONF_THRESHOLD,
                "csv_label": r["existing_csv_label"],
            })
        n_sheets["conflicts"] = _write_conflict_sheets(conflict_items, args.sheets_dir / "conflicts")

        # Quality review: blur-flagged labeled images.
        blur_items = []
        for record in quality:
            if record["file_present"] != "True" or record["status"] != "ok":
                continue
            if "blur_review" not in record["notes"]:
                continue
            rel = record["path"]
            if rel not in thumbs:
                image = convert_to_jpg(RAW_DIR / rel)
                if image is None:
                    continue
                thumbs[rel] = make_thumb(image)
            blur_items.append({
                "image_name": record["filename"],
                "thumb": thumbs[rel],
                "path": rel,
                "folder": record["class_folder"],
                "sug": suggestions.get(rel, ("", 0.0))[0],
                "conf": suggestions.get(rel, ("", 0.0))[1],
                "low": rel in suggestions and suggestions[rel][1] < LOW_CONF_THRESHOLD,
            })
        n_sheets["quality_review"] = save_sheets(
            blur_items, args.sheets_dir / "quality_review", "blur_review",
            QUALITY_GRID, THUMB_W + CELL_PAD,
            caption_fn=lambda it: [
                truncate(it["image_name"]),
                f"model: {truncate(it['sug'], 26)} {it['conf']:.2f}" + (" ?" if it["low"] else ""),
            ],
            title_fn=lambda i, t, n: f"quality_review / blur_flagged - sheet {i}/{t} ({n} images)",
        )

        # Zero-byte files cannot be thumbnailed: emit a plain list.
        blocked = [r for r in rows if r["row_type"] == "blocked_unreadable"]
        out = args.sheets_dir / "quality_review" / "unreadable_files.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            f"{len(blocked)} zero-byte files (cannot be viewed or labeled):\n"
            + "\n".join(f"  {r['relative_path']}" for r in blocked) + "\n",
            encoding="utf-8",
        )

    write_instructions(rows, n_sheets)
    print(f"wrote {INSTR_OUT.relative_to(PROJECT)}")
    print(f"sheets: {n_sheets}")
    print("done.")


def _sheet_item(row: dict, thumbs, suggestions) -> dict:
    sug, conf = suggestions.get(row["relative_path"], ("", 0.0))
    return {
        "image_name": row["image_name"],
        "thumb": thumbs[row["relative_path"]],
        "path": row["relative_path"],
        "folder": row["candidate_class_from_folder"],
        "sug": sug,
        "conf": conf,
        "low": bool(sug) and conf < LOW_CONF_THRESHOLD,
    }


def _write_conflict_sheets(items: list[dict], out_dir: Path) -> int:
    """12 pairs per sheet; each cell shows both copies side by side."""
    cols, rows_n = CONFLICT_GRID
    per_sheet = cols * rows_n
    cell_w = 2 * THUMB_W + CELL_PAD  # two thumbs + inner gap
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for start in range(0, len(items), per_sheet):
        chunk = items[start:start + per_sheet]
        index = start // per_sheet + 1
        total = (len(items) + per_sheet - 1) // per_sheet
        title = f"label conflicts (byte-identical pairs) - sheet {index}/{total} ({len(chunk)} pairs)"
        canvas = sheet_canvas(title, cols, rows_n, cell_w)
        draw = ImageDraw.Draw(canvas)
        for i, item in enumerate(chunk):
            col, row = i % cols, i // cols
            x = CELL_PAD + col * (cell_w + CELL_PAD)
            y = HEADER_H + CELL_PAD + row * (THUMB_H + CAPTION_H + CELL_PAD)
            canvas.paste(item["thumb"], (x, y))
            canvas.paste(item["alt_thumb"], (x + THUMB_W + CELL_PAD, y))
            line1 = (truncate(item["image_name"], 30)
                     + f"   model: {truncate(item['sug'], 22)} {item['conf']:.2f}"
                     + (" ?" if item["low"] else ""))
            draw.text((x, y + THUMB_H + 4), line1, fill=(20, 20, 20), font=FONT_CAPTION)
            csv_left = " [csv]" if item["csv_label"] == item["folder"] else ""
            csv_right = " [csv]" if item["csv_label"] == item["alt_folder"] else ""
            draw.text((x, y + THUMB_H + 22), truncate(item["folder"] + csv_left, 28),
                      fill=(0, 90, 160), font=FONT_CAPTION)
            draw.text((x + THUMB_W + CELL_PAD, y + THUMB_H + 22),
                      truncate(item["alt_folder"] + csv_right, 28),
                      fill=(160, 60, 0), font=FONT_CAPTION)
        canvas.save(out_dir / f"conflict_{index:02d}.jpg", quality=88)
        written += 1
    return written


if __name__ == "__main__":
    main()
