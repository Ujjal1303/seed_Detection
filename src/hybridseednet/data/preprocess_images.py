"""Format-agnostic image loading: JPEG/PNG/TIFF, HEIC (via ``pillow-heif``),
and camera RAW/DNG (via ``rawpy``) are all normalised to an RGB ``PIL.Image``.

Kept separate from the pipeline logic so the decoding rules can be unit-tested
in isolation and so the split planner can decode without importing the writer.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

try:  # pragma: no cover - optional dependency
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_OK = True
except ImportError:  # pragma: no cover
    HEIF_OK = False

try:  # pragma: no cover - optional dependency
    import rawpy

    RAWPY_OK = True
except ImportError:  # pragma: no cover
    RAWPY_OK = False

STANDARD_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".dng", ".heic", ".heif")


def is_jpeg_header(path: Path) -> bool:
    """Check a file's magic bytes for a JPEG signature, regardless of extension."""
    try:
        with open(path, "rb") as handle:
            header = handle.read(4)
        return header[:2] == b"\xff\xd8"
    except OSError:
        return False


def convert_to_jpg(src_path: Path, logger=None) -> Image.Image | None:
    """Read any supported image and return an RGB ``PIL.Image``, or ``None``.

    A ``.dng`` (or any RAW-ish file) whose magic bytes are *not* JPEG is routed
    through ``rawpy``; everything else goes through Pillow.
    """
    src_path = Path(src_path)
    ext = src_path.suffix.lower()

    if ext in STANDARD_SUFFIXES:
        if ext in (".dng",) and not is_jpeg_header(src_path):
            if not RAWPY_OK:
                if logger:
                    logger.error(f"rawpy not installed, cannot read {src_path.name}")
                return None
            try:
                with rawpy.imread(str(src_path)) as raw:
                    rgb = raw.postprocess(use_camera_wb=True, half_size=False)
                return Image.fromarray(rgb)
            except Exception as exc:
                if logger:
                    logger.warning(f"Could not read raw file {src_path.name}: {exc}")
                return None
        try:
            with Image.open(src_path) as img:
                return img.convert("RGB")
        except Exception as exc:
            if logger:
                logger.warning(f"Could not read {src_path.name}: {exc}")
            return None

    if logger:
        logger.warning(f"Unsupported format: {src_path.name}")
    return None
