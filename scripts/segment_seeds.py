"""Single-image seed segmentation.

Isolates the seed from its background so the classifier is not spending capacity on
the table, the lighting gradient, and the phone's own shadow. One image in, one
segmented image out, plus a machine-readable status.

Pipeline (fixed; the constants below are the parameters, not defaults to tune):

1. Resize so the longest edge is ``MAX_DIM`` px. Work happens at this size, and the
   result is written at this size -- no mask is ever upscaled back to the source
   resolution, so no resampling blur is baked into the output.
2. Convert to HSV and keep Saturation. The seeds are strongly chromatic against a
   low-chroma surface, so saturation separates them far more cleanly than any
   single RGB channel, and it is invariant to the exposure swings between capture
   sessions that dominate the Value channel.
3. Bilateral filter to denoise. Edge-preserving, so it smooths sensor noise inside
   the flat background without eroding the seed boundary the way a Gaussian would.
4. Otsu threshold. Chosen per image rather than fixed, because the saturation of
   the surface changes with the lighting and a global constant would not transfer.
5. Morphological open then close, to delete isolated noise specks and then seal the
   gaps that the specks left behind.
6. Largest external contour. ``RETR_EXTERNAL`` because the seed is one solid body;
   internal holes are not meaningful here.
7. Area sanity check. A contour filling a few pixels, or half the frame, means the
   segmentation latched onto the wrong thing. Those images are marked FAILED and
   reported -- never dropped in silence, because a silent drop is
   indistinguishable from an image that was never in the dataset.

NOTE: no illumination correction is applied. A division-based background
correction (dividing by a heavily blurred copy of the image) was tried and
rejected: it divides out the surface along with the lighting, and the table
texture in this dataset reappears amplified as high-frequency noise that the
bilateral filter then has to fight. The step is deliberately absent.

NOTE: the final Gaussian blur + rethreshold exists to de-jag the staircase edges
that ``CHAIN_APPROX_SIMPLE`` and the 5x5 morphology leave behind. The mask is
dilated by a pixel before the blur and rethresholded at 127 so the round trip is
area-neutral rather than eroding the shape.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
MAX_DIM = 1000
BILATERAL_D = 7
BILATERAL_SIGMA_COLOR = 50
BILATERAL_SIGMA_SPACE = 50
MORPH_KERNEL_SIZE = 5
MORPH_ITERATIONS = 2
MASK_BLUR_KSIZE = 3
MASK_RETHRESHOLD = 127
CROP_PADDING = 10
AREA_FRAC_MIN = 0.001
AREA_FRAC_MAX = 0.5
JPEG_QUALITY = 95

STATUS_OK = "OK"
STATUS_FAILED_UNREADABLE = "FAILED_unreadable"
STATUS_FAILED_NO_CONTOUR = "FAILED_nocontour"
STATUS_FAILED_AREA = "FAILED_area"

FAILURE_STATUSES = frozenset(
    {STATUS_FAILED_UNREADABLE, STATUS_FAILED_NO_CONTOUR, STATUS_FAILED_AREA}
)

_KERNEL: np.ndarray | None = None


def _kernel() -> np.ndarray:
    """Elliptical structuring element, built once (OpenCV wants a fresh array)."""
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
        )
    return _KERNEL


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass
class SegmentResult:
    """Outcome of segmenting one image.

    ``image`` and ``mask`` are only populated for OK results; failures carry the
    evidence that explains them (``area_frac`` for a size violation,
    ``otsu_threshold`` and the reason otherwise) rather than an empty picture.
    """

    status: str
    area_frac: float | None = None
    otsu_threshold: float | None = None
    reason: str = ""
    work_size: tuple[int, int] = (0, 0)
    out_size: tuple[int, int] = (0, 0)
    image: np.ndarray | None = None
    mask: np.ndarray | None = None

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def audit_row(self, path: str, split: str, class_name: str) -> dict:
        """One row for ``segmentation_audit.csv``."""
        return {
            "path": path,
            "split": split,
            "class": class_name,
            "status": self.status,
            "area_frac": "" if self.area_frac is None else f"{self.area_frac:.6f}",
            "otsu_threshold": ""
            if self.otsu_threshold is None
            else f"{self.otsu_threshold:.1f}",
        }


# --------------------------------------------------------------------------- #
# Pipeline steps
# --------------------------------------------------------------------------- #
def load_color(path: Path) -> np.ndarray | None:
    """Decode to a 3-channel uint8 BGR array, or ``None`` if unreadable."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def resize_to_max_dim(image: np.ndarray, max_dim: int = MAX_DIM) -> np.ndarray:
    """Downscale so the longest edge is ``max_dim``. Never upscales.

    ``INTER_AREA`` is the correct filter for downscaling -- it averages over the
    source footprint of each output pixel instead of point-sampling, which keeps
    the fine surface texture from aliasing into false saturation spikes.
    """
    height, width = image.shape[:2]
    scale = max_dim / max(height, width)
    if scale >= 1.0:
        return image
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def saturation_channel(image: np.ndarray) -> np.ndarray:
    """Saturation plane of the HSV decomposition."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]


def denoise(saturation: np.ndarray) -> np.ndarray:
    """Bilateral filter. No illumination correction -- see the module docstring."""
    return cv2.bilateralFilter(
        saturation,
        BILATERAL_D,
        BILATERAL_SIGMA_COLOR,
        BILATERAL_SIGMA_SPACE,
    )


def otsu_binary(saturation: np.ndarray) -> tuple[np.ndarray, float]:
    """Otsu threshold. Foreground is high saturation, i.e. the seed."""
    threshold, binary = cv2.threshold(
        saturation, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary, float(threshold)


def morph_cleanup(binary: np.ndarray) -> np.ndarray:
    """Open then close, to remove specks and then seal the holes they leave."""
    kernel = _kernel()
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=MORPH_ITERATIONS)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=MORPH_ITERATIONS)


def largest_contour(binary: np.ndarray) -> np.ndarray | None:
    """Biggest external contour by enclosed area, or ``None`` if the mask is empty."""
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def smooth_mask(shape: tuple[int, int], contour: np.ndarray) -> np.ndarray:
    """Filled contour mask, blurred and rethresholded to de-jag the boundary.

    The mask is dilated one pixel first so that the blur + ``> 127`` round trip
    lands back on the original silhouette instead of eating into it. Without the
    dilation the soft boundary falls under the threshold and every segment comes
    out a pixel or two thinner all the way round, which is a slow erosion that no
    per-image check would catch.
    """
    height, width = shape
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    dilated = cv2.dilate(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    )
    blurred = cv2.GaussianBlur(
        dilated, (MASK_BLUR_KSIZE, MASK_BLUR_KSIZE), sigmaX=0
    )
    _, smoothed = cv2.threshold(
        blurred, MASK_RETHRESHOLD, 255, cv2.THRESH_BINARY
    )
    return smoothed


def crop_to_mask(masked: np.ndarray, mask: np.ndarray, padding: int = CROP_PADDING) -> np.ndarray:
    """Crop to the mask's bounding box plus ``padding``, clamped to the frame."""
    coords = cv2.findNonZero(mask)
    if coords is None:
        return masked
    x, y, w, h = cv2.boundingRect(coords)
    height, width = masked.shape[:2]
    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(width, x + w + padding)
    y1 = min(height, y + h + padding)
    return masked[y0:y1, x0:x1]


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def segment_one(path: Path, max_dim: int = MAX_DIM) -> SegmentResult:
    """Segment one image. Never raises for bad input; returns a FAILED result."""
    path = Path(path)
    image = load_color(path)
    if image is None:
        return SegmentResult(status=STATUS_FAILED_UNREADABLE, reason=f"cannot decode {path}")

    work = resize_to_max_dim(image, max_dim)
    height, width = work.shape[:2]
    work_size = (width, height)

    saturation = saturation_channel(work)
    filtered = denoise(saturation)
    binary, threshold = otsu_binary(filtered)
    cleaned = morph_cleanup(binary)

    contour = largest_contour(cleaned)
    if contour is None:
        return SegmentResult(
            status=STATUS_FAILED_NO_CONTOUR,
            otsu_threshold=threshold,
            reason="thresholded mask is empty",
            work_size=work_size,
            mask=cleaned,
        )

    area = float(cv2.contourArea(contour))
    area_frac = area / float(height * width)
    if not (AREA_FRAC_MIN < area_frac < AREA_FRAC_MAX):
        # A contour this small is a speck; this large has swallowed the frame.
        # Either way the mask is not the seed, so nothing is written. The mask is
        # still returned so the rejected candidate can be eyeballed -- a failure
        # you cannot see is a failure you cannot tune.
        return SegmentResult(
            status=STATUS_FAILED_AREA,
            area_frac=area_frac,
            otsu_threshold=threshold,
            reason=(
                f"area_frac {area_frac:.6f} outside "
                f"({AREA_FRAC_MIN}, {AREA_FRAC_MAX})"
            ),
            work_size=work_size,
            mask=cleaned,
        )

    mask = smooth_mask((height, width), contour)
    masked = cv2.bitwise_and(work, work, mask=mask)
    cropped = crop_to_mask(masked, mask)
    out_h, out_w = cropped.shape[:2]

    return SegmentResult(
        status=STATUS_OK,
        area_frac=area_frac,
        otsu_threshold=threshold,
        work_size=work_size,
        out_size=(out_w, out_h),
        image=cropped,
        mask=mask,
    )


def write_image(path: Path, image: np.ndarray, quality: int = JPEG_QUALITY) -> None:
    """Write a BGR array, picking the encoder from the suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    elif suffix == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    else:
        params = []
    if not cv2.imwrite(str(path), image, params):
        raise OSError(f"cv2.imwrite failed for {path}")


# --------------------------------------------------------------------------- #
# Visual QC
# --------------------------------------------------------------------------- #
def _letterbox(image: np.ndarray, height: int) -> np.ndarray:
    """Scale to ``height`` preserving aspect, pad the remainder with mid grey."""
    src_h, src_w = image.shape[:2]
    if src_h == 0:
        return np.zeros((height, height, 3), dtype=np.uint8)
    scale = height / src_h
    new_w = max(1, int(round(src_w * scale)))
    resized = cv2.resize(image, (new_w, height), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, new_w, 3), 128, dtype=np.uint8)
    canvas[:height, :new_w] = resized
    return canvas


def make_preview(result: SegmentResult, source: np.ndarray, tile_height: int = 480) -> np.ndarray:
    """Left-to-right triptych: before | mask | after, for eyeballing quality."""
    panels: list[np.ndarray] = []

    before = _letterbox(source, tile_height)
    panels.append(before)

    if result.mask is not None:
        mask_bgr = cv2.cvtColor(result.mask, cv2.COLOR_GRAY2BGR)
        panels.append(_letterbox(mask_bgr, tile_height))

    if result.image is not None:
        panels.append(_letterbox(result.image, tile_height))

    widths = [p.shape[1] for p in panels]
    sep = 8
    canvas = np.full(
        (tile_height, sum(widths) + sep * (len(panels) - 1), 3), 40, dtype=np.uint8
    )
    x = 0
    for panel, width in zip(panels, widths):
        canvas[:, x : x + width] = panel
        x += width + sep

    label = result.reason if not result.ok else (
        f"area_frac={result.area_frac:.4f} otsu={result.otsu_threshold:.1f} "
        f"out={result.out_size[0]}x{result.out_size[1]}"
    )
    cv2.putText(
        canvas,
        f"{result.status}  {label}"[:90],
        (10, tile_height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Segment a single seed image and report its status.",
    )
    parser.add_argument("--in", dest="src", required=True, help="source image path")
    parser.add_argument("--out", dest="dst", default=None, help="output image path")
    parser.add_argument(
        "--preview",
        dest="preview",
        default=None,
        help="write a before/mask/after triptych to this path",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=MAX_DIM,
        help=f"longest edge for the working image (default {MAX_DIM})",
    )
    args = parser.parse_args()

    result = segment_one(Path(args.src), max_dim=args.max_dim)
    print(
        f"status={result.status} area_frac="
        f"{'' if result.area_frac is None else format(result.area_frac, '.6f')} "
        f"otsu={'' if result.otsu_threshold is None else format(result.otsu_threshold, '.1f')}"
    )
    if result.reason:
        print(f"reason={result.reason}")
    if result.ok:
        print(f"out_size={result.out_size[0]}x{result.out_size[1]}")

    if args.preview:
        source = load_color(Path(args.src))
        if source is None:
            source = np.zeros((result.work_size[1], result.work_size[0], 3), np.uint8)
        write_image(Path(args.preview), make_preview(result, source))
        print(f"preview -> {args.preview}")

    if args.dst:
        if not result.ok:
            raise SystemExit(f"refusing to write a {result.status} result to {args.dst}")
        write_image(Path(args.dst), result.image)


if __name__ == "__main__":
    main()
