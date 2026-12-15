"""Image preprocessing to make phone photos and scans readable for Tesseract.

Pipeline (each step is recorded and shown in the UI so it is transparent what was done):
  1. resample to a working resolution (upscale small images, shrink huge ones)
  2. detect the paper outline and correct perspective (skipped when no clear page is found)
  3. fix 90/180/270 degree rotation using Tesseract OSD
  4. deskew small rotations with a projection-profile search
  5. remove shadows / uneven lighting by dividing by an estimate of the paper background
  6. light denoising
The result is a clean grayscale image. Binarisation is left to Tesseract, which does a better
job on a normalised grayscale input than on a hard threshold made here.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

TARGET_LONG_SIDE = 3000
MIN_LONG_SIDE = 2200
MAX_LONG_SIDE = 3600


def preprocess_for_ocr(image: Image.Image, *, use_osd: bool = True) -> tuple[np.ndarray, list[str]]:
    steps: list[str] = []
    bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    bgr, note = _resample(bgr)
    if note:
        steps.append(note)

    warped = _correct_perspective(bgr)
    if warped is not None:
        bgr = warped
        steps.append("perspective correction (paper outline detected)")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if use_osd:
        gray, note = _fix_orientation(gray)
        if note:
            steps.append(note)

    gray, angle = _deskew(gray)
    if abs(angle) >= 0.2:
        steps.append(f"deskew {angle:+.1f} deg")

    gray = _normalise_illumination(gray)
    steps.append("shadow / uneven-light removal")
    if _is_noisy(gray):
        gray = cv2.fastNlMeansDenoising(gray, None, h=5, templateWindowSize=5, searchWindowSize=15)
        steps.append("denoise")
    gray, removed = _despeckle(gray)
    if removed:
        steps.append(f"despeckle ({removed} specks removed)")
    return gray, steps


# ------------------------------------------------------------------ steps
def _resample(bgr: np.ndarray) -> tuple[np.ndarray, str | None]:
    h, w = bgr.shape[:2]
    long_side = max(h, w)
    if long_side > MAX_LONG_SIDE:
        scale = TARGET_LONG_SIDE / long_side
        return cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), \
            f"downscaled {w}x{h} -> {int(w * scale)}x{int(h * scale)}"
    if long_side < MIN_LONG_SIDE:
        scale = TARGET_LONG_SIDE / long_side
        return cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), \
            f"upscaled {w}x{h} -> {int(w * scale)}x{int(h * scale)} (resolution improvement)"
    return bgr, None


def _order_points(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _page_quad(small: np.ndarray) -> np.ndarray | None:
    """Find the four corners of the paper using its outline (edges), which stays visible even when
    part of the page is in shadow (a brightness threshold would cut the shadowed corner off)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    edges = cv2.Canny(gray, 30, 90)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    area_ratio = cv2.contourArea(hull) / float(small.shape[0] * small.shape[1])
    if area_ratio < 0.30 or area_ratio > 0.97:  # no distinct page, or the page already fills the frame
        return None
    peri = cv2.arcLength(hull, True)
    for eps in (0.01, 0.015, 0.02, 0.03, 0.04):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
    pts = hull.reshape(-1, 2).astype(np.float32)  # fall back to the extreme points of the hull
    s, d = pts.sum(axis=1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _correct_perspective(bgr: np.ndarray) -> np.ndarray | None:
    """Warp the detected paper quadrilateral to a rectangle. Returns None if unsure."""
    h, w = bgr.shape[:2]
    scale = 800 / max(h, w)
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    quad = _page_quad(small)
    if quad is None:
        return None
    rect = _order_points(quad) / scale
    tl, tr, br, bl = rect
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if width < 500 or height < 500:
        return None
    ratio = max(width, height) / max(1, min(width, height))
    if not 1.15 <= ratio <= 1.75:  # not page-shaped (A4 is ~1.41); do not risk distorting the image
        return None
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(bgr, matrix, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def _fix_orientation(gray: np.ndarray) -> tuple[np.ndarray, str | None]:
    try:
        import pytesseract

        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        osd = pytesseract.image_to_osd(small, config="--psm 0", output_type=pytesseract.Output.DICT)
        rotate = int(osd.get("rotate", 0))
        confidence = float(osd.get("orientation_conf", 0))
    except Exception:  # OSD fails on sparse pages; that is fine, assume upright
        return gray, None
    if rotate in (90, 180, 270) and confidence >= 4:
        code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotate]
        return cv2.rotate(gray, code), f"orientation fix: rotated {rotate} deg (OSD confidence {confidence:.1f})"
    return gray, None


def _rotate(gray: np.ndarray, angle: float, border: int = 255) -> np.ndarray:
    h, w = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=border)


def _deskew(gray: np.ndarray, max_angle: float = 6.0) -> tuple[np.ndarray, float]:
    """Find the rotation that makes text rows sharpest (projection-profile method)."""
    scale = 900 / max(gray.shape)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    def score(angle: float) -> float:
        rotated = _rotate(binary, angle, border=0)
        profile = rotated.sum(axis=1).astype(np.float64)
        return float(np.sum(np.diff(profile) ** 2))

    coarse = np.arange(-max_angle, max_angle + 0.01, 0.5)
    best = max(coarse, key=score)
    fine = np.arange(best - 0.5, best + 0.51, 0.1)
    best = max(fine, key=score)
    if abs(best) < 0.2:
        return gray, 0.0
    return _rotate(gray, float(best), border=255), float(best)


def _normalise_illumination(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    background = cv2.GaussianBlur(background, (0, 0), 10)
    background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, np.maximum(background, 1), scale=255)


def _despeckle(gray: np.ndarray, max_area: int = 12) -> tuple[np.ndarray, int]:
    """Erase isolated ink specks (dust, scanner noise) that Tesseract would read as junk glyphs.

    Decimal points, commas and i-dots are tiny too, but they always sit next to real glyphs, so a
    speck is only removed when no larger ink component lies within ~8 px of it.
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    small = np.flatnonzero(areas[1:] <= max_area) + 1
    if small.size == 0:
        return gray, 0
    big_mask = np.isin(labels, np.flatnonzero(areas[1:] > max_area) + 1).astype(np.uint8)
    near_ink = cv2.dilate(big_mask, np.ones((17, 17), np.uint8))
    cx = np.clip(centroids[small, 0].astype(int), 0, gray.shape[1] - 1)
    cy = np.clip(centroids[small, 1].astype(int), 0, gray.shape[0] - 1)
    isolated = small[near_ink[cy, cx] == 0]
    if isolated.size == 0:
        return gray, 0
    mask = cv2.dilate(np.isin(labels, isolated).astype(np.uint8), np.ones((3, 3), np.uint8))
    cleaned = gray.copy()
    cleaned[mask > 0] = 255
    return cleaned, int(isolated.size)


def _is_noisy(gray: np.ndarray) -> bool:
    patch = gray[:: max(1, gray.shape[0] // 400), :: max(1, gray.shape[1] // 400)]
    return float(cv2.Laplacian(patch, cv2.CV_64F).var()) > 900.0
