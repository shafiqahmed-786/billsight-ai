"""Tesseract OCR wrapper.

Returns the same position-aware ``PageText`` structure as the PDF text layer, so the rest of the
pipeline does not care where the text came from. If Tesseract is not installed the caller gets
an ``OCRUnavailableError`` with install instructions; extraction is never faked.
"""
from __future__ import annotations

import logging
import os
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import Settings
from src.ingestion.layout import PageText, Word, group_words_into_lines
from src.ocr.preprocessing import preprocess_for_ocr
from src.utils.errors import OCRUnavailableError

logger = logging.getLogger(__name__)

INSTALL_HELP = (
    "Tesseract OCR is not installed or not on PATH. Install it and restart: "
    "Ubuntu/Debian: `sudo apt install tesseract-ocr`; macOS: `brew install tesseract`; "
    "Windows: install from https://github.com/UB-Mannheim/tesseract/wiki and set TESSERACT_CMD in .env "
    "(e.g. C:\\Program Files\\Tesseract-OCR\\tesseract.exe)."
)


_WINDOWS_TESSERACT_CANDIDATES = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)
_POSIX_TESSERACT_CANDIDATES = (
    Path("/usr/bin/tesseract"),
    Path("/usr/local/bin/tesseract"),
)


def _is_windows_only_path(cmd: str) -> bool:
    return (len(cmd) >= 2 and cmd[1] == ":") or "\\" in cmd or cmd.lower().endswith(".exe")


def _resolve_tesseract_cmd(settings: Settings) -> str | None:
    """Resolve the Tesseract executable path from settings, PATH, or standard OS install locations."""
    cmd = (settings.tesseract_cmd or "").strip()
    if cmd:
        if os.name != "nt" and _is_windows_only_path(cmd):
            logger.warning("Ignoring Windows-specific TESSERACT_CMD on POSIX host; auto-detecting tesseract.")
        else:
            if Path(cmd).is_file():
                return cmd
            return shutil.which(cmd)
    found = shutil.which("tesseract")
    if found:
        return found
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        candidates = list(_WINDOWS_TESSERACT_CANDIDATES)
        if local_app:
            candidates.append(Path(local_app) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    else:
        for candidate in _POSIX_TESSERACT_CANDIDATES:
            if candidate.is_file():
                return str(candidate)
    return None


def _pytesseract(settings: Settings):
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover
        raise OCRUnavailableError("The 'pytesseract' package is not installed (pip install pytesseract).") from exc
    # pytesseract keeps the binary path in module-global state, so always set it explicitly.
    pytesseract.pytesseract.tesseract_cmd = _resolve_tesseract_cmd(settings) or settings.tesseract_cmd or "tesseract"
    return pytesseract


@lru_cache(maxsize=4)
def _version(cmd: str) -> str:
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = cmd or "tesseract"
    return str(pytesseract.get_tesseract_version())


def ocr_status(settings: Settings) -> dict:
    """Used by the health endpoint and by the pipeline before OCR is attempted."""
    try:
        pytesseract = _pytesseract(settings)
        binary = _resolve_tesseract_cmd(settings)
        if not binary:
            return {"available": False, "message": INSTALL_HELP}
        version = _version(binary)
        langs = pytesseract.get_languages(config="")
        needed_langs = [part.strip() for part in settings.ocr_language.split("+") if part.strip()]
        if langs and any(lang not in langs for lang in needed_langs):
            return {
                "available": False,
                "message": f"Tesseract language data missing for '{settings.ocr_language}' (installed: {', '.join(langs)}).",
            }
        return {"available": True, "version": version, "binary": binary, "message": "ready"}
    except OCRUnavailableError as exc:
        return {"available": False, "message": exc.message}
    except Exception:
        return {"available": False, "message": INSTALL_HELP}


def ensure_ocr_available(settings: Settings) -> None:
    status = ocr_status(settings)
    if not status["available"]:
        raise OCRUnavailableError(status["message"])


def ocr_image(image: Image.Image, page_number: int, settings: Settings, *, psm: int = 6) -> PageText:
    """Preprocess and OCR one page image."""
    ensure_ocr_available(settings)
    pytesseract = _pytesseract(settings)
    gray, steps = preprocess_for_ocr(image)
    return ocr_gray(gray, page_number, settings, steps, psm=psm, pytesseract=pytesseract)


def ocr_gray(gray: np.ndarray, page_number: int, settings: Settings, steps: list[str], *,
             psm: int = 6, pytesseract=None) -> PageText:
    pytesseract = pytesseract or _pytesseract(settings)
    config = f"--oem 1 --psm {psm} -c preserve_interword_spaces=1"
    try:
        data = pytesseract.image_to_data(gray, lang=settings.ocr_language, config=config,
                                         output_type=pytesseract.Output.DICT, timeout=120)
    except pytesseract.TesseractNotFoundError as exc:
        raise OCRUnavailableError(INSTALL_HELP) from exc
    except RuntimeError as exc:  # timeout
        raise OCRUnavailableError("OCR timed out on this page. Try a smaller or clearer image.") from exc
    except pytesseract.TesseractError as exc:
        raise OCRUnavailableError(
            f"Tesseract failed (is the '{settings.ocr_language}' language data installed?).") from exc

    words: list[Word] = []
    confidences: list[float] = []
    for i, text in enumerate(data["text"]):
        text = (text or "").strip()
        conf = float(data["conf"][i])
        if not text or conf < 0:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append(Word(text=text, x0=float(x), y0=float(y), x1=float(x + w), y1=float(y + h), conf=conf))
        confidences.append(conf)
    height, width = gray.shape[:2]
    lines = group_words_into_lines(words, page_number)
    mean_conf = round(sum(confidences) / len(confidences), 1) if confidences else None
    logger.info("OCR page %d: %d words, mean confidence %s", page_number, len(words), mean_conf)
    return PageText(page_number=page_number, lines=lines, source="ocr", width=float(width),
                    height=float(height), ocr_confidence=mean_conf, preprocessing=steps)
