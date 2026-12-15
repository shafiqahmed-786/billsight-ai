"""Small file helpers used by the web app and the evaluation scripts."""
from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image

SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_data" / "invoices"
GROUND_TRUTH_DIR = Path(__file__).resolve().parents[2] / "sample_data" / "ground_truth"
SAMPLE_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}


def list_samples() -> list[Path]:
    if not SAMPLE_DIR.exists():
        return []
    return sorted(p for p in SAMPLE_DIR.iterdir() if p.suffix.lower() in SAMPLE_EXTENSIONS)


def resolve_sample(name: str) -> Path | None:
    """Return the sample path only if ``name`` is exactly a file inside the sample directory
    (no path traversal)."""
    if not name or name != Path(name).name:
        return None
    path = SAMPLE_DIR / name
    return path if path.is_file() and path.suffix.lower() in SAMPLE_EXTENSIONS else None


def image_to_data_url(image: Image.Image, max_side: int = 1500) -> str:
    image = image.copy()
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
