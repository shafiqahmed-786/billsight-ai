"""Upload validation.

Files are checked by extension, size and *content signature* (magic bytes), so a renamed file
cannot pretend to be a PDF or image. Uploads are processed entirely in memory and never written
to disk, so there is nothing to clean up afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath

from src.config import Settings
from src.utils.errors import FileValidationError

ALLOWED = {
    ".pdf": ("pdf", "application/pdf"),
    ".png": ("image", "image/png"),
    ".jpg": ("image", "image/jpeg"),
    ".jpeg": ("image", "image/jpeg"),
}
SIGNATURES = {
    "application/pdf": (b"%PDF-",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
}


@dataclass
class FileInfo:
    filename: str
    extension: str
    kind: str  # pdf | image
    mime_type: str
    size_bytes: int


def safe_filename(name: str | None) -> str:
    """Strip any directory components; keep a short display name."""
    base = PurePath(name or "upload").name.replace("\\", "/").split("/")[-1]
    return (base or "upload")[:120]


def validate_upload(filename: str | None, data: bytes, settings: Settings) -> FileInfo:
    name = safe_filename(filename)
    extension = PurePath(name).suffix.lower()
    if extension not in ALLOWED:
        raise FileValidationError(
            f"Unsupported file type '{extension or 'none'}'. Upload a PDF, PNG, JPG or JPEG file.")
    if not data:
        raise FileValidationError("The uploaded file is empty.")
    limit = int(settings.max_file_size_mb * 1024 * 1024)
    if len(data) > limit:
        raise FileValidationError(
            f"File is {len(data) / 1_048_576:.1f} MB; the limit is {settings.max_file_size_mb:g} MB.")
    kind, mime = ALLOWED[extension]
    head = data[:1024] if mime == "application/pdf" else data[:16]
    if mime == "application/pdf":
        valid = b"%PDF-" in head  # some generators put a few bytes before the header
    else:
        valid = any(head.startswith(sig) for sig in SIGNATURES[mime])
    if not valid:
        raise FileValidationError(
            f"The file content is not a valid {extension.lstrip('.').upper()} (signature check failed). "
            "It may be corrupt or renamed from another format.")
    return FileInfo(filename=name, extension=extension, kind=kind, mime_type=mime, size_bytes=len(data))
