"""Errors that carry a message safe to show to the user (no paths, keys or document text)."""
from __future__ import annotations


class BillSightError(Exception):
    """Base class. ``http_status`` is used by the web API."""

    http_status = 400
    code = "error"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class FileValidationError(BillSightError):
    code = "invalid_file"


class CorruptDocumentError(BillSightError):
    code = "corrupt_document"
    http_status = 422


class OCRUnavailableError(BillSightError):
    code = "ocr_unavailable"
    http_status = 503


class ExtractionError(BillSightError):
    code = "extraction_failed"
    http_status = 502


class ConfigurationError(BillSightError):
    code = "configuration_error"
    http_status = 400
