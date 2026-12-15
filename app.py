"""BillSight AI web application (Flask).

    python app.py            # http://127.0.0.1:5000

API
    GET  /api/health                 engine / OCR / LLM status (never includes secrets)
    GET  /api/samples                list of bundled synthetic sample invoices
    GET  /sample-files/<name>        a sample file (for preview and download)
    POST /api/extract                multipart: file=<upload> | sample=<name>, mode=auto|llm|rules
    POST /api/validate               JSON {invoice, source_text}: recompute all validation after edits
    POST /api/export/<json|csv|xlsx> JSON {invoice, source_text, filename}: re-validate, then download

Uploads are processed in memory and never stored.
"""
from __future__ import annotations

import logging
import os
from pathlib import PurePath

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from src.config import Settings, load_settings
from src.export.json_export import to_json_bytes
from src.export.tabular_export import to_csv, to_xlsx
from src.extraction.llm_client import ChatProvider
from src.ingestion.file_handler import safe_filename
from src.ocr.ocr_engine import ocr_status
from src.pipeline import process_document
from src.schemas.invoice import Invoice, SchemaError
from src.utils.errors import BillSightError, ConfigurationError, FileValidationError
from src.utils.file_utils import SAMPLE_DIR, GROUND_TRUTH_DIR, image_to_data_url, list_samples, resolve_sample
from src.utils.logging_config import setup_logging
from src.validation.invoice_validator import validate_invoice

VERSION = "1.0.0"
logger = logging.getLogger("billsight.app")


def create_app(settings: Settings | None = None, provider: ChatProvider | None = None) -> Flask:
    settings = settings or load_settings()
    setup_logging(settings.log_level)
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.config["MAX_CONTENT_LENGTH"] = int((settings.max_file_size_mb + 1) * 1024 * 1024)
    app.config["JSON_SORT_KEYS"] = False
    app.json.sort_keys = False  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ helpers
    def error(code: str, message: str, status: int):
        return jsonify({"error": {"code": code, "message": message}}), status

    def engine_info() -> dict:
        return {
            "default_mode": settings.extraction_mode,
            "llm_configured": settings.llm_configured,
            "llm_provider": settings.llm_provider if settings.llm_configured else None,
            "llm_model": settings.llm_model if settings.llm_configured else None,
        }

    def revalidated(payload: dict) -> tuple[Invoice, list[str]]:
        if not isinstance(payload, dict) or not isinstance(payload.get("invoice"), dict):
            raise FileValidationError("Request body must be JSON with an 'invoice' object.")
        invoice, coercion = Invoice.from_dict(payload["invoice"])
        if payload.get("edited"):
            invoice.extraction_metadata.edited_by_user = True
        source_text = payload.get("source_text")
        validate_invoice(invoice, source_text if isinstance(source_text, str) else None,
                         settings.amount_tolerance_inr)
        return invoice, coercion

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def index():
        return render_template("index.html", version=VERSION)

    @app.get("/sample-files/<path:name>")
    def sample_file(name: str):
        path = resolve_sample(name)
        if path is None:
            return error("not_found", "Sample not found.", 404)
        return send_from_directory(SAMPLE_DIR, path.name)

    # ------------------------------------------------------------------ API
    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "version": VERSION, "ocr": ocr_status(settings), "engine": engine_info(),
                        "limits": {"max_file_size_mb": settings.max_file_size_mb,
                                   "max_pdf_pages": settings.max_pdf_pages,
                                   "amount_tolerance_inr": settings.amount_tolerance_inr}})

    @app.get("/api/samples")
    def samples():
        return jsonify([{"name": p.name, "kind": "pdf" if p.suffix.lower() == ".pdf" else "image",
                         "size_kb": round(p.stat().st_size / 1024),
                         "has_ground_truth": (GROUND_TRUTH_DIR / f"{p.stem}.json").exists()}
                        for p in list_samples()])

    @app.post("/api/extract")
    def extract():
        mode = (request.form.get("mode") or settings.extraction_mode).lower()
        if mode not in ("auto", "llm", "rules"):
            raise ConfigurationError("mode must be auto, llm or rules.")
        sample_name = request.form.get("sample")
        upload = request.files.get("file")
        if sample_name:
            path = resolve_sample(sample_name)
            if path is None:
                raise FileValidationError("Unknown sample file.")
            data, filename = path.read_bytes(), path.name
        elif upload is not None and upload.filename:
            data, filename = upload.read(), safe_filename(upload.filename)
        else:
            raise FileValidationError("Choose a file to upload or pick a sample.")

        result = process_document(data, filename, settings, mode=mode, provider=provider)
        doc = result.text
        return jsonify({
            "invoice": result.invoice.to_dict(),
            "document": {
                "filename": result.file_info.filename, "kind": result.file_info.kind,
                "size_bytes": result.file_info.size_bytes, "pages": len(doc.pages),
                "text_source": doc.text_source, "ocr_confidence": doc.ocr_confidence,
                "previews": [image_to_data_url(img) for img in result.previews],
                "text": doc.full_text, "notes": result.notes,
            },
            "engine": engine_info(),
        })

    @app.post("/api/validate")
    def validate():
        invoice, coercion = revalidated(request.get_json(silent=True))
        return jsonify({"invoice": invoice.to_dict(), "coercion_warnings": coercion})

    @app.post("/api/export/<fmt>")
    def export(fmt: str):
        if fmt not in ("json", "csv", "xlsx"):
            return error("bad_format", "Export format must be json, csv or xlsx.", 400)
        payload = request.get_json(silent=True)
        invoice, _ = revalidated(payload)  # validation is always recomputed before export
        data = invoice.to_dict()
        stem = PurePath(safe_filename(payload.get("filename") or "invoice")).stem or "invoice"
        name = f"{stem}_billsight.{fmt}"
        if fmt == "json":
            body, mime = to_json_bytes(data), "application/json"
        elif fmt == "csv":
            body, mime = to_csv([(stem, data)]), "text/csv; charset=utf-8"
        else:
            body, mime = to_xlsx([(stem, data)]), \
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        return Response(body, mimetype=mime, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    # ------------------------------------------------------------------ errors and headers
    @app.errorhandler(BillSightError)
    def handle_known(exc: BillSightError):
        return error(exc.code, exc.message, exc.http_status)

    @app.errorhandler(SchemaError)
    def handle_schema(exc: SchemaError):
        return error("invalid_invoice_data", str(exc), 400)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_large(_exc):
        return error("file_too_large", f"The upload exceeds the {settings.max_file_size_mb:g} MB limit.", 413)

    @app.errorhandler(HTTPException)
    def handle_http(exc: HTTPException):
        return error(exc.name.lower().replace(" ", "_"), exc.description or exc.name, exc.code or 500)

    @app.errorhandler(Exception)
    def handle_unexpected(exc: Exception):
        logger.error("Unhandled %s while processing a request", type(exc).__name__, exc_info=False)
        return error("internal_error", "Something went wrong while processing this document. "
                                       "Try again, or try a different file.", 500)

    @app.after_request
    def security_headers(response: Response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")),
                    debug=False, threaded=True)
