"""Application configuration, read from environment variables (and an optional .env file).

Every setting has a safe default so the app launches without any API key. Secrets are only
ever read from the environment and are never logged or returned by the API.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is optional; plain environment variables always work.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# OpenAI-compatible endpoints. Each provider exposes /chat/completions with the same JSON shape,
# so one client covers all of them and the provider stays replaceable through configuration.
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash-lite",
        "key_env": "GEMINI_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",
        "key_env": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "google/gemini-2.5-flash-lite",
        "key_env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.1:8b",
        "key_env": "",  # local server, no key needed
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "",
        "key_env": "OPENAI_API_KEY",
    },
}


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


@dataclass
class Settings:
    # Extraction
    extraction_mode: str = "auto"  # auto | llm | rules
    llm_provider: str = "none"
    llm_model: str = ""
    llm_base_url: str = ""
    llm_api_key: str = field(default="", repr=False)
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    llm_json_mode: bool = True
    llm_max_input_chars: int = 24000

    # Files
    max_file_size_mb: float = 15.0
    max_pdf_pages: int = 10
    max_image_pixels: int = 40_000_000

    # OCR
    tesseract_cmd: str = ""
    ocr_language: str = "eng"
    ocr_render_dpi: int = 300

    # Validation
    amount_tolerance_inr: float = 0.50

    # Cost
    usd_to_inr: float = 95.0
    pricing_file: Path = PROJECT_ROOT / "config" / "pricing.json"
    price_input_per_mtok_override: float | None = None
    price_output_per_mtok_override: float | None = None

    log_level: str = "INFO"

    @property
    def llm_configured(self) -> bool:
        if self.llm_provider in ("", "none"):
            return False
        if not self.llm_base_url or not self.llm_model:
            return False
        # Local Ollama does not need a key; hosted providers do.
        return bool(self.llm_api_key) or self.llm_provider == "ollama"

    def public_summary(self) -> dict:
        """Configuration that is safe to show in the UI (never includes the key)."""
        return {
            "extraction_mode": self.extraction_mode,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model or None,
            "llm_configured": self.llm_configured,
            "amount_tolerance_inr": self.amount_tolerance_inr,
            "max_file_size_mb": self.max_file_size_mb,
            "max_pdf_pages": self.max_pdf_pages,
        }


def load_settings() -> Settings:
    provider = _env("LLM_PROVIDER", "none").lower()
    preset = PROVIDER_PRESETS.get(provider, {})
    key_env = preset.get("key_env", "")
    api_key = _env("LLM_API_KEY") or (_env(key_env) if key_env else "")
    if api_key.lower().startswith(("your-", "your_", "<your", "changeme", "xxx")):
        api_key = ""  # an untouched placeholder from .env.example is not a key

    def _opt_float(name: str) -> float | None:
        raw = _env(name)
        try:
            return float(raw) if raw else None
        except ValueError:
            return None

    mode = _env("EXTRACTION_MODE", "auto").lower()
    if mode not in ("auto", "llm", "rules"):
        mode = "auto"

    return Settings(
        extraction_mode=mode,
        llm_provider=provider,
        llm_model=_env("LLM_MODEL") or preset.get("model", ""),
        llm_base_url=(_env("LLM_BASE_URL") or preset.get("base_url", "")).rstrip("/"),
        llm_api_key=api_key,
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 60.0),
        llm_max_retries=max(0, _env_int("LLM_MAX_RETRIES", 2)),
        llm_json_mode=_env("LLM_JSON_MODE", "true").lower() in ("1", "true", "yes"),
        llm_max_input_chars=_env_int("LLM_MAX_INPUT_CHARS", 24000),
        max_file_size_mb=_env_float("MAX_FILE_SIZE_MB", 15.0),
        max_pdf_pages=_env_int("MAX_PDF_PAGES", 10),
        tesseract_cmd=_env("TESSERACT_CMD"),
        ocr_language=_env("OCR_LANGUAGE", "eng"),
        ocr_render_dpi=_env_int("OCR_RENDER_DPI", 300),
        amount_tolerance_inr=_env_float("AMOUNT_TOLERANCE_INR", 0.50),
        usd_to_inr=_env_float("USD_TO_INR", 95.0),
        pricing_file=Path(_env("PRICING_FILE") or PROJECT_ROOT / "config" / "pricing.json"),
        price_input_per_mtok_override=_opt_float("LLM_PRICE_INPUT_PER_MTOK"),
        price_output_per_mtok_override=_opt_float("LLM_PRICE_OUTPUT_PER_MTOK"),
        log_level=_env("LOG_LEVEL", "INFO").upper(),
    )
