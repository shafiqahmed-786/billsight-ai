"""Chooses between LLM extraction and the deterministic rules fallback.

Modes
* ``llm``   - LLM only. A missing key or provider failure is an error (nothing is faked).
* ``rules`` - rules only (no network, no key).
* ``auto``  - LLM if configured, otherwise the rules fallback; if the LLM call fails, falls back to
              the rules and says so. The fallback is always labelled in the metadata and warnings.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from src.config import Settings
from src.extraction.llm_client import ChatProvider, LLMError, OpenAICompatibleProvider
from src.extraction.llm_extractor import extract_with_llm
from src.extraction.prompts import PROMPT_VERSION
from src.extraction.rules_extractor import extract_with_rules
from src.ingestion.layout import DocumentText
from src.schemas.invoice import Invoice
from src.utils.errors import ConfigurationError, ExtractionError

logger = logging.getLogger(__name__)

RULES_LABEL = "rules-fallback"


@dataclass
class ExtractionOutcome:
    invoice: Invoice
    method: str  # llm | rules
    provider: str | None
    model: str | None
    is_fallback: bool = False
    fallback_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    warnings: list[str] = field(default_factory=list)


def run_extraction(doc: DocumentText, settings: Settings, mode: str | None = None,
                   provider: ChatProvider | None = None) -> ExtractionOutcome:
    mode = (mode or settings.extraction_mode).lower()
    if mode not in ("auto", "llm", "rules"):
        raise ConfigurationError(f"Unknown extraction mode '{mode}'. Use auto, llm or rules.")

    if mode == "rules":
        return _rules(doc, fallback=False, reason=None)

    if provider is None:
        if not settings.llm_configured:
            if mode == "llm":
                raise ConfigurationError(
                    "LLM mode was requested but no LLM provider/API key is configured. Set LLM_PROVIDER and an "
                    "API key in .env (see .env.example) or choose the rules fallback.")
            return _rules(doc, fallback=True, reason="No LLM provider configured; using the deterministic rules "
                                                     "fallback, which is less capable than LLM extraction.")
        provider = OpenAICompatibleProvider.from_settings(settings)

    try:
        result = extract_with_llm(doc.full_text, provider, settings)
    except LLMError as exc:
        logger.warning("LLM extraction failed (%s)", exc.kind)
        if mode == "llm":
            raise ExtractionError(exc.message) from exc
        return _rules(doc, fallback=True,
                      reason=f"LLM extraction failed ({exc.kind}: {exc.message}); used the rules fallback instead.")
    return ExtractionOutcome(result.invoice, "llm", getattr(provider, "name", None), result.model,
                             input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                             total_tokens=result.total_tokens, warnings=result.warnings)


def _rules(doc: DocumentText, *, fallback: bool, reason: str | None) -> ExtractionOutcome:
    invoice, warnings = extract_with_rules(doc)
    if reason:
        warnings = [f"FALLBACK: {reason}"] + warnings
    return ExtractionOutcome(invoice, "rules", RULES_LABEL, "deterministic-rules-v1", is_fallback=fallback,
                             fallback_reason=reason, warnings=warnings)


def annotate_metadata(invoice: Invoice, outcome: ExtractionOutcome) -> None:
    meta = invoice.extraction_metadata
    meta.method, meta.provider, meta.model = outcome.method, outcome.provider, outcome.model
    meta.is_fallback, meta.fallback_reason = outcome.is_fallback, outcome.fallback_reason
    meta.prompt_version = PROMPT_VERSION if outcome.method == "llm" else None
    meta.input_tokens, meta.output_tokens = outcome.input_tokens, outcome.output_tokens
    meta.total_tokens = outcome.total_tokens
    invoice.extraction_warnings = outcome.warnings + [w for w in invoice.extraction_warnings if w not in outcome.warnings]
