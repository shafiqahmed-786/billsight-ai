"""LLM-based structured extraction.

Flow: build prompt -> provider call -> parse JSON robustly -> (one repair retry if unparseable) ->
schema gate (Invoice.from_dict). Token usage from the provider is accumulated across attempts.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

from src.config import Settings
from src.extraction.llm_client import ChatProvider, LLMError
from src.extraction.prompts import PROMPT_VERSION, REPAIR_PROMPT, SYSTEM_PROMPT, build_user_prompt
from src.schemas.invoice import Invoice, SchemaError

logger = logging.getLogger(__name__)


@dataclass
class LLMExtraction:
    invoice: Invoice
    warnings: list[str] = field(default_factory=list)
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    model: str | None = None
    attempts: int = 1


def parse_json_response(text: str) -> dict:
    """Parse a model reply into a dict, tolerating fences, prose around the JSON and trailing commas."""
    if not text or not text.strip():
        raise ValueError("empty response")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start:end + 1])
    for candidate in candidates:
        for variant in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
            try:
                data = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
    raise ValueError("no valid JSON object found")


def _add(a: int | None, b: int | None) -> int | None:
    return b if a is None else (a if b is None else a + b)


def extract_with_llm(document_text: str, provider: ChatProvider, settings: Settings) -> LLMExtraction:
    user_prompt, truncated = build_user_prompt(document_text, settings.llm_max_input_chars)
    warnings: list[str] = []
    if truncated:
        warnings.append(f"Document text exceeded {settings.llm_max_input_chars} characters and was truncated "
                        "before being sent to the LLM; later pages/lines may be missing.")
    in_tokens = out_tokens = tot_tokens = None
    model = provider.model
    history: list[dict] | None = None
    last_problem = "unknown"
    for attempt in (1, 2):
        response = provider.complete(SYSTEM_PROMPT, user_prompt, history)
        in_tokens = _add(in_tokens, response.input_tokens)
        out_tokens = _add(out_tokens, response.output_tokens)
        resp_total = response.total_tokens
        if resp_total is None and response.input_tokens is not None and response.output_tokens is not None:
            resp_total = response.input_tokens + response.output_tokens
        tot_tokens = _add(tot_tokens, resp_total)
        model = response.model or model
        try:
            data = parse_json_response(response.text)
            invoice, coercion = Invoice.from_dict(data)
        except (ValueError, SchemaError) as exc:
            last_problem = str(exc)
            logger.warning("LLM reply rejected on attempt %d: %s", attempt, last_problem)
            history = [{"role": "assistant", "content": response.text[:4000]},
                       {"role": "user", "content": REPAIR_PROMPT}]
            continue
        return LLMExtraction(invoice=invoice, warnings=warnings + coercion, input_tokens=in_tokens,
                             output_tokens=out_tokens, total_tokens=tot_tokens, model=model, attempts=attempt)
    raise LLMError("bad_response", f"The LLM did not return a valid invoice JSON after a retry ({last_problem}).")


__all__ = ["extract_with_llm", "parse_json_response", "LLMExtraction", "PROMPT_VERSION"]
