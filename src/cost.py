"""Cost estimation from provider-reported token usage and a configurable price table.

Nothing here invents prices. If no price is configured for the model the result says
"pricing not configured" instead of a number. Costs are split into:
  * external LLM/API cost  - tokens x configured price (this module)
  * OCR cost               - local Tesseract: no per-call fee (compute only)
  * hosting/compute        - not estimated here; the evaluation report gives the formula and measured seconds
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.config import Settings


@dataclass
class Price:
    input_per_mtok: float
    output_per_mtok: float
    source_url: str | None = None
    confidence: str | None = None
    free_tier_available: bool = False
    notes: str | None = None


@dataclass
class CostEstimate:
    usd: float | None
    inr: float | None
    note: str


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def get_price(settings: Settings, provider: str | None, model: str | None) -> Price | None:
    if settings.price_input_per_mtok_override is not None and settings.price_output_per_mtok_override is not None:
        return Price(settings.price_input_per_mtok_override, settings.price_output_per_mtok_override,
                     confidence="set via LLM_PRICE_INPUT_PER_MTOK / LLM_PRICE_OUTPUT_PER_MTOK")
    if provider == "ollama":
        return Price(0.0, 0.0, confidence="local inference", notes="No API charge; compute cost not included.")
    entry = _load(str(settings.pricing_file)).get("models", {}).get(f"{provider}/{model}")
    if not entry:
        return None
    return Price(float(entry["input_usd_per_mtok"]), float(entry["output_usd_per_mtok"]), entry.get("source_url"),
                 entry.get("confidence"), bool(entry.get("free_tier_available")), entry.get("notes"))


def estimate_tokens(text: str) -> int:
    """Rough token count (about 3 characters per token). Used ONLY for projections, never for
    measured cost: numbers and Indian-format amounts tokenise less efficiently than prose, so this
    errs on the high side. Measured cost always uses provider-reported usage."""
    return math.ceil(len(text) / 3) if text else 0


def estimate_cost(settings: Settings, provider: str | None, model: str | None,
                  input_tokens: int | None, output_tokens: int | None) -> CostEstimate:
    if input_tokens is None or output_tokens is None:
        return CostEstimate(None, None, "Provider did not report token usage; cost unknown.")
    price = get_price(settings, provider, model)
    if price is None:
        return CostEstimate(None, None, f"pricing not configured for {provider}/{model} "
                                        "(add it to config/pricing.json or .env)")
    usd = (input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok) / 1_000_000
    return CostEstimate(round(usd, 6), round(usd * settings.usd_to_inr, 4),
                        "Estimated at paid-tier list price; a free tier would cost 0 within its limits."
                        if price.free_tier_available else "Estimated at configured list price.")
