"""A small, replaceable LLM client.

``ChatProvider`` is the interface the extractor depends on. ``OpenAICompatibleProvider``
implements it for any server that speaks the OpenAI ``/chat/completions`` format: Google Gemini
(OpenAI-compatible endpoint), Groq, OpenRouter, OpenAI and local Ollama. To use a different API,
write another class with the same ``complete`` method.

Failure handling: timeouts, connection errors, HTTP 429 and 5xx are retried with backoff;
authentication, quota and bad-request errors are not retried and produce a clear message.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Protocol

import requests

from src.config import Settings

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """kind: config | auth | quota | rate_limit | timeout | network | provider | bad_response"""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


@dataclass
class LLMResponse:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    model: str | None
    total_tokens: int | None = None


class ChatProvider(Protocol):
    name: str
    model: str

    def complete(self, system: str, user: str, history: list[dict] | None = None) -> LLMResponse: ...


class OpenAICompatibleProvider:
    def __init__(self, base_url: str, api_key: str, model: str, *, name: str = "openai-compatible",
                 timeout: float = 60.0, max_retries: int = 2, json_mode: bool = True,
                 session: requests.Session | None = None, sleep=time.sleep):
        self.base_url, self.api_key, self.model, self.name = base_url.rstrip("/"), api_key, model, name
        self.timeout, self.max_retries, self.json_mode = timeout, max_retries, json_mode
        self.session = session or requests.Session()
        self._sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings, session: requests.Session | None = None) -> "OpenAICompatibleProvider":
        if not settings.llm_configured:
            raise LLMError("config", "No LLM provider is configured. Set LLM_PROVIDER and an API key in .env "
                                     "(see .env.example), or use the rules fallback.")
        return cls(settings.llm_base_url, settings.llm_api_key, settings.llm_model, name=settings.llm_provider,
                   timeout=settings.llm_timeout_seconds, max_retries=settings.llm_max_retries,
                   json_mode=settings.llm_json_mode, session=session)

    # ------------------------------------------------------------------ request
    def complete(self, system: str, user: str, history: list[dict] | None = None) -> LLMResponse:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if history:
            messages.extend(history)
        payload: dict = {"model": self.model, "messages": messages, "temperature": 0}
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.name == "groq" and "gpt-oss" in self.model.lower():
            payload["max_tokens"] = 4096
            payload["reasoning_effort"] = "low"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = f"{self.base_url}/chat/completions"

        last_error: LLMError | None = None
        for attempt in range(self.max_retries + 1):
            retry_after: float | None = None
            try:
                response = self.session.post(url, json=payload, headers=headers, timeout=self.timeout)
            except requests.Timeout:
                last_error = LLMError("timeout", f"The LLM provider did not respond within {self.timeout:g}s.")
            except requests.ConnectionError:
                last_error = LLMError("network", "Could not reach the LLM provider (network error).")
            else:
                result = self._handle(response)
                if isinstance(result, LLMResponse):
                    return result
                last_error = result
                retry_after = self._retry_after_seconds(response)
            if last_error.kind not in ("timeout", "network", "rate_limit", "provider_5xx"):
                raise last_error
            if attempt < self.max_retries:
                if last_error.kind == "rate_limit" and retry_after is not None:
                    delay = max(1.0, min(retry_after + 0.5, 45.0))
                else:
                    delay = min(2 ** attempt * 1.5, 10.0)
                logger.warning("LLM call failed (%s); retry %d/%d in %.1fs", last_error.kind, attempt + 1,
                               self.max_retries, delay)
                self._sleep(delay)
        assert last_error is not None
        if last_error.kind == "provider_5xx":
            last_error = LLMError("provider", last_error.message)
        raise last_error

    @staticmethod
    def _retry_after_seconds(response: requests.Response) -> float | None:
        headers = getattr(response, "headers", None) or {}
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is None:
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    def _handle(self, response: requests.Response) -> LLMResponse | LLMError:
        status = response.status_code
        body = self._safe_json(response)
        detail = self._error_detail(body)
        if self.api_key and len(self.api_key) >= 8:
            detail = detail.replace(self.api_key, "[REDACTED]")
        err_obj = body.get("error") if isinstance(body.get("error"), dict) else {}
        err_code = str(err_obj.get("code") or "").lower()
        lower = detail.lower()
        if status in (401, 403):
            return LLMError("auth", "The LLM provider rejected the API key (authentication failed). "
                                    "Check LLM_API_KEY / the provider key in .env.")
        is_daily_quota = any(w in lower for w in ("tokens per day", "requests per day", "tpd", "rpd"))
        is_transient_rate = (
            err_code == "rate_limit_exceeded"
            or any(w in lower for w in ("rate limit", "rate_limit", "tokens per minute", "requests per minute", "try again in"))
        ) and not is_daily_quota
        if status == 402 or (status == 429 and not is_transient_rate and (
            is_daily_quota or any(w in lower for w in ("quota", "billing", "credit", "exhausted"))
        )):
            return LLMError("quota", "The LLM provider reports the quota or credit is exhausted. "
                                     "Wait for the quota to reset or switch provider/model.")
        if status == 429:
            return LLMError("rate_limit", "The LLM provider is rate-limiting requests (HTTP 429).")
        if status >= 500:
            return LLMError("provider_5xx", f"The LLM provider returned a server error (HTTP {status}).")
        if status == 400 and (err_code == "json_validate_failed" or "failed to validate json" in lower):
            return LLMError("bad_response", f"The LLM provider returned invalid JSON ({detail[:180]}).")
        if status >= 400:
            return LLMError("provider", f"The LLM provider rejected the request (HTTP {status}): {detail[:200]}")
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return LLMError("bad_response", "The LLM provider returned an unexpected response shape.")
        usage = body.get("usage") or {}
        in_tok = _int(usage.get("prompt_tokens"))
        out_tok = _int(usage.get("completion_tokens"))
        tot_tok = _int(usage.get("total_tokens"))
        if tot_tok is None and in_tok is not None and out_tok is not None:
            tot_tok = in_tok + out_tok
        return LLMResponse(text=text or "", input_tokens=in_tok,
                           output_tokens=out_tok, model=body.get("model") or self.model,
                           total_tokens=tot_tok)

    @staticmethod
    def _safe_json(response: requests.Response) -> dict:
        try:
            data = response.json()
            return data if isinstance(data, dict) else {"_list": data}
        except ValueError:
            return {}

    @staticmethod
    def _error_detail(body: dict) -> str:
        error = body.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)
        if isinstance(error, str):
            return error
        if isinstance(body.get("_list"), list) and body["_list"] and isinstance(body["_list"][0], dict):
            return str(body["_list"][0].get("error", {}).get("message", ""))
        return str(body.get("message", ""))


def _int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
