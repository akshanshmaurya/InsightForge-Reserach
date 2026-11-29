"""Single-provider async LLM client for the research study ranker."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import os
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional, Tuple

import groq
import httpx
import openai

_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
_REPO_ROOT = _BACKEND_DIR.parent
_DOTENV_PATHS: Tuple[Path, ...] = (_REPO_ROOT / ".env", _BACKEND_DIR / ".env")

SUPPORTED_PROVIDERS = frozenset({"openai", "groq", "gemini"})

PROVIDER_API_KEY_ENV: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

DEFAULT_MAX_OUTPUT_TOKENS = 120
DEFAULT_TEMPERATURE = 0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF_BASE_SECONDS = 1.0
DEFAULT_TIMEOUT_SECONDS = 30.0
GEMINI_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class LLMCallError(RuntimeError):
    """Raised when the configured LLM provider fails after retries or misconfiguration."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class LLMResult:
    """Normalized completion result returned by StudyLLMClient.complete."""

    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    model_returned: str


class _RetryableHTTPError(Exception):
    """Internal wrapper for retryable HTTP 429 / 5xx responses."""

    def __init__(
        self,
        status_code: int,
        headers: Optional[Mapping[str, str]] = None,
        detail: str = "",
        retry_after: Optional[float] = None,
    ) -> None:
        super().__init__(detail or f"HTTP {status_code}")
        self.status_code = status_code
        self.headers = headers or {}
        self.retry_after = retry_after


def _read_dotenv_fallback() -> Dict[str, str]:
    """Read key=value pairs from git-ignored .env files without mutating os.environ."""
    values: Dict[str, str] = {}
    for path in _DOTENV_PATHS:
        if not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            if key and key not in values:
                values[key] = val
    return values


def get_study_env(name: str) -> str:
    """Return stripped env var from process environment first, falling back to .env."""
    env_val = os.getenv(name)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return _read_dotenv_fallback().get(name, "").strip()


def resolve_study_llm_config(
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> Tuple[str, str]:
    """Read fixed study provider and model from explicit args, env vars, or .env."""
    raw_provider = provider if provider is not None else get_study_env("STUDY_LLM_PROVIDER")
    resolved_provider = raw_provider.strip().lower()
    if not resolved_provider:
        raise ValueError(
            "STUDY_LLM_PROVIDER environment variable is required "
            "(expected one of: openai, groq, gemini)."
        )
    if resolved_provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported STUDY_LLM_PROVIDER {resolved_provider!r}; "
            f"expected one of: {', '.join(sorted(SUPPORTED_PROVIDERS))}."
        )

    raw_model = model if model is not None else get_study_env("STUDY_LLM_MODEL")
    resolved_model = raw_model.strip()
    if not resolved_model:
        raise ValueError(
            "STUDY_LLM_MODEL environment variable is required and cannot be hardcoded or empty."
        )

    return resolved_provider, resolved_model


def _is_retryable_status(status_code: Optional[int]) -> bool:
    return status_code is not None and (status_code == 429 or 500 <= status_code < 600)


def _get_header_case_insensitive(headers: Mapping[str, str], name: str) -> Optional[str]:
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


def _parse_retry_after(headers: Mapping[str, str]) -> Optional[float]:
    raw = _get_header_case_insensitive(headers, "Retry-After")
    if not raw:
        return None
    stripped = raw.strip()
    try:
        seconds = float(stripped)
        if math.isfinite(seconds):
            return max(0.0, seconds)
    except ValueError:
        pass
    try:
        retry_dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None
    if retry_dt.tzinfo is None:
        retry_dt = retry_dt.replace(tzinfo=timezone.utc)
    delta = (retry_dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, delta)


def _extract_status_and_headers(
    exc: BaseException,
) -> Tuple[Optional[int], Mapping[str, str]]:
    if isinstance(exc, _RetryableHTTPError):
        return exc.status_code, exc.headers
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code, exc.response.headers
    status_code = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if isinstance(status_code, int):
        return status_code, headers if isinstance(headers, Mapping) else {}
    return None, {}


def _parse_gemini_retry_delay(response: httpx.Response) -> Optional[float]:
    """Extract Gemini JSON error RetryInfo.retryDelay (e.g. '42s') when present."""
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    err = payload.get("error")
    if not isinstance(err, dict):
        return None
    details = err.get("details")
    if isinstance(details, list):
        for item in details:
            if not isinstance(item, dict):
                continue
            raw_delay = item.get("retryDelay")
            if isinstance(raw_delay, str) and raw_delay.strip().endswith("s"):
                try:
                    seconds = float(raw_delay.strip()[:-1])
                    if math.isfinite(seconds):
                        return max(0.0, seconds)
                except ValueError:
                    pass
    return None


def _extract_gemini_text(payload: Dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        raise LLMCallError("Gemini returned no candidates")
    content = candidates[0].get("content") or {}
    parts = content.get("parts") or []
    text_chunks = [
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and not part.get("thought") and part.get("text")
    ]
    return "".join(text_chunks)


class StudyLLMClient:
    """Async client pinned to ONE fixed provider and ONE fixed model (no fallback cascade)."""

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        *,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_seconds: float = DEFAULT_BACKOFF_BASE_SECONDS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        sdk_client: Optional[Any] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        sleep_fn: Optional[Callable[[float], Awaitable[None]]] = None,
    ) -> None:
        self.provider, self.model = resolve_study_llm_config(provider=provider, model=model)
        self.max_output_tokens = int(max_output_tokens)
        self.temperature = float(temperature)
        self.max_retries = int(max_retries)
        self.backoff_base_seconds = float(backoff_base_seconds)
        self.timeout_seconds = float(timeout_seconds)

        self._injected_sdk_client = sdk_client
        self._injected_http_client = http_client
        self._sleep = sleep_fn or asyncio.sleep

        key_env = PROVIDER_API_KEY_ENV[self.provider]
        resolved_key = (api_key if api_key is not None else get_study_env(key_env)).strip()
        if not resolved_key and sdk_client is None and http_client is None:
            raise ValueError(
                f"Missing {key_env} environment variable for provider {self.provider!r}."
            )
        self._api_key = resolved_key

        self._owned_client: Optional[Any] = None
        self._owned_loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_provider_client(self) -> Any:
        """Return injected client or a keep-alive client bound to the current running loop."""
        if self.provider in {"openai", "groq"}:
            if self._injected_sdk_client is not None:
                return self._injected_sdk_client
            loop = asyncio.get_running_loop()
            if self._owned_client is not None and self._owned_loop is loop:
                return self._owned_client
            if self.provider == "openai":
                self._owned_client = openai.AsyncOpenAI(
                    api_key=self._api_key,
                    timeout=self.timeout_seconds,
                    max_retries=0,
                )
            else:
                self._owned_client = groq.AsyncGroq(
                    api_key=self._api_key,
                    timeout=self.timeout_seconds,
                    max_retries=0,
                )
            self._owned_loop = loop
            return self._owned_client

        if self._injected_http_client is not None:
            return self._injected_http_client
        loop = asyncio.get_running_loop()
        if self._owned_client is not None and self._owned_loop is loop:
            return self._owned_client
        self._owned_client = httpx.AsyncClient(timeout=self.timeout_seconds)
        self._owned_loop = loop
        return self._owned_client

    async def aclose(self) -> None:
        """Close owned underlying SDK/HTTP clients without touching injected test doubles."""
        client = self._owned_client
        self._owned_client = None
        self._owned_loop = None
        if client is None:
            return
        if hasattr(client, "aclose"):
            await client.aclose()
        elif hasattr(client, "close"):
            await client.close()

    async def complete(self, system: str, user: str) -> LLMResult:
        """Execute a deterministic single completion with bounded 429/5xx retries."""
        loop = asyncio.get_running_loop()
        last_status: Optional[int] = None
        last_error_name = ""

        for attempt in range(self.max_retries + 1):
            started = loop.time()
            try:
                text, tokens_in, tokens_out, model_returned = await self._call_once(
                    system=system,
                    user=user,
                )
                latency_ms = round((loop.time() - started) * 1000.0, 2)
                return LLMResult(
                    text=text,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    latency_ms=latency_ms,
                    model_returned=model_returned,
                )
            except LLMCallError:
                raise
            except (
                _RetryableHTTPError,
                httpx.HTTPStatusError,
                openai.APIStatusError,
                groq.APIStatusError,
            ) as exc:
                status_code, headers = _extract_status_and_headers(exc)
                last_status = status_code
                last_error_name = type(exc).__name__
                if not _is_retryable_status(status_code):
                    raise LLMCallError(
                        f"{self.provider} request failed with HTTP {status_code} ({last_error_name})",
                        status_code=status_code,
                    ) from None
                if attempt >= self.max_retries:
                    break
                retry_after = _parse_retry_after(headers)
                if retry_after is None:
                    retry_after = getattr(exc, "retry_after", None)
                delay = (
                    retry_after
                    if retry_after is not None
                    else self.backoff_base_seconds * (2**attempt)
                )
                await self._sleep(delay)
            except (httpx.TimeoutException, httpx.TransportError, openai.APIConnectionError, groq.APIConnectionError) as exc:
                raise LLMCallError(
                    f"{self.provider} request transport failure ({type(exc).__name__})"
                ) from None
            except Exception as exc:
                raise LLMCallError(
                    f"{self.provider} request failed ({type(exc).__name__})"
                ) from None

        raise LLMCallError(
            f"{self.provider} request failed with HTTP {last_status} after {self.max_retries + 1} attempts "
            f"({last_error_name})",
            status_code=last_status,
        )

    async def _call_once(self, system: str, user: str) -> Tuple[str, int, int, str]:
        if self.provider in {"openai", "groq"}:
            return await self._call_chat_sdk(system=system, user=user)
        return await self._call_gemini_http(system=system, user=user)

    async def _call_chat_sdk(self, system: str, user: str) -> Tuple[str, int, int, str]:
        client = self._get_provider_client()
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
        }
        if self.provider == "openai":
            kwargs["max_completion_tokens"] = self.max_output_tokens
        else:
            kwargs["max_tokens"] = self.max_output_tokens

        response = await client.chat.completions.create(**kwargs)
        choices = getattr(response, "choices", None) or []
        if not choices or getattr(choices[0], "message", None) is None:
            raise LLMCallError(f"{self.provider} returned empty choices")
        text = choices[0].message.content or ""

        usage = getattr(response, "usage", None)
        tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
        tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)
        model_returned = str(getattr(response, "model", None) or self.model)
        return text, tokens_in, tokens_out, model_returned

    async def _call_gemini_http(self, system: str, user: str) -> Tuple[str, int, int, str]:
        http_client = self._get_provider_client()
        url = GEMINI_ENDPOINT_TEMPLATE.format(model=self.model)
        # Pass the API key via header so it never appears in logged/error URLs.
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        body = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        response = await http_client.post(url, headers=headers, json=body)
        if _is_retryable_status(response.status_code):
            retry_delay = _parse_gemini_retry_delay(response)
            raise _RetryableHTTPError(
                response.status_code,
                response.headers,
                retry_after=retry_delay,
            )
        if response.status_code >= 400:
            raise LLMCallError(
                f"gemini request failed with HTTP {response.status_code}",
                status_code=response.status_code,
            )

        payload = response.json()
        text = _extract_gemini_text(payload)
        usage = payload.get("usageMetadata") or {}
        tokens_in = int(usage.get("promptTokenCount") or 0)
        tokens_out = int(usage.get("candidatesTokenCount") or 0)
        model_returned = str(payload.get("modelVersion") or self.model)
        return text, tokens_in, tokens_out, model_returned
