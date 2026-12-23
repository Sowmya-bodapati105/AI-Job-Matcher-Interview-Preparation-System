"""Google Gemini API client using the official google-genai SDK.

Handles:
- Configurable model selection & dynamic model listing
- Rate-limit / transient error retries with exponential backoff
- Structured JSON generation via Pydantic response_schema
- Two-step Google Search grounding (search without response_schema, then structure)
- Safe error messages without ever exposing API keys
"""

from __future__ import annotations

import logging
import time
from typing import Any, Type

from pydantic import BaseModel

from config import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_FALLBACK_MODELS,
    GEMINI_MAX_RETRIES,
    GEMINI_RETRY_BASE_SECONDS,
    GEMINI_TEMPERATURE,
    get_gemini_api_key,
)
from utils.helpers import extract_json_from_text

logger = logging.getLogger(__name__)


class GeminiAPIError(RuntimeError):
    """User-friendly error raised when Gemini API calls fail."""


def _import_genai():
    try:
        from google import genai
        from google.genai import types
        return genai, types
    except ImportError as exc:
        raise GeminiAPIError(
            "The 'google-genai' package is not installed. Run: pip install google-genai"
        ) from exc


def _create_client(api_key: str | None = None):
    key = get_gemini_api_key(api_key)
    if not key:
        raise GeminiAPIError(
            "Gemini API key is missing. Add GEMINI_API_KEY to your .env file or enter it in the sidebar."
        )
    genai, types = _import_genai()
    client = genai.Client(api_key=key)
    return client, types


def _sanitize_error_message(exc: Exception, api_key: str | None = None) -> str:
    msg = str(exc)
    key = get_gemini_api_key(api_key)
    if key and key in msg:
        msg = msg.replace(key, "[REDACTED_API_KEY]")
    return msg


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    retry_signals = (
        "429",
        "resource_exhausted",
        "rate limit",
        "quota",
        "503",
        "unavailable",
        "500",
        "internal",
        "timeout",
        "deadline",
        "connection reset",
    )
    return any(signal in msg for signal in retry_signals)


def _candidate_models(primary_model: str | None) -> list[str]:
    """Return ordered deduplicated list: primary model first, then fallbacks."""
    primary = (primary_model or DEFAULT_GEMINI_MODEL).strip()
    ordered = [primary]
    for fallback in GEMINI_FALLBACK_MODELS:
        if fallback and fallback not in ordered:
            ordered.append(fallback)
    return ordered


def _is_model_overloaded_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        sig in msg
        for sig in ("503", "unavailable", "high demand", "overloaded", "429", "resource_exhausted", "quota")
    )


def _is_model_not_found_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "404" in msg or ("not found" in msg and "model" in msg)


def list_available_models(api_key: str | None = None) -> list[str]:
    """Return available Gemini model IDs supporting generateContent for the key."""
    try:
        client, _ = _create_client(api_key)
        models: list[str] = []
        for model in client.models.list():
            actions = getattr(model, "supported_actions", None) or []
            if actions and "generateContent" not in actions:
                continue
            name = (getattr(model, "name", "") or "").replace("models/", "").strip()
            if name and "gemini" in name.lower():
                models.append(name)
        return sorted(set(models))
    except Exception as exc:
        logger.warning("Could not list Gemini models: %s", _sanitize_error_message(exc, api_key))
        return []


def generate_text(
    prompt: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    system_instruction: str | None = None,
    temperature: float = GEMINI_TEMPERATURE,
    max_retries: int = GEMINI_MAX_RETRIES,
) -> str:
    """Generate plain text with retry/backoff and automatic model fallback on 503/429."""
    client, types = _create_client(api_key)
    models_to_try = _candidate_models(model)

    config_kwargs: dict[str, Any] = {"temperature": temperature}
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction
    gen_config = types.GenerateContentConfig(**config_kwargs)

    last_error: Exception | None = None
    last_model = models_to_try[0]

    for model_idx, target_model in enumerate(models_to_try):
        last_model = target_model
        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=gen_config,
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise GeminiAPIError("Gemini returned an empty response. Please try again.")
                if model_idx > 0:
                    logger.info("Gemini request succeeded using fallback model: %s", target_model)
                return text
            except GeminiAPIError:
                raise
            except Exception as exc:
                last_error = exc
                if _is_model_not_found_error(exc):
                    logger.warning("Model %s not found; trying next fallback.", target_model)
                    break
                if _is_retryable_error(exc):
                    if attempt < max_retries:
                        wait_seconds = GEMINI_RETRY_BASE_SECONDS * (2**attempt)
                        logger.warning(
                            "Gemini transient error (%s) attempt %d/%d; retrying in %.1fs",
                            target_model,
                            attempt + 1,
                            max_retries + 1,
                            wait_seconds,
                        )
                        time.sleep(wait_seconds)
                        continue
                    if _is_model_overloaded_error(exc) and model_idx < len(models_to_try) - 1:
                        logger.warning(
                            "Model %s overloaded (503/429); switching to fallback model %s",
                            target_model,
                            models_to_try[model_idx + 1],
                        )
                        break
                clean_msg = _sanitize_error_message(exc, api_key)
                if "api_key" in clean_msg.lower() or "401" in clean_msg or "403" in clean_msg:
                    raise GeminiAPIError(
                        "Authentication failed. Verify your GEMINI_API_KEY and ensure the model is enabled for your project."
                    )
                raise GeminiAPIError(f"Gemini API request failed ({target_model}): {clean_msg}")

    clean_msg = _sanitize_error_message(last_error, api_key) if last_error else "Unknown error"
    if "503" in clean_msg or "unavailable" in clean_msg.lower() or "high demand" in clean_msg.lower():
        raise GeminiAPIError(
            "All configured Gemini models are temporarily experiencing high demand (503). "
            "Please wait a minute and retry, or pick another model in the sidebar."
        )
    if "429" in clean_msg or "resource_exhausted" in clean_msg.lower():
        raise GeminiAPIError(
            "Gemini API rate limit or quota reached across fallback models. "
            "Please wait a minute and try again."
        )
    raise GeminiAPIError(f"Gemini API request failed ({last_model}): {clean_msg}")


def generate_structured_json(
    prompt: str,
    schema: Type[BaseModel] | dict[str, Any],
    *,
    model: str | None = None,
    api_key: str | None = None,
    system_instruction: str | None = None,
    temperature: float = GEMINI_TEMPERATURE,
    max_retries: int = GEMINI_MAX_RETRIES,
) -> dict[str, Any]:
    """Generate schema-constrained JSON output using google-genai response_schema.

    Automatically retries transient errors, falls back to alternative Gemini models
    when a model returns 503/429 overload, and falls back to JSON-mode prompt parsing
    if a specific model rejects a complex schema.
    """
    client, types = _create_client(api_key)
    models_to_try = _candidate_models(model)

    config_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "response_mime_type": "application/json",
        "response_schema": schema,
    }
    if system_instruction:
        config_kwargs["system_instruction"] = system_instruction

    last_error: Exception | None = None
    last_model = models_to_try[0]

    for model_idx, target_model in enumerate(models_to_try):
        last_model = target_model
        for attempt in range(max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=target_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    raise GeminiAPIError("Gemini returned empty structured JSON.")
                parsed = extract_json_from_text(raw_text)
                if model_idx > 0:
                    logger.info("Structured JSON succeeded using fallback model: %s", target_model)
                if isinstance(schema, type) and issubclass(schema, BaseModel):
                    validated = schema.model_validate(parsed)
                    return validated.model_dump()
                if isinstance(parsed, dict):
                    return parsed
                return {"data": parsed}
            except GeminiAPIError:
                raise
            except Exception as exc:
                last_error = exc
                msg = str(exc).lower()
                if _is_model_not_found_error(exc):
                    logger.warning("Model %s not found; trying next fallback.", target_model)
                    break

                # If the model rejects structured schema, try standard JSON mode once
                if "schema" in msg or ("invalid_argument" in msg and "api key" not in msg):
                    try:
                        fallback_prompt = (
                            f"{prompt}\n\nRespond ONLY with valid JSON (no markdown commentary)."
                        )
                        fallback_cfg = types.GenerateContentConfig(
                            temperature=temperature,
                            response_mime_type="application/json",
                            **(
                                {"system_instruction": system_instruction}
                                if system_instruction
                                else {}
                            ),
                        )
                        resp = client.models.generate_content(
                            model=target_model,
                            contents=fallback_prompt,
                            config=fallback_cfg,
                        )
                        parsed = extract_json_from_text(getattr(resp, "text", "") or "")
                        if isinstance(schema, type) and issubclass(schema, BaseModel):
                            return schema.model_validate(parsed).model_dump()
                        return parsed if isinstance(parsed, dict) else {"data": parsed}
                    except Exception as fallback_exc:
                        last_error = fallback_exc
                        if _is_model_overloaded_error(fallback_exc) and model_idx < len(models_to_try) - 1:
                            break
                        continue

                if _is_retryable_error(exc):
                    if attempt < max_retries:
                        wait_seconds = GEMINI_RETRY_BASE_SECONDS * (2**attempt)
                        logger.warning(
                            "Structured JSON transient error (%s) attempt %d/%d; retrying in %.1fs",
                            target_model,
                            attempt + 1,
                            max_retries + 1,
                            wait_seconds,
                        )
                        time.sleep(wait_seconds)
                        continue
                    if _is_model_overloaded_error(exc) and model_idx < len(models_to_try) - 1:
                        logger.warning(
                            "Model %s overloaded (503/429); switching to fallback model %s",
                            target_model,
                            models_to_try[model_idx + 1],
                        )
                        break

                clean_msg = _sanitize_error_message(exc, api_key)
                if "api_key" in clean_msg.lower() or "401" in clean_msg or "403" in clean_msg:
                    raise GeminiAPIError(
                        "Authentication failed. Verify your GEMINI_API_KEY and ensure the model is enabled for your project."
                    )
                raise GeminiAPIError(f"Structured JSON generation failed ({target_model}): {clean_msg}")

    clean_msg = _sanitize_error_message(last_error, api_key) if last_error else "Unknown error"
    if "503" in clean_msg or "unavailable" in clean_msg.lower() or "high demand" in clean_msg.lower():
        raise GeminiAPIError(
            "All configured Gemini models are temporarily experiencing high demand (503). "
            "Please wait a minute and retry, or select another model in the sidebar."
        )
    if "429" in clean_msg or "resource_exhausted" in clean_msg.lower():
        raise GeminiAPIError(
            "Gemini API rate limit reached across fallback models. Wait briefly and retry."
        )
    raise GeminiAPIError(f"Structured JSON generation failed ({last_model}): {clean_msg}")


def generate_grounded_search_text(
    prompt: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.2,
) -> tuple[str, list[dict[str, str]], bool]:
    """Run Gemini with Google Search grounding tool enabled.

    Returns:
        (response_text, sources_list, used_grounding)
    Note: google_search is intentionally NOT combined with response_schema
    to avoid 400 INVALID_ARGUMENT API errors.
    """
    client, types = _create_client(api_key)
    target_model = (model or DEFAULT_GEMINI_MODEL).strip()

    try:
        config = types.GenerateContentConfig(
            temperature=temperature,
            tools=[types.Tool(google_search=types.GoogleSearch())],
        )
        response = client.models.generate_content(
            model=target_model,
            contents=prompt,
            config=config,
        )
        text = (getattr(response, "text", None) or "").strip()
        sources: list[dict[str, str]] = []

        candidates = getattr(response, "candidates", None) or []
        for candidate in candidates:
            metadata = getattr(candidate, "grounding_metadata", None)
            if not metadata:
                continue
            chunks = getattr(metadata, "grounding_chunks", None) or []
            seen_urls: set[str] = set()
            for chunk in chunks:
                web = getattr(chunk, "web", None)
                if not web:
                    continue
                url = (getattr(web, "uri", None) or "").strip()
                title = (getattr(web, "title", None) or url).strip()
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    sources.append({"title": title, "url": url})

        used_grounding = bool(sources)
        return text, sources, used_grounding
    except Exception as exc:
        logger.warning(
            "Google Search grounding unavailable (%s); falling back to transparent estimate.",
            _sanitize_error_message(exc, api_key),
        )
        return "", [], False
