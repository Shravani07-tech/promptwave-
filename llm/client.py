"""Unified LLM client: Groq primary, Gemini Flash fallback, JSON parsing, retries, and cost tracking."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

from google import genai
from google.genai import types
from groq import Groq
import requests

import config
from core.cache import get_cached_json, make_cache_key, set_cached_json


_PROVIDER_COOLDOWN: dict[str, float] = {}
log = logging.getLogger("signalmind.llm")
_KEY_STATUS_LOGGED = False
_SECRET_RE = re.compile(r"(gsk_|AIza|nvapi-|Bearer\s+)[A-Za-z0-9_\-\.]{4,}")


def _redact(text: str) -> str:
    return _SECRET_RE.sub(lambda m: m.group(1) + "***", text)


def _get_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val and not val.startswith("your_"):
        return val
    try:
        import streamlit as st

        if name in st.secrets:
            sval = str(st.secrets[name]).strip()
            if sval and not sval.startswith("your_"):
                return sval
    except Exception:
        pass
    return ""


def has_any_llm_key() -> bool:
    global _KEY_STATUS_LOGGED
    if not _KEY_STATUS_LOGGED:  # once per process: which key NAMES are visible (never the values)
        _KEY_STATUS_LOGGED = True
        status = {n: bool(_get_secret(n)) for n in ("GROQ_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY")}
        try:
            import streamlit as st
            names = sorted(st.secrets.keys())
        except Exception as exc:
            names = [f"<st.secrets unreadable: {type(exc).__name__}>"]
        log.warning("LLM key check: %s | top-level secret names: %s", status, names)
    return bool(
        _get_secret("GROQ_API_KEY")
        or _get_secret("GEMINI_API_KEY")
        or _get_secret("NVIDIA_API_KEY")
    )


@dataclass
class LLMCallResult:
    ok: bool
    data: dict[str, Any] | None = None
    raw_text: str = ""
    model: str | None = None
    provider: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    cost_inr: float = 0.0
    cached: bool = False
    error: str | None = None


def _estimate_cost(model: str | None, tokens_in: int, tokens_out: int) -> tuple[float, float]:
    if not model:
        return (0.0, 0.0)
    in_rate, out_rate = config.MODEL_PRICING_USD_PER_1M.get(model, (0.20, 0.40))
    usd = (tokens_in * in_rate + tokens_out * out_rate) / 1_000_000.0
    inr = usd * config.USD_TO_INR
    return (round(usd, 6), round(inr, 4))


def _parse_json_lenient(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    # Attempt extracting outermost JSON object
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("LLM output was not a JSON object")


def _call_groq(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[dict[str, Any], str, int, int]:
    api_key = _get_secret("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not configured")
    client = Groq(api_key=api_key, timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    content = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    tin = int(getattr(usage, "prompt_tokens", 0) or 0)
    tout = int(getattr(usage, "completion_tokens", 0) or 0)
    data = _parse_json_lenient(content)
    return (data, content, tin, tout)


def _call_gemini(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[dict[str, Any], str, int, int]:
    api_key = _get_secret("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not configured")
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=int(config.LLM_TIMEOUT_SECONDS * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    resp = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
        ),
    )
    content = getattr(resp, "text", "") or ""
    um = getattr(resp, "usage_metadata", None)
    tin = int(getattr(um, "prompt_token_count", 0) or 0)
    tout = int(getattr(um, "candidates_token_count", 0) or 0)
    data = _parse_json_lenient(content)
    return (data, content, tin, tout)


def _call_nvidia(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> tuple[dict[str, Any], str, int, int]:
    api_key = _get_secret("NVIDIA_API_KEY")
    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY not configured")
    url = f"{config.NVIDIA_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max(max_tokens, 1024),
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    resp = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=config.LLM_TIMEOUT_SECONDS,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"NVIDIA NIM HTTP {resp.status_code}: {resp.text[:250]}")
    body = resp.json()
    content = (((body.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
    usage = body.get("usage") or {}
    tin = int(usage.get("prompt_tokens", 0) or 0)
    tout = int(usage.get("completion_tokens", 0) or 0)
    data = _parse_json_lenient(content)
    return (data, content, tin, tout)


def call_llm_json(
    *,
    tier: Literal["fast", "strong"],
    system_prompt: str,
    user_prompt: str,
    evidence: str = "",
    temperature: float = 0.1,
    max_tokens: int = 1200,
    use_cache: bool = True,
) -> LLMCallResult:
    """Call Groq primary with automatic Gemini and NVIDIA NIM fallbacks, caching, retries, and cost metering."""
    groq_model = config.GROQ_FAST_MODEL if tier == "fast" else config.GROQ_STRONG_MODEL
    gemini_model = config.GEMINI_FAST_MODEL if tier == "fast" else config.GEMINI_STRONG_MODEL
    nvidia_model = config.NVIDIA_FAST_MODEL if tier == "fast" else config.NVIDIA_STRONG_MODEL
    cache_id = f"{groq_model}|{gemini_model}|{nvidia_model}"
    cache_key = make_cache_key(cache_id, system_prompt, user_prompt, evidence)

    if use_cache:
        cached = get_cached_json(cache_key)
        if cached is not None:
            return LLMCallResult(
                ok=True,
                data=cached.get("data"),
                raw_text=cached.get("raw_text", ""),
                model=cached.get("model", groq_model),
                provider="cache",
                tokens_in=0,
                tokens_out=0,
                cost_usd=0.0,
                cost_inr=0.0,
                cached=True,
            )

    errors: list[str] = []
    providers = [
        ("groq", groq_model, _call_groq),
        ("gemini", gemini_model, _call_gemini),
        ("nvidia", nvidia_model, _call_nvidia),
    ]

    timeout_s = config.LLM_TIMEOUT_SECONDS if tier == "fast" else max(config.LLM_TIMEOUT_SECONDS, 14)

    for prov_name, model_id, fn in providers:
        cool_key = f"{prov_name}:{model_id}"
        if time.time() < _PROVIDER_COOLDOWN.get(cool_key, 0.0):
            errors.append(f"{prov_name}({model_id}): skipped (cooldown)")
            continue
        for attempt in range(config.LLM_MAX_RETRIES):
            try:
                data, raw_text, tin, tout = fn(
                    model_id,
                    system_prompt,
                    user_prompt,
                    temperature,
                    max_tokens,
                )
                usd, inr = _estimate_cost(model_id, tin, tout)
                if use_cache:
                    set_cached_json(
                        cache_key,
                        {"data": data, "raw_text": raw_text, "model": model_id},
                    )
                return LLMCallResult(
                    ok=True,
                    data=data,
                    raw_text=raw_text,
                    model=model_id,
                    provider=prov_name,
                    tokens_in=tin,
                    tokens_out=tout,
                    cost_usd=usd,
                    cost_inr=inr,
                    cached=False,
                )
            except Exception as exc:
                err_msg = str(exc)
                log.warning("LLM %s %s failed: %s: %s", prov_name, model_id, type(exc).__name__, _redact(err_msg)[:300])
                errors.append(f"{prov_name}({model_id})#{attempt + 1}: {err_msg}")
                if any(tok in err_msg for tok in ("429", "rate_limit", "RESOURCE_EXHAUSTED")):
                    # Cooldown rate-limited model briefly so concurrent calls route straight to healthy providers
                    _PROVIDER_COOLDOWN[cool_key] = time.time() + 25.0
                elif "503" in err_msg or "UNAVAILABLE" in err_msg:
                    _PROVIDER_COOLDOWN[cool_key] = time.time() + 20.0
                elif "not configured" in err_msg or "model_not_found" in err_msg:
                    _PROVIDER_COOLDOWN[cool_key] = time.time() + 300.0
                # Fail fast to next fallback provider on missing key, model errors, rate limit (429), 503, or timeout
                if any(
                    tok in err_msg
                    for tok in (
                        "not configured",
                        "429",
                        "rate_limit",
                        "RESOURCE_EXHAUSTED",
                        "404",
                        "model_not_found",
                        "json_validate_failed",
                        "400",
                        "503",
                        "UNAVAILABLE",
                        "timed out",
                        "Timeout",
                    )
                ):
                    break
                time.sleep(0.2)

    return LLMCallResult(
        ok=False,
        data=None,
        error=" | ".join(errors) if errors else "No LLM provider available",
    )
