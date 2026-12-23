# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared OpenAI-compatible HTTP endpoint validation, URL normalization, retry predicates, and client pool sizing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

RETRYABLE_CLIENT_STATUS_CODES: frozenset[int] = frozenset({408, 429})

__all__ = [
    "RETRYABLE_CLIENT_STATUS_CODES",
    "RedactedApiKey",
    "build_httpx_client_limits",
    "build_image_generation_payload",
    "is_retryable_http_status",
    "redacted_api_key",
    "resolve_openai_api_url",
    "sanitize_endpoint_origin",
    "unwrap_api_key",
    "validate_http_endpoint_url",
]


def build_image_generation_payload(
    model: str, prompt: object, extra_body: Mapping[str, Any] | None
) -> dict[str, object]:
    """Build the JSON body for warmup and measured image generation requests."""
    body = dict(extra_body or {})
    size = body.get("size")
    if size is None:
        width, height = body.get("width"), body.get("height")
        if width is not None and height is not None:
            size = f"{width}x{height}"

    payload: dict[str, object] = {
        "model": model,
        "prompt": prompt,
        "n": int(body.pop("n", body.pop("num_outputs_per_prompt", 1)) or 1),
        "response_format": "b64_json",
    }
    if size is not None:
        payload["size"] = str(size)

    for key, value in body.items():
        if key in {"height", "width"}:
            continue
        payload.setdefault(key, value)
    return payload


class RedactedApiKey:
    """Bearer API key wrapper whose ``str`` and ``repr`` redact non-default secrets from CLI startup logs."""

    def __init__(self, value: str | RedactedApiKey) -> None:
        self._secret: str = value.reveal() if isinstance(value, RedactedApiKey) else str(value)

    def reveal(self) -> str:
        return self._secret

    def __bool__(self) -> bool:
        return bool(self._secret)

    def __repr__(self) -> str:
        if not self._secret or self._secret == "EMPTY":
            return repr(self._secret)
        return "'***'"

    def __str__(self) -> str:
        if not self._secret or self._secret == "EMPTY":
            return self._secret
        return "***"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RedactedApiKey):
            return self._secret == other._secret
        return False


def redacted_api_key(value: str | RedactedApiKey) -> RedactedApiKey:
    """``argparse`` type converter wrapping an API key in :class:`RedactedApiKey`."""
    return value if isinstance(value, RedactedApiKey) else RedactedApiKey(value)


def unwrap_api_key(value: object, default: str = "EMPTY") -> str:
    """Extract the underlying secret string from a :class:`RedactedApiKey` or plain string."""
    if isinstance(value, RedactedApiKey):
        return value.reveal()
    if isinstance(value, str):
        return value
    return default


def is_retryable_http_status(status_code: int) -> bool:
    """Return True for transient client (``408``/``429``) and server (``5xx``) HTTP status codes."""
    return status_code in RETRYABLE_CLIENT_STATUS_CODES or 500 <= status_code < 600


def validate_http_endpoint_url(raw_url: str, label: str = "endpoint_url") -> str:
    """Validate an HTTP(S) endpoint URL (port 1..65535, no userinfo/query/fragment) without echoing secrets."""
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ValueError(f"{label} must be a non-empty HTTP(S) URL")
    stripped = raw_url.strip()
    is_valid = False
    try:
        parsed = urlsplit(stripped)
        is_valid = (
            parsed.scheme in ("http", "https")
            and bool(parsed.hostname)
            and (parsed.port is None or 1 <= parsed.port <= 65535)
            and parsed.username is None
            and parsed.password is None
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        is_valid = False
    if not is_valid:
        raise ValueError(
            f"Invalid {label}: Endpoint base_url must be an HTTP(S) URL with a valid port (1..65535) "
            "and without embedded credentials, userinfo, query string, or fragment"
        ) from None
    return stripped


def sanitize_endpoint_origin(raw_url: str, *, preserve_path: bool = True) -> str:
    """Canonicalize an HTTP(S) base URL while dropping userinfo, query, and fragment without echoing raw input."""
    error_message: str | None = None
    scheme = ""
    hostname: str | None = None
    port: int | None = None
    clean_path = ""
    if not isinstance(raw_url, str) or not raw_url.strip():
        error_message = "Invalid endpoint URL: must include an http(s) scheme and hostname"
    else:
        try:
            parsed = urlsplit(raw_url.strip())
            scheme = parsed.scheme
            hostname = parsed.hostname
            if scheme not in ("http", "https") or not hostname:
                error_message = "Invalid endpoint URL: must include an http(s) scheme and hostname"
            else:
                port = parsed.port
                if port is not None and not (1 <= port <= 65535):
                    error_message = "Invalid port in endpoint URL: expected integer port in 1..65535"
                clean_path = parsed.path.rstrip("/") if preserve_path else ""
        except ValueError:
            error_message = "Invalid endpoint URL: malformed authority or port"

    if error_message is not None or hostname is None:
        raise ValueError(error_message or "Invalid endpoint URL") from None

    host_display = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    netloc = f"{host_display}:{port}" if port is not None else host_display
    return urlunsplit((scheme, netloc, clean_path, "", ""))


def resolve_openai_api_url(base_url: str, endpoint_suffix: str) -> str:
    """Resolve an OpenAI-compatible API endpoint URL (auto-inserting ``/v1`` when not already mounted)."""
    validated = validate_http_endpoint_url(base_url)
    canonical_origin = sanitize_endpoint_origin(validated, preserve_path=True)
    parsed = urlsplit(canonical_origin)
    suffix = endpoint_suffix if endpoint_suffix.startswith("/") else f"/{endpoint_suffix}"
    base_path = parsed.path.rstrip("/")
    if base_path.endswith(suffix):
        final_path = base_path
    elif base_path.endswith("/v1"):
        final_path = f"{base_path}{suffix}"
    else:
        final_path = f"{base_path}/v1{suffix}"
    return urlunsplit((parsed.scheme, parsed.netloc, final_path, "", ""))


def build_httpx_client_limits(max_concurrency: int) -> httpx.Limits:
    """Size ``httpx.Limits`` proportionally to configured concurrency to avoid connection churn or PoolTimeout."""
    effective_conc = max(1, int(max_concurrency))
    keepalive = max(20, effective_conc)
    connections = max(100, effective_conc * 2 + 16)
    return httpx.Limits(max_keepalive_connections=keepalive, max_connections=connections)
