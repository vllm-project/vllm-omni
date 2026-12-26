# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request construction and evaluation phases for SocialOmni."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from benchmarks.socialomni.client import RequestResult
from benchmarks.socialomni.dataset import (
    SocialOmniLevel1Sample,
)

RETRYABLE_STATUS = frozenset({408, 429})
LEVEL1_MAX_TOKENS = 32


def public_endpoint(url: str) -> str:
    endpoint = urlsplit(url)
    return endpoint._replace(netloc=endpoint.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl()


def chat_completions_url(base_url: str) -> str:
    endpoint = urlsplit(base_url)
    path = endpoint.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions" if path.endswith("/v1") else "/v1/chat/completions"
    return endpoint._replace(path=path).geturl()


def _headers(api_key_env: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key_env:
        token = os.environ.get(api_key_env)
        if not token:
            raise RuntimeError(f"API key environment variable is not set: {api_key_env}")
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _response_text(body: dict[str, Any]) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("invalid completion response: expected non-empty choices")
    if not isinstance(choices[0], dict):
        raise RuntimeError("invalid completion response: expected a choice object")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise RuntimeError("invalid completion response: expected a message object")
    if "content" not in message:
        raise RuntimeError("invalid completion response: missing message content")
    content = message["content"]
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        if any(
            not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str)
            for part in content
        ):
            raise RuntimeError("invalid completion response: expected text content parts")
        return "\n".join(part["text"].strip() for part in content).strip()
    if content is None:
        return ""
    raise RuntimeError("invalid completion response: unsupported message content")


async def request_chat_completion(
    session: aiohttp.ClientSession,
    *,
    api_url: str,
    payload: dict[str, Any],
    request_id: str,
    api_key_env: str | None = None,
    max_attempts: int = 3,
) -> RequestResult:
    """Send a chat completion, retrying transient errors up to max_attempts."""
    request_started = time.perf_counter()
    last = RequestResult(request_id=request_id, error="not attempted")
    for attempt in range(max_attempts):
        try:
            async with session.post(api_url, json=payload, headers=_headers(api_key_env)) as response:
                if response.status >= 400:
                    last = RequestResult(
                        request_id=request_id,
                        latency_s=time.perf_counter() - request_started,
                        error=f"HTTP {response.status}",
                    )
                    retry = response.status in RETRYABLE_STATUS or 500 <= response.status < 600
                else:
                    try:
                        body = json.loads(await response.read())
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        last = RequestResult(
                            request_id=request_id,
                            latency_s=time.perf_counter() - request_started,
                            error=f"invalid JSON response: {exc}",
                        )
                        retry = True
                    else:
                        if not isinstance(body, dict):
                            last = RequestResult(
                                request_id=request_id,
                                latency_s=time.perf_counter() - request_started,
                                error="invalid JSON response object",
                            )
                            retry = True
                        else:
                            usage = body.get("usage") or {}
                            if not isinstance(usage, dict):
                                usage = {}
                            try:
                                prompt_tokens = usage.get("prompt_tokens", 0)
                                completion_tokens = usage.get("completion_tokens", 0)
                                for count in (prompt_tokens, completion_tokens):
                                    if type(count) is not int or count < 0:
                                        raise ValueError("token counts must be non-negative integers")
                            except (TypeError, ValueError, OverflowError) as exc:
                                return RequestResult(
                                    request_id=request_id,
                                    latency_s=time.perf_counter() - request_started,
                                    error=f"invalid token usage: {exc}",
                                )
                            elapsed = time.perf_counter() - request_started
                            return RequestResult(
                                request_id=request_id,
                                text=_response_text(body),
                                is_success=True,
                                latency_s=elapsed,
                                prompt_tokens=prompt_tokens,
                                completion_tokens=completion_tokens,
                            )
        except RuntimeError as exc:
            return RequestResult(
                request_id=request_id,
                latency_s=time.perf_counter() - request_started,
                error=str(exc),
            )
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            last = RequestResult(
                request_id=request_id,
                latency_s=time.perf_counter() - request_started,
                error=f"{type(exc).__name__}: {public_endpoint(api_url)}",
            )
            retry = True
        if not retry or attempt + 1 == max_attempts:
            return last
        await asyncio.sleep(2**attempt)
    return last


def parse_choice(text: str, choices: Sequence[str]) -> str:
    content = (text or "").strip().upper()
    alphabet = "".join(re.escape(choice) for choice in choices)
    match = re.fullmatch(rf"(?:(?:ANSWER|CHOICE)\s*(?:IS|:)?\s*)?([{alphabet}])[.)]?", content) or re.fullmatch(
        rf"\\?BOXED\s*\{{\s*([{alphabet}])\s*\}}", content
    )
    return match.group(1) if match else ""


def build_level1_result_records(
    samples: Sequence[SocialOmniLevel1Sample], results: Sequence[RequestResult]
) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": sample.sample_id,
            "gold_answer": sample.gold_answer,
            "predicted_answer": (parse_choice(result.text, ("A", "B", "C", "D")) if result.is_success else ""),
            "visibility": sample.visibility,
            "is_success": result.is_success,
            "raw_response": result.text,
            "request": asdict(result),
        }
        for sample, result in zip(samples, results, strict=True)
    ]


def build_level1_prompt(sample: SocialOmniLevel1Sample) -> str:
    options = "\n".join(
        f"{letter}. {option}" for letter, option in zip(("A", "B", "C", "D"), sample.options, strict=True)
    )
    return (
        f"{sample.question}\n{options}\nUse the video and its audio. "
        "Reply only as Answer: X, where X is A, B, C, or D. Do not include an explanation."
    )


def model_payload(model: str, prompt: str, video_path: str, max_tokens: int) -> dict[str, Any]:
    video = base64.b64encode(Path(video_path).read_bytes()).decode("ascii")
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{video}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "mm_processor_kwargs": {"use_audio_in_video": True},
        "modalities": ["text"],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }


async def _request_model(
    session: aiohttp.ClientSession,
    *,
    model: str,
    base_url: str,
    prompt: str,
    video_path: str,
    max_tokens: int,
    request_id: str,
) -> RequestResult:
    try:
        payload = await asyncio.to_thread(model_payload, model, prompt, video_path, max_tokens)
    except OSError as exc:
        return RequestResult(request_id=request_id, error=f"media preparation failed: {exc}")
    return await request_chat_completion(
        session, api_url=chat_completions_url(base_url), payload=payload, request_id=request_id
    )


def make_level1_send_fn(
    model: str, base_url: str
) -> Callable[[aiohttp.ClientSession, SocialOmniLevel1Sample], Awaitable[RequestResult]]:
    async def send(session: aiohttp.ClientSession, sample: SocialOmniLevel1Sample) -> RequestResult:
        return await _request_model(
            session,
            model=model,
            base_url=base_url,
            prompt=build_level1_prompt(sample),
            video_path=sample.video_path,
            max_tokens=LEVEL1_MAX_TOKENS,
            request_id=sample.sample_id,
        )

    return send
